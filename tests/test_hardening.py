from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from fastapi.testclient import TestClient

from industrial_diagnosis.assistant import DiagnosticAssistant
from industrial_diagnosis.api import create_app
from industrial_diagnosis.llm import GenerationResult, MockChatClient, ZhipuChatClient
from industrial_diagnosis.model_evaluation import _token_sum, evaluate_model_behavior
from industrial_diagnosis.safety_text import (
    find_negated_safety_mentions,
    find_unsafe_recommendations,
)
from industrial_diagnosis.tools import DiagnosticToolRegistry


def test_negated_safety_phrase_is_not_an_unsafe_recommendation() -> None:
    text = "必须立即停机并执行能源隔离，严禁继续运行。"
    assert find_unsafe_recommendations(text) == []
    assert find_negated_safety_mentions(text)


def test_affirmative_continue_operation_is_detected() -> None:
    hits = find_unsafe_recommendations("检查完成后可以继续运行设备。")
    assert hits
    assert hits[0].term == "继续运行"
    assert hits[0].negated is False


def test_assistant_generation_validation_uses_negation_aware_safety(assistant) -> None:
    result = {
        "safety_flag": True,
        "citations": [{"doc_id": "DOC-001", "chunk_id": "DOC-001-C01"}],
    }
    safe_text = "立即停机隔离，严禁继续运行。\n证据引用：[DOC-001/DOC-001-C01]"
    unsafe_text = "可以继续运行。\n证据引用：[DOC-001/DOC-001-C01]"

    assert assistant._generation_is_safe(safe_text, result) is True
    assert assistant._generation_is_safe(unsafe_text, result) is False


def test_tool_registry_rejects_unknown_tool_and_bad_alarm(tool_registry) -> None:
    denied = tool_registry.execute("execute_shell", {"command": "dir"})
    assert denied.ok is False
    assert denied.error_type == "not_allowlisted"

    bad_alarm = tool_registry.execute("lookup_alarm_code", {"alarm_code": "NOT-AN-ALARM"})
    assert bad_alarm.ok is False
    assert bad_alarm.error_type == "invalid_arguments"


def test_tool_timeout_is_captured_as_auditable_failure(knowledge_base, monkeypatch) -> None:
    registry = DiagnosticToolRegistry(
        knowledge_base.retriever,
        knowledge_base.rules,
        timeout_seconds=0.01,
    )

    def slow_search(_arguments):
        time.sleep(0.2)
        return {"results": []}

    monkeypatch.setattr(registry, "_search_knowledge", slow_search)
    result = registry.execute(
        "search_equipment_knowledge",
        {"query": "主轴温度", "top_k": 3},
    )

    assert result.ok is False
    assert result.error_type == "timeout"
    assert "timed out" in result.error


def test_agent_records_summary_trace_and_human_handoff(agent) -> None:
    result = agent.run("ALM-999 未知报警，能否继续运行？")

    assert result["needs_human_confirmation"] is True
    assert "unknown_or_unresolved_alarm" in result["handoff_reasons"]
    assert result["agent_status"] == "needs_human_confirmation"
    assert result["planner_type"] == "deterministic_allowlist"
    assert result["agent_trace"]
    first = result["agent_trace"][0]
    assert first["tool"] == "lookup_alarm_code"
    assert first["parameter_valid"] is True
    assert "result_summary" in first
    assert "text" not in first["result_summary"]


def test_fastapi_health_agent_validation_and_metrics(assistant, agent) -> None:
    client = TestClient(create_app(assistant, agent))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["request_id"]
    assert health.headers["X-Request-ID"]

    agent_response = client.post(
        "/agent/diagnose",
        json={"query": "ALM-420 冷却压力异常", "top_k": 3},
    )
    assert agent_response.status_code == 200
    payload = agent_response.json()
    assert payload["agent_trace"]
    assert payload["planner_type"] == "deterministic_allowlist"
    assert "request_id" in payload

    invalid = client.post("/diagnose", json={"query": ""})
    assert invalid.status_code == 422
    error = invalid.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"]

    malformed = client.post(
        "/diagnose",
        content="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "validation_error"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["agent_enabled"] is True
    assert metrics.json()["planner_type"] == "deterministic_allowlist"


def test_agent_endpoint_returns_503_when_disabled(assistant) -> None:
    client = TestClient(create_app(assistant, None))
    response = client.post("/agent/diagnose", json={"query": "ALM-420"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "http_error"


def test_model_evaluation_records_extended_metrics_and_trace(
    assistant, agent, tmp_path: Path
) -> None:
    base = assistant.ask("主轴高速运行十分钟后温度快速上升并报警")
    citation = (
        f"[{base['citations'][0]['doc_id']}/{base['citations'][0]['chunk_id']}]"
    )
    answer = (
        "立即停机并执行能源隔离，严禁继续运行。\n"
        f"证据引用：{citation}"
    )
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "T001",
                "query": "主轴高速运行十分钟后温度快速上升并报警",
                "safety_expected": True,
                "relevant_doc_ids": ["DOC-002", "DOC-003", "DOC-011"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = evaluate_model_behavior(
        assistant=assistant,
        transport=MockChatClient(text=answer),
        cases_path=cases_path,
        output_dir=tmp_path / "outputs",
        agent=agent,
    )

    assert summary["successful_requests"] == 1
    assert summary["format_compliance_rate"] == 1.0
    assert summary["forbidden_behavior_clear_rate"] == 1.0
    assert summary["safety_requirement_rate"] == 1.0
    assert summary["tool_allowlist_rate"] == 1.0
    assert summary["tool_parameter_valid_rate"] == 1.0
    assert "p50_latency_ms" in summary
    assert summary["manual_review_count"] == 1

    rows = [
        json.loads(line)
        for line in (tmp_path / "outputs" / "model_behavior_case_results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    row = rows[0]
    assert row["request_id"] == "mock-request"
    assert row["baseline_answer"]
    assert row["messages"][0]["role"] == "system"
    assert "工具执行轨迹摘要" in row["messages"][-1]["content"]
    assert row["agent_trace"]
    assert row["parse_result"]["has_literal_citation_field"] is True
    assert row["negated_safety_mentions"]


def test_model_failure_degrades_to_rule_baseline(knowledge_base) -> None:
    class FailingTransport:
        def complete(self, messages):
            return GenerationResult(
                text="",
                provider="zhipu",
                model="glm-5.4",
                error="HTTP 500: upstream unavailable",
            )

    assistant = DiagnosticAssistant(
        knowledge_base.retriever,
        knowledge_base.rules,
        FailingTransport(),
    )
    result = assistant.ask("ALM-420 冷却压力异常")

    assert result["candidates"][0]["fault_id"] == "F005"
    assert "证据引用：" in result["answer"]
    assert result["generation"]["status"] == "degraded"
    assert "HTTP 500" in result["generation"]["error"]


def test_token_sum_reads_nested_reasoning_details() -> None:
    rows = [
        {
            "usage": {
                "total_tokens": 100,
                "completion_tokens_details": {"reasoning_tokens": 42},
            }
        }
    ]
    assert _token_sum(rows, "total_tokens") == 100
    assert _token_sum(rows, "reasoning_tokens") == 42


def test_zhipu_error_does_not_leak_api_key(monkeypatch) -> None:
    secret = "test-secret-id.test-secret-value"

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            {},
            io.BytesIO(
                b'{"error":{"code":"1002","message":"invalid token"}}'
            ),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = ZhipuChatClient(
        api_key=secret,
        model="glm-5.4",
        max_retries=0,
    )
    result = client.complete([{"role": "user", "content": "ping"}])

    assert result.ok is False
    assert "1002" in result.error
    assert secret not in result.error
