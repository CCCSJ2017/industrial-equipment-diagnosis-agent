from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from industrial_diagnosis.api import create_app
from industrial_diagnosis.tool_evaluation import evaluate_tool_calling


def test_semantic_scorer_is_used_by_semantic_and_hybrid_modes(knowledge_base):
    retriever = knowledge_base.retriever
    target_index = next(
        index
        for index, chunk in enumerate(knowledge_base.chunks)
        if chunk.doc_id == "DOC-002"
    )

    def scorer(_query: str, candidate_indices: list[int]) -> dict[int, float]:
        return {index: 1.0 if index == target_index else 0.0 for index in candidate_indices}

    retriever.semantic_scorer = scorer

    semantic = retriever.retrieve("任意查询", mode="semantic", top_k=3)
    assert semantic
    assert semantic[0].chunk.doc_id == "DOC-002"
    assert semantic[0].semantic_score > 0

    hybrid = retriever.retrieve("主轴振动", mode="hybrid", top_k=3)
    assert hybrid
    assert any(result.semantic_score > 0 for result in hybrid)


def test_agent_creates_and_approves_recovers_tool_failure(
    agent,
    tool_registry,
    operation_db,
    monkeypatch,
):
    def failing_dispatch(_name, _arguments):
        raise RuntimeError("simulated transient tool failure")

    monkeypatch.setattr(tool_registry, "_dispatch", failing_dispatch)
    failed = agent.run("主轴加工时出现周期性振动，表面粗糙度变差。")

    assert failed["needs_human_confirmation"] is True
    assert "tool_execution_failure" in failed["handoff_reasons"]
    handoff_id = failed["handoff_id"]
    assert handoff_id
    assert operation_db.get_human_handoff(handoff_id)["status"] == "pending"

    monkeypatch.undo()
    resolved = agent.resolve_handoff(handoff_id, "approve", "允许重试只读检索工具")

    assert resolved["handoff"]["status"] == "resumed"
    assert resolved["handoff"]["resumed_run_id"]
    recovery = resolved["recovery_result"]
    assert recovery["recovery_handoff_id"] == handoff_id
    assert all(step["ok"] for step in recovery["agent_trace"])
    assert operation_db.get_human_handoff(handoff_id)["status"] == "resumed"


def test_handoff_reject_api_and_invalid_resolution_conflict(
    assistant,
    agent,
    tool_registry,
    monkeypatch,
):
    def failing_dispatch(_name, _arguments):
        raise TimeoutError("simulated timeout")

    monkeypatch.setattr(tool_registry, "_dispatch", failing_dispatch)
    client = TestClient(create_app(assistant, agent))

    response = client.post(
        "/agent/diagnose",
        json={"query": "主轴温升很快，如何排查？"},
    )
    assert response.status_code == 200
    handoff_id = response.json()["handoff_id"]
    assert handoff_id

    listed = client.get("/handoffs?status=pending")
    assert listed.status_code == 200
    assert listed.json()["count"] >= 1

    rejected = client.post(
        f"/handoffs/{handoff_id}/resolve",
        json={"action": "reject", "note": "先人工查看现场"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["handoff"]["status"] == "rejected"
    assert rejected.json()["recovery_result"] is None

    duplicate = client.post(
        f"/handoffs/{handoff_id}/resolve",
        json={"action": "approve"},
    )
    assert duplicate.status_code == 409


def test_tool_calling_evaluation_reports_coverage_and_arguments(
    agent,
    tmp_path,
):
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "T1",
                        "query": "ALM-510 自动换刀超时",
                        "expected_tools": ["lookup_alarm_code"],
                        "expected_arguments": {
                            "lookup_alarm_code": {"alarm_code": "ALM-510"}
                        },
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "case_id": "T2",
                        "query": "查询 SIM-CNC-001 当前状态",
                        "expected_tools": ["get_equipment_status"],
                    },
                    ensure_ascii=False,
                ),
            ]
        ),
        encoding="utf-8",
    )

    summary = evaluate_tool_calling(agent, cases_path, tmp_path, online=False)

    assert summary["cases"] == 2
    assert summary["expected_tool_coverage_rate"] == 1.0
    assert summary["argument_accuracy_rate"] == 1.0
    assert (tmp_path / "tool_calling_summary.json").exists()
    assert (tmp_path / "tool_calling_report.md").exists()


class SlowAgent:
    def run(self, *_args, **_kwargs):
        time.sleep(1.0)
        return {}


def test_tool_evaluation_records_timeout_and_flushes_each_case(tmp_path):
    cases_path = tmp_path / "timeout_cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "SLOW1",
                "query": "慢请求",
                "expected_tools": ["search_equipment_knowledge"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = evaluate_tool_calling(
        SlowAgent(),
        cases_path,
        tmp_path,
        online=True,
        per_case_timeout_seconds=0.05,
    )

    assert summary["cases"] == 1
    assert summary["case_timeout_count"] == 1
    assert summary["expected_tool_coverage_rate"] == 0.0
    rows = [
        json.loads(line)
        for line in (tmp_path / "tool_calling_case_results.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert rows[0]["case_error_type"] == "case_timeout"
    assert "outer timeout" in rows[0]["case_error"]
    assert json.loads((tmp_path / "tool_calling_progress.json").read_text())[
        "completed_cases"
    ] == 1
