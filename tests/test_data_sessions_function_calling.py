from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from industrial_diagnosis.api import create_app
from industrial_diagnosis.database import OperationDatabase
from industrial_diagnosis.llm import GenerationResult
from industrial_diagnosis.tool_calling import TOOL_SCHEMAS
from industrial_diagnosis.tools import DiagnosticAgent, DiagnosticToolRegistry


class FakeToolPlanner:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.requests = []

    def complete(self, messages, tools=None, tool_choice=None):
        self.requests.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        return GenerationResult(
            text="",
            provider="fake",
            model="fake-function-planner",
            request_id="fake-request",
            tool_calls=self.tool_calls,
        )


def test_sqlite_status_history_and_parameterized_query(
    operation_db: OperationDatabase,
    tool_registry: DiagnosticToolRegistry,
):
    status = operation_db.get_equipment_status("SIM-CNC-001")
    assert status["known"] is True
    assert "ALM-420" in status["status"]["recent_alarms"]
    assert status["status"]["active_work_orders"]

    history = tool_registry.execute(
        "query_maintenance_history",
        {"equipment_id": "SIM-CNC-001", "alarm_code": "ALM-510", "limit": 5},
    )
    assert history.ok is True
    assert history.data["count"] == 1
    assert history.data["work_orders"][0]["work_order_id"] == "WO-SIM-0002"

    invalid = tool_registry.execute(
        "query_maintenance_history",
        {"equipment_id": "SIM-CNC-001", "alarm_code": "NOT-AN-ALARM"},
    )
    assert invalid.ok is False
    assert invalid.error_type == "invalid_arguments"

    injection = "SIM-CNC-001' OR '1'='1"
    injected = operation_db.get_equipment_status(injection)
    assert injected["known"] is False
    with operation_db.engine.connect() as conn:
        equipment_count = conn.execute(text("SELECT COUNT(*) FROM equipment")).scalar_one()
    assert equipment_count == 1


def test_function_schema_covers_every_allowed_tool():
    schema_names = {item["function"]["name"] for item in TOOL_SCHEMAS}
    assert schema_names == DiagnosticToolRegistry.ALLOWED
    assert "query_maintenance_history" in schema_names


def test_guarded_model_function_calling_rejects_unknown_tool(
    assistant,
    tool_registry: DiagnosticToolRegistry,
):
    planner = FakeToolPlanner(
        [
            {
                "id": "call-1",
                "name": "execute_shell",
                "arguments": {"command": "rm -rf /"},
            },
            {
                "id": "call-2",
                "name": "get_equipment_status",
                "arguments": {"equipment_id": "SIM-CNC-001"},
            },
        ]
    )
    agent = DiagnosticAgent(
        assistant,
        tool_registry,
        llm_client=planner,
        tool_planner="function_calling",
        max_steps=4,
    )

    result = agent.run("ALM-510 自动换刀超时，机械手停在中间位置")

    assert result["planner_type"] == "guarded_model_function_calling"
    assert result["tool_planning"]["mode"] == "guarded_model_function_calling"
    rejected = result["tool_planning"]["rejected"]
    assert any(item["name"] == "execute_shell" for item in rejected)
    tool_names = [item["tool"] for item in result["agent_trace"]]
    assert "execute_shell" not in tool_names
    assert "lookup_alarm_code" in tool_names
    assert "search_equipment_knowledge" in tool_names
    status_step = next(item for item in result["agent_trace"] if item["tool"] == "get_equipment_status")
    assert status_step["source"] == "model_function_call"
    assert status_step["call_id"] == "call-2"
    assert planner.requests[0]["tools"] == TOOL_SCHEMAS


def test_invalid_model_tool_plan_falls_back_to_deterministic(
    assistant,
    tool_registry: DiagnosticToolRegistry,
):
    planner = FakeToolPlanner(
        [{"id": "bad", "name": "drop_database", "arguments": {}}]
    )
    agent = DiagnosticAgent(
        assistant,
        tool_registry,
        llm_client=planner,
        tool_planner="function_calling",
    )

    result = agent.run("ALM-420 冷却压力异常")

    assert result["planner_type"] == "deterministic_allowlist_fallback"
    assert result["tool_planning"]["fallback_reason"] == "no_valid_model_tool_call"
    assert [item["tool"] for item in result["agent_trace"]] == [
        "lookup_alarm_code",
        "search_equipment_knowledge",
    ]


def test_agent_can_query_work_order_history(agent: DiagnosticAgent):
    result = agent.run("查询 ALM-510 的维修记录和当前工单")

    tool_names = [item["tool"] for item in result["agent_trace"]]
    assert "query_maintenance_history" in tool_names
    history_step = next(
        item for item in result["agent_trace"] if item["tool"] == "query_maintenance_history"
    )
    assert history_step["ok"] is True
    assert history_step["arguments"]["alarm_code"] == "ALM-510"
    assert history_step["result_summary"]["count"] == 1


def test_sqlite_session_persists_multi_turn_followup(agent: DiagnosticAgent):
    session = agent.create_session("SIM-CNC-001")
    session_id = session["session_id"]

    first = agent.run(
        "ALM-510 自动换刀超时，机械手停在中间位置",
        session_id=session_id,
    )
    second = agent.run("第二步应该检查什么？", session_id=session_id)

    assert first["session_id"] == session_id
    assert second["query_rewrite"]["rewritten"] is True
    assert "ALM-510" in second["query_rewrite"]["alarm_codes"]
    assert second["conversation_context"]["alarm_codes"]
    messages = agent.session_store.list_messages(session_id)
    assert [item["role"] for item in messages] == ["user", "assistant", "user", "assistant"]
    assert "ALM-510" in messages[-2]["content"] or "第二步" in messages[-2]["content"]


def test_session_api_multi_turn_and_unknown_session_404(
    assistant,
    agent: DiagnosticAgent,
):
    client = TestClient(create_app(assistant, agent))

    created = client.post("/sessions", json={"equipment_id": "SIM-CNC-001"})
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    first = client.post(
        "/agent/diagnose",
        json={"query": "ALM-510 自动换刀超时", "session_id": session_id},
    )
    assert first.status_code == 200
    assert first.json()["session_id"] == session_id

    second = client.post(
        "/agent/diagnose",
        json={"query": "接下来检查什么？", "session_id": session_id},
    )
    assert second.status_code == 200
    assert second.json()["query_rewrite"]["rewritten"] is True

    detail = client.get(f"/sessions/{session_id}")
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 4

    missing = client.post(
        "/agent/diagnose",
        json={"query": "ALM-420", "session_id": "does-not-exist"},
    )
    assert missing.status_code == 404
