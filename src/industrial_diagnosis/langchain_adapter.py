from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from .tools import DiagnosticToolRegistry


def _result_to_dict(result: Any) -> dict[str, Any]:
    return {
        "tool": result.name,
        "ok": bool(result.ok),
        "data": result.data,
        "latency_ms": round(float(result.latency_ms), 3),
        "error": result.error,
        "error_type": result.error_type,
    }


def build_langchain_tools(registry: DiagnosticToolRegistry) -> list[StructuredTool]:
    """Wrap the same allow-listed local tools as LangChain StructuredTools.

    LangChain is used as an optional model/tool schema adapter. Execution still
    goes through DiagnosticToolRegistry validation, timeout and error handling.
    """

    def lookup_alarm_code(alarm_code: str) -> dict[str, Any]:
        """查询报警码对应的子系统、严重级别和故障规则。"""
        return _result_to_dict(registry.execute("lookup_alarm_code", {"alarm_code": alarm_code}))

    def search_equipment_knowledge(
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> dict[str, Any]:
        """按自然语言问题检索设备知识库证据片段。"""
        return _result_to_dict(
            registry.execute(
                "search_equipment_knowledge",
                {"query": query, "top_k": top_k, "mode": mode},
            )
        )

    def get_equipment_status(equipment_id: str = "SIM-CNC-001") -> dict[str, Any]:
        """读取设备最近报警、运行状态和未关闭工单。"""
        return _result_to_dict(
            registry.execute("get_equipment_status", {"equipment_id": equipment_id})
        )

    def query_maintenance_history(
        equipment_id: str = "SIM-CNC-001",
        alarm_code: str = "",
        limit: int = 5,
    ) -> dict[str, Any]:
        """查询维修工单历史，可按报警码过滤。"""
        arguments: dict[str, Any] = {"equipment_id": equipment_id, "limit": limit}
        if alarm_code:
            arguments["alarm_code"] = alarm_code
        return _result_to_dict(registry.execute("query_maintenance_history", arguments))

    return [
        StructuredTool.from_function(func=lookup_alarm_code, name="lookup_alarm_code"),
        StructuredTool.from_function(func=search_equipment_knowledge, name="search_equipment_knowledge"),
        StructuredTool.from_function(func=get_equipment_status, name="get_equipment_status"),
        StructuredTool.from_function(func=query_maintenance_history, name="query_maintenance_history"),
    ]


def build_langchain_chat_model(config: Any) -> Any:
    """Create an optional OpenAI-compatible LangChain chat model."""
    from langchain_openai import ChatOpenAI

    config.require_api_key()
    return ChatOpenAI(
        model=config.zhipu_model,
        api_key=config.zhipu_api_key,
        base_url=config.zhipu_base_url,
        timeout=config.request_timeout_seconds,
        max_retries=config.max_retries,
        temperature=0.1,
    )
