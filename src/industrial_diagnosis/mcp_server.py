from __future__ import annotations

import json
from typing import Any

from .tools import DiagnosticToolRegistry


def create_mcp_server(registry: DiagnosticToolRegistry):
    """Create a stdio MCP server exposing only the existing allow-listed tools."""
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("industrial-equipment-diagnosis")

    def execute(tool_name: str, arguments: dict[str, Any]) -> str:
        result = registry.execute(tool_name, arguments)
        return json.dumps(
            {
                "tool": result.name,
                "ok": result.ok,
                "data": result.data,
                "latency_ms": round(result.latency_ms, 3),
                "error": result.error,
                "error_type": result.error_type,
            },
            ensure_ascii=False,
        )

    @mcp.tool()
    def lookup_alarm_code(alarm_code: str) -> str:
        """查询报警码、子系统、严重级别和关联故障规则。"""
        return execute("lookup_alarm_code", {"alarm_code": alarm_code})

    @mcp.tool()
    def search_equipment_knowledge(query: str, top_k: int = 5, mode: str = "hybrid") -> str:
        """检索设备知识库，返回可引用片段 ID 和摘要。"""
        return execute(
            "search_equipment_knowledge",
            {"query": query, "top_k": top_k, "mode": mode},
        )

    @mcp.tool()
    def get_equipment_status(equipment_id: str = "SIM-CNC-001") -> str:
        """读取设备状态、最近报警和未关闭工单。"""
        return execute("get_equipment_status", {"equipment_id": equipment_id})

    @mcp.tool()
    def query_maintenance_history(
        equipment_id: str = "SIM-CNC-001",
        alarm_code: str = "",
        limit: int = 5,
    ) -> str:
        """查询维修工单历史，可按报警码过滤。"""
        arguments: dict[str, Any] = {"equipment_id": equipment_id, "limit": limit}
        if alarm_code:
            arguments["alarm_code"] = alarm_code
        return execute("query_maintenance_history", arguments)

    return mcp


def main() -> None:
    """Run with: python -m industrial_diagnosis.mcp_server."""
    from pathlib import Path

    from .database import OperationDatabase
    from .ingestion import build_knowledge_base

    root = Path.cwd()
    kb = build_knowledge_base(root / "data", root / "outputs")
    db = OperationDatabase(root / "outputs" / "equipment_operations.db", rules=kb.rules)
    registry = DiagnosticToolRegistry(kb.retriever, kb.rules, database=db)
    server = create_mcp_server(registry)
    server.run()


if __name__ == "__main__":
    main()
