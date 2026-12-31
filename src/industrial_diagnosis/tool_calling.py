from __future__ import annotations

from typing import Any


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_alarm_code",
            "description": "查询报警码对应的子系统、严重级别和本地故障规则。",
            "parameters": {
                "type": "object",
                "properties": {
                    "alarm_code": {
                        "type": "string",
                        "description": "设备报警码，例如 ALM-420。",
                    }
                },
                "required": ["alarm_code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_equipment_knowledge",
            "description": "按问题、设备、子系统和检索模式查询设备知识库片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或症状描述。"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid", "vector", "semantic", "bm25", "lexical"],
                        "default": "hybrid",
                    },
                    "filters": {
                        "type": "object",
                        "description": "可选元数据过滤条件，例如 equipment_id、subsystem、doc_type。",
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_equipment_status",
            "description": "读取模拟 SQLite 业务库中的设备状态、最近报警和未关闭工单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "equipment_id": {
                        "type": "string",
                        "description": "设备编号，例如 SIM-CNC-001；缺省为演示设备。",
                        "default": "SIM-CNC-001",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_maintenance_history",
            "description": "查询模拟 SQLite 业务库中的维修工单历史，可按报警码过滤。",
            "parameters": {
                "type": "object",
                "properties": {
                    "equipment_id": {"type": "string", "default": "SIM-CNC-001"},
                    "alarm_code": {"type": "string", "description": "可选报警码过滤。"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                },
                "required": ["equipment_id"],
                "additionalProperties": False,
            },
        },
    },
]


def tool_names() -> list[str]:
    return [item["function"]["name"] for item in TOOL_SCHEMAS]
