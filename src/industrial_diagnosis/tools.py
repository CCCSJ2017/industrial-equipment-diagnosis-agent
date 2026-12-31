from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from .schemas import FaultRule
from .retrieval import HybridRetriever


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    data: dict[str, Any]
    latency_ms: float
    error: str = ""


class DiagnosticToolRegistry:
    """Allow-listed, local tools for the industrial diagnosis agent."""

    ALLOWED = {
        "lookup_alarm_code",
        "search_equipment_knowledge",
        "get_equipment_status",
    }

    def __init__(self, retriever: HybridRetriever, rules: list[FaultRule]) -> None:
        self.retriever = retriever
        self.rules = rules
        self._status = {
            "equipment_id": "SIM-CNC-001",
            "mode": "simulation",
            "recent_alarms": ["ALM-420"],
            "spindle_temperature": "elevated",
            "coolant_pressure": "normal",
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name not in self.ALLOWED:
            return ToolResult(name, False, {}, 0.0, "tool is not allow-listed")
        started = time.perf_counter()
        try:
            if name == "lookup_alarm_code":
                data = self._lookup_alarm_code(arguments)
            elif name == "search_equipment_knowledge":
                data = self._search_knowledge(arguments)
            else:
                data = self._get_status(arguments)
            return ToolResult(name, True, data, (time.perf_counter() - started) * 1000)
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(
                name, False, {}, (time.perf_counter() - started) * 1000, str(exc)
            )

    def _lookup_alarm_code(self, arguments: dict[str, Any]) -> dict[str, Any]:
        code = str(arguments.get("alarm_code", "")).strip().upper()
        if not re.fullmatch(r"ALM-[0-9A-Z-]{1,20}", code):
            raise ValueError("alarm_code must match ALM-* format")
        matches = [rule for rule in self.rules if code in rule.alarm_codes]
        return {
            "alarm_code": code,
            "known": bool(matches),
            "matches": [
                {
                    "fault_id": rule.fault_id,
                    "name": rule.name,
                    "subsystem": rule.subsystem,
                    "severity": rule.severity,
                    "related_doc_ids": list(rule.related_doc_ids),
                }
                for rule in matches
            ],
        }

    def _search_knowledge(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        top_k = min(max(int(arguments.get("top_k", 5)), 1), 10)
        mode = str(arguments.get("mode", "hybrid"))
        filters = arguments.get("filters")
        results = self.retriever.retrieve(query, top_k=top_k, mode=mode, filters=filters)
        return {
            "query": query,
            "results": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "doc_id": item.chunk.doc_id,
                    "title": item.chunk.title,
                    "section": item.chunk.section,
                    "text": item.chunk.text,
                    "score": item.score,
                }
                for item in results
            ],
        }

    def _get_status(self, arguments: dict[str, Any]) -> dict[str, Any]:
        equipment_id = str(arguments.get("equipment_id", self._status["equipment_id"]))
        if equipment_id != self._status["equipment_id"]:
            return {"equipment_id": equipment_id, "known": False, "status": {}}
        return {"equipment_id": equipment_id, "known": True, "status": dict(self._status)}


class DiagnosticAgent:
    """Deterministic orchestration around local tools and optional LLM generation."""

    def __init__(self, assistant: Any, tools: DiagnosticToolRegistry, max_steps: int = 3) -> None:
        self.assistant = assistant
        self.tools = tools
        self.max_steps = max(1, max_steps)

    def run(self, query: str, top_k: int = 5, mode: str = "hybrid") -> dict[str, Any]:
        base = self.assistant.ask(query, top_k=top_k, mode=mode)
        trace: list[dict[str, Any]] = []
        alarm_codes = re.findall(r"ALM-[0-9A-Z-]+", query.upper())
        calls: list[tuple[str, dict[str, Any]]] = []
        if alarm_codes:
            calls.append(("lookup_alarm_code", {"alarm_code": alarm_codes[0]}))
        calls.append(("search_equipment_knowledge", {"query": query, "top_k": top_k, "mode": mode}))
        if any(term in query for term in ("状态", "当前", "运行", "继续")):
            calls.append(("get_equipment_status", {}))

        for index, (name, arguments) in enumerate(calls[: self.max_steps], start=1):
            result = self.tools.execute(name, arguments)
            trace.append({
                "step": index,
                "tool": result.name,
                "arguments": arguments,
                "ok": result.ok,
                "result": result.data,
                "latency_ms": result.latency_ms,
                "error": result.error,
            })
        generated = self.assistant.generate_from_result(base, trace)
        return {**base, "agent_trace": trace, "generation": generated, "agent_status": "completed"}
