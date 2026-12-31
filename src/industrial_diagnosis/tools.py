from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from .retrieval import HybridRetriever
from .schemas import FaultRule


@dataclass(frozen=True)
class ToolResult:
    name: str
    ok: bool
    data: dict[str, Any]
    latency_ms: float
    error: str = ""
    error_type: str = ""


class DiagnosticToolRegistry:
    """Allow-listed, local tools for the deterministic diagnosis orchestrator."""

    ALLOWED = {
        "lookup_alarm_code",
        "search_equipment_knowledge",
        "get_equipment_status",
    }

    def __init__(
        self,
        retriever: HybridRetriever,
        rules: list[FaultRule],
        timeout_seconds: float = 5.0,
    ) -> None:
        self.retriever = retriever
        self.rules = rules
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self._status = {
            "equipment_id": "SIM-CNC-001",
            "mode": "simulation",
            "recent_alarms": ["ALM-420"],
            "spindle_temperature": "elevated",
            "coolant_pressure": "normal",
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        if name not in self.ALLOWED:
            return ToolResult(
                name,
                False,
                {},
                0.0,
                "tool is not allow-listed",
                "not_allowlisted",
            )
        if not isinstance(arguments, dict):
            return ToolResult(
                name,
                False,
                {},
                0.0,
                "tool arguments must be an object",
                "invalid_arguments",
            )

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tool-{name}")
        future = executor.submit(self._dispatch, name, arguments)
        try:
            data = future.result(timeout=self.timeout_seconds)
            return ToolResult(
                name,
                True,
                data,
                (time.perf_counter() - started) * 1000,
            )
        except FutureTimeoutError:
            future.cancel()
            return ToolResult(
                name,
                False,
                {},
                (time.perf_counter() - started) * 1000,
                f"tool timed out after {self.timeout_seconds:.1f}s",
                "timeout",
            )
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(
                name,
                False,
                {},
                (time.perf_counter() - started) * 1000,
                str(exc),
                "invalid_arguments",
            )
        except Exception as exc:  # Tool failures must become auditable results.
            return ToolResult(
                name,
                False,
                {},
                (time.perf_counter() - started) * 1000,
                f"{type(exc).__name__}: {exc}",
                "tool_error",
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "lookup_alarm_code":
            return self._lookup_alarm_code(arguments)
        if name == "search_equipment_knowledge":
            return self._search_knowledge(arguments)
        return self._get_status(arguments)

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
        if mode not in {"hybrid", "vector", "lexical", "bm25"}:
            raise ValueError("mode must be hybrid, vector, lexical, or bm25")
        filters = arguments.get("filters")
        if filters is not None and not isinstance(filters, dict):
            raise ValueError("filters must be an object")
        results = self.retriever.retrieve(query, top_k=top_k, mode=mode, filters=filters)
        return {
            "query": query,
            "result_count": len(results),
            "chunk_ids": [item.chunk.chunk_id for item in results],
            "doc_ids": sorted({item.chunk.doc_id for item in results}),
            "top_results": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "doc_id": item.chunk.doc_id,
                    "title": item.chunk.title,
                    "section": item.chunk.section,
                    "score": round(float(item.score), 6),
                }
                for item in results[:3]
            ],
        }

    def _get_status(self, arguments: dict[str, Any]) -> dict[str, Any]:
        equipment_id = str(arguments.get("equipment_id", self._status["equipment_id"]))
        if equipment_id != self._status["equipment_id"]:
            return {"equipment_id": equipment_id, "known": False, "status": {}}
        return {"equipment_id": equipment_id, "known": True, "status": dict(self._status)}

    @staticmethod
    def summarize(name: str, data: dict[str, Any]) -> dict[str, Any]:
        if not data:
            return {}
        if name == "lookup_alarm_code":
            return {
                "alarm_code": data.get("alarm_code"),
                "known": data.get("known"),
                "match_count": len(data.get("matches", [])),
                "fault_ids": [item.get("fault_id") for item in data.get("matches", [])],
            }
        if name == "search_equipment_knowledge":
            return {
                "query": data.get("query"),
                "result_count": data.get("result_count"),
                "chunk_ids": data.get("chunk_ids", []),
                "doc_ids": data.get("doc_ids", []),
                "top_results": data.get("top_results", []),
            }
        if name == "get_equipment_status":
            status = data.get("status", {})
            return {
                "equipment_id": data.get("equipment_id"),
                "known": data.get("known"),
                "mode": status.get("mode"),
                "recent_alarm_count": len(status.get("recent_alarms", [])),
            }
        return data


class DiagnosticAgent:
    """Fixed-step, allow-list tool orchestrator.

    This is not an autonomous model function-calling agent. The local planner
    decides which deterministic tools may run; the optional LLM only organizes
    the already validated diagnosis and evidence.
    """

    def __init__(
        self,
        assistant: Any,
        tools: DiagnosticToolRegistry,
        max_steps: int = 3,
    ) -> None:
        self.assistant = assistant
        self.tools = tools
        self.max_steps = max(1, min(int(max_steps), 5))

    @staticmethod
    def plan_calls(query: str, top_k: int = 5, mode: str = "hybrid") -> list[tuple[str, dict[str, Any]]]:
        alarm_codes = re.findall(r"ALM-[0-9A-Z-]+", query.upper())
        calls: list[tuple[str, dict[str, Any]]] = []
        if alarm_codes:
            calls.append(("lookup_alarm_code", {"alarm_code": alarm_codes[0]}))
        calls.append(
            (
                "search_equipment_knowledge",
                {"query": query, "top_k": top_k, "mode": mode},
            )
        )
        if any(term in query for term in ("状态", "当前", "运行", "继续")):
            calls.append(("get_equipment_status", {}))
        return calls

    def run(self, query: str, top_k: int = 5, mode: str = "hybrid") -> dict[str, Any]:
        base = self.assistant.ask(query, top_k=top_k, mode=mode)
        trace: list[dict[str, Any]] = []

        for index, (name, arguments) in enumerate(
            self.plan_calls(query, top_k, mode)[: self.max_steps],
            start=1,
        ):
            result = self.tools.execute(name, arguments)
            trace.append(
                {
                    "step": index,
                    "tool": result.name,
                    "arguments": arguments,
                    "ok": result.ok,
                    "parameter_valid": result.error_type != "invalid_arguments",
                    "error_type": result.error_type,
                    "result_summary": self.tools.summarize(result.name, result.data),
                    "citation_ids": [
                        item.get("chunk_id")
                        for item in result.data.get("top_results", [])
                        if isinstance(item, dict) and item.get("chunk_id")
                    ],
                    "latency_ms": round(result.latency_ms, 3),
                    "error": result.error,
                }
            )

        handoff_reasons: list[str] = []
        if base.get("conflict_flag"):
            handoff_reasons.append("alarm_subsystem_conflict")
        if base.get("abstained") and base.get("safety_caution"):
            handoff_reasons.append("unknown_or_unresolved_alarm")
        if any(not item["ok"] for item in trace):
            handoff_reasons.append("tool_execution_failure")

        safety_fallback_active = bool(
            base.get("safety_flag")
            or base.get("safety_caution")
            or base.get("conflict_flag")
            or base.get("abstained")
        )
        if handoff_reasons:
            agent_status = "needs_human_confirmation"
        elif safety_fallback_active:
            agent_status = "safety_guidance"
        else:
            agent_status = "completed"

        generated = self.assistant.generate_from_result(base, trace)
        return {
            **base,
            "agent_trace": trace,
            "generation": generated,
            "agent_status": agent_status,
            "safety_fallback_active": safety_fallback_active,
            "needs_human_confirmation": bool(handoff_reasons),
            "handoff_reasons": handoff_reasons,
            "planner_type": "deterministic_allowlist",
        }
