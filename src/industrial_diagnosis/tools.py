from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from .conversation import resolve_contextual_query
from .database import OperationDatabase
from .prompting import build_tool_planning_messages
from .retrieval import HybridRetriever
from .schemas import FaultRule
from .tool_calling import TOOL_SCHEMAS


ALARM_CODE_PATTERN = r"ALM-[0-9A-Z-]{1,20}"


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
        "query_maintenance_history",
    }

    def __init__(
        self,
        retriever: HybridRetriever,
        rules: list[FaultRule],
        timeout_seconds: float = 5.0,
        database: OperationDatabase | None = None,
    ) -> None:
        self.retriever = retriever
        self.rules = rules
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.database = database or OperationDatabase(rules=rules)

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
        if name == "query_maintenance_history":
            return self._query_history(arguments)
        return self._get_status(arguments)

    def _lookup_alarm_code(self, arguments: dict[str, Any]) -> dict[str, Any]:
        code = str(arguments.get("alarm_code", "")).strip().upper()
        if not re.fullmatch(ALARM_CODE_PATTERN, code):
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
        if mode not in {"hybrid", "vector", "semantic", "lexical", "bm25"}:
            raise ValueError("mode must be hybrid, vector, semantic, lexical, or bm25")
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

    @staticmethod
    def _equipment_id(arguments: dict[str, Any]) -> str:
        equipment_id = str(arguments.get("equipment_id") or "SIM-CNC-001").strip()
        if len(equipment_id) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", equipment_id):
            raise ValueError("equipment_id format is invalid")
        return equipment_id

    def _get_status(self, arguments: dict[str, Any]) -> dict[str, Any]:
        equipment_id = self._equipment_id(arguments)
        return self.database.get_equipment_status(equipment_id)

    def _query_history(self, arguments: dict[str, Any]) -> dict[str, Any]:
        equipment_id = self._equipment_id(arguments)
        limit = int(arguments.get("limit", 5))
        alarm_code = arguments.get("alarm_code")
        if alarm_code:
            alarm_code = str(alarm_code).strip().upper()
            if not re.fullmatch(ALARM_CODE_PATTERN, alarm_code):
                raise ValueError("alarm_code must match ALM-* format")
        return self.database.get_maintenance_history(equipment_id, limit=limit, alarm_code=alarm_code)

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
                "active_work_order_count": len(status.get("active_work_orders", [])),
            }
        if name == "query_maintenance_history":
            return {
                "equipment_id": data.get("equipment_id"),
                "alarm_code": data.get("alarm_code"),
                "count": data.get("count"),
                "work_order_ids": [
                    item.get("work_order_id") for item in data.get("work_orders", [])
                ],
            }
        return data


class DiagnosticAgent:
    """Fixed-step, allow-list tool orchestrator with optional guarded model planning."""

    def __init__(
        self,
        assistant: Any,
        tools: DiagnosticToolRegistry,
        max_steps: int = 4,
        session_store: OperationDatabase | None = None,
        llm_client: Any | None = None,
        tool_planner: str = "deterministic",
        audit_store: Any | None = None,
        handoff_store: Any | None = None,
    ) -> None:
        self.assistant = assistant
        self.tools = tools
        self.max_steps = max(1, min(int(max_steps), 5))
        self.session_store = session_store
        self.audit_store = audit_store or session_store
        self.handoff_store = handoff_store or session_store
        self.llm_client = llm_client
        self.tool_planner = "function_calling" if tool_planner == "function_calling" else "deterministic"
        self.planner_type = (
            "guarded_model_function_calling_with_local_guardrails"
            if self.tool_planner == "function_calling"
            else "deterministic_allowlist"
        )

    @staticmethod
    def plan_calls(query: str, top_k: int = 5, mode: str = "hybrid") -> list[tuple[str, dict[str, Any]]]:
        alarm_codes = re.findall(ALARM_CODE_PATTERN, query.upper())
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
            calls.append(
                (
                    "get_equipment_status",
                    {"equipment_id": "SIM-CNC-001"},
                )
            )
        if any(term in query for term in ("工单", "维修记录", "保养记录", "历史维修", "维修历史")):
            history_arguments: dict[str, Any] = {
                "equipment_id": "SIM-CNC-001",
                "limit": 5,
            }
            if alarm_codes:
                history_arguments["alarm_code"] = alarm_codes[0]
            calls.append(("query_maintenance_history", history_arguments))
        return calls

    def _deterministic_plan(
        self, query: str, top_k: int, mode: str
    ) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "arguments": arguments,
                "source": "deterministic_policy",
                "call_id": "",
            }
            for name, arguments in self.plan_calls(query, top_k, mode)
        ]

    def _plan_with_optional_model(
        self,
        query: str,
        top_k: int,
        mode: str,
        context: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        deterministic = self._deterministic_plan(query, top_k, mode)
        if self.tool_planner != "function_calling":
            return deterministic, {"mode": "deterministic", "model_requested": False}
        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            return deterministic, {
                "mode": "deterministic",
                "model_requested": True,
                "fallback_reason": "no_chat_client",
            }

        messages = build_tool_planning_messages(query, context)
        try:
            response = self.llm_client.complete(messages, tools=TOOL_SCHEMAS, tool_choice="auto")
        except Exception as exc:  # Planning failure must not break diagnosis.
            return deterministic, {
                "mode": "deterministic_fallback",
                "model_requested": True,
                "fallback_reason": "planner_exception",
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }

        if not getattr(response, "ok", False):
            return deterministic, {
                "mode": "deterministic_fallback",
                "model_requested": True,
                "provider": getattr(response, "provider", ""),
                "model": getattr(response, "model", ""),
                "request_id": getattr(response, "request_id", ""),
                "fallback_reason": "model_request_failed",
                "error": getattr(response, "error", "unknown planner error"),
            }

        requested = getattr(response, "tool_calls", None) or []
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for call in requested[: self.max_steps]:
            name = str(call.get("name", ""))
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            if name not in self.tools.ALLOWED:
                rejected.append({**call, "reject_reason": "not_allowlisted"})
            elif call.get("argument_error"):
                rejected.append({**call, "reject_reason": call["argument_error"]})
            else:
                accepted.append(
                    {
                        "name": name,
                        "arguments": arguments,
                        "source": "model_function_call",
                        "call_id": call.get("id", ""),
                    }
                )

        if not accepted:
            return deterministic, {
                "mode": "deterministic_fallback",
                "model_requested": True,
                "provider": response.provider,
                "model": response.model,
                "request_id": response.request_id,
                "latency_ms": response.latency_ms,
                "requested_count": len(requested),
                "accepted_count": 0,
                "rejected": rejected,
                "fallback_reason": "no_valid_model_tool_call",
            }

        names = {item["name"] for item in accepted}
        guardrail_added: list[str] = []
        alarm_codes = re.findall(ALARM_CODE_PATTERN, query.upper())
        if alarm_codes and "lookup_alarm_code" not in names:
            accepted.insert(
                0,
                {
                    "name": "lookup_alarm_code",
                    "arguments": {"alarm_code": alarm_codes[0]},
                    "source": "local_safety_guardrail",
                    "call_id": "",
                },
            )
            guardrail_added.append("lookup_alarm_code")
        if "search_equipment_knowledge" not in names:
            accepted.append(
                {
                    "name": "search_equipment_knowledge",
                    "arguments": {"query": query, "top_k": top_k, "mode": mode},
                    "source": "local_evidence_guardrail",
                    "call_id": "",
                }
            )
            guardrail_added.append("search_equipment_knowledge")

        return accepted[: self.max_steps], {
            "mode": "guarded_model_function_calling",
            "model_requested": True,
            "provider": response.provider,
            "model": response.model,
            "request_id": response.request_id,
            "latency_ms": response.latency_ms,
            "requested_count": len(requested),
            "accepted_count": len(accepted),
            "rejected": rejected,
            "guardrail_added_tools": guardrail_added,
            "usage": getattr(response, "usage", {}) or {},
        }

    def create_session(self, equipment_id: str | None = None) -> dict[str, Any]:
        if self.session_store is None:
            raise RuntimeError("session store is not configured")
        return self.session_store.create_session(equipment_id)

    def run(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        session_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
        persist_user_message: bool = True,
        recovery_handoff_id: str = "",
    ) -> dict[str, Any]:
        session_context: dict[str, Any] = {}
        loaded_history = list(history or [])
        if session_id and self.session_store is not None:
            session = self.session_store.get_session(session_id)
            if session is None:
                raise KeyError(f"unknown session_id: {session_id}")
            session_context = session.get("context", {})
            loaded_history = self.session_store.list_messages(session_id)
            if persist_user_message:
                self.session_store.add_message(session_id, "user", query)

        run_id = ""
        handoff_id = ""
        if self.audit_store is not None and hasattr(self.audit_store, "start_agent_run"):
            run_id = self.audit_store.start_agent_run(query, session_id)

        resolved_query, rewrite_meta = resolve_contextual_query(
            query, loaded_history, session_context
        )
        base = self.assistant.ask(
            resolved_query,
            top_k=top_k,
            mode=mode,
            history=loaded_history,
        )
        plan, planning_meta = self._plan_with_optional_model(
            resolved_query, top_k, mode, session_context
        )
        trace: list[dict[str, Any]] = []

        for index, call in enumerate(plan[: self.max_steps], start=1):
            name = call["name"]
            arguments = call.get("arguments", {})
            result = self.tools.execute(name, arguments)
            trace.append(
                {
                    "step": index,
                    "tool": result.name,
                    "call_id": call.get("call_id", ""),
                    "source": call.get("source", "deterministic_policy"),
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
            if run_id and hasattr(self.audit_store, "record_tool_audit"):
                self.audit_store.record_tool_audit(run_id, index, trace[-1])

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

        if (
            handoff_reasons
            and self.handoff_store is not None
            and hasattr(self.handoff_store, "create_human_handoff")
        ):
            primary_reason = handoff_reasons[0]
            handoff_id = self.handoff_store.create_human_handoff(
                query=query,
                reason=primary_reason,
                run_id=run_id,
                session_id=session_id,
                payload={
                    "resolved_query": resolved_query,
                    "handoff_reasons": handoff_reasons,
                    "agent_status": agent_status,
                    "trace": trace,
                    "recovery_handoff_id": recovery_handoff_id,
                    "note": (
                        "Approval resumes read-only diagnosis/tool retry. "
                        "It does not authorize physical equipment control."
                    ),
                },
            )

        alarm_codes = sorted(set(re.findall(ALARM_CODE_PATTERN, resolved_query.upper())))
        status_tool = next(
            (item for item in trace if item["tool"] == "get_equipment_status" and item["ok"]),
            None,
        )
        equipment_id = session_context.get("equipment_id") or "SIM-CNC-001"
        if status_tool:
            equipment_id = status_tool["arguments"].get("equipment_id", equipment_id)
        next_context = {
            "equipment_id": equipment_id,
            "alarm_codes": alarm_codes or session_context.get("alarm_codes", []),
            "subsystem": base.get("subsystem") or session_context.get("subsystem", ""),
            "last_query": query,
            "last_resolved_query": resolved_query,
            "last_agent_status": agent_status,
        }

        if session_id and self.session_store is not None:
            self.session_store.update_session_context(session_id, next_context)
            self.session_store.add_message(
                session_id,
                "assistant",
                base.get("answer", ""),
                {
                    "agent_status": agent_status,
                    "citation_count": len(base.get("citations", [])),
                    "tool_count": len(trace),
                    "planner_mode": planning_meta.get("mode"),
                    "handoff_id": handoff_id,
                },
            )

        planner_type = (
            "guarded_model_function_calling"
            if planning_meta.get("mode") == "guarded_model_function_calling"
            else "deterministic_allowlist_fallback"
            if planning_meta.get("mode") == "deterministic_fallback"
            else "deterministic_allowlist"
        )
        if run_id and hasattr(self.audit_store, "finish_agent_run"):
            self.audit_store.finish_agent_run(
                run_id,
                "needs_human" if handoff_reasons else agent_status,
                final_status=agent_status,
                error_type="tool_failure" if any(not item["ok"] for item in trace) else "",
                result={"agent_status": agent_status, "tool_count": len(trace)},
            )
        return {
            "run_id": run_id,
            **base,
            "original_query": query,
            "query_rewrite": rewrite_meta,
            "session_id": session_id,
            "conversation_context": next_context,
            "agent_trace": trace,
            "tool_planning": planning_meta,
            "generation": generated,
            "agent_status": agent_status,
            "safety_fallback_active": safety_fallback_active,
            "needs_human_confirmation": bool(handoff_reasons),
            "handoff_reasons": handoff_reasons,
            "handoff_id": handoff_id,
            "recovery_handoff_id": recovery_handoff_id,
            "planner_type": planner_type,
        }

    def resolve_handoff(
        self,
        handoff_id: str,
        action: str,
        note: str = "",
    ) -> dict[str, Any]:
        if self.handoff_store is None or not hasattr(
            self.handoff_store, "get_human_handoff"
        ):
            raise RuntimeError("handoff store is not configured")
        handoff = self.handoff_store.get_human_handoff(handoff_id)
        if handoff is None:
            raise KeyError(f"unknown handoff_id: {handoff_id}")
        if handoff["status"] != "pending":
            raise ValueError(f"handoff is already {handoff['status']}")

        if action == "reject":
            resolved = self.handoff_store.resolve_human_handoff(
                handoff_id,
                "reject",
                note=note,
                status="rejected",
            )
            return {"handoff": resolved, "recovery_result": None}
        if action != "approve":
            raise ValueError("action must be approve or reject")

        payload = handoff.get("payload") or {}
        query = payload.get("resolved_query") or handoff["query_text"]
        session_id = handoff.get("session_id")
        if session_id and self.session_store is not None and note:
            self.session_store.add_message(
                session_id,
                "system",
                f"人工确认后恢复诊断：{note}",
                {"event": "handoff_approved", "handoff_id": handoff_id},
            )

        try:
            recovery_result = self.run(
                query,
                session_id=session_id,
                persist_user_message=False,
                recovery_handoff_id=handoff_id,
            )
        except Exception as exc:
            self.handoff_store.resolve_human_handoff(
                handoff_id,
                "approve",
                note=f"{note}\nresume_failed: {type(exc).__name__}: {exc}"[:2000],
                status="resume_failed",
            )
            raise

        self.handoff_store.resolve_human_handoff(
            handoff_id,
            "approve",
            note=note,
            resumed_run_id=recovery_result.get("run_id", ""),
            status="resumed",
        )
        resolved = self.handoff_store.get_human_handoff(handoff_id)
        return {"handoff": resolved, "recovery_result": recovery_result}
