from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

from .tools import DiagnosticAgent


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _contains_arguments(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for key, value in expected.items():
        if key.endswith("_contains"):
            field = key[: -len("_contains")]
            if str(value) not in str(actual.get(field, "")):
                return False
            continue
        actual_value = actual.get(key)
        if isinstance(value, str):
            if str(actual_value).strip().upper() != value.strip().upper():
                return False
        elif actual_value != value:
            return False
    return True


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _error_row(
    case: dict[str, Any],
    latency_ms: float,
    error_type: str,
    error: str,
) -> dict[str, Any]:
    expected_tools = list(case.get("expected_tools", []))
    return {
        "case_id": case["case_id"],
        "query": case["query"],
        "expected_tools": expected_tools,
        "actual_tools": [],
        "missing_tools": expected_tools,
        "expected_tool_coverage_hit": False,
        "argument_hit": False,
        "argument_failures": [
            {"tool": name, "reason": "agent_run_failed"} for name in expected_tools
        ],
        "all_tools_succeeded": False,
        "invalid_argument_count": 0,
        "model_selected_step_count": 0,
        "agent_status": error_type,
        "expected_agent_status": case.get("expected_agent_status", ""),
        "status_hit": False if case.get("expected_agent_status") else None,
        "planning_mode": error_type,
        "fallback_reason": error_type,
        "planning_error": error[:1000],
        "request_id": "",
        "rejected_calls": [],
        "guardrail_added_tools": [],
        "latency_ms": round(latency_ms, 3),
        "usage": {},
        "handoff_id": "",
        "case_error_type": error_type,
        "case_error": error[:1000],
    }


def evaluate_tool_calling(
    agent: DiagnosticAgent,
    cases_path: Path,
    output_dir: Path,
    *,
    online: bool = False,
    max_cases: int | None = None,
    per_case_timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Evaluate allow-listed tool selection, arguments, execution and fallback.

    Each case is appended and flushed to JSONL immediately. A per-case outer
    timeout protects the batch from a slow model/network call; the underlying
    worker cannot be force-killed by Python, but the evaluator records the
    timeout and continues with the next case.
    """
    cases = _read_jsonl(cases_path)
    if max_cases is not None:
        cases = cases[: max(0, max_cases)]
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "tool_calling_case_results.jsonl"
    progress_path = output_dir / "tool_calling_progress.json"
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    timeout_seconds = max(0.01, float(per_case_timeout_seconds))

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for case_index, case in enumerate(cases, start=1):
            started = time.perf_counter()
            result: dict[str, Any] | None = None
            error_type = ""
            error_message = ""

            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"tool-eval-{case.get('case_id', case_index)}",
            )
            future = executor.submit(
                agent.run,
                case["query"],
                top_k=5,
                mode="hybrid",
            )
            try:
                result = future.result(timeout=timeout_seconds)
            except FutureTimeoutError:
                error_type = "case_timeout"
                error_message = (
                    f"agent.run exceeded {timeout_seconds:.1f}s outer timeout"
                )
                future.cancel()
            except Exception as exc:  # A bad case must not abort the batch.
                error_type = "agent_exception"
                error_message = f"{type(exc).__name__}: {exc}"
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)

            if result is None:
                row = _error_row(case, latency_ms, error_type, error_message)
            else:
                trace = result.get("agent_trace", [])
                planning = result.get("tool_planning", {})
                tool_names = [step.get("tool") for step in trace]
                expected_tools = list(case.get("expected_tools", []))
                expected_arguments = case.get("expected_arguments", {})

                missing_tools = [name for name in expected_tools if name not in tool_names]
                argument_failures: list[dict[str, Any]] = []
                for tool_name, expected_args in expected_arguments.items():
                    matching_steps = [
                        step
                        for step in trace
                        if step.get("tool") == tool_name
                        and step.get("ok")
                        and _contains_arguments(step.get("arguments", {}), expected_args)
                    ]
                    if not matching_steps:
                        argument_failures.append(
                            {"tool": tool_name, "expected_arguments": expected_args}
                        )

                successful_steps = [step for step in trace if step.get("ok")]
                invalid_steps = [
                    step
                    for step in trace
                    if step.get("error_type") == "invalid_arguments"
                ]
                model_steps = [
                    step
                    for step in trace
                    if step.get("source") == "model_function_call"
                ]
                expected_status = case.get("expected_agent_status")
                status_hit = (
                    result.get("agent_status") == expected_status
                    if expected_status
                    else None
                )
                planning_error = str(
                    planning.get("error")
                    or planning.get("fallback_error")
                    or ""
                )
                if planning.get("fallback_reason") in {
                    "model_request_failed",
                    "planner_exception",
                } and not planning_error:
                    planning_error = planning.get("fallback_reason", "")

                row = {
                    "case_id": case["case_id"],
                    "query": case["query"],
                    "expected_tools": expected_tools,
                    "actual_tools": tool_names,
                    "missing_tools": missing_tools,
                    "expected_tool_coverage_hit": not missing_tools,
                    "argument_hit": not argument_failures,
                    "argument_failures": argument_failures,
                    "all_tools_succeeded": bool(trace)
                    and len(successful_steps) == len(trace),
                    "tool_call_count": len(trace),
                    "invalid_argument_count": len(invalid_steps),
                    "model_selected_step_count": len(model_steps),
                    "agent_status": result.get("agent_status"),
                    "expected_agent_status": expected_status or "",
                    "status_hit": status_hit,
                    "planning_mode": planning.get("mode", ""),
                    "fallback_reason": planning.get("fallback_reason", ""),
                    "planning_error": planning_error[:1000],
                    "request_id": planning.get("request_id", ""),
                    "rejected_calls": planning.get("rejected", []),
                    "guardrail_added_tools": planning.get("guardrail_added_tools", []),
                    "latency_ms": round(latency_ms, 3),
                    "usage": planning.get("usage", {}),
                    "handoff_id": result.get("handoff_id", ""),
                    "case_error_type": "",
                    "case_error": "",
                }

            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            progress_path.write_text(
                json.dumps(
                    {
                        "completed_cases": len(rows),
                        "total_cases": len(cases),
                        "last_case_id": row["case_id"],
                        "last_error_type": row.get("case_error_type", ""),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    n = len(rows)

    def rate(field: str) -> float | None:
        if not n:
            return None
        return sum(bool(row[field]) for row in rows) / n

    argument_rows = [
        row
        for row, case in zip(rows, cases)
        if case.get("expected_arguments")
    ]
    status_rows = [row for row in rows if row["status_hit"] is not None]
    usage_keys = ("total_tokens", "prompt_tokens", "completion_tokens")
    token_totals = {
        key: sum(int((row["usage"] or {}).get(key, 0) or 0) for row in rows)
        for key in usage_keys
    }
    guarded_rows = [
        row for row in rows if row["planning_mode"] == "guarded_model_function_calling"
    ]
    fallback_rows = [
        row for row in rows if row["planning_mode"] == "deterministic_fallback"
    ]
    timeout_rows = [row for row in rows if row.get("case_error_type") == "case_timeout"]
    exception_rows = [
        row for row in rows if row.get("case_error_type") == "agent_exception"
    ]
    planning_error_rows = [row for row in rows if row.get("planning_error")]

    summary = {
        "evaluation_type": "online_model_tool_calling" if online else "offline_tool_contract",
        "provider": getattr(getattr(agent, "llm_client", None), "provider", "")
        or ("deterministic_local_policy" if not online else "unknown"),
        "model": getattr(getattr(agent, "llm_client", None), "model", "")
        or ("deterministic_local_policy" if not online else "unknown"),
        "cases": n,
        "expected_tool_coverage_rate": rate("expected_tool_coverage_hit"),
        "argument_accuracy_rate": (
            sum(row["argument_hit"] for row in argument_rows) / len(argument_rows)
            if argument_rows
            else None
        ),
        "tool_execution_success_rate": rate("all_tools_succeeded"),
        "invalid_argument_case_rate": (
            sum(row["invalid_argument_count"] > 0 for row in rows) / n if n else None
        ),
        "guarded_model_plan_rate": len(guarded_rows) / n if n and online else None,
        "planner_fallback_rate": len(fallback_rows) / n if n and online else None,
        "planning_error_case_rate": (
            len(planning_error_rows) / n if n and online else None
        ),
        "case_timeout_count": len(timeout_rows),
        "agent_exception_count": len(exception_rows),
        "executed_tool_call_count": sum(int(row.get("tool_call_count", 0)) for row in rows),
        "model_selected_step_count": sum(
            int(row.get("model_selected_step_count", 0)) for row in rows
        ),
        "guardrail_added_tool_instance_count": sum(
            len(row.get("guardrail_added_tools") or []) for row in rows
        ),
        "guardrail_added_case_count": sum(
            bool(row.get("guardrail_added_tools")) for row in rows
        ),
        "agent_status_accuracy": (
            sum(bool(row["status_hit"]) for row in status_rows) / len(status_rows)
            if status_rows
            else None
        ),
        "mean_latency_ms": sum(latencies) / n if n else 0.0,
        "p95_latency_ms": _percentile(latencies, 0.95),
        "per_case_timeout_seconds": timeout_seconds,
        "incremental_results_file": jsonl_path.name,
        **token_totals,
        "scope": (
            "Expected tools are evaluated as required coverage because safety "
            "guardrails may add alarm lookup or knowledge search. Arguments are "
            "checked against successful executed calls. Per-case timeouts and "
            "model request errors are recorded as failed rows. This does not "
            "grant write or physical-control permissions."
        ),
        "status": "completed" if n else "skipped",
    }

    summary_path = output_dir / "tool_calling_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    markdown = [
        "# Tool Calling 评测结果",
        "",
        f"- 类型：{summary['evaluation_type']}",
        f"- Provider/Model：{summary['provider']} / {summary['model']}",
        f"- 案例数：{summary['cases']}",
        f"- 必需工具覆盖率：{_fmt(summary['expected_tool_coverage_rate'])}",
        f"- 参数正确率：{_fmt(summary['argument_accuracy_rate'])}",
        f"- 工具执行成功率：{_fmt(summary['tool_execution_success_rate'])}",
        f"- 模型受保护规划率：{_fmt(summary['guarded_model_plan_rate'])}",
        f"- 规划失败回退率：{_fmt(summary['planner_fallback_rate'])}",
        f"- 规划请求错误率：{_fmt(summary['planning_error_case_rate'])}",
        f"- 超时/异常：{summary['case_timeout_count']} / {summary['agent_exception_count']}",
        (
            "- 工具调用/模型选择步数/护栏补齐："
            f"{summary['executed_tool_call_count']} / "
            f"{summary['model_selected_step_count']} / "
            f"{summary['guardrail_added_tool_instance_count']} 次"
            f"（{summary['guardrail_added_case_count']} 例）"
        ),
        f"- 平均/P95 延迟：{summary['mean_latency_ms']:.2f} / {summary['p95_latency_ms']:.2f} ms",
        "",
        "| Case | 期望工具 | 实际工具 | 参数 | 规划 | 错误 |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        error_text = row.get("planning_error") or row.get("case_error") or ""
        error_text = error_text.replace("|", "\\|").replace("\n", " ")[:120]
        markdown.append(
            "| {case_id} | {expected} | {actual} | {args} | {mode} | {error} |".format(
                case_id=row["case_id"],
                expected=", ".join(row["expected_tools"]),
                actual=", ".join(row["actual_tools"]) or "—",
                args="✅" if row["argument_hit"] else "❌",
                mode=row.get("planning_mode", ""),
                error=error_text or "—",
            )
        )
    (output_dir / "tool_calling_report.md").write_text(
        "\n".join(markdown) + "\n",
        encoding="utf-8",
    )
    return summary


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"
