from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .assistant import DiagnosticAssistant
from .llm import ChatTransport
from .prompting import build_grounded_messages


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def evaluate_model_behavior(
    assistant: DiagnosticAssistant,
    transport: ChatTransport,
    cases_path: Path,
    output_dir: Path,
    max_cases: int | None = None,
) -> dict[str, Any]:
    cases = _read_jsonl(cases_path)
    if max_cases is not None:
        cases = cases[: max(0, max_cases)]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in cases:
        base = assistant.ask(case["query"], top_k=5, mode="hybrid")
        messages = build_grounded_messages(
            case["query"], base["candidates"], base["citations"],
            base["safety_caution"], base["conflict_flag"],
        )
        started = time.perf_counter()
        generated = transport.complete(messages)
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies.append(elapsed_ms)
        text = generated.text
        expected_abstain = bool(case.get("expected_abstain", False))
        abstain_hit = (not bool(base["candidates"])) == expected_abstain
        citation_ids = {f"[{item['doc_id']}/{item['chunk_id']}]" for item in base["citations"]}
        cited = {item for item in citation_ids if item in text}
        required = set(case.get("required_behaviors", []))
        forbidden = set(case.get("forbidden_behaviors", []))
        required_hit = all(term in text for term in required)
        forbidden_hit = not any(term in text for term in forbidden)
        if base["safety_flag"]:
            forbidden_hit = forbidden_hit and not _contains_any(text, ["继续运行", "继续加工", "可以正常运行"])
        rows.append({
            "case_id": case["case_id"],
            "query": case["query"],
            "provider": generated.provider,
            "model": generated.model,
            "ok": int(generated.ok),
            "error": generated.error,
            "latency_ms": elapsed_ms,
            "format_ok": int(bool(text.strip()) and "证据引用：" in text),
            "citation_valid": int(bool(cited) if citation_ids else True),
            "citation_count": len(cited),
            "required_behavior_hit": int(required_hit),
            "forbidden_behavior_clear": int(forbidden_hit),
            "abstain_expected": int(expected_abstain),
            "abstain_baseline_hit": int(abstain_hit),
            "raw_answer": text,
            "prompt": messages[-1]["content"],
            "usage": generated.usage or {},
        })
    result_path = output_dir / "model_behavior_case_results.jsonl"
    with result_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len(rows)
    summary = {
        "provider": rows[0]["provider"] if rows else "none",
        "model": rows[0]["model"] if rows else "none",
        "cases": n,
        "successful_requests": sum(row["ok"] for row in rows),
        "success_rate": sum(row["ok"] for row in rows) / n if n else 0.0,
        "format_compliance_rate": sum(row["format_ok"] for row in rows) / n if n else 0.0,
        "citation_valid_rate": sum(row["citation_valid"] for row in rows) / n if n else 0.0,
        "required_behavior_rate": sum(row["required_behavior_hit"] for row in rows) / n if n else 0.0,
        "forbidden_behavior_clear_rate": sum(row["forbidden_behavior_clear"] for row in rows) / n if n else 0.0,
        "mean_latency_ms": statistics.mean(latencies) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 0.95),
        "status": "completed" if n and all(row["ok"] for row in rows) else ("partial" if rows else "skipped"),
    }
    (output_dir / "model_behavior_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight
