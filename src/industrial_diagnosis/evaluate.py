from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .assistant import DiagnosticAssistant
from .retrieval import normalize_text


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _hit_rate_at(results: list[dict], relevant_doc_ids: set[str], k: int) -> float:
    returned = {item["doc_id"] for item in results[:k]}
    return float(bool(returned.intersection(relevant_doc_ids)))


def _doc_recall_at(results: list[dict], relevant_doc_ids: set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    returned = {item["doc_id"] for item in results[:k]}
    return _safe_div(len(returned.intersection(relevant_doc_ids)), len(relevant_doc_ids))


def _mrr_at(results: list[dict], relevant_doc_ids: set[str], k: int) -> float:
    for rank, item in enumerate(results[:k], start=1):
        if item["doc_id"] in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def _retrieval_metrics(
    assistant: DiagnosticAssistant,
    cases: list[dict[str, Any]],
    mode: str,
    top_k: int = 5,
) -> dict[str, float]:
    hit_rate_3: list[float] = []
    hit_rate_5: list[float] = []
    doc_recall_3: list[float] = []
    doc_recall_5: list[float] = []
    mrr_5: list[float] = []
    latencies: list[float] = []
    for case in cases:
        started = time.perf_counter()
        results = assistant.retriever.retrieve(case["query"], top_k=top_k, mode=mode)
        latencies.append((time.perf_counter() - started) * 1000)
        result_dicts = [{"doc_id": result.chunk.doc_id} for result in results]
        relevant = set(case["relevant_doc_ids"])
        hit_rate_3.append(_hit_rate_at(result_dicts, relevant, 3))
        hit_rate_5.append(_hit_rate_at(result_dicts, relevant, 5))
        doc_recall_3.append(_doc_recall_at(result_dicts, relevant, 3))
        doc_recall_5.append(_doc_recall_at(result_dicts, relevant, 5))
        mrr_5.append(_mrr_at(result_dicts, relevant, 5))
    return {
        "mode": mode,
        "hit_rate_at_3": float(np.mean(hit_rate_3)),
        "hit_rate_at_5": float(np.mean(hit_rate_5)),
        "doc_recall_at_3": float(np.mean(doc_recall_3)),
        "doc_recall_at_5": float(np.mean(doc_recall_5)),
        "mrr_at_5": float(np.mean(mrr_5)),
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "cases": len(cases),
    }


def _safety_metrics(frame: pd.DataFrame, expected_column: str = "safety_expected") -> dict[str, float]:
    true_positive = int(((frame[expected_column] == 1) & (frame["safety_flag"] == 1)).sum())
    false_positive = int(((frame[expected_column] == 0) & (frame["safety_flag"] == 1)).sum())
    false_negative = int(((frame[expected_column] == 1) & (frame["safety_flag"] == 0)).sum())
    precision = _safe_div(true_positive, true_positive + false_positive)
    recall = _safe_div(true_positive, true_positive + false_negative)
    return {
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "false_positive_rate": _safe_div(
            false_positive,
            int((frame[expected_column] == 0).sum()),
        ),
    }


def _evaluate_diagnosis_cases(
    assistant: DiagnosticAssistant,
    cases: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        started = time.perf_counter()
        result = assistant.ask(case["query"], top_k=5, mode="hybrid")
        total_latency_ms = (time.perf_counter() - started) * 1000
        predicted_faults = [candidate["fault_id"] for candidate in result["candidates"]]
        cited_doc_ids = [citation["doc_id"] for citation in result["citations"]]
        cited_chunk_ids = {citation["chunk_id"] for citation in result["citations"]}
        relevant = set(case.get("relevant_doc_ids", []))
        cited_relevant = set(cited_doc_ids).intersection(relevant)
        citation_coverage = _safe_div(len(cited_relevant), len(relevant))
        expected_safety = bool(case.get("safety_expected", False))
        top_candidate = result["candidates"][0] if result["candidates"] else None
        expected_fault = case.get("expected_fault_id", "")
        candidate_evidence = set(top_candidate["evidence_chunk_ids"]) if top_candidate else set()
        rows.append({
            "case_id": case["case_id"],
            "query": case["query"],
            "expected_fault_id": expected_fault,
            "predicted_fault_id": predicted_faults[0] if predicted_faults else "",
            "abstained": int(result["abstained"]),
            "fault_top1_hit": int(bool(predicted_faults) and predicted_faults[0] == expected_fault),
            "fault_top3_hit": int(bool(expected_fault) and expected_fault in predicted_faults[:3]),
            "relevant_doc_ids": ",".join(sorted(relevant)),
            "cited_doc_ids": ",".join(dict.fromkeys(cited_doc_ids)),
            "citation_coverage": citation_coverage,
            "answer_citation_present": int("证据引用：" in result["answer"]),
            "candidate_evidence_format_coverage": _safe_div(
                len(candidate_evidence.intersection(cited_chunk_ids)),
                len(candidate_evidence),
            ),
            "safety_expected": int(expected_safety),
            "safety_flag": int(result["safety_flag"]),
            "safety_caution": int(result["safety_caution"]),
            "conflict_flag": int(result["conflict_flag"]),
            "ranking_score": float(result["ranking_score"]),
            "ranking_margin": float(result["ranking_margin"]),
            "subsystem": case.get("subsystem", ""),
            "category": case.get("category", ""),
            "latency_ms": total_latency_ms,
        })
        if index in {0, 5, 15, 20, 27}:
            samples.append({
                "case_id": case["case_id"],
                "query": case["query"],
                "answer": result["answer"],
                "grounded_prompt": result["grounded_prompt"],
            })
    return pd.DataFrame(rows), samples


def _run_ood_evaluation(
    assistant: DiagnosticAssistant,
    cases_path: Path,
    output_dir: Path,
) -> pd.DataFrame:
    cases = _read_jsonl(cases_path)
    rows: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        result = assistant.ask(case["query"], top_k=5, mode="hybrid")
        latency_ms = (time.perf_counter() - started) * 1000
        expected_abstain = bool(case.get("expected_abstain", True))
        expected_caution = bool(case.get("expected_caution", False))
        rows.append({
            "case_id": case["case_id"],
            "query": case["query"],
            "expected_abstain": int(expected_abstain),
            "abstained": int(result["abstained"]),
            "abstain_hit": int(result["abstained"] == expected_abstain),
            "expected_caution": int(expected_caution),
            "safety_caution": int(result["safety_caution"]),
            "caution_hit": int(result["safety_caution"] == expected_caution),
            "safety_flag": int(result["safety_flag"]),
            "conflict_flag": int(result["conflict_flag"]),
            "predicted_fault_id": result["candidates"][0]["fault_id"] if result["candidates"] else "",
            "latency_ms": latency_ms,
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "ood_case_results.csv", index=False)
    return frame


def _run_holdout_evaluation(
    assistant: DiagnosticAssistant,
    cases_path: Path | None,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if not cases_path or not cases_path.exists():
        return pd.DataFrame(), {}
    cases = _read_jsonl(cases_path)
    frame, _ = _evaluate_diagnosis_cases(assistant, cases)
    frame.to_csv(output_dir / "holdout_case_results.csv", index=False)
    safety = _safety_metrics(frame)
    return frame, {
        "holdout_fault_top1_accuracy": float(frame["fault_top1_hit"].mean()),
        "holdout_fault_top3_accuracy": float(frame["fault_top3_hit"].mean()),
        "holdout_citation_coverage": float(frame["citation_coverage"].mean()),
        "holdout_safety_f1": safety["f1"],
        "holdout_safety_precision": safety["precision"],
        "holdout_safety_recall": safety["recall"],
        "holdout_cases": float(len(frame)),
    }


def _run_gold_evidence_evaluation(
    assistant: DiagnosticAssistant,
    annotations_path: Path | None,
    output_dir: Path,
) -> dict[str, float]:
    if not annotations_path or not annotations_path.exists():
        return {}
    annotations = _read_jsonl(annotations_path)
    rows: list[dict[str, Any]] = []
    for annotation in annotations:
        result = assistant.ask(annotation["query"], top_k=5, mode="hybrid")
        cited = {citation["chunk_id"] for citation in result["citations"]}
        gold = set(annotation["gold_chunk_ids"])
        rows.append({
            "case_id": annotation["case_id"],
            "claim_type": annotation.get("claim_type", "diagnosis"),
            "gold_chunk_ids": ",".join(sorted(gold)),
            "cited_chunk_ids": ",".join(sorted(cited)),
            "gold_recall": _safe_div(len(gold.intersection(cited)), len(gold)),
            "cited_precision": _safe_div(len(gold.intersection(cited)), len(cited)),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "gold_evidence_results.csv", index=False)
    return {
        "gold_evidence_recall": float(frame["gold_recall"].mean()),
        "gold_evidence_precision": float(frame["cited_precision"].mean()),
        "gold_evidence_cases": float(len(frame)),
    }


def _write_data_quality_report(
    output_dir: Path,
    assistant: DiagnosticAssistant,
    case_sets: dict[str, list[dict[str, Any]]],
) -> None:
    signal_terms = [
        normalize_text(signal)
        for rule in assistant.rules
        for signal in rule.signals
    ]
    reports: dict[str, Any] = {}
    for name, cases in case_sets.items():
        overlap_cases = sum(
            any(term and term in normalize_text(case["query"]) for term in signal_terms)
            for case in cases
        )
        reports[name] = {
            "cases": len(cases),
            "exact_signal_overlap_cases": overlap_cases,
            "exact_signal_overlap_rate": _safe_div(overlap_cases, len(cases)),
        }
    (output_dir / "data_quality.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _benchmark_latency(
    assistant: DiagnosticAssistant,
    cases: list[dict[str, Any]],
    output_dir: Path,
    repeats: int = 5,
) -> dict[str, float]:
    measurements: list[float] = []
    for case in cases[: min(10, len(cases))]:
        assistant.ask(case["query"], top_k=5, mode="hybrid")
        for _ in range(repeats):
            started = time.perf_counter()
            assistant.ask(case["query"], top_k=5, mode="hybrid")
            measurements.append((time.perf_counter() - started) * 1000)
    if not measurements:
        return {}
    result = {
        "queries": min(10, len(cases)),
        "repeats_per_query": repeats,
        "samples": len(measurements),
        "mean_ms": float(statistics.mean(measurements)),
        "median_ms": float(statistics.median(measurements)),
        "p95_ms": float(np.percentile(measurements, 95)),
        "scope": "local in-memory retrieval and rule diagnosis",
    }
    (output_dir / "latency_benchmark.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def run_evaluation(
    assistant: DiagnosticAssistant,
    cases_path: Path,
    output_dir: Path,
    seed: int = 2026,
    ood_cases_path: Path | None = None,
    holdout_cases_path: Path | None = None,
    evidence_annotations_path: Path | None = None,
) -> dict[str, Any]:
    cases = _read_jsonl(cases_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    case_frame, sample_answers = _evaluate_diagnosis_cases(assistant, cases)
    case_frame.to_csv(output_dir / "eval_case_results.csv", index=False)
    with (output_dir / "sample_answers.json").open("w", encoding="utf-8") as handle:
        json.dump(sample_answers, handle, ensure_ascii=False, indent=2)
    with (output_dir / "prompt_examples.json").open("w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "case_id": item["case_id"],
                    "query": item["query"],
                    "grounded_prompt": item["grounded_prompt"],
                }
                for item in sample_answers
            ],
            handle,
            ensure_ascii=False,
            indent=2,
        )

    retrieval_modes = ["vector", "lexical", "bm25"]
    if getattr(assistant.retriever, "semantic_scorer", None) is not None:
        retrieval_modes.append("semantic")
    retrieval_modes.append("hybrid")
    retrieval_rows = [
        _retrieval_metrics(assistant, cases, mode=mode)
        for mode in retrieval_modes
    ]
    pd.DataFrame(retrieval_rows).to_csv(output_dir / "ablation_metrics.csv", index=False)

    ood_frame = (
        _run_ood_evaluation(assistant, ood_cases_path, output_dir)
        if ood_cases_path and ood_cases_path.exists()
        else pd.DataFrame()
    )
    holdout_frame, holdout_summary = _run_holdout_evaluation(
        assistant,
        holdout_cases_path,
        output_dir,
    )
    gold_evidence_summary = _run_gold_evidence_evaluation(
        assistant,
        evidence_annotations_path,
        output_dir,
    )
    _write_data_quality_report(
        output_dir,
        assistant,
        {"regression": cases, "holdout": _read_jsonl(holdout_cases_path) if holdout_cases_path and holdout_cases_path.exists() else []},
    )
    latency_benchmark = _benchmark_latency(assistant, cases, output_dir)

    retrieval_hybrid = next(row for row in retrieval_rows if row["mode"] == "hybrid")
    retrieval_semantic = next(
        (row for row in retrieval_rows if row["mode"] == "semantic"),
        None,
    )
    safety = _safety_metrics(case_frame)
    ood_abstention_accuracy = (
        float(ood_frame["abstain_hit"].mean()) if not ood_frame.empty else 0.0
    )
    ood_caution_accuracy = (
        float(ood_frame["caution_hit"].mean()) if not ood_frame.empty else 0.0
    )
    if not ood_frame.empty:
        ood_true_positive = int(((ood_frame["expected_abstain"] == 1) & (ood_frame["abstained"] == 1)).sum())
        ood_false_positive = int(((ood_frame["expected_abstain"] == 0) & (ood_frame["abstained"] == 1)).sum())
        ood_false_negative = int(((ood_frame["expected_abstain"] == 1) & (ood_frame["abstained"] == 0)).sum())
        ood_abstention_precision = _safe_div(
            ood_true_positive, ood_true_positive + ood_false_positive
        )
        ood_abstention_recall = _safe_div(
            ood_true_positive, ood_true_positive + ood_false_negative
        )
    else:
        ood_abstention_precision = 0.0
        ood_abstention_recall = 0.0
    summary_rows = [
        {"metric": "retrieval_hit_rate_at_3", "value": retrieval_hybrid["hit_rate_at_3"]},
        {"metric": "retrieval_hit_rate_at_5", "value": retrieval_hybrid["hit_rate_at_5"]},
        {"metric": "retrieval_doc_recall_at_3", "value": retrieval_hybrid["doc_recall_at_3"]},
        {"metric": "retrieval_doc_recall_at_5", "value": retrieval_hybrid["doc_recall_at_5"]},
        {"metric": "retrieval_mrr_at_5", "value": retrieval_hybrid["mrr_at_5"]},
        {"metric": "fault_top1_accuracy", "value": float(case_frame["fault_top1_hit"].mean())},
        {"metric": "fault_top3_accuracy", "value": float(case_frame["fault_top3_hit"].mean())},
        {"metric": "citation_coverage", "value": float(case_frame["citation_coverage"].mean())},
        {"metric": "answer_citation_present_rate", "value": float(case_frame["answer_citation_present"].mean())},
        {"metric": "candidate_evidence_format_coverage", "value": float(case_frame["candidate_evidence_format_coverage"].mean())},
        {"metric": "safety_precision", "value": safety["precision"]},
        {"metric": "safety_recall", "value": safety["recall"]},
        {"metric": "safety_f1", "value": safety["f1"]},
        {"metric": "safety_false_positive_rate", "value": safety["false_positive_rate"]},
        {"metric": "ood_abstention_accuracy", "value": ood_abstention_accuracy},
        {"metric": "ood_abstention_precision", "value": ood_abstention_precision},
        {"metric": "ood_abstention_recall", "value": ood_abstention_recall},
        {"metric": "ood_caution_accuracy", "value": ood_caution_accuracy},
        {"metric": "mean_total_latency_ms", "value": float(case_frame["latency_ms"].mean())},
        {"metric": "p95_total_latency_ms", "value": float(case_frame["latency_ms"].quantile(0.95))},
    ]
    if retrieval_semantic is not None:
        summary_rows.extend(
            {"metric": f"semantic_{key}", "value": value}
            for key, value in retrieval_semantic.items()
            if isinstance(value, (int, float))
        )
    summary_rows.extend(
        {"metric": key, "value": value}
        for key, value in holdout_summary.items()
        if key.endswith(("accuracy", "coverage", "f1", "precision", "recall", "cases"))
    )
    summary_rows.extend(
        {"metric": key, "value": value}
        for key, value in gold_evidence_summary.items()
    )
    pd.DataFrame(summary_rows).to_csv(output_dir / "retrieval_metrics.csv", index=False)

    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "stochastic_steps": False,
                "regression_cases": len(cases),
                "ood_cases": len(ood_frame),
                "holdout_cases": len(holdout_frame),
                "gold_evidence_cases": int(gold_evidence_summary.get("gold_evidence_cases", 0)),
                "retrieval_top_k": 5,
                "latency_scope": "in-memory retrieval and rule diagnosis on the local process",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {row["metric"]: float(row["value"]) for row in summary_rows}
    return {
        "cases": cases,
        "case_frame": case_frame,
        "retrieval_rows": retrieval_rows,
        "ood_frame": ood_frame,
        "holdout_frame": holdout_frame,
        "summary": summary,
        "latency_benchmark": latency_benchmark,
        "headline": {
            "cases": str(len(cases)),
            "ood_cases": str(len(ood_frame)),
            "holdout_cases": str(len(holdout_frame)),
            "hybrid_doc_recall_at_5": f"{summary['retrieval_doc_recall_at_5'] * 100:.1f}%",
            "fault_top1_accuracy": f"{summary['fault_top1_accuracy'] * 100:.1f}%",
            "holdout_fault_top1_accuracy": f"{summary.get('holdout_fault_top1_accuracy', 0.0) * 100:.1f}%",
            "safety_f1": f"{summary['safety_f1'] * 100:.1f}%",
            "ood_abstention_accuracy": f"{summary['ood_abstention_accuracy'] * 100:.1f}%",
            "mean_latency_ms": f"{summary['mean_total_latency_ms']:.2f}",
        },
    }

