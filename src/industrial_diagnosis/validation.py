from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .schemas import Chunk, Document, FaultRule


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_knowledge_assets(
    data_dir: Path,
    documents: Iterable[Document],
    chunks: Iterable[Chunk],
    rules: Iterable[FaultRule],
) -> None:
    """Validate references shared by the knowledge base and evaluation sets."""

    documents = list(documents)
    chunks = list(chunks)
    document_ids = {document.doc_id for document in documents}
    chunk_ids = {chunk.chunk_id for chunk in chunks}
    fault_rules = list(rules)
    fault_ids = {rule.fault_id for rule in fault_rules}
    if len(chunk_ids) != len(chunks):
        raise ValueError("Duplicate chunk_id found in generated knowledge chunks")
    if not fault_rules:
        raise ValueError("At least one fault rule is required")
    allowed_severities = {"low", "medium", "high", "critical"}
    for rule in fault_rules:
        if rule.severity not in allowed_severities:
            raise ValueError(f"Unknown severity for {rule.fault_id}: {rule.severity}")
        if not rule.signals or not rule.checks or not rule.actions:
            raise ValueError(f"Fault rule {rule.fault_id} is missing operational content")
        if not rule.stop_condition.strip():
            raise ValueError(f"Fault rule {rule.fault_id} is missing stop_condition")
        unknown_docs = set(rule.related_doc_ids) - document_ids
        if unknown_docs:
            raise ValueError(
                f"Fault rule {rule.fault_id} references unknown documents: "
                + ", ".join(sorted(unknown_docs))
            )

    for filename in ("evaluation_cases.jsonl", "holdout_cases.jsonl"):
        path = data_dir / filename
        for row in _read_jsonl(path):
            expected_fault = str(row.get("expected_fault_id", ""))
            if expected_fault not in fault_ids:
                raise ValueError(f"{filename} references unknown fault: {expected_fault}")
            unknown_docs = set(row.get("relevant_doc_ids", [])) - document_ids
            if unknown_docs:
                raise ValueError(
                    f"{filename} references unknown documents: "
                    + ", ".join(sorted(unknown_docs))
                )

    for row in _read_jsonl(data_dir / "evidence_annotations.jsonl"):
        unknown_chunks = set(row.get("gold_chunk_ids", [])) - chunk_ids
        if unknown_chunks:
            raise ValueError(
                "Evidence annotation references unknown chunks: "
                + ", ".join(sorted(unknown_chunks))
            )
