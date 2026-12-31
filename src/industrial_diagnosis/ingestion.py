from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from .retrieval import HybridRetriever
from .schemas import Chunk, Document, FaultRule, KnowledgeBase
from .validation import validate_knowledge_assets


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return records


def load_documents(path: Path) -> list[Document]:
    required_fields = (
        "doc_id",
        "title",
        "doc_type",
        "equipment",
        "subsystem",
        "version",
        "source",
        "content",
    )
    records = _read_jsonl(path)
    documents: list[Document] = []
    for index, record in enumerate(records, start=1):
        missing = [field for field in required_fields if not str(record.get(field, "")).strip()]
        if missing:
            raise ValueError(f"Missing fields at {path}:{index}: {', '.join(missing)}")
        documents.append(
            Document(
                doc_id=str(record["doc_id"]),
                title=str(record["title"]),
                doc_type=str(record["doc_type"]),
                equipment=str(record["equipment"]),
                subsystem=str(record["subsystem"]),
                version=str(record["version"]),
                source=str(record["source"]),
                content=str(record["content"]),
                keywords=tuple(record.get("keywords", [])),
            )
        )
    doc_ids = [document.doc_id for document in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError(f"Duplicate doc_id found in {path}")
    return documents


def load_fault_rules(path: Path) -> list[FaultRule]:
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    rules = [
        FaultRule(
            fault_id=str(record["fault_id"]),
            name=str(record["name"]),
            subsystem=str(record["subsystem"]),
            severity=str(record["severity"]),
            signals=tuple(record.get("signals", [])),
            causes=tuple(record.get("causes", [])),
            checks=tuple(record.get("checks", [])),
            actions=tuple(record.get("actions", [])),
            stop_condition=str(record.get("stop_condition", "")),
            related_doc_ids=tuple(record.get("related_doc_ids", [])),
            follow_up_questions=tuple(record.get("follow_up_questions", [])),
            alarm_codes=tuple(record.get("alarm_codes", [])),
            signal_aliases={
                str(signal): tuple(str(alias) for alias in aliases)
                for signal, aliases in record.get("signal_aliases", {}).items()
            },
        )
        for record in records
    ]
    fault_ids = [rule.fault_id for rule in rules]
    if len(fault_ids) != len(set(fault_ids)):
        raise ValueError(f"Duplicate fault_id found in {path}")
    return rules


def _split_section(block: str) -> tuple[str, str]:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not lines:
        return "General", ""
    first = re.sub(r"^#+\s*", "", lines[0]).strip()
    body = "\n".join(lines[1:]).strip()
    return first or "General", body


def chunk_document(document: Document, max_chars: int = 420, overlap_chars: int = 70) -> list[Chunk]:
    blocks = re.split(r"(?=^###\s+)", document.content, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    chunk_number = 0
    for block in blocks:
        section, body = _split_section(block)
        if not body:
            continue
        paragraphs = [part.strip() for part in re.split(r"\n{2,}|\n", body) if part.strip()]
        buffer = ""
        for paragraph in paragraphs:
            candidate = f"{buffer}\n{paragraph}".strip() if buffer else paragraph
            if buffer and len(candidate) > max_chars:
                chunk_number += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}-C{chunk_number:02d}",
                        doc_id=document.doc_id,
                        title=document.title,
                        section=section,
                        text=buffer,
                        doc_type=document.doc_type,
                        equipment=document.equipment,
                        subsystem=document.subsystem,
                        version=document.version,
                        source=document.source,
                        keywords=document.keywords,
                    )
                )
                buffer = f"{buffer[-overlap_chars:]}\n{paragraph}".strip()
            else:
                buffer = candidate
        if buffer:
            chunk_number += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-C{chunk_number:02d}",
                    doc_id=document.doc_id,
                    title=document.title,
                    section=section,
                    text=buffer,
                    doc_type=document.doc_type,
                    equipment=document.equipment,
                    subsystem=document.subsystem,
                    version=document.version,
                    source=document.source,
                        keywords=document.keywords,
                )
            )
    return chunks


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_knowledge_base(data_dir: Path, output_dir: Path) -> KnowledgeBase:
    documents = load_documents(data_dir / "documents.jsonl")
    chunks = chunk_documents(documents)
    rules = load_fault_rules(data_dir / "fault_rules.json")
    document_ids = {document.doc_id for document in documents}
    unknown_related_docs = {
        doc_id
        for rule in rules
        for doc_id in rule.related_doc_ids
        if doc_id not in document_ids
    }
    if unknown_related_docs:
        raise ValueError(
            "Fault rules reference unknown documents: "
            + ", ".join(sorted(unknown_related_docs))
        )
    validate_knowledge_assets(
        data_dir=data_dir,
        documents=documents,
        chunks=chunks,
        rules=rules,
    )
    alarm_to_subsystem: dict[str, str] = {}
    for rule in rules:
        for alarm_code in rule.alarm_codes:
            previous = alarm_to_subsystem.setdefault(alarm_code.upper(), rule.subsystem)
            if previous != rule.subsystem:
                raise ValueError(
                    f"Alarm code {alarm_code} maps to multiple subsystems: "
                    f"{previous}, {rule.subsystem}"
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_output = output_dir / "chunks.jsonl"
    _write_jsonl(chunk_output, [asdict(chunk) for chunk in chunks])
    retriever = HybridRetriever(chunks)
    return KnowledgeBase(
        documents=documents,
        chunks=chunks,
        retriever=retriever,
        rules=rules,
        chunk_output_path=str(chunk_output.relative_to(output_dir)),
    )

