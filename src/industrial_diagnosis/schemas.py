from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str
    equipment: str
    subsystem: str
    version: str
    source: str
    content: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    doc_type: str
    equipment: str
    subsystem: str
    version: str
    source: str
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class FaultRule:
    fault_id: str
    name: str
    subsystem: str
    severity: str
    signals: tuple[str, ...]
    causes: tuple[str, ...]
    checks: tuple[str, ...]
    actions: tuple[str, ...]
    stop_condition: str
    related_doc_ids: tuple[str, ...]
    follow_up_questions: tuple[str, ...]
    alarm_codes: tuple[str, ...] = ()
    signal_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    chunk: Chunk
    score: float
    vector_score: float
    lexical_score: float
    matched_terms: tuple[str, ...]
    bm25_score: float = 0.0
    semantic_score: float = 0.0


@dataclass
class KnowledgeBase:
    documents: list[Document]
    chunks: list[Chunk]
    retriever: Any
    rules: list[FaultRule]
    chunk_output_path: str


@dataclass(frozen=True)
class FaultCandidate:
    fault_id: str
    name: str
    severity: str
    score: float
    matched_signals: tuple[str, ...]
    causes: tuple[str, ...]
    checks: tuple[str, ...]
    actions: tuple[str, ...]
    stop_condition: str
    evidence_chunk_ids: tuple[str, ...]
    follow_up_questions: tuple[str, ...]


@dataclass
class DiagnosisResult:
    query: str
    subsystem: str
    intent: str
    candidates: list[FaultCandidate]
    citations: list[RetrievalResult]
    safety_flag: bool
    answer: str
    latency_ms: float

