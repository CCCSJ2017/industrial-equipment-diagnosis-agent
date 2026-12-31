from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Callable, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .schemas import Chunk, RetrievalResult


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]+|[\u4e00-\u9fff]+")
SEARCH_SYNONYMS = {
    "端部偏摆": "主轴端径向跳动",
    "抖动": "振动",
    "滤网": "过滤器",
    "安全链": "安全回路",
    "控制柜": "电气柜",
    "烧焦味": "焦糊气味",
    "位置跟随误差": "跟随误差",
    "工作台过载": "进给轴过载",
    "润滑压力低": "润滑低压报警",
    "油泵无法建立压力": "泵出口压力",
    "喷嘴出液变少": "喷嘴流量变小",
}


def normalize_text(text: str) -> str:
    """Normalize user and document text without removing alarm-code hyphens."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", "", normalized)


def expand_query(query: str) -> str:
    expanded = normalize_text(query)
    expansions = [SEARCH_SYNONYMS[term] for term in SEARCH_SYNONYMS if term in expanded]
    return expanded + " " + " ".join(expansions)


def _query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for token in _TOKEN_PATTERN.findall(expand_query(query)):
        terms.append(token)
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            if len(token) >= 2:
                terms.extend(token[index : index + 2] for index in range(len(token) - 1))
            if len(token) >= 3:
                terms.extend(token[index : index + 3] for index in range(len(token) - 2))
    return list(dict.fromkeys(term for term in terms if term.strip()))


def _term_counter(text: str) -> Counter[str]:
    return Counter(_query_terms(text))


class HybridRetriever:
    """Character TF-IDF, weighted lexical, BM25, and hybrid retrieval."""

    MODES = {"vector", "semantic", "lexical", "bm25", "hybrid"}

    def __init__(
        self,
        chunks: list[Chunk],
        semantic_scorer: Callable[[str, list[int]], dict[int, float]] | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Retriever requires at least one chunk")
        self.chunks = chunks
        self.semantic_scorer = semantic_scorer
        self.corpus = [self._search_text(chunk) for chunk in chunks]
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            lowercase=False,
            sublinear_tf=True,
            min_df=1,
            max_features=60000,
        )
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        self.term_counters = [_term_counter(text) for text in self.corpus]
        self.document_lengths = np.asarray(
            [sum(counter.values()) for counter in self.term_counters],
            dtype=float,
        )
        self.average_document_length = float(np.mean(self.document_lengths)) or 1.0
        document_frequency: Counter[str] = Counter()
        for counter in self.term_counters:
            document_frequency.update(counter.keys())
        self.document_frequency = document_frequency
        self._bm25_k1 = 1.5
        self._bm25_b = 0.75

    @staticmethod
    def _search_text(chunk: Chunk) -> str:
        return normalize_text(
            " ".join(
                [
                    chunk.title,
                    chunk.section,
                    chunk.text,
                    chunk.doc_type,
                    chunk.equipment,
                    chunk.subsystem,
                    " ".join(chunk.keywords),
                ]
            )
        )

    @staticmethod
    def _matches_filters(chunk: Chunk, filters: dict[str, str | Iterable[str]] | None) -> bool:
        if not filters:
            return True
        for field, expected in filters.items():
            actual = getattr(chunk, field, None)
            if isinstance(expected, str):
                if actual != expected:
                    return False
            else:
                if actual not in set(expected):
                    return False
        return True

    def _lexical_score(self, query: str, chunk: Chunk) -> tuple[float, tuple[str, ...]]:
        terms = _query_terms(query)
        title = normalize_text(chunk.title)
        section = normalize_text(chunk.section)
        text = self._search_text(chunk)
        counts = Counter()
        matched: list[str] = []
        for term in terms:
            if term in text:
                matched.append(term)
                weight = 2.6 if term in title else 1.0
                weight += 0.6 if term in section else 0.0
                counts[term] += weight
        if not terms:
            return 0.0, ()
        coverage = len(matched) / len(terms)
        phrase_bonus = 0.0
        raw_query = normalize_text(query)
        if len(raw_query) >= 2 and raw_query in text:
            phrase_bonus = 0.35
        score = min(
            1.0,
            0.72 * coverage
            + 0.08 * min(sum(counts.values()) / max(len(terms), 1), 1.0)
            + phrase_bonus,
        )
        return score, tuple(matched)

    def _bm25_score(self, query_terms: list[str], document_index: int) -> float:
        counter = self.term_counters[document_index]
        document_length = self.document_lengths[document_index]
        score = 0.0
        document_count = len(self.chunks)
        for term in query_terms:
            term_frequency = counter.get(term, 0)
            if not term_frequency:
                continue
            document_frequency = self.document_frequency.get(term, 0)
            idf = math.log(
                1.0
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = term_frequency + self._bm25_k1 * (
                1.0
                - self._bm25_b
                + self._bm25_b * document_length / self.average_document_length
            )
            score += idf * (
                term_frequency * (self._bm25_k1 + 1.0) / denominator
            )
        return score

    @staticmethod
    def _normalise_scores(scores: np.ndarray) -> np.ndarray:
        maximum = float(scores.max()) if scores.size else 0.0
        return scores / maximum if maximum > 0 else np.zeros_like(scores)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        filters: dict[str, str | Iterable[str]] | None = None,
        min_score: float = 0.001,
    ) -> list[RetrievalResult]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {', '.join(sorted(self.MODES))}")
        if top_k <= 0:
            return []
        if min_score < 0:
            raise ValueError("min_score must be non-negative")
        candidate_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if self._matches_filters(chunk, filters)
        ]
        if not candidate_indices:
            return []

        if mode == "semantic" and self.semantic_scorer is None:
            raise ValueError("semantic vector index is not configured")

        query_vector = self.vectorizer.transform([expand_query(query)])
        vector_scores = (
            self.matrix[candidate_indices] @ query_vector.T
        ).toarray().ravel()
        query_terms = _query_terms(query)
        bm25_raw = np.asarray(
            [self._bm25_score(query_terms, index) for index in candidate_indices],
            dtype=float,
        )
        bm25_scores = self._normalise_scores(bm25_raw)
        semantic_raw = np.zeros(len(candidate_indices), dtype=float)
        if self.semantic_scorer is not None and mode in {"semantic", "hybrid"}:
            score_by_index = self.semantic_scorer(query, candidate_indices) or {}
            for local_index, chunk_index in enumerate(candidate_indices):
                semantic_raw[local_index] = float(score_by_index.get(chunk_index, 0.0))
        semantic_scores = self._normalise_scores(semantic_raw)

        scored: list[tuple[int, float, float, float, float, float, tuple[str, ...]]] = []
        for local_index, chunk_index in enumerate(candidate_indices):
            lexical_score, matched_terms = self._lexical_score(
                query,
                self.chunks[chunk_index],
            )
            vector_score = float(vector_scores[local_index])
            bm25_score = float(bm25_scores[local_index])
            semantic_score = float(semantic_scores[local_index])
            if mode == "vector":
                score = vector_score
            elif mode == "semantic":
                score = semantic_score
            elif mode == "lexical":
                score = lexical_score
            elif mode == "bm25":
                score = bm25_score
            elif self.semantic_scorer is not None:
                # The local default embedding is a deterministic hashed lexical
                # vector, so semantic rank is a minority signal until a real
                # neural embedding provider is configured.
                score = (
                    0.15 * semantic_score
                    + 0.4675 * vector_score
                    + 0.17 * lexical_score
                    + 0.2125 * bm25_score
                )
            else:
                score = (
                    0.55 * vector_score
                    + 0.20 * lexical_score
                    + 0.25 * bm25_score
                )
            scored.append(
                (
                    chunk_index,
                    score,
                    vector_score,
                    lexical_score,
                    bm25_score,
                    semantic_score,
                    matched_terms,
                )
            )
        scored.sort(key=lambda item: (-item[1], item[0]))
        scored = [item for item in scored if item[1] >= min_score]
        if not scored:
            return []

        selected: list[tuple[int, float, float, float, float, float, tuple[str, ...]]] = []
        per_doc: Counter[str] = Counter()
        for item in scored:
            doc_id = self.chunks[item[0]].doc_id
            if per_doc[doc_id] >= 2:
                continue
            selected.append(item)
            per_doc[doc_id] += 1
            if len(selected) >= top_k:
                break
        if len(selected) < top_k:
            selected_indices = {item[0] for item in selected}
            selected.extend(item for item in scored if item[0] not in selected_indices)
            selected = selected[:top_k]
        return [
            RetrievalResult(
                chunk=self.chunks[index],
                score=float(score),
                vector_score=float(vector_score),
                lexical_score=float(lexical_score),
                matched_terms=matched_terms,
                bm25_score=float(bm25_score),
                semantic_score=float(semantic_score),
            )
            for (
                index,
                score,
                vector_score,
                lexical_score,
                bm25_score,
                semantic_score,
                matched_terms,
            ) in selected
        ]

