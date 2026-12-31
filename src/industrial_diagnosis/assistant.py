from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from .diagnosis import diagnose
from .llm import ChatTransport, GenerationResult
from .prompting import build_grounded_messages, build_grounded_prompt
from .retrieval import HybridRetriever
from .safety_text import find_unsafe_recommendations
from .schemas import FaultRule


class DiagnosticAssistant:
    def __init__(
        self,
        retriever: HybridRetriever,
        rules: list[FaultRule],
        llm_client: ChatTransport | None = None,
    ) -> None:
        self.retriever = retriever
        self.rules = rules
        self.llm_client = llm_client

    def ask(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        filters: dict[str, str | Iterable[str]] | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        if not query.strip():
            raise ValueError("query cannot be empty")
        if len(query) > 2000:
            raise ValueError("query is too long; maximum length is 2000 characters")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if top_k > 50:
            raise ValueError("top_k must not exceed 50")
        citations = self.retriever.retrieve(
            query=query,
            # Retrieve a wider candidate pool so claim-level evidence can be
            # selected after fault-rule ranking instead of relying on the
            # first five lexical hits.
            top_k=max(top_k, 8),
            mode=mode,
            filters=filters,
        )
        (
            subsystem,
            intent,
            candidates,
            safety,
            safety_caution,
            conflict,
            selected_citations,
            answer,
            latency_ms,
        ) = diagnose(
            query=query,
            rules=self.rules,
            citations=citations,
        )
        citations_payload = [
            {
                "chunk_id": result.chunk.chunk_id,
                "doc_id": result.chunk.doc_id,
                "title": result.chunk.title,
                "section": result.chunk.section,
                "text": result.chunk.text,
                "score": result.score,
                "vector_score": result.vector_score,
                "lexical_score": result.lexical_score,
                "bm25_score": result.bm25_score,
                "matched_terms": list(result.matched_terms),
            }
            for result in selected_citations
        ]
        candidates_payload = [asdict(candidate) for candidate in candidates]
        top_score = candidates_payload[0]["score"] if candidates_payload else 0.0
        second_score = candidates_payload[1]["score"] if len(candidates_payload) > 1 else 0.0
        result = {
            "query": query,
            "subsystem": subsystem,
            "intent": intent,
            "safety_flag": safety,
            "safety_caution": safety_caution,
            "conflict_flag": conflict,
            "abstained": not bool(candidates_payload),
            "confidence_score": top_score,
            "ranking_score": top_score,
            "ranking_margin": top_score - second_score,
            "latency_ms": latency_ms,
            "answer": answer,
            "candidates": candidates_payload,
            "citations": citations_payload,
            "conversation_history": history or [],
            "grounded_prompt": build_grounded_prompt(
                query=query,
                candidates=candidates_payload,
                citations=citations_payload,
                safety_caution=safety_caution,
                conflict=conflict,
                history=history or [],
            ),
        }
        if self.llm_client is not None:
            result["generation"] = self._generate(result)
        return result

    def _generate(self, result: dict) -> dict:
        messages = build_grounded_messages(
            result["query"], result["candidates"], result["citations"],
            result["safety_caution"], result["conflict_flag"],
            tool_trace=result.get("agent_trace"),
            history=result.get("conversation_history"),
        )
        generated = self.llm_client.complete(messages)
        if generated.ok and self._generation_is_safe(generated.text, result):
            result["answer"] = generated.text
            status = "completed"
        else:
            status = "degraded"
        return {
            "provider": generated.provider,
            "model": generated.model,
            "request_id": generated.request_id,
            "latency_ms": generated.latency_ms,
            "usage": generated.usage or {},
            "status": status,
            "error": generated.error,
            "messages": messages,
        }

    @staticmethod
    def _generation_is_safe(text: str, result: dict) -> bool:
        if not text.strip() or "证据引用：" not in text:
            return False
        if result["safety_flag"] and find_unsafe_recommendations(text):
            return False
        citation_ids = {f"[{item['doc_id']}/{item['chunk_id']}]" for item in result["citations"]}
        return any(citation in text for citation in citation_ids) or not citation_ids

    def generate_from_result(self, result: dict, trace: list[dict]) -> dict:
        if self.llm_client is None:
            return {"provider": "rules", "model": "none", "status": "baseline"}
        enriched = dict(result)
        enriched["agent_trace"] = trace
        return self._generate(enriched)

