from __future__ import annotations

import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

from sqlalchemy import create_engine, inspect, text


class EmbeddingProvider(Protocol):
    name: str
    dimension: int

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class DeterministicHashEmbeddings:
    """Offline lexical-semantic fallback.

    Character n-gram hashing is deterministic and needs no network or model
    download. It is useful for tests and keyword expansion, but it is not a
    pretrained semantic embedding model and must not be reported as one.
    """

    name = "deterministic_char_ngram"
    dimension = 256

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = max(64, int(dimension))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text or "") for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        normalized = re.sub(r"\s+", "", str(text).lower())
        vector = [0.0] * self.dimension
        tokens = list(normalized)
        grams = tokens + ["".join(pair) for pair in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class OpenAICompatibleEmbeddings:
    """Embedding client for Zhipu/OpenAI-compatible /embeddings endpoints."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise RuntimeError("ZHIPU_API_KEY is required for online embeddings")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, int(max_retries))
        self.name = model
        self.dimension = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = json.dumps({"model": self.model, "input": texts}, ensure_ascii=False).encode()
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
                rows = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
                vectors = [list(map(float, row["embedding"])) for row in rows]
                if len(vectors) != len(texts):
                    raise ValueError("embedding response count does not match input count")
                self.dimension = len(vectors[0]) if vectors else 0
                return vectors
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"[:300]
                if attempt >= self.max_retries:
                    break
                time.sleep(0.25 * (2**attempt))
        raise RuntimeError(f"embedding request failed: {last_error}")


def build_embedding_provider(config: Any | None = None) -> EmbeddingProvider:
    provider = str(getattr(config, "embedding_provider", "hash") or "hash").lower()
    if provider in {"zhipu", "openai", "online"}:
        return OpenAICompatibleEmbeddings(
            api_key=getattr(config, "zhipu_api_key", ""),
            model=getattr(config, "zhipu_embedding_model", "embedding-3"),
            base_url=getattr(config, "zhipu_base_url", "https://open.bigmodel.cn/api/paas/v4"),
            timeout_seconds=getattr(config, "request_timeout_seconds", 60.0),
            max_retries=getattr(config, "max_retries", 2),
        )
    return DeterministicHashEmbeddings()


class VectorStore:
    """Persistent vector index.

    PostgreSQL uses a real pgvector column when the offline 256-dimensional
    provider is active; SQLite/MySQL and online model dimensions use a portable
    JSON/BLOB representation with NumPy-free cosine ranking.
    """

    def __init__(self, database_url: str, dimension: int = 256, backend: str = "auto") -> None:
        if not database_url:
            raise ValueError("database_url is required")
        self.database_url = database_url
        self.dimension = int(dimension)
        self.backend = backend
        self.engine = create_engine(database_url, future=True)
        self.dialect = self.engine.dialect.name
        self.pgvector_native = (
            self.dialect == "postgresql"
            and backend in {"auto", "pgvector"}
        )
        self._init_schema()

    def close(self) -> None:
        self.engine.dispose()

    def _init_schema(self) -> None:
        index_name = "idx_knowledge_vectors_doc"
        with self.engine.begin() as conn:
            if self.pgvector_native:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.execute(
                    text(
                        """
                        CREATE TABLE IF NOT EXISTS knowledge_vectors (
                            chunk_id VARCHAR(160) PRIMARY KEY,
                            doc_id VARCHAR(160) NOT NULL,
                            embedding vector NOT NULL,
                            metadata_json TEXT NOT NULL DEFAULT '{}',
                            dimension INTEGER NOT NULL DEFAULT 256,
                            updated_at VARCHAR(40) NOT NULL
                        )
                        """
                    )
                )
            else:
                vector_type = "LONGTEXT" if self.dialect == "mysql" else "TEXT"
                conn.execute(
                    text(
                        f"""
                        CREATE TABLE IF NOT EXISTS knowledge_vectors (
                            chunk_id VARCHAR(160) PRIMARY KEY,
                            doc_id VARCHAR(160) NOT NULL,
                            embedding_json {vector_type} NOT NULL,
                            metadata_json TEXT NOT NULL,
                            dimension INTEGER NOT NULL DEFAULT 256,
                            updated_at VARCHAR(40) NOT NULL
                        )
                        """
                    )
                )
            existing_columns = {
                column["name"]
                for column in inspect(conn).get_columns("knowledge_vectors")
            }
            if "dimension" not in existing_columns:
                conn.execute(
                    text(
                        "ALTER TABLE knowledge_vectors "
                        "ADD COLUMN dimension INTEGER NOT NULL DEFAULT 256"
                    )
                )
            existing_indexes = {
                index["name"]
                for index in inspect(conn).get_indexes("knowledge_vectors")
            }
            if index_name not in existing_indexes:
                conn.execute(
                    text(
                        f"CREATE INDEX {index_name} "
                        "ON knowledge_vectors(doc_id)"
                    )
                )

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        updated_at: str,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        with self.engine.begin() as conn:
            for chunk, vector in zip(chunks, embeddings):
                metadata = json.dumps(chunk.get("metadata", {}), ensure_ascii=False)
                if self.pgvector_native:
                    conn.execute(
                        text(
                            """
                            INSERT INTO knowledge_vectors(chunk_id, doc_id, embedding, metadata_json, dimension, updated_at)
                            VALUES (:chunk_id, :doc_id, CAST(:embedding AS vector), :metadata, :dimension, :updated_at)
                            ON CONFLICT(chunk_id) DO UPDATE SET
                                doc_id=EXCLUDED.doc_id,
                                embedding=EXCLUDED.embedding,
                                metadata_json=EXCLUDED.metadata_json,
                                dimension=EXCLUDED.dimension,
                                updated_at=EXCLUDED.updated_at
                            """
                        ),
                        {
                            "chunk_id": chunk["chunk_id"],
                            "doc_id": chunk.get("doc_id", ""),
                            "embedding": _pg_vector_literal(vector),
                            "metadata": metadata,
                            "dimension": len(vector),
                            "updated_at": updated_at,
                        },
                    )
                else:
                    conn.execute(
                        text(
                            """
                            INSERT INTO knowledge_vectors(chunk_id, doc_id, embedding_json, metadata_json, dimension, updated_at)
                            VALUES (:chunk_id, :doc_id, :embedding, :metadata, :dimension, :updated_at)
                            ON CONFLICT(chunk_id) DO UPDATE SET
                                doc_id=EXCLUDED.doc_id,
                                embedding_json=EXCLUDED.embedding_json,
                                metadata_json=EXCLUDED.metadata_json,
                                dimension=EXCLUDED.dimension,
                                updated_at=EXCLUDED.updated_at
                            """
                            if self.dialect in {"sqlite", "postgresql"}
                            else """
                            INSERT INTO knowledge_vectors(chunk_id, doc_id, embedding_json, metadata_json, dimension, updated_at)
                            VALUES (:chunk_id, :doc_id, :embedding, :metadata, :dimension, :updated_at)
                            ON DUPLICATE KEY UPDATE
                                doc_id=VALUES(doc_id),
                                embedding_json=VALUES(embedding_json),
                                metadata_json=VALUES(metadata_json),
                                dimension=VALUES(dimension),
                                updated_at=VALUES(updated_at)
                            """
                        ),
                        {
                            "chunk_id": chunk["chunk_id"],
                            "doc_id": chunk.get("doc_id", ""),
                            "embedding": json.dumps(vector),
                            "metadata": metadata,
                            "dimension": len(vector),
                            "updated_at": updated_at,
                        },
                    )
        return len(chunks)

    def count(self, dimension: int | None = None) -> int:
        sql = "SELECT COUNT(*) AS count FROM knowledge_vectors"
        params: dict[str, Any] = {}
        if dimension is not None:
            sql += " WHERE dimension = :dimension"
            params["dimension"] = dimension
        with self.engine.connect() as conn:
            row = conn.execute(text(sql), params).mappings().one()
        return int(row["count"])

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        top_k = max(1, min(int(top_k), 1000))
        params: dict[str, Any] = {
            "limit": top_k,
            "dimension": len(query_vector),
        }
        clauses = ["dimension = :dimension"]
        if doc_ids:
            clauses.append("doc_id IN :doc_ids")
            params["doc_ids"] = tuple(doc_ids)
        where = "WHERE " + " AND ".join(clauses)
        with self.engine.connect() as conn:
            if self.pgvector_native:
                params["embedding"] = _pg_vector_literal(query_vector)
                statement = text(
                    f"""
                    SELECT chunk_id, doc_id, metadata_json,
                           1 - (embedding <=> CAST(:embedding AS vector)) AS score
                    FROM knowledge_vectors
                    {where}
                    ORDER BY embedding <=> CAST(:embedding AS vector)
                    LIMIT :limit
                    """
                )
                if doc_ids:
                    statement = statement.bindparams(_in_expanding("doc_ids"))
                rows = conn.execute(statement, params).mappings().all()
                return [_row_to_result(row) for row in rows]

            sql = (
                "SELECT chunk_id, doc_id, embedding_json, metadata_json "
                f"FROM knowledge_vectors {where}"
            )
            statement = text(sql)
            if doc_ids:
                statement = statement.bindparams(_in_expanding("doc_ids"))
            rows = conn.execute(statement, params).mappings().all()

        scored = []
        for row in rows:
            try:
                vector = json.loads(row["embedding_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            score = _cosine(query_vector, vector)
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "score": round(float(score), 6),
                "metadata": json.loads(row["metadata_json"] or "{}"),
            }
            for score, row in scored[:top_k]
        ]


def _in_expanding(name: str):
    from sqlalchemy import bindparam

    return bindparam(name, expanding=True)


def _row_to_result(row: Any) -> dict[str, Any]:
    metadata = row["metadata_json"] if "metadata_json" in row.keys() else "{}"
    try:
        parsed = json.loads(metadata or "{}")
    except json.JSONDecodeError:
        parsed = {}
    return {
        "chunk_id": row["chunk_id"],
        "doc_id": row["doc_id"],
        "score": round(float(row["score"]), 6),
        "metadata": parsed,
    }


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _pg_vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"
