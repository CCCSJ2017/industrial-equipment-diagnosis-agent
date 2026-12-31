from __future__ import annotations

from pathlib import Path

from industrial_diagnosis.api import create_app
from industrial_diagnosis.cache import MemoryCache
from industrial_diagnosis.embeddings import DeterministicHashEmbeddings, VectorStore
from industrial_diagnosis.langchain_adapter import build_langchain_tools
from industrial_diagnosis.mcp_server import create_mcp_server
from industrial_diagnosis.public_data import sync_milling_wear_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_memory_cache_ttl_roundtrip():
    cache = MemoryCache(default_ttl_seconds=60)
    cache.set_json("k", {"value": 1})
    assert cache.get_json("k") == {"value": 1}
    cache.delete("k")
    assert cache.get_json("k") is None


def test_deterministic_vectors_and_sqlite_vector_search(tmp_path):
    provider = DeterministicHashEmbeddings(dimension=128)
    texts = ["主轴温度过高", "切削液压力不足", "自动换刀机械手卡滞"]
    vectors = provider.embed_texts(texts)
    assert len(vectors) == 3
    assert all(len(vector) == 128 for vector in vectors)

    store = VectorStore(f"sqlite:///{(tmp_path / 'vectors.db').as_posix()}", dimension=128)
    chunks = [
        {"chunk_id": "C1", "doc_id": "D1", "metadata": {"title": "主轴"}},
        {"chunk_id": "C2", "doc_id": "D2", "metadata": {"title": "冷却"}},
        {"chunk_id": "C3", "doc_id": "D3", "metadata": {"title": "换刀"}},
    ]
    store.upsert_chunks(chunks, vectors, "2026-12-31T00:00:00+00:00")
    query = provider.embed_texts(["换刀机械手卡住"])[0]
    results = store.search(query, top_k=2)
    assert results
    assert results[0]["chunk_id"] == "C3"
    store.close()


def test_langchain_tools_wrap_same_allowlist(tool_registry):
    tools = build_langchain_tools(tool_registry)
    names = {tool.name for tool in tools}
    assert names == {
        "lookup_alarm_code",
        "search_equipment_knowledge",
        "get_equipment_status",
        "query_maintenance_history",
    }
    result = tools[0].invoke({"alarm_code": "ALM-510"})
    assert result["ok"] is True


def test_mcp_server_exposes_registry(tool_registry):
    server = create_mcp_server(tool_registry)
    assert server is not None
    assert server.name == "industrial-equipment-diagnosis"


def test_agent_run_audit_is_persisted(agent, operation_db):
    result = agent.run("查询 ALM-510 的维修历史", top_k=3)
    run_id = result["run_id"]
    assert run_id
    with operation_db.engine.connect() as conn:
        from sqlalchemy import text

        run_status = conn.execute(
            text("SELECT status FROM agent_runs WHERE run_id=:id"), {"id": run_id}
        ).scalar_one()
        audit_count = conn.execute(
            text("SELECT COUNT(*) FROM tool_call_audit WHERE run_id=:id"), {"id": run_id}
        ).scalar_one()
    assert run_status in {"completed", "needs_human", "safety_guidance"}
    assert audit_count >= 1


def test_public_dataset_endpoint_uses_cache(assistant):
    from fastapi.testclient import TestClient

    cache = MemoryCache()
    client = TestClient(create_app(assistant, cache=cache))
    first = client.get("/public/milling-wear?limit=2")
    second = client.get("/public/milling-wear?limit=2")
    metrics = client.get("/metrics")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True
    assert metrics.json()["cache_backend"] == "memory"


def test_nasa_milling_public_data_sync(operation_db):
    csv_path = PROJECT_ROOT / "data" / "public" / "nasa_milling_wear_features.csv"
    summary = sync_milling_wear_records(operation_db, csv_path)
    assert summary["records"] == 167
    assert summary["measured_vb_records"] > 0
    assert summary["missing_vb_records"] >= 0
    assert summary["derived_alert_records"] > 0
    assert summary["derived_alert_records"] <= summary["measured_vb_records"]
    sync_milling_wear_records(operation_db, csv_path)
    with operation_db.engine.connect() as conn:
        from sqlalchemy import text

        count = conn.execute(
            text("SELECT COUNT(*) FROM public_records WHERE dataset='nasa_milling_wear'")
        ).scalar_one()
        labels = dict(
            conn.execute(
                text(
                    "SELECT label, COUNT(*) FROM public_records "
                    "WHERE dataset='nasa_milling_wear' GROUP BY label"
                )
            ).all()
        )
    assert count == 167
    assert labels["derived_wear_threshold_alert"] == summary["derived_alert_records"]
    assert labels["wear_not_measured"] == summary["missing_vb_records"]
