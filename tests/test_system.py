import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from industrial_diagnosis.assistant import DiagnosticAssistant
from industrial_diagnosis.api import _DiagnosticHandler
from industrial_diagnosis.ingestion import build_knowledge_base
from industrial_diagnosis.sensor import evaluate_ai4i


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _assistant(tmp_path: Path) -> DiagnosticAssistant:
    kb = build_knowledge_base(PROJECT_ROOT / "data", tmp_path / "outputs")
    return DiagnosticAssistant(kb.retriever, kb.rules)


def test_ingestion_creates_chunks(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    assert len(assistant.retriever.chunks) >= 30


def test_hybrid_retrieval_returns_relevant_spindle_evidence(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    results = assistant.retriever.retrieve("主轴高速后温度报警和轴承润滑不足", top_k=5)
    assert results
    assert any(result.chunk.doc_id in {"DOC-002", "DOC-003", "DOC-011"} for result in results)


def test_diagnostic_answer_contains_safety_and_citations(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("液压夹具压力下降，工件松动，能否继续加工？")
    assert result["safety_flag"] is True
    assert result["candidates"][0]["fault_id"] == "F007"
    assert "证据来源" in result["answer"]
    assert result["citations"]


def test_metadata_filter_limits_subsystem(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    results = assistant.retriever.retrieve(
        "报警和检查",
        top_k=5,
        filters={"subsystem": "coolant"},
    )
    assert results
    assert all(result.chunk.subsystem == "coolant" for result in results)


def test_unknown_query_abstains_without_safety_warning(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("今天天气怎么样？")
    assert result["abstained"] is True
    assert result["safety_flag"] is False
    assert "未达到故障候选置信阈值" in result["answer"]


def test_alarm_code_maps_to_correct_subsystem_and_fault(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("ALM-420")
    assert result["subsystem"] == "coolant"
    assert result["candidates"][0]["fault_id"] == "F005"


def test_negated_coolant_signal_does_not_override_quality_fault(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("冷却液温度正常但尺寸超差")
    assert result["candidates"][0]["fault_id"] == "F009"


def test_answer_contains_claim_level_evidence_reference(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("主轴高速运行十分钟后温度快速上升并报警")
    assert "初步判断" in result["answer"]
    assert "证据引用：[DOC-" in result["answer"]


def test_unknown_alarm_gets_safe_caution(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("ALM-999，能否继续运行？")
    assert result["abstained"] is True
    assert result["safety_caution"] is True
    assert "不要继续运行" in result["answer"]


def test_unknown_alarm_code_alone_gets_safe_caution(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("ALM-1234")
    assert result["abstained"] is True
    assert result["safety_caution"] is True


def test_alarm_and_subsystem_conflict_abstains(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("ALM-420液压压力下降，能否继续加工？")
    assert result["abstained"] is True
    assert result["conflict_flag"] is True
    assert "冲突" in result["answer"]


def test_bm25_retrieval_mode_returns_evidence(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    results = assistant.retriever.retrieve(
        "主轴温度升得很快",
        top_k=3,
        mode="bm25",
    )
    assert results
    assert results[0].bm25_score > 0


def test_signal_alias_handles_paraphrase(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    result = assistant.ask("换刀后主轴抖动明显，建议测量端部偏摆")
    assert result["candidates"][0]["fault_id"] == "F002"


def test_local_json_api_health_and_diagnose(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    handler = type("TestDiagnosticHandler", (_DiagnosticHandler,), {"assistant": assistant})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        health = json.loads(urllib.request.urlopen(base_url + "/health").read())
        assert health["status"] == "ok"
        request = urllib.request.Request(
            base_url + "/diagnose",
            data=json.dumps({"query": "ALM-420"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        result = json.loads(urllib.request.urlopen(request).read())
        assert result["candidates"][0]["fault_id"] == "F005"
    finally:
        server.shutdown()
        server.server_close()


def test_assistant_rejects_unbounded_requests(tmp_path: Path) -> None:
    assistant = _assistant(tmp_path)
    with pytest.raises(ValueError, match="too long"):
        assistant.ask("x" * 2001)
    with pytest.raises(ValueError, match="50"):
        assistant.ask("主轴报警", top_k=51)


def test_public_ai4i_sensor_evaluation(tmp_path: Path) -> None:
    summary = evaluate_ai4i(PROJECT_ROOT / "data" / "public" / "ai4i2020.csv", tmp_path / "sensor")
    assert summary["rows"] == 10_000
    assert 0.0 <= summary["best_test_average_precision"] <= 1.0
    assert (tmp_path / "sensor" / "public_sensor_metrics.csv").exists()

