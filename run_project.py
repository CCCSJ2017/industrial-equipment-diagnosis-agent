from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from industrial_diagnosis.assistant import DiagnosticAssistant
from industrial_diagnosis.api import serve
from industrial_diagnosis.cache import build_cache
from industrial_diagnosis.config import AppConfig
from industrial_diagnosis.database import OperationDatabase
from industrial_diagnosis.embeddings import VectorStore, build_embedding_provider
from industrial_diagnosis.llm import MockChatClient, ZhipuChatClient
from industrial_diagnosis.model_evaluation import evaluate_model_behavior
from industrial_diagnosis.public_data import sync_milling_wear_records
from industrial_diagnosis.tools import DiagnosticAgent, DiagnosticToolRegistry
from industrial_diagnosis.tool_evaluation import evaluate_tool_calling
from industrial_diagnosis.evaluate import run_evaluation
from industrial_diagnosis.ingestion import build_knowledge_base
from industrial_diagnosis.report import run_report
from industrial_diagnosis.sensor import evaluate_ai4i


def main() -> None:
    parser = argparse.ArgumentParser(description="工业设备知识库与故障辅助诊断系统")
    parser.add_argument("--query", help="中文故障描述。指定后只运行一次诊断查询")
    parser.add_argument("--top-k", type=int, default=5, help="返回的知识片段数量")
    parser.add_argument("--output", default="outputs", help="输出目录")
    parser.add_argument("--seed", type=int, default=2026, help="评测随机种子")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出单次诊断结果")
    parser.add_argument("--serve", action="store_true", help="启动本地 JSON API")
    parser.add_argument("--host", default="127.0.0.1", help="API 监听地址")
    parser.add_argument("--port", type=int, default=8000, help="API 监听端口")
    parser.add_argument("--llm", action="store_true", help="启用智谱大模型生成")
    parser.add_argument("--agent", action="store_true", help="启用受控工具 Agent API")
    parser.add_argument(
        "--function-calling",
        action="store_true",
        help="在线模式下允许模型生成受白名单约束的工具调用请求；失败自动回退确定性规划",
    )
    parser.add_argument("--session-id", default=None, help="复用 SQLite 中持久化的多轮会话 ID")
    parser.add_argument("--model-eval", action="store_true", help="运行模型行为评测，默认使用 mock")
    parser.add_argument("--model-eval-online", action="store_true", help="使用智谱 API 运行模型行为评测")
    parser.add_argument("--model-eval-max-cases", type=int, default=None, help="限制模型行为评测案例数")
    parser.add_argument("--model-eval-cases", default=None, help="自定义模型行为评测 JSONL 路径")
    parser.add_argument("--build-vectors", action="store_true", help="构建持久化向量索引（默认离线哈希向量）")
    parser.add_argument("--vector-retrieval", action="store_true", help="把向量库语义检索接入 RAG 混合排序与评测")
    parser.add_argument("--tool-calling-eval", action="store_true", help="运行离线工具调用契约评测")
    parser.add_argument("--tool-calling-eval-online", action="store_true", help="使用真实在线模型运行 Tool Calling 评测")
    parser.add_argument("--tool-calling-max-cases", type=int, default=None, help="限制 Tool Calling 评测案例数")
    parser.add_argument("--tool-calling-cases", default=None, help="自定义 Tool Calling JSONL 案例路径")
    parser.add_argument("--tool-calling-timeout", type=float, default=45.0, help="单例 Agent 评测外层超时秒数")
    parser.add_argument("--sync-public-data", action="store_true", help="将已打包的 NASA 公开铣削数据同步到业务库")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    output_dir = project_root / args.output
    knowledge_base = build_knowledge_base(data_dir, output_dir)
    config = AppConfig.from_env()
    if args.tool_calling_eval_online:
        args.function_calling = True
    vector_retrieval_enabled = (
        args.vector_retrieval or config.vector_retrieval_enabled
    )

    llm_client = None
    if args.llm or config.generation_enabled or args.tool_calling_eval_online:
        config.require_api_key()
        llm_client = ZhipuChatClient(
            api_key=config.zhipu_api_key,
            model=config.zhipu_model,
            base_url=config.zhipu_base_url,
            timeout_seconds=config.request_timeout_seconds,
            max_retries=config.max_retries,
        )
    assistant = DiagnosticAssistant(knowledge_base.retriever, knowledge_base.rules, llm_client)
    configured_db_path = Path(config.equipment_database_path)
    if not configured_db_path.is_absolute() and configured_db_path.parent == Path("outputs"):
        database_path = output_dir / configured_db_path.name
    elif not configured_db_path.is_absolute():
        database_path = project_root / configured_db_path
    else:
        database_path = configured_db_path
    database_url = config.database_url
    if not database_url:
        database_url = f"sqlite:///{database_path.as_posix()}"
    database = OperationDatabase(
        database_path,
        rules=knowledge_base.rules,
        database_url=database_url,
        seed_demo=config.seed_demo_data,
    )
    cache = build_cache(config.redis_url, config.cache_ttl_seconds)
    public_sync = None
    milling_csv = data_dir / "public" / "nasa_milling_wear_features.csv"
    sync_enabled = args.sync_public_data or os.getenv("SYNC_PUBLIC_DATA", "0").lower() in {"1", "true", "yes"}
    if sync_enabled and milling_csv.exists():
        public_sync = sync_milling_wear_records(database, milling_csv)

    vector_index_info = None
    vector_store = None
    embedding_provider = None
    if args.build_vectors or vector_retrieval_enabled:
        embedding_provider = build_embedding_provider(config)
        embedding_dimension = getattr(embedding_provider, "dimension", 256)
        vector_store = VectorStore(database_url, dimension=embedding_dimension)
        texts = [chunk.text for chunk in knowledge_base.chunks]
        if args.build_vectors or vector_store.count(embedding_dimension) < len(texts):
            vectors = embedding_provider.embed_texts(texts)
            vector_index_info = vector_store.upsert_chunks(
                [
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "metadata": {
                            "title": chunk.title,
                            "section": chunk.section,
                            "version": getattr(chunk, "version", ""),
                        },
                    }
                    for chunk in knowledge_base.chunks
                ],
                vectors,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )

        if vector_retrieval_enabled:
            chunk_index_by_id = {
                chunk.chunk_id: index
                for index, chunk in enumerate(knowledge_base.chunks)
            }

            def semantic_scorer(query: str, candidate_indices: list[int]) -> dict[int, float]:
                query_vector = embedding_provider.embed_texts([query])[0]
                hits = vector_store.search(
                    query_vector,
                    top_k=len(knowledge_base.chunks),
                )
                allowed = set(candidate_indices)
                scores: dict[int, float] = {}
                for hit in hits:
                    index = chunk_index_by_id.get(hit["chunk_id"])
                    if index is not None and index in allowed:
                        scores[index] = float(hit["score"])
                return scores

            knowledge_base.retriever.semantic_scorer = semantic_scorer

        if not vector_retrieval_enabled:
            vector_store.close()
            vector_store = None
    tools = DiagnosticToolRegistry(
        knowledge_base.retriever,
        knowledge_base.rules,
        timeout_seconds=config.tool_timeout_seconds,
        database=database,
    )
    planner_mode = (
        "function_calling"
        if args.function_calling or config.tool_planner == "function_calling"
        else "deterministic"
    )
    # The deterministic orchestrator is inexpensive and is also used to record
    # tool traces during model evaluation. It is exposed over HTTP only with
    # --agent to preserve the original API startup behavior.
    agent = DiagnosticAgent(
        assistant,
        tools,
        session_store=database,
        audit_store=database,
        llm_client=llm_client,
        tool_planner=planner_mode,
        handoff_store=database,
    )
    api_agent = agent if args.agent else None

    if args.serve:
        serve(
            assistant,
            host=args.host,
            port=args.port,
            agent=api_agent,
            log_level=config.log_level,
            cache=cache,
        )
        return

    if args.query:
        result = agent.run(args.query, top_k=args.top_k, session_id=args.session_id)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(result["answer"])
        return

    run_tool_eval_only = (
        (args.tool_calling_eval or args.tool_calling_eval_online)
        and not (args.model_eval or args.model_eval_online)
    )
    if run_tool_eval_only:
        if args.tool_calling_cases:
            tool_cases_path = Path(args.tool_calling_cases)
            if not tool_cases_path.is_absolute():
                tool_cases_path = project_root / tool_cases_path
        else:
            tool_cases_path = data_dir / "tool_calling_cases.jsonl"
        tool_summary = evaluate_tool_calling(
            agent=agent,
            cases_path=tool_cases_path,
            output_dir=output_dir,
            online=bool(args.tool_calling_eval_online),
            max_cases=args.tool_calling_max_cases,
            per_case_timeout_seconds=args.tool_calling_timeout,
        )
        if vector_store is not None:
            vector_store.close()
        print(json.dumps(tool_summary, ensure_ascii=False, indent=2))
        return

    evaluation = run_evaluation(
        assistant=assistant,
        cases_path=data_dir / "evaluation_cases.jsonl",
        output_dir=output_dir,
        seed=args.seed,
        ood_cases_path=data_dir / "ood_cases.jsonl",
        holdout_cases_path=data_dir / "holdout_cases.jsonl",
        evidence_annotations_path=data_dir / "evidence_annotations.jsonl",
    )
    if not args.query and not args.serve:
        evaluation["sensor"] = evaluate_ai4i(
            data_dir / "public" / "ai4i2020.csv",
            output_dir,
            seed=args.seed,
        )
    if args.model_eval or args.model_eval_online:
        if args.model_eval_online:
            config.require_api_key()
            eval_client = ZhipuChatClient(
                api_key=config.zhipu_api_key,
                model=config.zhipu_model,
                base_url=config.zhipu_base_url,
                timeout_seconds=config.request_timeout_seconds,
                max_retries=config.max_retries,
            )
        else:
            eval_client = MockChatClient()
        if args.model_eval_cases:
            model_cases_path = Path(args.model_eval_cases)
            if not model_cases_path.is_absolute():
                model_cases_path = project_root / model_cases_path
        else:
            labeled_cases = data_dir / "model_behavior_cases.jsonl"
            model_cases_path = (
                labeled_cases if labeled_cases.exists() else data_dir / "evaluation_cases.jsonl"
            )
        evaluation["model_behavior"] = evaluate_model_behavior(
            assistant=assistant,
            transport=eval_client,
            cases_path=model_cases_path,
            output_dir=output_dir,
            max_cases=args.model_eval_max_cases,
            agent=agent,
            baseline_summary=evaluation.get("summary"),
        )
    if args.tool_calling_eval or args.tool_calling_eval_online:
        if args.tool_calling_cases:
            tool_cases_path = Path(args.tool_calling_cases)
            if not tool_cases_path.is_absolute():
                tool_cases_path = project_root / tool_cases_path
        else:
            tool_cases_path = data_dir / "tool_calling_cases.jsonl"
        evaluation["tool_calling"] = evaluate_tool_calling(
            agent=agent,
            cases_path=tool_cases_path,
            output_dir=output_dir,
            online=bool(args.tool_calling_eval_online),
            max_cases=args.tool_calling_max_cases,
            per_case_timeout_seconds=args.tool_calling_timeout,
        )

    if not (args.model_eval or args.model_eval_online):
        existing_model_summary = output_dir / "model_behavior_summary.json"
        if existing_model_summary.exists():
            try:
                evaluation["model_behavior"] = json.loads(
                    existing_model_summary.read_text(encoding="utf-8")
                )
            except json.JSONDecodeError:
                # A corrupted optional model summary should not break offline runs.
                pass

    run_report(
        output_dir=output_dir,
        knowledge_base=knowledge_base,
        evaluation=evaluation,
    )
    print("Industrial equipment diagnosis project complete")
    print(f"Output directory: {output_dir.resolve()}")
    for key, value in evaluation["headline"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

