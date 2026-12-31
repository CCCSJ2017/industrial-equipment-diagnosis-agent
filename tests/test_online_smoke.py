import os
from pathlib import Path

import pytest

from industrial_diagnosis.config import AppConfig
from industrial_diagnosis.llm import ZhipuChatClient
from industrial_diagnosis.model_evaluation import evaluate_model_behavior


PROJECT_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.online


@pytest.mark.skipif(
    os.getenv("RUN_ONLINE_TESTS") != "1",
    reason="真实智谱调用默认跳过；设置 RUN_ONLINE_TESTS=1 且提供 ZHIPU_API_KEY 后显式运行。",
)
def test_zhipu_single_case_smoke(assistant, agent, tmp_path):
    config = AppConfig.from_env()
    config.require_api_key()
    client = ZhipuChatClient(
        api_key=config.zhipu_api_key,
        model=config.zhipu_model,
        base_url=config.zhipu_base_url,
        timeout_seconds=config.request_timeout_seconds,
        max_retries=config.max_retries,
    )

    summary = evaluate_model_behavior(
        assistant=assistant,
        transport=client,
        cases_path=PROJECT_ROOT / "data" / "model_behavior_cases.jsonl",
        output_dir=tmp_path,
        max_cases=1,
        agent=agent,
    )

    assert summary["status"] == "completed"
    assert summary["successful_requests"] == 1
    assert summary["format_compliance_rate"] == 1.0
    assert summary["citation_valid_rate"] == 1.0
