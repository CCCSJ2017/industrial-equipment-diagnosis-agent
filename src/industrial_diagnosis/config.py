from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    zhipu_api_key: str = ""
    zhipu_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    zhipu_model: str = "glm-4-flash"
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    tool_timeout_seconds: float = 5.0
    generation_enabled: bool = False
    log_level: str = "INFO"
    equipment_database_path: str = "outputs/equipment_operations.db"
    tool_planner: str = "deterministic"

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            zhipu_api_key=os.getenv("ZHIPU_API_KEY", ""),
            zhipu_base_url=os.getenv(
                "ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
            ).rstrip("/"),
            zhipu_model=os.getenv("ZHIPU_MODEL", "glm-4-flash"),
            request_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "5")),
            generation_enabled=os.getenv("LLM_ENABLED", "0").lower()
            in {"1", "true", "yes", "on"},
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            equipment_database_path=os.getenv(
                "EQUIPMENT_DATABASE_PATH", "outputs/equipment_operations.db"
            ),
            tool_planner=os.getenv("AGENT_TOOL_PLANNER", "deterministic").lower(),
        )

    def require_api_key(self) -> None:
        if not self.zhipu_api_key:
            raise RuntimeError("ZHIPU_API_KEY is required when LLM generation is enabled")
