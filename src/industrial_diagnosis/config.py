from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    zhipu_api_key: str = ""
    zhipu_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    zhipu_model: str = "glm-4-flash"
    zhipu_embedding_model: str = "embedding-3"
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    tool_timeout_seconds: float = 5.0
    generation_enabled: bool = False
    log_level: str = "INFO"
    equipment_database_path: str = "outputs/equipment_operations.db"
    database_url: str = ""
    redis_url: str = ""
    cache_ttl_seconds: int = 300
    tool_planner: str = "deterministic"
    embedding_provider: str = "hash"
    vector_backend: str = "auto"
    vector_retrieval_enabled: bool = False
    langchain_enabled: bool = False
    mcp_enabled: bool = False
    seed_demo_data: bool = True
    public_data_dir: str = "data/public"

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            zhipu_api_key=os.getenv("ZHIPU_API_KEY", ""),
            zhipu_base_url=os.getenv(
                "ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
            ).rstrip("/"),
            zhipu_model=os.getenv("ZHIPU_MODEL", "glm-4-flash"),
            zhipu_embedding_model=os.getenv("ZHIPU_EMBEDDING_MODEL", "embedding-3"),
            request_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "5")),
            generation_enabled=_bool("LLM_ENABLED", False),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            equipment_database_path=os.getenv(
                "EQUIPMENT_DATABASE_PATH", "outputs/equipment_operations.db"
            ),
            database_url=os.getenv("DATABASE_URL", "").strip(),
            redis_url=os.getenv("REDIS_URL", "").strip(),
            cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "300")),
            tool_planner=os.getenv("AGENT_TOOL_PLANNER", "deterministic").lower(),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "hash").lower(),
            vector_backend=os.getenv("VECTOR_BACKEND", "auto").lower(),
            vector_retrieval_enabled=_bool("VECTOR_RETRIEVAL_ENABLED", False),
            langchain_enabled=_bool("LANGCHAIN_ENABLED", False),
            mcp_enabled=_bool("MCP_ENABLED", False),
            seed_demo_data=_bool("SEED_DEMO_DATA", True),
            public_data_dir=os.getenv("PUBLIC_DATA_DIR", "data/public"),
        )

    def require_api_key(self) -> None:
        if not self.zhipu_api_key:
            raise RuntimeError("ZHIPU_API_KEY is required when LLM generation is enabled")
