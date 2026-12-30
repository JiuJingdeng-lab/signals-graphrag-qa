"""Central configuration and logging setup."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # SiliconFlow
    siliconflow_api_key: str = ""
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"

    # Optional separate OpenAI-compatible provider for chat/extraction (e.g. DeepSeek official API).
    # Falls back to SiliconFlow when left empty.
    llm_api_key: str = ""
    llm_base_url: str = ""

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password123"

    # Local paths
    raw_data_dir: Path = Path("data/raw")
    aliases_path: Path = Path("data/aliases.csv")
    cache_dir: Path = Path("cache")
    chroma_dir: Path = Path("storage/chroma")
    enable_api_cache: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("signals-graphrag-qa")
