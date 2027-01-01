from pathlib import Path
from typing import Literal

from pydantic import PositiveInt
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """
    Application configuration.
    """

    openai_api_key: str = ""
    openai_base_url: str | None = None
    redis_url: str | None = None
    chat_memory_ttl_seconds: PositiveInt = 86400
    chat_include_last_answer: bool = False
    chat_max_chars: PositiveInt = 2000
    bm25_documents_directory: Path | None = None
    chat_free_rerank: bool = False
    jina_api_key: str = ""
    jina_mmr_lambda: float = 0.75
    jina_chat_stage: Literal[
        "clinic", "hybrid_rrf", "hybrid_mmr", "rerank", "mmr", "llm_mmr", "adaptive_mmr"
    ] = "clinic"
    gradio_server_port: PositiveInt | None = None
    qdrant_path: Path = Path("qdrant_data")
    hybrid_enabled: bool = False
    hyde_enabled: bool = False

    openai_embedding_model: str = (
        "text-embedding-3-small"
    )

    openai_chat_model: str = (
        "gpt-4.1-mini"
    )

    qdrant_collection_name: str = (
        "dental_clinic"
    )

    reranker_enabled: bool = True

    reranker_model_name: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    mmr_enabled: bool = True

    mmr_lambda: float = 0.5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
