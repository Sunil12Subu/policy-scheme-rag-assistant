"""Settings from environment variables or .env. Nothing secret lives in the code."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: SecretStr | None = None  # SecretStr prints as '**********' in logs
    llm_model: str = "claude-haiku-5-5"  # "fake" = offline FakeLLM, used in CI
    judge_model: str = "claude-sonnet-5-5"
    prompt_version: str = "v3"  # key in generation.prompts.PROMPTS
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    data_dir: Path = Path("data/raw")
    index_dir: Path = Path("index")
