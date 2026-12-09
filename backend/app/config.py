from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Which model writes the answers: "openai" (also any OpenAI-compatible API) or "anthropic".
    llm_provider: str = "openai"
    # Which model makes embeddings: "openai" or "local" (free, runs on your CPU, no key).
    embedding_provider: str = "openai"

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    # Leave empty for OpenAI. Set to any OpenAI-compatible endpoint to use another
    # provider, e.g. Google Gemini's free tier:
    # https://generativelanguage.googleapis.com/v1beta/openai/
    openai_base_url: str | None = None
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    anthropic_model: str = "claude-haiku-5-5"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"

    data_dir: Path = Path("data")
    collection_name: str = "ragdesk"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    # Chunks scoring below this relevance (0..1) are ignored, so off-topic
    # questions get "I don't know" instead of a made-up answer.
    min_relevance: float = 0.25
    # Hybrid search: also match exact keywords (names, codes, numbers) that embeddings miss.
    hybrid_search: bool = True
    # A keyword-only hit must contain at least this share of the question's keywords.
    keyword_coverage: float = 0.5
    # How much of a document is read to write its summary and suggested questions.
    insights_chars: int = 6000

    max_upload_mb: int = 20
    # On first start, index the PDFs in this folder so the app opens with a working demo.
    seed_samples: bool = True
    samples_dir: Path = Path("samples")
    cors_origins: list[str] = ["http://localhost:5173"]

    def missing_keys(self) -> list[str]:
        missing = []
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY")
        needs_openai = self.llm_provider == "openai" or self.embedding_provider == "openai"
        if needs_openai and not self.openai_api_key:
            missing.append("OPENAI_API_KEY")
        return missing

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        # One store per embedding model: vectors from different models can't be mixed.
        model = self.embedding_model if self.embedding_provider == "openai" else self.local_embedding_model
        return self.data_dir / "chroma" / model.replace("/", "_")


@lru_cache
def get_settings() -> Settings:
    return Settings()
