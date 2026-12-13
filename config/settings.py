"""
Configuration management for DocuMind.

Loads settings from the `.env` file using `python-dotenv` and exposes
a simple `Settings` class so the rest of the application does not read
environment variables directly everywhere.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


# Determine the project root directory (DocuMind/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_environment() -> None:
    """Load environment variables from the project's `.env` file if present."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


@dataclass
class Settings:
    """Central configuration object for DocuMind."""

    # CoForge LLM API settings
    coforge_llm_api_url: str = ""
    coforge_llm_model: str = "GPT-4o-mini"
    coforge_llm_api_key: str = ""
    coforge_llm_auth_header: str = "Authorization"
    coforge_llm_auth_prefix: str = "Bearer"
    llm_temperature: Optional[float] = 0.2
    llm_max_tokens: Optional[int] = 800
    api_timeout_seconds: int = 30

    # CoForge Embedding API settings
    coforge_embedding_model: str = ""
    coforge_embedding_api_url: str = ""
    coforge_embedding_api_key: str = ""
    coforge_embedding_auth_header: str = "Authorization"
    coforge_embedding_auth_prefix: str = "Bearer"

    # Chunking parameters
    chunk_size: int = 800
    chunk_overlap: int = 150
    separators: List[str] = field(
        default_factory=lambda: ["\n\n", "\n", ". ", " ", ""]
    )

    # Retrieval parameters
    top_k: int = 3

    # Storage paths
    faiss_index_path: str = str(PROJECT_ROOT / "data" / "faiss_index")
    documents_dir: str = str(PROJECT_ROOT / "data" / "documents")

    @classmethod
    def from_env(cls) -> "Settings":
        """Create a Settings instance populated from environment variables."""
        load_environment()

        def _parse_int(name: str, default: int) -> int:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Environment variable {name} must be an integer, got '{raw}'."
                ) from exc

        def _parse_optional_float(name: str, default: Optional[float]) -> Optional[float]:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Environment variable {name} must be a number, got '{raw}'."
                ) from exc

        def _parse_optional_int(name: str, default: Optional[int]) -> Optional[int]:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Environment variable {name} must be an integer, got '{raw}'."
                ) from exc

        def _resolve_path(raw_path: str, default_rel: str) -> str:
            value = raw_path.strip() or default_rel
            path = Path(value)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            return str(path)

        return cls(
            coforge_llm_api_url=os.getenv(
                "COFORGE_LLM_API_URL",
                "https://quasarmarket.coforge.com/qag/llmrouter-api/v2/chat/completion",
            ).strip(),
            coforge_llm_model=os.getenv("COFORGE_LLM_MODEL", "GPT-4o-mini").strip(),
            coforge_llm_api_key=os.getenv("COFORGE_LLM_API_KEY", "").strip(),
            coforge_llm_auth_header=os.getenv(
                "COFORGE_LLM_AUTH_HEADER", "Authorization"
            ).strip(),
            coforge_llm_auth_prefix=os.getenv(
                "COFORGE_LLM_AUTH_PREFIX", "Bearer"
            ).strip(),
            llm_temperature=_parse_optional_float("LLM_TEMPERATURE", 0.2),
            llm_max_tokens=_parse_optional_int("LLM_MAX_TOKENS", 800),
            api_timeout_seconds=_parse_int("API_TIMEOUT_SECONDS", 30),
            coforge_embedding_model=os.getenv("COFORGE_EMBEDDING_MODEL", "").strip(),
            coforge_embedding_api_url=os.getenv("COFORGE_EMBEDDING_API_URL", "").strip(),
            coforge_embedding_api_key=os.getenv("COFORGE_EMBEDDING_API_KEY", "").strip(),
            coforge_embedding_auth_header=os.getenv(
                "COFORGE_EMBEDDING_AUTH_HEADER", "Authorization"
            ).strip(),
            coforge_embedding_auth_prefix=os.getenv(
                "COFORGE_EMBEDDING_AUTH_PREFIX", "Bearer"
            ).strip(),
            chunk_size=_parse_int("CHUNK_SIZE", 800),
            chunk_overlap=_parse_int("CHUNK_OVERLAP", 150),
            top_k=_parse_int("TOP_K", 3),
            faiss_index_path=_resolve_path(
                os.getenv("FAISS_INDEX_PATH", ""), "data/faiss_index"
            ),
            documents_dir=_resolve_path(
                os.getenv("DOCUMENTS_DIR", ""), "data/documents"
            ),
        )

    def validate_llm_config(self) -> List[str]:
        """Return a list of missing or invalid LLM API settings."""
        errors: List[str] = []
        if not self.coforge_llm_api_url:
            errors.append("COFORGE_LLM_API_URL is missing in .env.")
        if not self.coforge_llm_model:
            errors.append("COFORGE_LLM_MODEL is missing in .env.")
        if not self.coforge_llm_api_key:
            errors.append(
                "COFORGE_LLM_API_KEY is missing in .env (obtain from CoForge)."
            )
        return errors

    def validate_embedding_config(self) -> List[str]:
        """Return a list of missing or invalid Embedding API settings."""
        errors: List[str] = []
        if not self.coforge_embedding_api_url:
            errors.append(
                "COFORGE_EMBEDDING_API_URL is missing in .env (obtain from CoForge)."
            )
        if not self.coforge_embedding_model:
            errors.append(
                "COFORGE_EMBEDDING_MODEL is missing in .env (obtain from CoForge)."
            )
        if not self.coforge_embedding_api_key:
            errors.append(
                "COFORGE_EMBEDDING_API_KEY is missing in .env (obtain from CoForge)."
            )
        return errors
