"""Central settings, read from environment variables (and the .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """All runtime settings in one place, so no other module reads os.environ directly."""

    ollama_base_url: str
    ollama_model: str
    ollama_api_token: str  # Bearer token the ngrok tunnel checks; empty for a local Ollama
    data_dir: Path
    models_dir: Path
    memory_db_path: Path


def _project_path(env_name: str, default: str) -> Path:
    """Read a path from the environment; relative paths are resolved from the project root."""
    path = Path(os.getenv(env_name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_settings() -> Settings:
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        ollama_api_token=os.getenv("OLLAMA_API_TOKEN", "").strip(),
        data_dir=_project_path("DATA_DIR", "data"),
        models_dir=_project_path("MODELS_DIR", "models"),
        memory_db_path=_project_path("MEMORY_DB_PATH", "data/memory.sqlite"),
    )
