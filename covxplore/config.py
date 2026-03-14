"""Configuration loaded from environment variables / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
_DEFAULT_AKAUT_BASE_URL = "http://localhost:8080"
_DEFAULT_MAX_GENERATIONS = 15
_DEFAULT_STAGNATION_LIMIT = 3
_DEFAULT_CANDIDATES_PER_GENERATION = 8
_DEFAULT_MAX_RETRY_PER_CANDIDATE = 2
_DEFAULT_AKAUT_TIMEOUT = 120.0
_DEFAULT_LLM_TIMEOUT = 60.0


@dataclass(frozen=True)
class Config:
    """Immutable runtime configuration."""

    # DeepSeek
    deepseek_api_key: str
    deepseek_base_url: str = _DEFAULT_DEEPSEEK_BASE_URL
    deepseek_model: str = _DEFAULT_DEEPSEEK_MODEL

    # AkaUT REST API
    akaut_base_url: str = _DEFAULT_AKAUT_BASE_URL

    # Evolution
    max_generations: int = _DEFAULT_MAX_GENERATIONS
    stagnation_limit: int = _DEFAULT_STAGNATION_LIMIT
    candidates_per_generation: int = _DEFAULT_CANDIDATES_PER_GENERATION
    max_retry_per_candidate: int = _DEFAULT_MAX_RETRY_PER_CANDIDATE

    # Timeouts (seconds)
    akaut_timeout: float = _DEFAULT_AKAUT_TIMEOUT
    llm_timeout: float = _DEFAULT_LLM_TIMEOUT

    # LangSmith (optional — tracing disabled when langsmith_api_key is empty)
    langsmith_api_key: str = ""
    langsmith_project: str = "covxplore"
    langsmith_endpoint: str = "https://api.smith.langchain.com"


def load_config(env_file: Path | str | None = None) -> Config:
    """Load configuration from environment, optionally reading a .env file first."""
    load_dotenv(env_file or Path(__file__).resolve().parent.parent / ".env")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise ValueError(
            "DEEPSEEK_API_KEY is required. Set it in .env or as an environment variable."
        )

    return Config(
        deepseek_api_key=api_key,
        deepseek_base_url=os.environ.get(
            "DEEPSEEK_BASE_URL", _DEFAULT_DEEPSEEK_BASE_URL
        ),
        deepseek_model=os.environ.get("DEEPSEEK_MODEL", _DEFAULT_DEEPSEEK_MODEL),
        akaut_base_url=os.environ.get("AKAUT_BASE_URL", _DEFAULT_AKAUT_BASE_URL),
        max_generations=int(
            os.environ.get("MAX_GENERATIONS", str(_DEFAULT_MAX_GENERATIONS))
        ),
        stagnation_limit=int(
            os.environ.get("STAGNATION_LIMIT", str(_DEFAULT_STAGNATION_LIMIT))
        ),
        candidates_per_generation=int(
            os.environ.get(
                "CANDIDATES_PER_GENERATION", str(_DEFAULT_CANDIDATES_PER_GENERATION)
            )
        ),
        max_retry_per_candidate=int(
            os.environ.get(
                "MAX_RETRY_PER_CANDIDATE", str(_DEFAULT_MAX_RETRY_PER_CANDIDATE)
            )
        ),
        akaut_timeout=float(
            os.environ.get("AKAUT_TIMEOUT", str(_DEFAULT_AKAUT_TIMEOUT))
        ),
        llm_timeout=float(os.environ.get("LLM_TIMEOUT", str(_DEFAULT_LLM_TIMEOUT))),
        langsmith_api_key=os.environ.get("LANGCHAIN_API_KEY", ""),
        langsmith_project=os.environ.get("LANGCHAIN_PROJECT", "covxplore"),
        langsmith_endpoint=os.environ.get(
            "LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"
        ),
    )
