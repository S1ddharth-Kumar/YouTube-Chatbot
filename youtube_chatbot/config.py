"""Application configuration and filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "YouTube Chat"
DEFAULT_CHAT_GREETING = (
    "Share a YouTube link, let me build the transcript knowledge base, "
    "and then ask anything about the video."
)


def secret_or_env(name: str, default: str = "") -> str:
    """Read a value from environment vars first, then Streamlit secrets.

    Environment variables take precedence for local development.
    Streamlit secrets are used as a fallback for deployments.
    """
    # Try environment first
    value = os.getenv(name)
    if value is not None:
        return value
    # Fallback to Streamlit secrets
    try:
        import streamlit as st
        value = st.secrets.get(name)
        if value is not None:
            return str(value)
    except Exception:
        pass
    return default

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "indexes"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
EVALUATION_DIR = DATA_DIR / "evaluations"
LOG_DIR = DATA_DIR / "logs"
ASSETS_DIR = PROJECT_ROOT / "assets"

for directory in (DATA_DIR, INDEX_DIR, TRANSCRIPT_DIR, EVALUATION_DIR, LOG_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DEFAULT_EMBEDDING_MODEL = secret_or_env(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
DEFAULT_VECTOR_STORE = secret_or_env("VECTOR_STORE_BACKEND", "faiss").strip().lower()
DEFAULT_CHUNKING_STRATEGY = secret_or_env(
    "DEFAULT_CHUNKING_STRATEGY", "recursive"
).strip().lower()
DEFAULT_CHUNK_SIZE = int(secret_or_env("DEFAULT_CHUNK_SIZE", "900"))
DEFAULT_CHUNK_OVERLAP = int(secret_or_env("DEFAULT_CHUNK_OVERLAP", "150"))
DEFAULT_TOP_K = int(secret_or_env("DEFAULT_TOP_K", "4"))
DEFAULT_TEMPERATURE = float(secret_or_env("DEFAULT_TEMPERATURE", "0.2"))
DEFAULT_LLM_MODELS = [
    model.strip()
    for model in secret_or_env(
        "GROQ_MODELS",
        secret_or_env(
            "LLM_MODELS",
            secret_or_env(
                "OPENAI_MODELS",
                secret_or_env(
                    "OPENAI_MODEL",
                    "openai/gpt-oss-20b,openai/gpt-oss-120b",
                ),
            ),
        ),
    ).split(",")
    if model.strip()
]

SUPPORTED_VECTOR_STORES = ("faiss", "chroma")
SUPPORTED_CHUNKING_STRATEGIES = ("fixed", "recursive")
TRANSCRIPT_LANGUAGES = ("en", "en-IN", "hi")
