"""Application configuration and filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "YouTube Intelligence Chatbot"
DEFAULT_CHAT_GREETING = (
    "Share a YouTube link, let me build the transcript knowledge base, "
    "and then ask anything about the video."
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "indexes"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
ASSETS_DIR = PROJECT_ROOT / "assets"

for directory in (DATA_DIR, INDEX_DIR, TRANSCRIPT_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_VECTOR_STORE = os.getenv("VECTOR_STORE_BACKEND", "faiss").strip().lower()
DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", "900"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "150"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "4"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.2"))
DEFAULT_LLM_MODELS = [
    model.strip()
    for model in os.getenv(
        "GROQ_MODELS",
        os.getenv(
            "LLM_MODELS",
            os.getenv(
                "OPENAI_MODELS",
                os.getenv(
                    "OPENAI_MODEL",
                    "openai/gpt-oss-20b,openai/gpt-oss-120b",
                ),
            ),
        ),
    ).split(",")
    if model.strip()
]

SUPPORTED_VECTOR_STORES = ("faiss", "chroma")
TRANSCRIPT_LANGUAGES = ("en", "en-IN", "hi")
