"""Structured JSON logging for debugging chats and evaluations."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone

from youtube_chatbot.config import LOG_DIR
from youtube_chatbot.models import RetrievedChunk


class LoggingService:
    """Persist debug traces so retrieval behavior is easy to inspect later."""

    def log_chat_interaction(
        self,
        *,
        video_id: str,
        question: str,
        answer: str,
        retrieved_chunks: list[RetrievedChunk],
        model_name: str,
        chunking_strategy: str,
        vector_store_kind: str,
    ) -> str:
        """Append a single chat interaction to a daily JSONL log."""
        timestamp = datetime.now(timezone.utc)
        log_path = LOG_DIR / f"chat-{timestamp:%Y%m%d}.jsonl"
        payload = {
            "timestamp_utc": timestamp.isoformat(),
            "video_id": video_id,
            "question": question,
            "answer": answer,
            "model_name": model_name,
            "chunking_strategy": chunking_strategy,
            "vector_store_kind": vector_store_kind,
            "retrieved_chunks": [asdict(chunk) for chunk in retrieved_chunks],
        }
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(payload, ensure_ascii=True) + "\n")
        return str(log_path)

    def log_evaluation_report(self, payload: dict, *, video_id: str, label: str) -> str:
        """Write a full evaluation report to a timestamped JSON file."""
        timestamp = datetime.now(timezone.utc)
        safe_label = "".join(character if character.isalnum() else "-" for character in label).strip("-")
        log_path = LOG_DIR / f"evaluation-{video_id}-{safe_label}-{timestamp:%Y%m%dT%H%M%SZ}.json"
        with log_path.open("w", encoding="utf-8") as log_file:
            json.dump(payload, log_file, indent=2, ensure_ascii=True)
        return str(log_path)
