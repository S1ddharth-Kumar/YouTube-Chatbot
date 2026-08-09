"""Shared data structures used across the application."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class VideoMetadata:
    """Basic descriptive information about a YouTube video."""

    video_id: str
    url: str
    title: str
    author: str
    length_seconds: int
    thumbnail_url: str | None = None

    @property
    def length_label(self) -> str:
        """Format the video duration in a reader-friendly way."""
        total_seconds = max(self.length_seconds, 0)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"


@dataclass(slots=True)
class VideoBundle:
    """The raw assets we need before vector indexing starts."""

    metadata: VideoMetadata
    transcript_text: str
    transcript_segments: list[dict]
    transcript_language: str


@dataclass(slots=True)
class KnowledgeBase:
    """Indexed transcript plus the metadata required by the UI."""

    metadata: VideoMetadata
    vector_store: object
    vector_store_kind: str
    cache_key: str
    index_path: str
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    chunking_strategy: str
    transcript_language: str
    transcript_text: str


@dataclass(slots=True)
class SourceSnippet:
    """A short transcript excerpt used to support an answer."""

    timestamp: str
    preview: str
    chunk_index: int


@dataclass(slots=True)
class RetrievedChunk:
    """A raw retrieved chunk used for debugging and evaluation."""

    timestamp: str
    content: str
    chunk_index: int


@dataclass(slots=True)
class ChatAnswer:
    """Final structured response returned to the Streamlit UI and evaluators."""

    answer: str
    sources: list[SourceSnippet]
    retrieved_chunks: list[RetrievedChunk]
    log_path: str | None = None
