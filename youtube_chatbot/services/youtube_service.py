"""Helpers for validating YouTube URLs and extracting transcript data."""

from __future__ import annotations

import json
import os
import re
from urllib.parse import parse_qs, urlparse

from langchain_core.runnables import RunnableLambda, RunnableParallel
from yt_dlp import YoutubeDL

from youtube_chatbot.config import TRANSCRIPT_DIR, TRANSCRIPT_LANGUAGES
from youtube_chatbot.models import VideoBundle, VideoMetadata
from youtube_chatbot.services.transcript_fetchers import TranscriptFetcherChain, TranscriptFetcherError


class VideoProcessingError(RuntimeError):
    """Raised when the app cannot prepare a usable transcript knowledge base."""


class YouTubeIngestionService:
    """Coordinate transcript and metadata extraction with LCEL parallelism."""

    def __init__(self) -> None:
        # Load proxies from environment for timedtext fetcher
        proxy_env = os.getenv("YOUTUBE_TRANSCRIPT_PROXIES", "")
        proxies = [p.strip() for p in proxy_env.split(",") if p.strip()] if proxy_env else None
        
        self.transcript_fetcher = TranscriptFetcherChain(proxies=proxies)
        self.pipeline = RunnableParallel(
            transcript=RunnableLambda(self.fetch_transcript_bundle),
            metadata=RunnableLambda(self.fetch_video_metadata),
        )

    def ingest(self, url: str) -> VideoBundle:
        """Run transcript and metadata extraction at the same time."""
        validated_url = self.validate_url(url)
        result = self.pipeline.invoke(validated_url)
        transcript_payload = result["transcript"]
        metadata = result["metadata"]

        return VideoBundle(
            metadata=metadata,
            transcript_text=transcript_payload["transcript_text"],
            transcript_segments=transcript_payload["segments"],
            transcript_language=transcript_payload["language"],
        )

    @staticmethod
    def validate_url(url: str) -> str:
        """Ensure the user supplied a recognisable YouTube URL."""
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()

        is_supported_host = hostname in {
            "www.youtube.com",
            "youtube.com",
            "m.youtube.com",
            "youtu.be",
        }
        if not is_supported_host:
            raise VideoProcessingError("Please provide a valid YouTube watch link.")

        _ = YouTubeIngestionService.extract_video_id(url)
        return url

    @staticmethod
    def extract_video_id(url: str) -> str:
        """Extract the canonical video id from a normal watch URL or short URL."""
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()

        if hostname == "youtu.be":
            video_id = parsed.path.strip("/")
        else:
            query_values = parse_qs(parsed.query)
            video_id = query_values.get("v", [""])[0]

        if not re.fullmatch(r"[\w-]{11}", video_id):
            raise VideoProcessingError("That YouTube link does not contain a valid video id.")

        return video_id

    def fetch_transcript_bundle(self, url: str) -> dict:
        """Retrieve transcript segments and write a local JSON cache for inspection."""
        video_id = self.extract_video_id(url)

        try:
            result = self.transcript_fetcher.fetch(video_id, TRANSCRIPT_LANGUAGES)
        except TranscriptFetcherError as error:
            raise VideoProcessingError(
                f"I could not fetch the transcript for that video. "
                f"Tried multiple sources: {error}"
            ) from error

        # Convert TranscriptSegment objects to dict format for compatibility
        segments = [
            {
                "text": seg.text,
                "start": seg.start,
                "duration": seg.duration,
                "timestamp": seg.timestamp,
            }
            for seg in result.segments
        ]

        if not segments:
            raise VideoProcessingError("The transcript was returned empty, so nothing can be indexed.")

        payload = {
            "video_id": video_id,
            "language": result.language,
            "segments": segments,
            "transcript_text": result.transcript_text,
        }
        cache_path = TRANSCRIPT_DIR / f"{video_id}.json"
        cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        return payload

    def fetch_video_metadata(self, url: str) -> VideoMetadata:
        """Retrieve title, author, duration, and thumbnail without downloading media."""
        video_id = self.extract_video_id(url)
        options = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
        }

        try:
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=False)
        except Exception as error:
            raise VideoProcessingError(
                "I could not fetch the basic metadata for that video."
            ) from error

        return VideoMetadata(
            video_id=video_id,
            url=info.get("webpage_url") or url,
            title=info.get("title") or "Untitled Video",
            author=info.get("uploader") or info.get("channel") or "Unknown Creator",
            length_seconds=int(info.get("duration") or 0),
            thumbnail_url=info.get("thumbnail"),
        )

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Convert raw seconds into timestamps such as 03:14 or 1:05:22."""
        rounded = max(int(seconds), 0)
        hours, remainder = divmod(rounded, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"
