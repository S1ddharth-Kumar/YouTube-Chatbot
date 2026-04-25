"""Helpers for validating YouTube URLs and extracting transcript data."""

from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlparse

from langchain_core.runnables import RunnableLambda, RunnableParallel
from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled

from youtube_chatbot.config import TRANSCRIPT_DIR, TRANSCRIPT_LANGUAGES
from youtube_chatbot.models import VideoBundle, VideoMetadata


class VideoProcessingError(RuntimeError):
    """Raised when the app cannot prepare a usable transcript knowledge base."""


class YouTubeIngestionService:
    """Coordinate transcript and metadata extraction with LCEL parallelism."""

    def __init__(self) -> None:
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
        transcript_api = self.build_transcript_api()

        try:
            raw_segments, language = self.fetch_transcript_segments(
                transcript_api=transcript_api,
                video_id=video_id,
            )
        except TranscriptsDisabled as error:
            raise VideoProcessingError(
                "Captions are disabled for this video, so the chatbot cannot build a transcript."
            ) from error
        except NoTranscriptFound as error:
            raise VideoProcessingError(
                "This video does not have a usable transcript in the configured languages."
            ) from error
        except Exception as error:
            raise VideoProcessingError(
                "I could not fetch the transcript for that video. "
                f"Library details: {error}"
            ) from error
        segments = []
        transcript_lines = []
        for raw_segment in raw_segments:
            text = str(self.read_segment_value(raw_segment, "text", "")).replace("\n", " ").strip()
            start = float(self.read_segment_value(raw_segment, "start", 0.0))
            duration = float(self.read_segment_value(raw_segment, "duration", 0.0))
            if not text:
                continue

            segment = {
                "text": text,
                "start": start,
                "duration": duration,
                "timestamp": self.format_timestamp(start),
            }
            segments.append(segment)
            transcript_lines.append(f"[{segment['timestamp']}] {text}")

        if not segments:
            raise VideoProcessingError("The transcript was returned empty, so nothing can be indexed.")

        payload = {
            "video_id": video_id,
            "language": language,
            "segments": segments,
            "transcript_text": "\n".join(transcript_lines),
        }
        cache_path = TRANSCRIPT_DIR / f"{video_id}.json"
        cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
        return payload

    @staticmethod
    def build_transcript_api():
        """Create a transcript API client for new library versions or return the class for old ones."""
        try:
            return YouTubeTranscriptApi()
        except TypeError:
            # Older versions exposed static methods directly on the class.
            return YouTubeTranscriptApi

    def fetch_transcript_segments(self, transcript_api, video_id: str) -> tuple[list, str]:
        """Support both the modern and legacy youtube-transcript-api interfaces."""
        languages = list(TRANSCRIPT_LANGUAGES)

        if hasattr(transcript_api, "fetch"):
            fetched_transcript = transcript_api.fetch(video_id, languages=languages)
            raw_segments = self.normalise_fetched_transcript(fetched_transcript)
            language = (
                getattr(fetched_transcript, "language_code", None)
                or getattr(fetched_transcript, "language", None)
                or "unknown"
            )
            return raw_segments, language

        transcript_list = self.list_transcripts(transcript_api, video_id)
        transcript = None
        language = "unknown"

        for language_code in languages:
            try:
                transcript = transcript_list.find_manually_created_transcript([language_code])
                language = language_code
                break
            except NoTranscriptFound:
                continue

        if transcript is None:
            transcript = transcript_list.find_generated_transcript(languages)
            language = getattr(transcript, "language_code", "unknown")

        fetched_transcript = transcript.fetch()
        return self.normalise_fetched_transcript(fetched_transcript), language

    @staticmethod
    def list_transcripts(transcript_api, video_id: str):
        """Call the right list method for whichever library version is installed."""
        if hasattr(transcript_api, "list"):
            return transcript_api.list(video_id)
        if hasattr(transcript_api, "list_transcripts"):
            return transcript_api.list_transcripts(video_id)
        raise RuntimeError("Unsupported youtube-transcript-api version: missing list methods.")

    @staticmethod
    def normalise_fetched_transcript(fetched_transcript) -> list:
        """Convert fetched transcript objects into a plain list of segment records."""
        if hasattr(fetched_transcript, "to_raw_data"):
            return fetched_transcript.to_raw_data()
        return list(fetched_transcript)

    @staticmethod
    def read_segment_value(segment, key: str, default):
        """Support transcript library versions that return dicts or objects."""
        if isinstance(segment, dict):
            return segment.get(key, default)
        return getattr(segment, key, default)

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
