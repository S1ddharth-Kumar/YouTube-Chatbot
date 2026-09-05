"""Multiple transcript fetching strategies with automatic fallback."""

from __future__ import annotations

import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from yt_dlp import YoutubeDL
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled

from youtube_chatbot.config import TRANSCRIPT_LANGUAGES
from youtube_chatbot.models import VideoMetadata


@dataclass
class TranscriptSegment:
    """Normalized transcript segment."""
    text: str
    start: float
    duration: float
    timestamp: str


@dataclass
class TranscriptResult:
    """Result from a transcript fetcher."""
    video_id: str
    language: str
    segments: list[TranscriptSegment]
    transcript_text: str
    source: str


class TranscriptFetcherError(Exception):
    """Base exception for transcript fetching errors."""
    pass


class TranscriptFetcher(ABC):
    """Abstract base class for transcript fetchers."""

    @abstractmethod
    def fetch(self, video_id: str, languages: tuple[str, ...]) -> TranscriptResult:
        """Fetch transcript for a video."""
        pass

    @abstractmethod
    def get_source_name(self) -> str:
        """Return the name of this fetcher for logging."""
        pass

    def _format_timestamp(self, seconds: float) -> str:
        """Convert seconds to timestamp format."""
        rounded = max(int(seconds), 0)
        hours, remainder = divmod(rounded, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _normalize_segments(self, raw_segments: list[dict], language: str) -> list[TranscriptSegment]:
        """Normalize raw segments to TranscriptSegment objects."""
        segments = []
        transcript_lines = []
        for seg in raw_segments:
            text = str(seg.get("text", "")).replace("\n", " ").strip()
            start = float(seg.get("start", 0.0))
            duration = float(seg.get("duration", 0.0))
            if not text:
                continue
            segment = TranscriptSegment(
                text=text,
                start=start,
                duration=duration,
                timestamp=self._format_timestamp(start),
            )
            segments.append(segment)
            transcript_lines.append(f"[{segment.timestamp}] {text}")
        
        if not segments:
            raise TranscriptFetcherError("No valid segments found")
        
        return segments, "\n".join(transcript_lines)


class YouTubeTranscriptApiFetcher(TranscriptFetcher):
    """Primary fetcher using youtube-transcript-api library."""

    def __init__(self) -> None:
        self._api = None

    def _get_api(self):
        if self._api is None:
            try:
                self._api = YouTubeTranscriptApi()
            except TypeError:
                self._api = YouTubeTranscriptApi
        return self._api

    def get_source_name(self) -> str:
        return "youtube-transcript-api"

    def fetch(self, video_id: str, languages: tuple[str, ...]) -> TranscriptResult:
        api = self._get_api()
        lang_list = list(languages)

        if hasattr(api, "fetch"):
            fetched = api.fetch(video_id, languages=lang_list)
            raw_segments = self._normalize_fetched(fetched)
            language = (
                getattr(fetched, "language_code", None)
                or getattr(fetched, "language", None)
                or "unknown"
            )
        else:
            transcript_list = self._list_transcripts(api, video_id)
            transcript = None
            language = "unknown"

            for lang_code in lang_list:
                try:
                    transcript = transcript_list.find_manually_created_transcript([lang_code])
                    language = lang_code
                    break
                except NoTranscriptFound:
                    continue

            if transcript is None:
                transcript = transcript_list.find_generated_transcript(lang_list)
                language = getattr(transcript, "language_code", "unknown")

            fetched = transcript.fetch()
            raw_segments = self._normalize_fetched(fetched)

        segments, transcript_text = self._normalize_segments(raw_segments, language)
        return TranscriptResult(
            video_id=video_id,
            language=language,
            segments=segments,
            transcript_text=transcript_text,
            source=self.get_source_name(),
        )

    @staticmethod
    def _list_transcripts(api, video_id: str):
        if hasattr(api, "list"):
            return api.list(video_id)
        if hasattr(api, "list_transcripts"):
            return api.list_transcripts(video_id)
        raise TranscriptFetcherError("Unsupported youtube-transcript-api version")

    @staticmethod
    def _normalize_fetched(fetched) -> list[dict]:
        if hasattr(fetched, "to_raw_data"):
            return fetched.to_raw_data()
        return list(fetched)


class YtDlpFetcher(TranscriptFetcher):
    """Fallback fetcher using yt-dlp to extract subtitles."""

    def get_source_name(self) -> str:
        return "yt-dlp"

    def fetch(self, video_id: str, languages: tuple[str, ...]) -> TranscriptResult:
        url = f"https://www.youtube.com/watch?v={video_id}"
        
        # Try to get manually created subtitles first, then auto-generated
        subtitle_langs = list(languages)
        # Add common fallbacks
        for lang in ("en", "en-US", "en-GB", "hi"):
            if lang not in subtitle_langs:
                subtitle_langs.append(lang)

        options = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": subtitle_langs,
            "subtitlesformat": "json3",
        }

        try:
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False)
                
                # Check for subtitles
                subtitles = info.get("subtitles") or {}
                automatic_captions = info.get("automatic_captions") or {}
                
                # Try manual subtitles first
                for lang in subtitle_langs:
                    if lang in subtitles:
                        return self._parse_subtitle_data(subtitles[lang], video_id, lang, "manual")
                
                # Then try automatic captions
                for lang in subtitle_langs:
                    if lang in automatic_captions:
                        return self._parse_subtitle_data(automatic_captions[lang], video_id, lang, "auto")
                
                raise TranscriptFetcherError("No subtitles found via yt-dlp")
                
        except Exception as e:
            raise TranscriptFetcherError(f"yt-dlp fetch failed: {e}") from e

    def _parse_subtitle_data(self, subtitle_list: list[dict], video_id: str, lang: str, sub_type: str) -> TranscriptResult:
        # Find the json3 format
        json3_url = None
        for sub in subtitle_list:
            if sub.get("ext") == "json3":
                json3_url = sub.get("url")
                break
        
        if not json3_url:
            # Try to get any format
            json3_url = subtitle_list[0].get("url") if subtitle_list else None
        
        if not json3_url:
            raise TranscriptFetcherError("No subtitle URL found")
        
        # Fetch the subtitle content
        req = Request(json3_url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        
        # Parse json3 format
        raw_segments = []
        for event in data.get("events", []):
            if "segs" not in event:
                continue
            start_ms = event.get("tStartMs", 0)
            duration_ms = event.get("dDurationMs", 0)
            text_parts = []
            for seg in event["segs"]:
                if "utf8" in seg:
                    text_parts.append(seg["utf8"])
            text = "".join(text_parts).replace("\n", " ").strip()
            if text:
                raw_segments.append({
                    "text": text,
                    "start": start_ms / 1000.0,
                    "duration": duration_ms / 1000.0,
                })
        
        if not raw_segments:
            raise TranscriptFetcherError("No valid segments in subtitle data")
        
        language = f"{lang} ({sub_type})"
        segments, transcript_text = self._normalize_segments(raw_segments, language)
        return TranscriptResult(
            video_id=video_id,
            language=language,
            segments=segments,
            transcript_text=transcript_text,
            source=self.get_source_name(),
        )


class YouTubeTimedtextFetcher(TranscriptFetcher):
    """Fallback fetcher using YouTube's internal timedtext API."""

    # Multiple timedtext endpoints for rotation
    TIMEDTEXT_ENDPOINTS = [
        "https://www.youtube.com/api/timedtext",
        "https://www.youtube-nocookie.com/api/timedtext",
    ]

    def __init__(self, proxies: list[str] | None = None) -> None:
        self._last_endpoint_index = 0
        self._proxies = proxies or self._load_proxies_from_env()
        self._proxy_index = 0

    @staticmethod
    def _load_proxies_from_env() -> list[str]:
        """Load proxies from environment variable."""
        proxy_env = os.getenv("YOUTUBE_TRANSCRIPT_PROXIES", "")
        if proxy_env:
            return [p.strip() for p in proxy_env.split(",") if p.strip()]
        return []

    def get_source_name(self) -> str:
        return "youtube-timedtext"

    def _get_next_endpoint(self) -> str:
        """Rotate through endpoints to avoid rate limiting."""
        endpoint = self.TIMEDTEXT_ENDPOINTS[self._last_endpoint_index]
        self._last_endpoint_index = (self._last_endpoint_index + 1) % len(self.TIMEDTEXT_ENDPOINTS)
        return endpoint

    def _get_opener(self):
        """Create opener with optional proxy."""
        if not self._proxies:
            return None
        proxy = self._proxies[self._proxy_index]
        self._proxy_index = (self._proxy_index + 1) % len(self._proxies)
        proxy_handler = ProxyHandler({"http": proxy, "https": proxy})
        return build_opener(proxy_handler)

    def fetch(self, video_id: str, languages: tuple[str, ...]) -> TranscriptResult:
        """Try each fetcher in order until one succeeds."""
        last_error = None
        
        for lang in languages:
            for attempt in range(2):  # Try each language twice (different endpoints)
                try:
                    endpoint = self._get_next_endpoint()
                    result = self._fetch_timedtext(endpoint, video_id, lang)
                    if result:
                        segments, transcript_text = self._normalize_segments(result["segments"], result["language"])
                        return TranscriptResult(
                            video_id=video_id,
                            language=result["language"],
                            segments=segments,
                            transcript_text=transcript_text,
                            source=self.get_source_name(),
                        )
                except Exception as e:
                    last_error = e
                    # Add small delay between attempts
                    time.sleep(random.uniform(0.5, 1.5))
                    continue
        
        raise TranscriptFetcherError(f"All timedtext attempts failed: {last_error}")

    def _fetch_timedtext(self, endpoint: str, video_id: str, lang: str) -> dict | None:
        """Fetch timedtext from YouTube API."""
        # First, get the track list
        params = {
            "v": video_id,
            "type": "tracklist",
        }
        url = f"{endpoint}?{self._build_query(params)}"
        
        req = Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        
        opener = self._get_opener()
        if opener:
            with opener.open(req, timeout=10) as response:
                tracklist_xml = response.read().decode("utf-8")
        else:
            with urlopen(req, timeout=10) as response:
                tracklist_xml = response.read().decode("utf-8")
        
        # Parse tracklist to find the right track
        track_id = self._extract_track_id(tracklist_xml, lang)
        if not track_id:
            return None
        
        # Now fetch the actual transcript
        params = {
            "v": video_id,
            "lang": lang,
            "name": track_id,
            "fmt": "json3",
        }
        url = f"{endpoint}?{self._build_query(params)}"
        
        req = Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        
        opener = self._get_opener()
        if opener:
            with opener.open(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
        else:
            with urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
        
        # Parse json3 format
        raw_segments = []
        for event in data.get("events", []):
            if "segs" not in event:
                continue
            start_ms = event.get("tStartMs", 0)
            duration_ms = event.get("dDurationMs", 0)
            text_parts = []
            for seg in event["segs"]:
                if "utf8" in seg:
                    text_parts.append(seg["utf8"])
            text = "".join(text_parts).replace("\n", " ").strip()
            if text:
                raw_segments.append({
                    "text": text,
                    "start": start_ms / 1000.0,
                    "duration": duration_ms / 1000.0,
                })
        
        if not raw_segments:
            return None
        
        return {"segments": raw_segments, "language": lang}

    @staticmethod
    def _build_query(params: dict) -> str:
        return "&".join(f"{k}={v}" for k, v in params.items())

    @staticmethod
    def _extract_track_id(xml_content: str, lang: str) -> str | None:
        """Extract track ID from tracklist XML."""
        # Simple regex extraction for track ID
        # Look for track with matching lang_code
        pattern = rf'<track[^>]*lang_code="{re.escape(lang)}"[^>]*name="([^"]+)"'
        match = re.search(pattern, xml_content)
        if match:
            return match.group(1)
        
        # Fallback: get first track
        pattern = r'<track[^>]*name="([^"]+)"'
        match = re.search(pattern, xml_content)
        if match:
            return match.group(1)
        
        return None


class TranscriptFetcherChain:
    """Chain of transcript fetchers with automatic fallback."""

    def __init__(self, fetchers: list[TranscriptFetcher] | None = None, proxies: list[str] | None = None) -> None:
        if fetchers is None:
            fetchers = [
                YouTubeTranscriptApiFetcher(),
                YtDlpFetcher(),
                YouTubeTimedtextFetcher(proxies=proxies),
            ]
        self.fetchers = fetchers

    def fetch(self, video_id: str, languages: tuple[str, ...] = TRANSCRIPT_LANGUAGES) -> TranscriptResult:
        """Try each fetcher in order until one succeeds."""
        last_error = None
        
        for fetcher in self.fetchers:
            try:
                result = fetcher.fetch(video_id, languages)
                return result
            except TranscriptFetcherError as e:
                last_error = e
                continue
            except Exception as e:
                last_error = TranscriptFetcherError(f"{fetcher.get_source_name()} unexpected error: {e}")
                continue
        
        raise TranscriptFetcherError(
            f"All transcript fetchers failed. Last error: {last_error}"
        )

    def add_fetcher(self, fetcher: TranscriptFetcher, position: int = -1) -> None:
        """Add a fetcher to the chain."""
        if position < 0:
            self.fetchers.append(fetcher)
        else:
            self.fetchers.insert(position, fetcher)