"""Shared immutable domain contracts for plexsub."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class JobStatus(StrEnum):
    """Lifecycle states of a subtitle generation job."""

    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class MediaItem:
    """Resolved Plex media item ready for queue ingestion or processing."""

    rating_key: str
    library_name: str
    media_type: str  # "movie" | "episode"
    title: str
    plex_file_path: str  # Raw path reported by Plex
    local_file_path: Path  # Mapped path on local filesystem
    file_size: int
    file_mtime: int
    added_at: int  # Unix epoch seconds
    audio_stream_index: int  # 0-based audio stream index matching target lang or 0
    has_embedded_target_sub: bool


@dataclass(frozen=True, slots=True)
class JobRecord:
    """Persisted queue record stored in SQLite."""

    rating_key: str
    library_name: str
    media_type: str
    title: str
    file_path: str
    file_size: int
    file_mtime: int
    added_at: int
    status: JobStatus
    skip_reason: str | None
    srt_path: str | None
    attempts: int
    last_error: str | None
    updated_at: int
    sub_source: str | None = None
    asr_risk_score: float | None = None
    asr_risk_reason: str | None = None
    sync_confidence: float | None = None
    sync_offset_sec: float | None = None
    provider_name: str | None = None
    provider_file_id: str | None = None
    provider_hash: str | None = None
    provider_checked_at: int | None = None
    provider_status: str | None = None
    duration_sec: float | None = None
    audio_language: str | None = None


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Cached heuristic quality and anomaly analysis for a generated SRT."""

    risk_score: float
    reasons: tuple[str, ...]
    cue_count: int
    max_cue_duration_sec: float
    word_loops: int
    adjacent_dups: int
    micro_cues: int
    was_translated: bool


@dataclass(frozen=True, slots=True)
class SubtitleCandidate:
    """Ranked remote subtitle candidate returned by a subtitle provider."""

    provider: str
    file_id: str
    release: str
    language: str
    fps: float
    download_count: int
    from_trusted: bool
    hearing_impaired: bool
    moviehash_match: bool
    score: float


@dataclass(frozen=True, slots=True)
class SubtitleCue:
    """Single timed subtitle entry."""

    index: int  # 1-based SRT cue number
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True, slots=True)
class Watermark:
    """Per-library incremental polling watermark."""

    library_name: str
    last_added_at: int
    last_run_at: int


__all__ = [
    "JobRecord",
    "JobStatus",
    "MediaItem",
    "QualityReport",
    "SubtitleCandidate",
    "SubtitleCue",
    "Watermark",
]
