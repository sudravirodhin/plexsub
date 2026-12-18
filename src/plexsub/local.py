"""Local filesystem media scanning, embedded subtitle extraction, and SRT sync checks."""

from __future__ import annotations

import bisect
import enum
import hashlib
import importlib
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from plexsub.config import Config
from plexsub.db import JobStore
from plexsub.models import JobRecord, JobStatus, MediaItem, SubtitleCue
from plexsub.opensubtitles import (
    OpenSubtitlesClient,
    QuotaExhaustedError,
    is_skip_extra_filename,
    strip_subtitle_ads,
)
from plexsub.plex import normalize_language
from plexsub.postprocess import OllamaPostProcessor
from plexsub.sync import (
    SyncCheckResult,
    _decode_bytes,
    _select_anchor_centers,
    analyze_srt_quality,
    build_target_srt_path,
    build_vad_reference_cues,
    compute_sync_consensus,
    count_non_latin_chars,
    match_window_dialogue,
    parse_srt,
    parse_srt_bytes,
    sync_cues_with_alass,
    verify_cues_against_reference,
    verify_windowed_cross_lingual_iou,
)
from plexsub.transcribe import Transcriber, render_srt, write_srt_atomic

logger = logging.getLogger(__name__)
_DEFAULT_BUILD_VAD_REF = build_vad_reference_cues


def _get_av() -> Any:
    """Resolve PyAV lazily via module attributes so monkeypatches to ``av`` apply."""
    mod: Any = sys.modules[__name__]
    return mod.av

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mkv", ".mp4", ".avi", ".m4v", ".mov", ".wmv", ".ts", ".webm"}
)
TEXT_SUB_CODECS: frozenset[str] = frozenset(
    {"subrip", "ass", "ssa", "mov_text", "webvtt", "srt", "text"}
)
_CODEC_PRIORITY: dict[str, int] = {
    "subrip": 3,
    "srt": 3,
    "text": 3,
    "webvtt": 2,
    "ass": 2,
    "ssa": 2,
    "mov_text": 1,
}
_SUBDIR_NAMES: frozenset[str] = frozenset({"subs", "subtitles", "sub"})
_NON_DIALOGUE_TITLE_RE = re.compile(
    r"\b(?:signs?|songs?|lyrics?|forced|commentary)\b", re.IGNORECASE
)
_FULL_TITLE_RE = re.compile(r"\b(?:full|dialogue)\b", re.IGNORECASE)
_ASS_DRAWING_RE = re.compile(r"\\p[1-9]\d*")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")


@dataclass(frozen=True, slots=True)
class MediaProbe:
    """Stream inspection summary for a local media container."""

    duration_sec: float
    audio_stream_index: int
    audio_language: str | None
    embedded_text_sub_index: int | None
    embedded_text_sub_codec: str | None
    has_bitmap_sub: bool


@dataclass(frozen=True, slots=True)
class ScanOutcome:
    """Outcome for a single media file processed by LocalScanner."""

    video_path: Path
    action: str
    srt_path: Path | None
    detail: str


@dataclass(frozen=True, slots=True)
class UpgradeOutcome:
    """Outcome for a single candidate evaluated by SubtitleUpgrader."""

    video_path: Path
    action: str
    srt_path: Path | None
    detail: str
    candidate_score: float | None = None
    risk_score: float = 0.0


@dataclass(frozen=True, slots=True)
class UpgradeSummary:
    """Aggregate result returned by SubtitleUpgrader.upgrade()."""

    outcomes: list[UpgradeOutcome]
    downloads_used: int
    remaining_quota: int | None


def _local_rating_key(video_path: Path) -> str:
    """Compute a deterministic SQLite rating_key for a local file path."""
    norm = str(video_path.resolve()).lower().encode("utf-8")
    digest = hashlib.sha256(norm).hexdigest()[:16]
    return f"local:{digest}"


def _stream_lang(stream: Any) -> str:
    meta = getattr(stream, "metadata", None)
    if not isinstance(meta, dict):
        return ""
    for key in ("language", "LANGUAGE", "lang"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            canon = normalize_language(val)
            return "" if canon in {"und", "unk", "mis", "mul", "zxx"} else canon
    return ""


def _stream_title(stream: Any) -> str:
    meta = getattr(stream, "metadata", None)
    if not isinstance(meta, dict):
        return ""
    for key in ("title", "TITLE", "name"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _stream_is_forced(stream: Any) -> bool:
    disp = getattr(stream, "disposition", None)
    if disp is not None:
        if isinstance(disp, enum.IntFlag):
            forced_flag = getattr(type(disp), "forced", None)
            if isinstance(forced_flag, enum.IntFlag):
                return bool(disp & forced_flag)
        else:
            forced = getattr(disp, "forced", False)
            if isinstance(forced, bool) and forced:
                return True
            if isinstance(forced, int) and forced != 0:
                return True
    title = _stream_title(stream)
    return bool(re.search(r"\bforced\b", title, re.IGNORECASE))


def discover_videos(root: Path, *, include_plex_versions: bool = False) -> list[Path]:
    """Recursively discover video files under ``root``, sorted deterministically."""
    if not root.exists():
        raise FileNotFoundError(f"Scan root does not exist: {root}")
    if root.is_file():
        return [root] if root.suffix.lower() in VIDEO_EXTENSIONS else []

    videos: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if not include_plex_versions and "plex versions" in {p.lower() for p in path.parts}:
            continue
        videos.append(path)
    videos.sort(key=lambda p: str(p).lower())
    return videos


@dataclass(frozen=True, slots=True)
class _DirListing:
    """Cached single-pass ``os.scandir`` snapshot of a directory."""

    file_names: frozenset[str]
    file_names_lower: frozenset[str]
    dir_names: dict[str, Path]
    dir_names_lower: dict[str, Path]
    srt_entries: tuple[tuple[str, str, Path], ...]
    srt_names_lower: tuple[str, ...]
    sub_dirs: tuple[Path, ...]
    has_multiple_videos: bool


def _scan_dir_listing(parent: Path) -> _DirListing | None:
    try:
        with os.scandir(parent) as entries:
            file_names: set[str] = set()
            file_names_lower: set[str] = set()
            dir_names: dict[str, Path] = {}
            dir_names_lower: dict[str, Path] = {}
            srt_list: list[tuple[str, str, Path]] = []
            sub_dir_list: list[tuple[str, Path]] = []
            video_count = 0

            for entry in entries:
                name = entry.name
                name_lower = name.lower()
                if entry.is_file():
                    file_names.add(name)
                    file_names_lower.add(name_lower)
                    dot = name_lower.rfind(".")
                    if dot > 0:
                        ext = name_lower[dot:]
                        if ext == ".srt":
                            srt_list.append((name_lower, name, Path(entry.path)))
                        elif ext in VIDEO_EXTENSIONS:
                            video_count += 1
                elif entry.is_dir():
                    dir_path = Path(entry.path)
                    dir_names[name] = dir_path
                    dir_names_lower[name_lower] = dir_path
                    if name_lower in _SUBDIR_NAMES:
                        sub_dir_list.append((name_lower, dir_path))
    except OSError:
        return None

    srt_list.sort(key=lambda item: item[0])
    sub_dir_list.sort(key=lambda item: item[0])
    return _DirListing(
        file_names=frozenset(file_names),
        file_names_lower=frozenset(file_names_lower),
        dir_names=dir_names,
        dir_names_lower=dir_names_lower,
        srt_entries=tuple(srt_list),
        srt_names_lower=tuple(item[0] for item in srt_list),
        sub_dirs=tuple(item[1] for item in sub_dir_list),
        has_multiple_videos=video_count > 1,
    )


def _get_dir_listing(
    parent: Path,
    dir_cache: dict[Path, _DirListing | None] | None,
) -> _DirListing | None:
    if dir_cache is None:
        return _scan_dir_listing(parent)
    if parent in dir_cache:
        return dir_cache[parent]
    listing = _scan_dir_listing(parent)
    dir_cache[parent] = listing
    return listing


def _match_sidecar_in_listing(
    listing: _DirListing,
    stem_prefix: str,
    target_canon: str,
    *,
    ignore_forced: bool,
) -> Path | None:
    stem_prefix_lower = stem_prefix.lower()
    idx = bisect.bisect_left(listing.srt_names_lower, stem_prefix_lower)
    entries = listing.srt_entries
    prefix_len = len(stem_prefix)
    while idx < len(entries):
        name_lower, name, path = entries[idx]
        if not name_lower.startswith(stem_prefix_lower):
            break
        idx += 1
        remainder = name[prefix_len:-4]
        if not remainder:
            continue
        tokens = [tok for tok in remainder.split(".") if tok]
        if not tokens:
            continue
        if ignore_forced and any(tok.lower() == "forced" for tok in tokens):
            continue
        if normalize_language(tokens[0]) == target_canon:
            return path
    return None


def find_existing_target_sidecar(
    media_path: Path,
    language: str = "en",
    naming_suffix: str = "{lang}.srt",
    *,
    ignore_forced: bool = True,
    _dir_cache: dict[Path, _DirListing | None] | None = None,
) -> Path | None:
    """Return an existing sidecar SRT matching ``media_path`` in target ``language``."""
    rendered_suffix = naming_suffix.replace("{lang}", language).lstrip(".")
    raw_suffixes = [
        rendered_suffix,
        f"{language}.srt".lstrip("."),
        f"{language}.default.srt".lstrip("."),
        "srt",
    ]
    seen: set[str] = set()
    suffixes: list[str] = []
    for suffix in raw_suffixes:
        if not suffix or suffix in seen:
            continue
        seen.add(suffix)
        suffixes.append(suffix)

    parent = media_path.parent
    if _dir_cache is None:
        for suffix in suffixes:
            candidate = media_path.with_name(f"{media_path.stem}.{suffix}")
            if candidate.is_file():
                return candidate
        target_canon = normalize_language(language)
        if not target_canon:
            return None
        listing = _scan_dir_listing(parent)
        if listing is None:
            return None
        return _match_sidecar_in_listing(
            listing,
            f"{media_path.stem}.",
            target_canon,
            ignore_forced=ignore_forced,
        )

    listing = _get_dir_listing(parent, _dir_cache)
    if listing is None:
        return None
    case_insensitive = os.name == "nt"
    for suffix in suffixes:
        candidate_name = f"{media_path.stem}.{suffix}"
        hit = (
            candidate_name.lower() in listing.file_names_lower
            if case_insensitive
            else candidate_name in listing.file_names
        )
        if hit:
            return media_path.with_name(candidate_name)

    target_canon = normalize_language(language)
    if not target_canon:
        return None
    return _match_sidecar_in_listing(
        listing,
        f"{media_path.stem}.",
        target_canon,
        ignore_forced=ignore_forced,
    )


def find_subdir_target_srt(
    media_path: Path,
    language: str = "en",
    *,
    _dir_cache: dict[Path, _DirListing | None] | None = None,
) -> Path | None:
    """Locate a matching target-language SRT in a sibling ``Subs/`` or ``Subtitles/`` folder."""
    target_canon = normalize_language(language)
    if not target_canon:
        return None

    parent = media_path.parent
    parent_listing = _get_dir_listing(parent, _dir_cache)
    if parent_listing is None or not parent_listing.sub_dirs:
        return None

    case_insensitive = os.name == "nt"
    candidate_dirs: list[Path] = []
    for child in parent_listing.sub_dirs:
        stem_dir: Path | None = None
        if _dir_cache is not None:
            child_listing = _get_dir_listing(child, _dir_cache)
            if child_listing is not None:
                stem_dir = (
                    child_listing.dir_names_lower.get(media_path.stem.lower())
                    if case_insensitive
                    else child_listing.dir_names.get(media_path.stem)
                )
        else:
            probe_stem = child / media_path.stem
            if probe_stem.is_dir():
                stem_dir = probe_stem

        if stem_dir is not None:
            candidate_dirs.append(stem_dir)
        elif not parent_listing.has_multiple_videos:
            candidate_dirs.append(child)

    matches: list[tuple[int, str, Path]] = []
    for sub_dir in candidate_dirs:
        sub_listing = _get_dir_listing(sub_dir, _dir_cache)
        if sub_listing is None:
            continue
        for name_lower, _name, srt_path in sub_listing.srt_entries:
            stem_lower = name_lower[:-4]
            tokens = [tok for tok in re.split(r"[^a-z0-9]+", stem_lower) if tok]
            if not any(normalize_language(tok) == target_canon for tok in tokens):
                continue
            is_forced = "forced" in tokens
            is_sdh = "sdh" in tokens or "hi" in tokens
            score = (0 if not is_forced else 10) + (0 if not is_sdh else 2)
            matches.append((score, name_lower, srt_path))

    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    # Do not promote a forced-only subtitle as full dialogue
    best_score, _name, best_path = matches[0]
    if best_score >= 10:
        return None
    return best_path


def probe_media_streams(
    media_path: Path,
    language: str = "en",
    *,
    ignore_forced: bool = True,
) -> MediaProbe:
    """Inspect audio and subtitle streams of ``media_path`` using PyAV."""
    target_canon = normalize_language(language)
    with _get_av().open(str(media_path)) as container:
        raw_dur = getattr(container, "duration", None)
        duration_sec = float(raw_dur) / 1_000_000.0 if raw_dur and raw_dur > 0 else 0.0

        audio_streams = list(container.streams.audio)
        audio_idx = 0
        audio_lang: str | None = None
        if audio_streams:
            for idx, a_stream in enumerate(audio_streams):
                s_lang = _stream_lang(a_stream)
                if target_canon and s_lang == target_canon:
                    audio_idx = idx
                    audio_lang = s_lang
                    break
            else:
                first_lang = _stream_lang(audio_streams[0])
                audio_lang = first_lang or None

        best_sub: tuple[int, int, str] | None = None
        has_bitmap_sub = False
        for s_stream in container.streams.subtitles:
            codec_ctx = getattr(s_stream, "codec_context", None)
            codec_name = (getattr(codec_ctx, "name", None) or "").lower()
            if codec_name not in TEXT_SUB_CODECS:
                has_bitmap_sub = True
                continue

            if ignore_forced and _stream_is_forced(s_stream):
                continue

            title = _stream_title(s_stream)
            if _NON_DIALOGUE_TITLE_RE.search(title) and not _FULL_TITLE_RE.search(title):
                continue

            s_lang = _stream_lang(s_stream)
            if target_canon and s_lang and s_lang != target_canon:
                continue

            lang_score = 2 if (target_canon and s_lang == target_canon) else 1
            codec_score = _CODEC_PRIORITY.get(codec_name, 0)
            score = lang_score * 10 + codec_score
            if best_sub is None or score > best_sub[0]:
                best_sub = (score, int(s_stream.index), codec_name)

        return MediaProbe(
            duration_sec=duration_sec,
            audio_stream_index=audio_idx,
            audio_language=audio_lang,
            embedded_text_sub_index=best_sub[1] if best_sub is not None else None,
            embedded_text_sub_codec=best_sub[2] if best_sub is not None else None,
            has_bitmap_sub=has_bitmap_sub,
        )


def clean_ass_dialogue(raw_text: str) -> str:
    """Strip ASS/SSA override blocks and vector drawings into clean subtitle text."""
    if not raw_text:
        return ""
    if _ASS_DRAWING_RE.search(raw_text):
        return ""
    text = raw_text.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    text = _ASS_TAG_RE.sub("", text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def _extract_rect_text(rect: Any) -> str:
    for attr in ("dialogue", "text"):
        val = getattr(rect, attr, None)
        if isinstance(val, bytes) and val.strip():
            return _decode_bytes(val)
        if isinstance(val, str) and val.strip():
            return val
    ass_val = getattr(rect, "ass", None)
    if isinstance(ass_val, bytes) and ass_val.strip():
        ass_str = _decode_bytes(ass_val)
        parts = ass_str.split(",", 8)
        return parts[8] if len(parts) == 9 else ass_str
    if isinstance(ass_val, str) and ass_val.strip():
        parts = ass_val.split(",", 8)
        return parts[8] if len(parts) == 9 else ass_val
    return ""


def extract_embedded_subtitles(media_path: Path, stream_index: int) -> list[SubtitleCue]:
    """Extract and clean cues from an embedded text subtitle stream via PyAV."""
    raw_entries: list[tuple[float, float | None, str]] = []
    with _get_av().open(str(media_path)) as container:
        stream = container.streams[stream_index]
        time_base = getattr(stream, "time_base", None)
        for packet in container.demux(stream):
            if packet.dts is None and packet.pts is None:
                continue
            pts = packet.pts if packet.pts is not None else packet.dts
            if pts is None or time_base is None:
                continue
            start_sec = max(0.0, float(pts * time_base))

            pkt_dur = getattr(packet, "duration", None)
            base_end_sec: float | None = None
            if isinstance(pkt_dur, int) and pkt_dur > 0:
                base_end_sec = start_sec + float(pkt_dur * time_base)

            decoded = packet.decode()
            for item in decoded:
                raw_text = _extract_rect_text(item)
                cleaned = clean_ass_dialogue(raw_text)
                if not cleaned:
                    continue
                end_sec = base_end_sec
                if end_sec is None:
                    end_disp = getattr(item, "end_display_time", None)
                    if isinstance(end_disp, (int, float)) and end_disp > 0:
                        end_sec = start_sec + (float(end_disp) / 1000.0)
                raw_entries.append((start_sec, end_sec, cleaned))

    if not raw_entries:
        return []

    raw_entries.sort(key=lambda entry: (entry[0], entry[1] or entry[0], entry[2]))
    cues: list[SubtitleCue] = []
    seen: set[tuple[int, str]] = set()
    for idx, (start_sec, end_sec, text) in enumerate(raw_entries):
        dedup_key = (round(start_sec * 100), text)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        resolved_end = end_sec
        if resolved_end is None or resolved_end <= start_sec:
            next_start = raw_entries[idx + 1][0] if idx + 1 < len(raw_entries) else None
            if next_start is not None and next_start > start_sec:
                resolved_end = min(next_start, start_sec + 5.0)
            else:
                resolved_end = start_sec + 2.0

        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_sec=start_sec,
                end_sec=resolved_end,
                text=text,
            )
        )
    return cues


def shift_cues(cues: list[SubtitleCue], offset_sec: float) -> list[SubtitleCue]:
    """Shift subtitle cue timestamps by ``offset_sec`` while keeping valid non-negative spans."""
    shifted: list[SubtitleCue] = []
    for cue in cues:
        new_start = max(0.0, cue.start_sec + offset_sec)
        new_end = max(new_start + 0.1, cue.end_sec + offset_sec)
        shifted.append(
            SubtitleCue(
                index=len(shifted) + 1,
                start_sec=new_start,
                end_sec=new_end,
                text=cue.text,
            )
        )
    return shifted


def _backup_with_suffix(path: Path, suffix: str) -> Path:
    """Create a backup copy beside ``path`` without overwriting an existing backup."""
    bak_path = path.with_name(f"{path.name}{suffix}")
    if not bak_path.exists():
        shutil.copy2(path, bak_path)
    return bak_path


def backup_file(path: Path) -> Path:
    """Create a ``.bak`` copy beside ``path`` without overwriting an existing backup."""
    return _backup_with_suffix(path, ".bak")


def _resolve_alass_bin(config: Config) -> Path | None:
    raw = config.opensubtitles.alass_bin.strip()
    if not raw:
        return None
    candidate = Path(raw)
    return candidate if candidate.is_file() else None


def _is_under_root(
    file_path: Path,
    root: Path,
    *,
    root_resolved: Path | None = None,
) -> bool:
    resolved_root = root.resolve(strict=False) if root_resolved is None else root_resolved
    try:
        return file_path.resolve(strict=False).is_relative_to(resolved_root)
    except OSError:
        return str(file_path).lower().startswith(str(root).lower())


def verify_srt_sync(
    media_path: Path,
    existing_cues: list[SubtitleCue],
    transcriber: Transcriber,
    *,
    duration_sec: float = 0.0,
    audio_stream_index: int = 0,
    task: Literal["transcribe", "translate"] = "transcribe",
    language_override: str | None = None,
    max_offset_sec: float = 0.75,
    max_shift_sec: float = 15.0,
    window_cache: list[tuple[float, float, list[SubtitleCue]]] | None = None,
) -> SyncCheckResult:
    """Spot-check existing SRT cues against windowed ASR transcriptions."""
    if not existing_cues:
        return SyncCheckResult(
            status="unsynced",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="Existing SRT has no cues",
        )

    centers = _select_anchor_centers(existing_cues, duration_sec)
    if not centers:
        return SyncCheckResult(
            status="unverifiable",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="No anchor cues available",
        )

    window_offsets: list[float] = []
    window_sims: list[float] = []
    window_refs: list[tuple[float, float, list[SubtitleCue]]] = []

    for center in centers:
        req_start = max(0.0, center - 20.0)
        req_end = center + 20.0
        cached_entry = (
            next(
                (
                    entry
                    for entry in window_cache
                    if entry[0] <= req_start and entry[1] >= req_end
                ),
                None,
            )
            if window_cache is not None
            else None
        )
        if cached_entry is not None:
            win_start, win_end, asr_cues = cached_entry
        else:
            half_win = 30.0 if window_cache is not None else 25.0
            win_dur = 60.0 if window_cache is not None else 50.0
            win_start = max(0.0, center - half_win)
            win_end = win_start + win_dur
            asr_cues = transcriber.transcribe_window(
                media_path,
                start_sec=win_start,
                duration_sec=win_dur,
                audio_stream_index=audio_stream_index,
                task=task,
                language_override=language_override,
            )
            if window_cache is not None:
                window_cache.append((win_start, win_end, asr_cues))

        if not asr_cues:
            continue
        window_refs.append((win_start, win_end, asr_cues))

        matched = match_window_dialogue(
            asr_cues,
            existing_cues,
            center,
            min_snippet_sim=0.50,
            pair_ref=False,
            pair_cand=True,
            iterate_ref=True,
        )
        if matched is not None:
            offset, sim = matched
            window_offsets.append(offset)
            window_sims.append(sim)

    result = compute_sync_consensus(
        window_offsets,
        window_sims,
        max_offset_sec=max_offset_sec,
        max_shift_sec=max_shift_sec,
    )
    if result.status == "unsynced" and window_refs:
        asr_non_latin = sum(
            count_non_latin_chars(c.text) for _ws, _we, cues in window_refs for c in cues
        )
        cand_non_latin = sum(count_non_latin_chars(c.text) for c in existing_cues)
        if task == "translate" or (asr_non_latin >= 10 and cand_non_latin < 10):
            return verify_windowed_cross_lingual_iou(window_refs, existing_cues)
    return result


def _is_plausible_full_dialogue(cues: list[SubtitleCue], duration_sec: float) -> bool:
    """Reject sparse credits-only embedded tracks on full-length videos."""
    if not cues:
        return False
    if duration_sec >= 600.0:
        min_expected = max(25, int((duration_sec / 60.0) * 2.0))
        return len(cues) >= min_expected
    return True


def _folder_bucket(file_path: Path) -> tuple[str, int]:
    lowered_parts = {part.lower() for part in file_path.parts}
    if "movies" in lowered_parts or "movie" in lowered_parts:
        return "movies", 0
    if "anime" in lowered_parts:
        return "anime", 1
    if lowered_parts & {"series", "tv", "tv shows", "tvshows"}:
        return "series", 2
    return "other", 3


def _upgrade_sort_key(
    job: JobRecord,
    priority: Literal["risk", "movies", "anime", "series"],
) -> tuple[int, float, int, str]:
    path = Path(job.file_path)
    bucket, bucket_rank = _folder_bucket(path)
    risk = float(job.asr_risk_score or 0.0)
    if priority == "risk":
        return (0, -risk, bucket_rank, str(path).lower())
    priority_rank = 0 if bucket == priority else 1
    return (priority_rank, -risk, bucket_rank, str(path).lower())


@dataclass
class _VideoScanCache:
    """Transient per-video verification and VAD cache freed immediately after each file."""

    media_path: Path
    window_cache: list[tuple[float, float, list[SubtitleCue]]] = field(default_factory=list)
    vad_refs_by_stream: dict[int, list[SubtitleCue]] = field(default_factory=dict)


class LocalScanner:
    """Resumable directory scanner for SRT extraction, sync verification, OpenSubtitles, and ASR."""

    def __init__(
        self,
        config: Config,
        store: JobStore,
        transcriber: Transcriber,
        postprocessor: OllamaPostProcessor,
        opensubtitles: OpenSubtitlesClient | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._transcriber = transcriber
        self._postprocessor = postprocessor
        self._opensubtitles = opensubtitles
        self._video_cache: _VideoScanCache | None = None

    def _is_real_transcriber(self) -> bool:
        return isinstance(self._transcriber, Transcriber) and not hasattr(
            self._transcriber, "assert_called"
        )

    def _begin_video_cache(self, media_path: Path) -> None:
        self._video_cache = _VideoScanCache(media_path=media_path)
        if self._is_real_transcriber():
            self._transcriber.begin_media_cache(media_path)

    def _clear_video_cache(self) -> None:
        self._video_cache = None
        if self._is_real_transcriber():
            self._transcriber.clear_media_cache()

    def _build_media_item(
        self,
        media_path: Path,
        probe: MediaProbe | None = None,
        *,
        stat_result: os.stat_result | None = None,
    ) -> MediaItem:
        stat = stat_result if stat_result is not None else media_path.stat()
        return MediaItem(
            rating_key=_local_rating_key(media_path),
            library_name="Local",
            media_type="movie",
            title=media_path.stem,
            plex_file_path=str(media_path),
            local_file_path=media_path,
            file_size=stat.st_size,
            file_mtime=int(stat.st_mtime),
            added_at=int(time.time()),
            audio_stream_index=probe.audio_stream_index if probe is not None else 0,
            has_embedded_target_sub=(
                probe.embedded_text_sub_index is not None if probe is not None else False
            ),
        )

    def _asr_params(
        self, probe: MediaProbe
    ) -> tuple[Literal["transcribe", "translate"], str | None]:
        target_canon = normalize_language(self._config.subtitles.language)
        if probe.audio_language and target_canon and probe.audio_language != target_canon:
            return "translate", probe.audio_language
        return "transcribe", None

    def _run_full_asr(
        self,
        media_path: Path,
        target_srt: Path,
        probe: MediaProbe,
    ) -> list[SubtitleCue]:
        task, lang_override = self._asr_params(probe)
        cues = self._transcriber.transcribe(
            media_path,
            audio_stream_index=probe.audio_stream_index,
            task=task,
            language_override=lang_override,
        )
        raw_detected = getattr(self._transcriber, "last_detected_language", None)
        detected_lang = (
            raw_detected.strip()
            if isinstance(raw_detected, str) and raw_detected.strip()
            else None
        )
        cues = self._postprocessor.process(
            cues,
            source_language=probe.audio_language or detected_lang,
            fail_on_translate_error=True,
        )
        content = render_srt(
            cues,
            max_chars=self._config.subtitles.max_line_chars,
            max_lines=self._config.subtitles.max_lines,
        )
        write_srt_atomic(target_srt, content)
        return cues

    def _verify_and_align_cues(
        self,
        video: Path,
        cues: list[SubtitleCue],
        probe: MediaProbe,
        *,
        alass_first: bool = False,
    ) -> tuple[list[SubtitleCue], SyncCheckResult, bool]:
        """Verify subtitle cues against audio, applying shift or alass alignment as needed.

        Returns ``(final_cues, sync_result, was_modified)``.
        """
        task, lang_override = self._asr_params(probe)
        cache = (
            self._video_cache
            if self._video_cache is not None and self._video_cache.media_path == video
            else _VideoScanCache(media_path=video)
        )

        def _verify(target_cues: list[SubtitleCue]) -> SyncCheckResult:
            return verify_srt_sync(
                video,
                target_cues,
                self._transcriber,
                duration_sec=probe.duration_sec,
                audio_stream_index=probe.audio_stream_index,
                task=task,
                language_override=lang_override,
                max_offset_sec=self._config.subtitles.sync_max_offset_sec,
                max_shift_sec=self._config.subtitles.sync_max_shift_sec,
                window_cache=cache.window_cache,
            )

        def _try_alass() -> list[SubtitleCue] | None:
            alass_bin = _resolve_alass_bin(self._config)
            if alass_bin is None:
                return None
            try:
                stream_idx = probe.audio_stream_index
                vad_ref = cache.vad_refs_by_stream.get(stream_idx)
                if vad_ref is None:
                    if (
                        self._is_real_transcriber()
                        and build_vad_reference_cues is _DEFAULT_BUILD_VAD_REF
                    ):
                        pcm = self._transcriber.get_or_decode_pcm(
                            video, audio_stream_index=stream_idx
                        )
                        windows = self._transcriber.get_or_compute_speech_windows(
                            pcm,
                            media_path=video,
                            audio_stream_index=stream_idx,
                            min_silence_ms=400,
                        )
                        vad_ref = build_vad_reference_cues(
                            video,
                            audio_stream_index=stream_idx,
                            pcm=pcm,
                            speech_windows=windows,
                        )
                    else:
                        vad_ref = build_vad_reference_cues(
                            video, audio_stream_index=stream_idx
                        )
                    cache.vad_refs_by_stream[stream_idx] = vad_ref
                if vad_ref:
                    return sync_cues_with_alass(vad_ref, cues, alass_bin)
            except Exception as exc:
                logger.warning("alass VAD alignment failed for %s: %s", video.name, exc)
            return None

        if alass_first:
            aligned = _try_alass()
            primary = aligned if aligned is not None else cues
            sync_res = _verify(primary)
            if sync_res.status == "in_sync":
                return primary, sync_res, aligned is not None
            if sync_res.status == "constant_offset":
                return shift_cues(primary, sync_res.median_offset_sec), sync_res, True
            if aligned is not None:
                raw_res = _verify(cues)
                if raw_res.status == "in_sync":
                    return cues, raw_res, False
                if raw_res.status == "constant_offset":
                    return shift_cues(cues, raw_res.median_offset_sec), raw_res, True
            return primary, sync_res, aligned is not None

        sync_res = _verify(cues)
        if sync_res.status == "in_sync":
            return cues, sync_res, False
        if sync_res.status == "constant_offset":
            return shift_cues(cues, sync_res.median_offset_sec), sync_res, True

        aligned = _try_alass()
        if aligned is not None:
            aligned_res = _verify(aligned)
            if aligned_res.status == "in_sync":
                return aligned, aligned_res, True
            if aligned_res.status == "constant_offset":
                return shift_cues(aligned, aligned_res.median_offset_sec), aligned_res, True
            return cues, aligned_res, False
        return cues, sync_res, False

    def _try_opensubtitles_for_new_video(
        self,
        key: str,
        video: Path,
        target_srt: Path,
        probe: MediaProbe,
        *,
        backup_existing: bool,
    ) -> str | None:
        """Attempt OpenSubtitles search -> alass sync -> ASR word check.

        Returns descriptive detail string on committed download, else ``None``.
        """
        os_cfg = self._config.opensubtitles
        if not os_cfg.enabled or self._opensubtitles is None:
            return None
        if is_skip_extra_filename(video) or (
            probe.duration_sec > 0.0 and probe.duration_sec < os_cfg.min_duration_sec
        ):
            return None
        if not self._opensubtitles.has_quota_for_upgrade(reserve=0):
            return None

        try:
            moviehash, candidates = self._opensubtitles.search(
                video, language=self._config.subtitles.language
            )
        except Exception as exc:
            logger.warning("OpenSubtitles search failed for %s: %s", video.name, exc)
            return None

        best = next(
            (cand for cand in candidates if cand.score >= os_cfg.min_candidate_score),
            None,
        )
        if best is None:
            self._store.record_provider_result(
                key,
                provider_name="opensubtitles",
                provider_status="no_match",
                provider_hash=moviehash,
            )
            return None

        try:
            raw_bytes, _rem = self._opensubtitles.download_srt(best.file_id, reserve=0)
        except QuotaExhaustedError as exc:
            logger.info("OpenSubtitles quota exhausted for %s: %s", video.name, exc)
            return None
        except Exception as exc:
            logger.warning("OpenSubtitles download failed for %s: %s", video.name, exc)
            return None

        cand_cues = parse_srt_bytes(raw_bytes)
        if os_cfg.strip_ads:
            cand_cues = strip_subtitle_ads(cand_cues)
        if not cand_cues:
            self._store.record_provider_result(
                key,
                provider_name="opensubtitles",
                provider_status="rejected_mismatch",
                provider_hash=moviehash,
                provider_file_id=best.file_id,
            )
            return None

        final_cues, sync_res, _was_modified = self._verify_and_align_cues(
            video, cand_cues, probe, alass_first=True
        )
        if sync_res.status not in {"in_sync", "constant_offset"}:
            self._store.record_provider_result(
                key,
                provider_name="opensubtitles",
                provider_status="rejected_mismatch",
                provider_hash=moviehash,
                provider_file_id=best.file_id,
                sync_confidence=sync_res.avg_similarity,
                sync_offset_sec=sync_res.median_offset_sec,
            )
            return None

        if backup_existing and target_srt.exists() and self._config.subtitles.sync_backup_replaced:
            backup_file(target_srt)

        rendered = render_srt(
            final_cues,
            max_chars=self._config.subtitles.max_line_chars,
            max_lines=self._config.subtitles.max_lines,
        )
        write_srt_atomic(target_srt, rendered)
        self._store.mark_done(key, str(target_srt))
        self._store.record_provider_result(
            key,
            provider_name="opensubtitles",
            provider_status="upgraded",
            provider_hash=moviehash,
            provider_file_id=best.file_id,
            sub_source="opensubtitles",
            sync_confidence=sync_res.avg_similarity,
            sync_offset_sec=sync_res.median_offset_sec,
            asr_risk_score=0.0,
            asr_risk_reason="opensubtitles verified",
        )
        return (
            f"{best.release or best.file_id} "
            f"(score={best.score:.1f}, sim={sync_res.avg_similarity:.2f})"
        )

    def _acquire_or_transcribe(
        self,
        key: str,
        video: Path,
        target_srt: Path,
        probe: MediaProbe,
        *,
        backup_existing: bool,
        replaced_reason: str | None = None,
    ) -> ScanOutcome:
        os_detail = self._try_opensubtitles_for_new_video(
            key,
            video,
            target_srt,
            probe,
            backup_existing=backup_existing,
        )
        if os_detail is not None:
            return ScanOutcome(video, "downloaded_opensubtitles", target_srt, os_detail)

        if backup_existing and target_srt.exists() and self._config.subtitles.sync_backup_replaced:
            backup_file(target_srt)

        cues = self._run_full_asr(video, target_srt, probe)
        self._store.mark_done(key, str(target_srt))
        report = analyze_srt_quality(target_srt, cues, duration_sec=probe.duration_sec)
        sub_source = "skip_extra" if is_skip_extra_filename(video) else "asr"
        self._store.update_analysis(
            key,
            sub_source=sub_source,
            asr_risk_score=report.risk_score,
            asr_risk_reason=", ".join(report.reasons) or "clean",
        )
        detail = (
            f"replaced unsynced SRT ({replaced_reason})"
            if replaced_reason is not None
            else f"{len(cues)} cues generated via {self._config.asr.backend}"
        )
        return ScanOutcome(video, "transcribed", target_srt, detail)

    def _process_existing_srt(
        self,
        media_path: Path,
        srt_path: Path,
        probe: MediaProbe,
        *,
        existing_sub_source: str | None,
        check_existing: bool,
        run_asr: bool,
        asr_used: int,
        asr_limit: int | None,
        is_promoted_subdir: bool,
    ) -> tuple[ScanOutcome, bool]:
        """Verify, shift, or replace an existing SRT. Returns (outcome, used_asr_slot)."""
        key = _local_rating_key(media_path)
        fallback_source = "human_sidecar" if existing_sub_source is None else None
        if not check_existing:
            if is_promoted_subdir:
                cues = parse_srt(srt_path)
                target_srt = build_target_srt_path(
                    media_path,
                    self._config.subtitles.language,
                    self._config.subtitles.naming_suffix,
                )
                write_srt_atomic(
                    target_srt,
                    render_srt(
                        cues,
                        max_chars=self._config.subtitles.max_line_chars,
                        max_lines=self._config.subtitles.max_lines,
                    ),
                )
                self._store.mark_done(key, str(target_srt))
                if fallback_source is not None:
                    self._store.update_analysis(key, sub_source=fallback_source)
                return (
                    ScanOutcome(
                        media_path,
                        "promoted_subs_srt",
                        target_srt,
                        "copied without sync check",
                    ),
                    False,
                )
            self._store.mark_done(key, str(srt_path))
            if fallback_source is not None:
                self._store.update_analysis(key, sub_source=fallback_source)
            return ScanOutcome(media_path, "in_sync", srt_path, "sync check skipped"), False

        cues = parse_srt(srt_path)
        final_cues, sync_res, was_modified = self._verify_and_align_cues(
            media_path, cues, probe, alass_first=False
        )
        dest_srt = (
            build_target_srt_path(
                media_path,
                self._config.subtitles.language,
                self._config.subtitles.naming_suffix,
            )
            if is_promoted_subdir
            else srt_path
        )

        if sync_res.status in {"in_sync", "constant_offset"}:
            if was_modified or is_promoted_subdir:
                if (
                    was_modified
                    and not is_promoted_subdir
                    and self._config.subtitles.sync_backup_replaced
                ):
                    backup_file(dest_srt)
                write_srt_atomic(
                    dest_srt,
                    render_srt(
                        final_cues,
                        max_chars=self._config.subtitles.max_line_chars,
                        max_lines=self._config.subtitles.max_lines,
                    ),
                )
            self._store.mark_done(key, str(dest_srt))
            self._store.update_analysis(
                key,
                sub_source=fallback_source,
                sync_confidence=sync_res.avg_similarity,
                sync_offset_sec=sync_res.median_offset_sec,
            )
            if was_modified:
                detail = (
                    f"shifted {sync_res.median_offset_sec:+.2f}s ({sync_res.reason})"
                    if sync_res.status == "constant_offset"
                    else f"alass-synced ({sync_res.reason})"
                )
                return ScanOutcome(media_path, "shifted", dest_srt, detail), False
            action = "promoted_subs_srt" if is_promoted_subdir else "in_sync"
            return ScanOutcome(media_path, action, dest_srt, sync_res.reason), False

        if not run_asr or (asr_limit is not None and asr_used >= asr_limit):
            return (
                ScanOutcome(
                    media_path,
                    "needs_asr",
                    dest_srt if not is_promoted_subdir else None,
                    f"unsynced ({sync_res.reason})",
                ),
                False,
            )

        outcome = self._acquire_or_transcribe(
            key,
            media_path,
            dest_srt,
            probe,
            backup_existing=not is_promoted_subdir,
            replaced_reason=sync_res.reason,
        )
        return outcome, outcome.action == "transcribed"

    def scan(
        self,
        root: Path,
        *,
        check_existing: bool = True,
        run_asr: bool = True,
        force: bool = False,
        dry_run: bool = False,
        limit: int | None = None,
        progress_cb: Callable[[int, int, ScanOutcome], None] | None = None,
    ) -> list[ScanOutcome]:
        """Scan ``root`` and ensure every video has a synced target-language sidecar SRT."""
        videos = discover_videos(root)
        total = len(videos)
        outcomes: list[ScanOutcome] = []
        asr_used = 0
        lang = self._config.subtitles.language
        suffix = self._config.subtitles.naming_suffix
        ignore_forced = self._config.subtitles.ignore_forced_embedded
        dir_cache: dict[Path, _DirListing | None] = {}

        for idx, video in enumerate(videos, start=1):
            key = _local_rating_key(video)
            stat = video.stat()
            existing_job = None if dry_run else self._store.get_job(key)
            if (
                not dry_run
                and not force
                and existing_job is not None
                and existing_job.status == JobStatus.DONE
                and existing_job.file_path == str(video)
                and existing_job.file_size == stat.st_size
                and existing_job.file_mtime == int(stat.st_mtime)
                and existing_job.srt_path is not None
                and Path(existing_job.srt_path).is_file()
            ):
                outcome = ScanOutcome(
                    video, "already_done", Path(existing_job.srt_path), "cached in JobStore"
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            if dry_run:
                sidecar = find_existing_target_sidecar(
                    video, lang, suffix, ignore_forced=ignore_forced, _dir_cache=dir_cache
                )
                subdir_srt = (
                    None
                    if sidecar is not None
                    else find_subdir_target_srt(video, lang, _dir_cache=dir_cache)
                )
                if sidecar is not None:
                    detail = f"existing sidecar: {sidecar.name}"
                elif subdir_srt is not None:
                    detail = f"subdir SRT: {subdir_srt.name}"
                else:
                    probe = probe_media_streams(video, lang, ignore_forced=ignore_forced)
                    if (
                        self._config.subtitles.extract_embedded
                        and probe.embedded_text_sub_index is not None
                    ):
                        detail = f"extract embedded ({probe.embedded_text_sub_codec})"
                    else:
                        detail = "needs ASR"
                outcome = ScanOutcome(video, "dry_run", sidecar, detail)
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            self._begin_video_cache(video)
            try:
                existing_sub_source = (
                    existing_job.sub_source if existing_job is not None else None
                )
                probe = probe_media_streams(video, lang, ignore_forced=ignore_forced)
                item = self._build_media_item(video, probe, stat_result=stat)
                self._store.enqueue(item, force=True)
                self._store.update_analysis(
                    key,
                    duration_sec=probe.duration_sec,
                    audio_language=probe.audio_language,
                )

                sidecar = find_existing_target_sidecar(
                    video, lang, suffix, ignore_forced=ignore_forced, _dir_cache=dir_cache
                )
                if sidecar is not None:
                    outcome, used_asr = self._process_existing_srt(
                        video,
                        sidecar,
                        probe,
                        existing_sub_source=existing_sub_source,
                        check_existing=check_existing,
                        run_asr=run_asr,
                        asr_used=asr_used,
                        asr_limit=limit,
                        is_promoted_subdir=False,
                    )
                    if used_asr:
                        asr_used += 1
                    outcomes.append(outcome)
                    if progress_cb is not None:
                        progress_cb(idx, total, outcome)
                    if run_asr and limit is not None and asr_used >= limit:
                        break
                    continue

                subdir_srt = find_subdir_target_srt(video, lang, _dir_cache=dir_cache)
                if subdir_srt is not None:
                    outcome, used_asr = self._process_existing_srt(
                        video,
                        subdir_srt,
                        probe,
                        existing_sub_source=existing_sub_source,
                        check_existing=check_existing,
                        run_asr=run_asr,
                        asr_used=asr_used,
                        asr_limit=limit,
                        is_promoted_subdir=True,
                    )
                    if outcome.action in {
                        "promoted_subs_srt",
                        "shifted",
                        "downloaded_opensubtitles",
                        "transcribed",
                    }:
                        dir_cache.pop(video.parent, None)
                    if used_asr:
                        asr_used += 1
                    outcomes.append(outcome)
                    if progress_cb is not None:
                        progress_cb(idx, total, outcome)
                    if run_asr and limit is not None and asr_used >= limit:
                        break
                    continue

                target_srt = build_target_srt_path(
                    video,
                    self._config.subtitles.language,
                    self._config.subtitles.naming_suffix,
                )
                embedded_reject_reason: str | None = None
                if (
                    self._config.subtitles.extract_embedded
                    and probe.embedded_text_sub_index is not None
                ):
                    extracted = extract_embedded_subtitles(video, probe.embedded_text_sub_index)
                    if extracted and _is_plausible_full_dialogue(extracted, probe.duration_sec):
                        final_cues = extracted
                        sync_res: SyncCheckResult | None = None
                        was_modified = False
                        if check_existing:
                            final_cues, sync_res, was_modified = self._verify_and_align_cues(
                                video, extracted, probe, alass_first=False
                            )
                            if sync_res.status not in {"in_sync", "constant_offset"}:
                                logger.warning(
                                    "Embedded subtitle track for %s failed sync verification "
                                    "(%s); falling back",
                                    video.name,
                                    sync_res.reason,
                                )
                                embedded_reject_reason = sync_res.reason

                        if embedded_reject_reason is None:
                            rendered = render_srt(
                                final_cues,
                                max_chars=self._config.subtitles.max_line_chars,
                                max_lines=self._config.subtitles.max_lines,
                            )
                            if rendered.strip():
                                write_srt_atomic(target_srt, rendered)
                                dir_cache.pop(video.parent, None)
                                self._store.mark_done(key, str(target_srt))
                                if sync_res is None:
                                    risk_reason = "embedded track (sync check skipped)"
                                elif was_modified:
                                    risk_reason = "embedded track synced & verified"
                                else:
                                    risk_reason = "embedded track verified"
                                self._store.update_analysis(
                                    key,
                                    sub_source="human_embedded",
                                    sync_confidence=(
                                        sync_res.avg_similarity if sync_res is not None else None
                                    ),
                                    sync_offset_sec=(
                                        sync_res.median_offset_sec
                                        if sync_res is not None
                                        else None
                                    ),
                                    asr_risk_score=0.0,
                                    asr_risk_reason=risk_reason,
                                )
                                action = "shifted" if was_modified else "extracted_embedded"
                                detail = (
                                    f"{len(final_cues)} cues from "
                                    f"{probe.embedded_text_sub_codec}"
                                )
                                if sync_res is not None:
                                    if was_modified:
                                        sync_note = (
                                            f"shifted {sync_res.median_offset_sec:+.2f}s"
                                            if sync_res.status == "constant_offset"
                                            else "alass-synced"
                                        )
                                        detail = f"{detail}, {sync_note} ({sync_res.reason})"
                                    else:
                                        detail = f"{detail} ({sync_res.reason})"
                                outcome = ScanOutcome(video, action, target_srt, detail)
                                outcomes.append(outcome)
                                if progress_cb is not None:
                                    progress_cb(idx, total, outcome)
                                continue
                    elif extracted:
                        logger.info(
                            "Skipping sparse embedded track for %s (%d cues for %.0fs)",
                            video.name,
                            len(extracted),
                            probe.duration_sec,
                        )

                if not run_asr or (limit is not None and asr_used >= limit):
                    detail = (
                        f"unsynced embedded track ({embedded_reject_reason})"
                        if embedded_reject_reason is not None
                        else "asr skipped (--no-asr or --limit reached)"
                    )
                    outcome = ScanOutcome(
                        video,
                        "needs_asr",
                        None,
                        detail,
                    )
                    outcomes.append(outcome)
                    if progress_cb is not None:
                        progress_cb(idx, total, outcome)
                    continue

                outcome = self._acquire_or_transcribe(
                    key,
                    video,
                    target_srt,
                    probe,
                    backup_existing=False,
                    replaced_reason=embedded_reject_reason,
                )
                if outcome.action in {"downloaded_opensubtitles", "transcribed"}:
                    dir_cache.pop(video.parent, None)
                if outcome.action == "transcribed":
                    asr_used += 1
            except Exception as exc:
                logger.warning("Local scan failed for %s: %s", video, exc)
                self._store.mark_failed(key, str(exc))
                outcome = ScanOutcome(video, "failed", None, str(exc))
            finally:
                self._clear_video_cache()

            outcomes.append(outcome)
            if progress_cb is not None:
                progress_cb(idx, total, outcome)
            if run_asr and limit is not None and asr_used >= limit:
                break

        return outcomes


class SubtitleUpgrader:
    """Cached SRT quality analyzer and quota-bounded OpenSubtitles incremental upgrader."""

    def __init__(
        self,
        config: Config,
        store: JobStore,
        client: OpenSubtitlesClient,
    ) -> None:
        self._config = config
        self._store = store
        self._client = client

    def analyze_library(
        self,
        root: Path,
        *,
        asr_since: int | None = None,
        force: bool = False,
    ) -> dict[str, int]:
        """Classify sub_source and cache QualityReport risk scores across JobStore rows."""
        counts: dict[str, int] = {}
        jobs = self._store.list_all_jobs()
        root_resolved = root.resolve(strict=False)
        pending_updates: list[tuple[str, str | None, float | None, str | None]] = []

        for job in jobs:
            video_path = Path(job.file_path)
            if not _is_under_root(video_path, root, root_resolved=root_resolved):
                continue

            if job.sub_source is not None and not force:
                sub_source = job.sub_source
            elif is_skip_extra_filename(video_path):
                sub_source = "skip_extra"
            elif asr_since is not None and job.updated_at < asr_since:
                sub_source = "human_existing"
            else:
                sub_source = "asr"

            risk_score: float | None = job.asr_risk_score
            risk_reason: str | None = job.asr_risk_reason

            should_score = (job.asr_risk_score is None or force) and job.srt_path is not None
            if should_score and job.srt_path is not None:
                srt_path = Path(job.srt_path)
                if srt_path.is_file():
                    report = analyze_srt_quality(srt_path, duration_sec=job.duration_sec or 0.0)
                    risk_score = report.risk_score
                    risk_reason = ", ".join(report.reasons) or "clean"
            elif sub_source == "human_existing" and risk_score is None:
                risk_score = 0.0
                risk_reason = "existing human subtitle"
            elif sub_source == "skip_extra" and risk_score is None:
                risk_score = 0.0
                risk_reason = "extra/sample skipped"

            if (
                sub_source != job.sub_source
                or risk_score != job.asr_risk_score
                or risk_reason != job.asr_risk_reason
            ):
                pending_updates.append((job.rating_key, sub_source, risk_score, risk_reason))
            counts[sub_source] = counts.get(sub_source, 0) + 1

        if pending_updates:
            self._store.update_analyses_batch(pending_updates)

        return counts

    def upgrade(
        self,
        root: Path,
        *,
        max_downloads: int | None = None,
        priority: Literal["risk", "movies", "anime", "series"] = "risk",
        dry_run: bool = False,
        progress_cb: Callable[[int, int, UpgradeOutcome], None] | None = None,
    ) -> UpgradeSummary:
        """Incrementally upgrade eligible ASR SRTs via OpenSubtitles within quota limits."""
        os_cfg = self._config.opensubtitles
        effective_limit = os_cfg.daily_upgrade_limit if max_downloads is None else max_downloads
        if effective_limit <= 0:
            return UpgradeSummary([], 0, self._client.remaining_downloads)

        cooldown_sec = os_cfg.miss_cooldown_days * 86400
        root_resolved = root.resolve(strict=False)
        candidates = [
            job
            for job in self._store.list_upgrade_candidates(cooldown_sec=cooldown_sec)
            if _is_under_root(Path(job.file_path), root, root_resolved=root_resolved)
        ]
        candidates.sort(key=lambda job: _upgrade_sort_key(job, priority))

        total = len(candidates)
        outcomes: list[UpgradeOutcome] = []
        downloads_used = 0
        lang = self._config.subtitles.language
        ignore_forced = self._config.subtitles.ignore_forced_embedded
        alass_bin = _resolve_alass_bin(self._config)

        for idx, job in enumerate(candidates, start=1):
            if downloads_used >= effective_limit:
                break
            if not dry_run and not self._client.has_quota_for_upgrade():
                outcomes.append(
                    UpgradeOutcome(
                        Path(job.file_path),
                        "quota_exhausted",
                        None,
                        f"remaining quota at/below reserve ({os_cfg.quota_reserve})",
                        risk_score=float(job.asr_risk_score or 0.0),
                    )
                )
                break

            video_path = Path(job.file_path)
            risk_score = float(job.asr_risk_score or 0.0)

            if not video_path.is_file():
                outcome = UpgradeOutcome(
                    video_path,
                    "skipped_missing",
                    None,
                    "media file missing on disk",
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            if is_skip_extra_filename(video_path):
                if not dry_run:
                    self._store.update_analysis(job.rating_key, sub_source="skip_extra")
                outcome = UpgradeOutcome(
                    video_path,
                    "skipped_extra",
                    None,
                    "extra/sample filename",
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            stat = video_path.stat()
            if (
                job.duration_sec is not None
                and job.file_size == stat.st_size
                and job.file_mtime == int(stat.st_mtime)
            ):
                duration_sec = job.duration_sec
                audio_language = job.audio_language
            else:
                try:
                    probe = probe_media_streams(video_path, lang, ignore_forced=ignore_forced)
                except Exception as exc:
                    logger.warning("Probe failed during upgrade for %s: %s", video_path.name, exc)
                    outcome = UpgradeOutcome(
                        video_path,
                        "failed",
                        None,
                        f"probe error: {exc}",
                        risk_score=risk_score,
                    )
                    outcomes.append(outcome)
                    if progress_cb is not None:
                        progress_cb(idx, total, outcome)
                    continue
                duration_sec = probe.duration_sec
                audio_language = probe.audio_language
                if not dry_run:
                    self._store.update_analysis(
                        job.rating_key,
                        duration_sec=duration_sec,
                        audio_language=audio_language,
                    )

            if duration_sec > 0.0 and duration_sec < os_cfg.min_duration_sec:
                if not dry_run:
                    self._store.update_analysis(job.rating_key, sub_source="skip_extra")
                outcome = UpgradeOutcome(
                    video_path,
                    "skipped_extra",
                    None,
                    f"duration {duration_sec:.0f}s < {os_cfg.min_duration_sec:.0f}s",
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            try:
                moviehash, search_results = self._client.search(
                    video_path,
                    language=lang,
                    moviehash=job.provider_hash,
                )
            except Exception as exc:
                logger.warning("OpenSubtitles search failed for %s: %s", video_path.name, exc)
                outcome = UpgradeOutcome(
                    video_path,
                    "failed",
                    None,
                    f"search error: {exc}",
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            eligible = [
                cand
                for cand in search_results
                if cand.score >= os_cfg.min_candidate_score
                and not (
                    job.provider_status == "rejected_mismatch"
                    and job.provider_file_id == cand.file_id
                )
            ]
            best = eligible[0] if eligible else None
            if best is None:
                top_score = search_results[0].score if search_results else None
                if not dry_run:
                    self._store.record_provider_result(
                        job.rating_key,
                        provider_name="opensubtitles",
                        provider_status="no_match",
                        provider_hash=moviehash,
                    )
                outcome = UpgradeOutcome(
                    video_path,
                    "no_match",
                    None,
                    f"no candidate >= {os_cfg.min_candidate_score:.0f}",
                    candidate_score=top_score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            if dry_run:
                downloads_used += 1
                outcome = UpgradeOutcome(
                    video_path,
                    "dry_run_match",
                    None,
                    (
                        f"{best.release or best.file_id} "
                        f"(score={best.score:.1f}, hash={best.moviehash_match})"
                    ),
                    candidate_score=best.score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            if not self._client.has_quota_for_upgrade():
                outcome = UpgradeOutcome(
                    video_path,
                    "quota_exhausted",
                    None,
                    f"remaining quota at/below reserve ({os_cfg.quota_reserve})",
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                break

            try:
                raw_bytes, _rem = self._client.download_srt(
                    best.file_id, reserve=os_cfg.quota_reserve
                )
            except QuotaExhaustedError as exc:
                outcome = UpgradeOutcome(
                    video_path,
                    "quota_exhausted",
                    None,
                    str(exc),
                    candidate_score=best.score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                break
            except Exception as exc:
                logger.warning("OpenSubtitles download failed for %s: %s", video_path.name, exc)
                outcome = UpgradeOutcome(
                    video_path,
                    "failed",
                    None,
                    f"download error: {exc}",
                    candidate_score=best.score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            downloads_used += 1
            cand_cues = parse_srt_bytes(raw_bytes)
            if os_cfg.strip_ads:
                cand_cues = strip_subtitle_ads(cand_cues)

            target_srt = (
                Path(job.srt_path)
                if job.srt_path
                else build_target_srt_path(
                    video_path,
                    self._config.subtitles.language,
                    self._config.subtitles.naming_suffix,
                )
            )
            if not cand_cues:
                self._store.record_provider_result(
                    job.rating_key,
                    provider_name="opensubtitles",
                    provider_status="rejected_mismatch",
                    provider_hash=moviehash,
                    provider_file_id=best.file_id,
                )
                outcome = UpgradeOutcome(
                    video_path,
                    "rejected",
                    target_srt,
                    "downloaded SRT contained 0 cues",
                    candidate_score=best.score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            ref_cues = parse_srt(target_srt) if target_srt.is_file() else []
            quality_ref = analyze_srt_quality(
                target_srt, ref_cues, duration_sec=duration_sec
            )
            target_canon = normalize_language(lang)
            is_foreign_audio = bool(
                audio_language and target_canon and audio_language != target_canon
            )
            cross_lingual = quality_ref.was_translated or is_foreign_audio

            aligned_cues = cand_cues
            if alass_bin is not None and ref_cues:
                try:
                    aligned_cues = sync_cues_with_alass(ref_cues, cand_cues, alass_bin)
                except Exception as exc:
                    logger.warning(
                        "alass alignment failed for %s (%s); verifying unaligned cues",
                        video_path.name,
                        exc,
                    )

            sync_res = verify_cues_against_reference(
                ref_cues,
                aligned_cues,
                duration_sec=duration_sec,
                max_offset_sec=self._config.subtitles.sync_max_offset_sec,
                max_shift_sec=self._config.subtitles.sync_max_shift_sec,
                cross_lingual_ref=cross_lingual,
            )

            if sync_res.status == "constant_offset":
                final_cues = shift_cues(aligned_cues, sync_res.median_offset_sec)
            elif sync_res.status == "in_sync":
                final_cues = aligned_cues
            else:
                self._store.record_provider_result(
                    job.rating_key,
                    provider_name="opensubtitles",
                    provider_status="rejected_mismatch",
                    provider_hash=moviehash,
                    provider_file_id=best.file_id,
                    sync_confidence=sync_res.avg_similarity,
                    sync_offset_sec=sync_res.median_offset_sec,
                )
                outcome = UpgradeOutcome(
                    video_path,
                    "rejected",
                    target_srt,
                    f"{sync_res.reason} ({best.release or best.file_id})",
                    candidate_score=best.score,
                    risk_score=risk_score,
                )
                outcomes.append(outcome)
                if progress_cb is not None:
                    progress_cb(idx, total, outcome)
                continue

            if target_srt.is_file() and self._config.subtitles.sync_backup_replaced:
                _backup_with_suffix(target_srt, ".asr.bak")

            rendered = render_srt(
                final_cues,
                max_chars=self._config.subtitles.max_line_chars,
                max_lines=self._config.subtitles.max_lines,
            )
            write_srt_atomic(target_srt, rendered)
            self._store.record_provider_result(
                job.rating_key,
                provider_name="opensubtitles",
                provider_status="upgraded",
                provider_hash=moviehash,
                provider_file_id=best.file_id,
                sub_source="opensubtitles",
                sync_confidence=sync_res.avg_similarity,
                sync_offset_sec=sync_res.median_offset_sec,
                asr_risk_score=0.0,
                asr_risk_reason="upgraded via opensubtitles",
            )
            outcome = UpgradeOutcome(
                video_path,
                "upgraded",
                target_srt,
                (
                    f"{best.release or best.file_id} "
                    f"(score={best.score:.1f}, sim={sync_res.avg_similarity:.2f})"
                ),
                candidate_score=best.score,
                risk_score=risk_score,
            )
            outcomes.append(outcome)
            if progress_cb is not None:
                progress_cb(idx, total, outcome)

        return UpgradeSummary(
            outcomes=outcomes,
            downloads_used=downloads_used,
            remaining_quota=self._client.remaining_downloads,
        )


def __getattr__(name: str) -> Any:
    if name == "av":
        av_mod = importlib.import_module("av")
        globals()["av"] = av_mod
        return av_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LocalScanner",
    "MediaProbe",
    "ScanOutcome",
    "SubtitleUpgrader",
    "SyncCheckResult",
    "UpgradeOutcome",
    "UpgradeSummary",
    "VIDEO_EXTENSIONS",
    "backup_file",
    "clean_ass_dialogue",
    "discover_videos",
    "extract_embedded_subtitles",
    "find_existing_target_sidecar",
    "find_subdir_target_srt",
    "parse_srt",
    "probe_media_streams",
    "shift_cues",
    "verify_srt_sync",
]
