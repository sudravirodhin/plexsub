"""SRT parsing, cached quality risk scoring, alass alignment, and reference sync verification."""

from __future__ import annotations

import re
import statistics
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from plexsub.models import QualityReport, SubtitleCue
from plexsub.transcribe import (
    _TARGET_SAMPLE_RATE,
    _compute_speech_windows,
    _decode_audio_pcm,
    render_srt,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

_SRT_TIMING_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})"
)
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"</?(?:i|b|u|s|font[^>]*)>", re.IGNORECASE)
_BRACKET_SDH_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_SPEAKER_PREFIX_RE = re.compile(r"^[A-Z0-9][A-Z0-9 .'-]{0,20}:\s+")
_WORD_RE = re.compile(r"[a-z0-9']+")
_SIMPLE_WORD_RE = re.compile(r"(?:[^\w']|_)+")
NON_LATIN_SCRIPT_RE = re.compile(
    r"["
    r"\u0370-\u03ff"  # Greek
    r"\u0400-\u04ff"  # Cyrillic
    r"\u0590-\u05ff"  # Hebrew
    r"\u0600-\u06ff"  # Arabic
    r"\u0900-\u097f"  # Devanagari
    r"\u0e00-\u0e7f"  # Thai
    r"\u3040-\u30ff"  # Hiragana & Katakana
    r"\u3400-\u4dbf"  # CJK Extension A
    r"\u4e00-\u9fff"  # CJK Unified Ideographs
    r"\uac00-\ud7af"  # Hangul Syllables
    r"]"
)

_WINDOW_HALF_SEC = 45.0
_MIN_SNIPPET_SIM = 0.45
_HIGH_SINGLE_MATCH_SIM = 0.65
_CROSS_LINGUAL_MIN_RATIO = 0.35
_CROSS_LINGUAL_MAX_RATIO = 3.0
_CROSS_LINGUAL_MULTI_IOU = 0.45
_CROSS_LINGUAL_SINGLE_IOU = 0.55


@dataclass(frozen=True, slots=True)
class SyncCheckResult:
    """Result of windowed dialogue or VAD sync check against an existing SRT."""

    status: Literal["in_sync", "constant_offset", "unsynced", "unverifiable"]
    median_offset_sec: float
    offset_spread_sec: float
    matched_windows: int
    avg_similarity: float
    reason: str


def _decode_bytes(raw: bytes) -> str:
    """Decode subtitle bytes across UTF-8 BOM, UTF-8, Windows-1252, and Latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_srt_timestamp(ts_text: str) -> float:
    """Parse an SRT timestamp ``HH:MM:SS,mmm`` (or ``.mmm``) to seconds."""
    normalized = ts_text.strip().replace(",", ".")
    parts = normalized.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid SRT timestamp: {ts_text!r}")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600.0 + minutes * 60.0 + seconds


def parse_srt_text(content: str) -> list[SubtitleCue]:
    """Parse SRT text tolerantly across CRLF, BOM, missing indices, and blank gaps."""
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    cues: list[SubtitleCue] = []
    i = 0
    total_lines = len(lines)
    while i < total_lines:
        match = _SRT_TIMING_RE.match(lines[i])
        if match is None:
            i += 1
            continue

        start_sec = max(0.0, _parse_srt_timestamp(match.group(1)))
        end_sec = max(start_sec, _parse_srt_timestamp(match.group(2)))
        i += 1

        text_lines: list[str] = []
        while i < total_lines:
            line = lines[i]
            if not line.strip():
                i += 1
                break
            if (
                line.strip().isdigit()
                and i + 1 < total_lines
                and _SRT_TIMING_RE.match(lines[i + 1])
            ):
                break
            if _SRT_TIMING_RE.match(line):
                break
            text_lines.append(line.strip())
            i += 1

        body = "\n".join(part for part in text_lines if part).strip()
        if body:
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=body,
                )
            )
    return cues


def parse_srt_bytes(raw: bytes) -> list[SubtitleCue]:
    """Decode raw SRT bytes and parse cues tolerantly."""
    return parse_srt_text(_decode_bytes(raw))


def parse_srt(path: Path) -> list[SubtitleCue]:
    """Parse an existing SRT file tolerantly across encodings and formatting quirks."""
    return parse_srt_bytes(path.read_bytes())


def count_non_latin_chars(text: str) -> int:
    """Count non-Latin script characters (CJK, Kana, Hangul, Cyrillic, Arabic, etc.)."""
    return len(NON_LATIN_SCRIPT_RE.findall(text))


def build_target_srt_path(
    media_path: Path,
    language: str,
    naming_suffix: str = "{lang}.srt",
) -> Path:
    """Compute the sidecar ``.srt`` path adjacent to ``media_path``."""
    rendered_suffix = naming_suffix.format(lang=language).lstrip(".")
    return media_path.with_name(f"{media_path.stem}.{rendered_suffix}")


def _normalize_dialogue(text: str) -> str:
    """Strip ASS/HTML tags, SDH brackets, and speaker prefixes for dialogue matching."""
    cleaned = _ASS_TAG_RE.sub(" ", text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _BRACKET_SDH_RE.sub(" ", cleaned)
    cleaned = _SPEAKER_PREFIX_RE.sub(" ", cleaned)
    words = _WORD_RE.findall(cleaned.lower())
    return " ".join(words)


def _text_similarity(a_norm: str, b_norm: str) -> float:
    """Compute fuzzy dialogue similarity in [0.0, 1.0] for normalized cue strings."""
    if not a_norm or not b_norm:
        return 0.0
    words_a = a_norm.split()
    words_b = b_norm.split()
    if min(len(words_a), len(words_b)) < 3 and min(len(a_norm), len(b_norm)) < 12:
        return 0.0
    seq_ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    set_a = set(words_a)
    set_b = set(words_b)
    overlap = len(set_a & set_b) / max(1, min(len(set_a), len(set_b)))
    return max(seq_ratio, 0.5 * seq_ratio + 0.5 * overlap)


def _select_anchor_centers(cues: list[SubtitleCue], duration_sec: float) -> list[float]:
    """Select up to three well-spaced interior dialogue timestamps as anchor centers."""
    if not cues:
        return []
    eligible = [
        cue for cue in cues if len(_normalize_dialogue(cue.text).split()) >= 3
    ] or cues

    span = duration_sec if duration_sec > 0 else eligible[-1].end_sec
    if span > 180.0:
        interior = [cue for cue in eligible if 60.0 <= cue.start_sec <= (span - 60.0)]
        if len(interior) >= 3:
            eligible = interior

    if len(eligible) <= 3:
        return [cue.start_sec for cue in eligible]

    fractions = (0.20, 0.50, 0.80)
    centers: list[float] = []
    for frac in fractions:
        idx = min(len(eligible) - 1, max(0, int(round((len(eligible) - 1) * frac))))
        t = eligible[idx].start_sec
        if not any(abs(t - prev) < 40.0 for prev in centers):
            centers.append(t)
    return centers


def compute_sync_consensus(
    window_offsets: list[float],
    window_sims: list[float],
    *,
    max_offset_sec: float,
    max_shift_sec: float,
    min_single_window_sim: float = 0.70,
) -> SyncCheckResult:
    """Aggregate per-window offset estimates into a 2-of-3 inlier sync verdict."""
    if not window_offsets:
        return SyncCheckResult(
            status="unsynced",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="No spoken dialogue matched existing SRT in sampled windows",
        )

    median_offset = statistics.median(window_offsets)
    spread = max(window_offsets) - min(window_offsets) if len(window_offsets) > 1 else 0.0
    avg_sim = statistics.mean(window_sims) if window_sims else 0.0

    in_sync_inliers = [w for w in window_offsets if abs(w) <= max_offset_sec]
    if len(in_sync_inliers) >= 2 or (
        abs(median_offset) <= max_offset_sec and spread <= max(1.0, max_offset_sec * 1.5)
    ):
        resolved_offset = (
            statistics.median(in_sync_inliers)
            if len(in_sync_inliers) >= 2
            else median_offset
        )
        return SyncCheckResult(
            status="in_sync",
            median_offset_sec=resolved_offset,
            offset_spread_sec=spread,
            matched_windows=len(window_offsets),
            avg_similarity=avg_sim,
            reason="Matched dialogue within tolerance",
        )

    cluster = [w for w in window_offsets if abs(w - median_offset) <= 1.25]
    cluster_offset = statistics.median(cluster) if len(cluster) >= 2 else median_offset
    if abs(cluster_offset) <= max_shift_sec and (
        len(cluster) >= 2
        or (len(window_offsets) == 1 and avg_sim >= min_single_window_sim)
    ):
        return SyncCheckResult(
            status="constant_offset",
            median_offset_sec=cluster_offset,
            offset_spread_sec=spread,
            matched_windows=len(window_offsets),
            avg_similarity=avg_sim,
            reason=f"Constant offset {cluster_offset:+.2f}s detected",
        )

    return SyncCheckResult(
        status="unsynced",
        median_offset_sec=median_offset,
        offset_spread_sec=spread,
        matched_windows=len(window_offsets),
        avg_similarity=avg_sim,
        reason=f"Drifted or mismatched offset={median_offset:+.2f}s spread={spread:.2f}s",
    )


def analyze_srt_quality(
    srt_path: Path,
    cues: list[SubtitleCue] | None = None,
    *,
    duration_sec: float = 0.0,
) -> QualityReport:
    """Compute cached heuristic quality and ASR anomaly metrics for an SRT file."""
    if cues is None:
        resolved_cues = parse_srt(srt_path) if srt_path.is_file() else []
    else:
        resolved_cues = cues

    was_translated = False
    bak = srt_path.with_name(f"{srt_path.name}.bak")
    if bak.is_file():
        raw_bak = _decode_bytes(bak.read_bytes())
        was_translated = count_non_latin_chars(raw_bak) >= 30

    if not resolved_cues:
        return QualityReport(
            risk_score=100.0,
            reasons=("0 cues",),
            cue_count=0,
            max_cue_duration_sec=0.0,
            word_loops=0,
            adjacent_dups=0,
            micro_cues=0,
            was_translated=was_translated,
        )

    max_dur = max(max(0.0, c.end_sec - c.start_sec) for c in resolved_cues)
    long_cues_25 = sum(1 for c in resolved_cues if (c.end_sec - c.start_sec) >= 25.0)
    long_cues_15 = sum(1 for c in resolved_cues if (c.end_sec - c.start_sec) >= 15.0)
    micro_cues = sum(1 for c in resolved_cues if (c.end_sec - c.start_sec) < 0.25)

    norms = [_SIMPLE_WORD_RE.sub(" ", c.text.lower()).strip() for c in resolved_cues]
    adjacent_dups = sum(
        1
        for a, b in zip(norms, norms[1:], strict=False)
        if a and a == b and len(a.split()) >= 2
    )

    word_loops = 0
    for norm in norms:
        ws = norm.split()
        if len(ws) >= 6:
            top_cnt = Counter(ws).most_common(1)[0][1]
            if top_cnt >= 4 and (top_cnt / len(ws)) >= 0.45:
                word_loops += 1

    score = 0.0
    reasons: list[str] = []

    if was_translated:
        score += 30.0
        reasons.append("ASR+LLM-translated")

    if max_dur >= 25.0:
        score += 25.0 + 3.0 * long_cues_25
        reasons.append(f"max_dur={max_dur:.1f}s")
    elif long_cues_15 >= 3:
        score += 10.0 + long_cues_15
        reasons.append(f"{long_cues_15} cues>=15s")

    if word_loops >= 3:
        score += min(35.0, word_loops * 3.0)
        reasons.append(f"{word_loops} word-loops")

    if adjacent_dups >= 4:
        score += min(25.0, adjacent_dups * 2.0)
        reasons.append(f"{adjacent_dups} dup-cues")

    if (micro_cues / len(resolved_cues)) > 0.05:
        score += 10.0
        reasons.append(f"{micro_cues} micro-cues")

    if duration_sec >= 600.0 and (len(resolved_cues) / (duration_sec / 60.0)) < 1.5:
        score += 15.0
        reasons.append("low cue density")

    return QualityReport(
        risk_score=round(min(100.0, score), 1),
        reasons=tuple(reasons),
        cue_count=len(resolved_cues),
        max_cue_duration_sec=max_dur,
        word_loops=word_loops,
        adjacent_dups=adjacent_dups,
        micro_cues=micro_cues,
        was_translated=was_translated,
    )


def sync_cues_with_alass(
    ref_cues: list[SubtitleCue],
    cand_cues: list[SubtitleCue],
    alass_bin: Path,
    *,
    timeout_sec: float = 60.0,
) -> list[SubtitleCue]:
    """Align candidate cues against reference cues using an external ``alass`` binary."""
    with tempfile.TemporaryDirectory(prefix="plexsub_alass_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ref_path = tmp_path / "ref.srt"
        in_path = tmp_path / "in.srt"
        out_path = tmp_path / "out.srt"

        ref_path.write_text(render_srt(ref_cues), encoding="utf-8")
        in_path.write_text(render_srt(cand_cues), encoding="utf-8")

        args = [str(ref_path), str(in_path), str(out_path)]
        if alass_bin.suffix.lower() in {".bat", ".cmd"}:
            cmd = ["cmd", "/c", str(alass_bin), *args]
        else:
            cmd = [str(alass_bin), *args]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"alass execution failed: {exc}") from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"alass failed with exit code {proc.returncode}: {detail}")

        if not out_path.is_file():
            raise RuntimeError(f"alass did not produce expected output file: {out_path}")

        return parse_srt(out_path)


def build_vad_reference_cues(
    media_path: Path,
    *,
    audio_stream_index: int = 0,
    pcm: npt.NDArray[np.float32] | None = None,
    speech_windows: list[tuple[int, int]] | None = None,
) -> list[SubtitleCue]:
    """Extract Silero VAD speech windows from media audio as synthetic SRT cues."""
    if speech_windows is not None:
        windows = speech_windows
    else:
        audio = (
            pcm
            if pcm is not None
            else _decode_audio_pcm(media_path, audio_stream_index=audio_stream_index)
        )
        windows = _compute_speech_windows(audio)
    cues: list[SubtitleCue] = []
    for start_sample, end_sample in windows:
        start_sec = max(0.0, start_sample / _TARGET_SAMPLE_RATE)
        end_sec = end_sample / _TARGET_SAMPLE_RATE
        if end_sec > start_sec:
            cues.append(
                SubtitleCue(
                    index=len(cues) + 1,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text="speech",
                )
            )
    return cues


def _build_dialogue_snippets(
    cues: list[SubtitleCue],
    *,
    include_pairs: bool = True,
) -> list[tuple[float, float, str]]:
    """Build normalized 1-cue and optional adjacent 2-cue dialogue snippets."""
    snippets: list[tuple[float, float, str]] = []
    for idx, cue in enumerate(cues):
        norm1 = _normalize_dialogue(cue.text)
        if norm1:
            snippets.append((cue.start_sec, cue.end_sec, norm1))
        if (
            include_pairs
            and idx + 1 < len(cues)
            and (cues[idx + 1].start_sec - cue.end_sec) <= 3.0
        ):
            norm2 = _normalize_dialogue(f"{cue.text} {cues[idx + 1].text}")
            if norm2:
                snippets.append((cue.start_sec, cues[idx + 1].end_sec, norm2))
    return snippets


def match_window_dialogue(
    ref_cues: list[SubtitleCue],
    cand_cues: list[SubtitleCue],
    center: float,
    *,
    min_snippet_sim: float = _MIN_SNIPPET_SIM,
    pair_ref: bool = True,
    pair_cand: bool = True,
    iterate_ref: bool = False,
) -> tuple[float, float] | None:
    """Compute median ``ref - cand`` offset and similarity in ``[center - 45, center + 45]``."""
    win_start = center - _WINDOW_HALF_SEC
    win_end = center + _WINDOW_HALF_SEC
    nearby_ref = [c for c in ref_cues if win_start <= c.start_sec <= win_end]
    nearby_cand = [c for c in cand_cues if win_start <= c.start_sec <= win_end]
    if not nearby_ref or not nearby_cand:
        return None

    ref_snippets = _build_dialogue_snippets(nearby_ref, include_pairs=pair_ref)
    cand_snippets = _build_dialogue_snippets(nearby_cand, include_pairs=pair_cand)
    if not ref_snippets or not cand_snippets:
        return None

    outer = ref_snippets if iterate_ref else cand_snippets
    inner = cand_snippets if iterate_ref else ref_snippets
    sign = 1.0 if iterate_ref else -1.0

    matched_deltas: list[float] = []
    matched_scores: list[float] = []
    for o_start, o_end, o_norm in outer:
        if len(o_norm.split()) < 3 and len(o_norm) < 12:
            continue
        best_score = 0.0
        best_delta = 0.0
        o_mid = 0.5 * (o_start + o_end)
        for i_start, i_end, i_norm in inner:
            score = _text_similarity(o_norm, i_norm)
            if score > best_score:
                best_score = score
                i_mid = 0.5 * (i_start + i_end)
                best_delta = sign * 0.5 * ((o_start - i_start) + (o_mid - i_mid))
        if best_score >= min_snippet_sim:
            matched_deltas.append(best_delta)
            matched_scores.append(best_score)

    if len(matched_deltas) >= 2 or (
        len(matched_deltas) == 1 and matched_scores[0] >= _HIGH_SINGLE_MATCH_SIM
    ):
        return statistics.median(matched_deltas), statistics.mean(matched_scores)
    return None


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching time intervals into sorted disjoint spans."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[float, float]] = [ordered[0]]
    for start_sec, end_sec in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start_sec <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end_sec))
        else:
            merged.append((start_sec, end_sec))
    return merged


def _window_intervals(
    cues: list[SubtitleCue],
    win_start: float,
    win_end: float,
) -> list[tuple[float, float]]:
    """Extract cue spans clipped to ``[win_start, win_end]`` as merged disjoint intervals."""
    clipped: list[tuple[float, float]] = []
    for cue in cues:
        start_sec = max(win_start, cue.start_sec)
        end_sec = min(win_end, cue.end_sec)
        if end_sec > start_sec:
            clipped.append((start_sec, end_sec))
    return _merge_intervals(clipped)


def _interval_iou(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
) -> float:
    """Compute temporal Intersection-over-Union between two disjoint interval lists."""
    total_first = sum(end - start for start, end in first)
    total_second = sum(end - start for start, end in second)
    if total_first <= 0.0 and total_second <= 0.0:
        return 0.0

    i = 0
    j = 0
    inter = 0.0
    while i < len(first) and j < len(second):
        overlap_start = max(first[i][0], second[j][0])
        overlap_end = min(first[i][1], second[j][1])
        if overlap_end > overlap_start:
            inter += overlap_end - overlap_start
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1

    union = total_first + total_second - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _score_window_ious(window_ious: list[float]) -> SyncCheckResult:
    """Evaluate per-window temporal IoU scores against single/multi-window thresholds."""
    threshold = (
        _CROSS_LINGUAL_SINGLE_IOU if len(window_ious) == 1 else _CROSS_LINGUAL_MULTI_IOU
    )
    passing = [iou for iou in window_ious if iou >= threshold]
    required = 1 if len(window_ious) == 1 else 2
    if len(passing) >= required:
        avg_iou = statistics.mean(passing)
        return SyncCheckResult(
            status="in_sync",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=len(passing),
            avg_similarity=avg_iou,
            reason=(
                f"Cross-lingual temporal IoU matched "
                f"({len(passing)}/{len(window_ious)} windows, avg_iou={avg_iou:.2f})"
            ),
        )

    avg_iou = statistics.mean(window_ious) if window_ious else 0.0
    return SyncCheckResult(
        status="unsynced",
        median_offset_sec=0.0,
        offset_spread_sec=0.0,
        matched_windows=len(passing),
        avg_similarity=avg_iou,
        reason=(
            f"Cross-lingual temporal IoU too low "
            f"({len(passing)}/{len(window_ious)} windows, avg_iou={avg_iou:.2f})"
        ),
    )


def verify_windowed_cross_lingual_iou(
    window_refs: list[tuple[float, float, list[SubtitleCue]]],
    cand_cues: list[SubtitleCue],
) -> SyncCheckResult:
    """Verify candidate cues against per-window reference spans using temporal IoU."""
    if not window_refs or not cand_cues:
        return SyncCheckResult(
            status="unsynced",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="No cues available for cross-lingual temporal verification",
        )

    window_ious: list[float] = []
    for win_start, win_end, ref_cues in window_refs:
        ref_ivs = _window_intervals(ref_cues, win_start, win_end)
        cand_ivs = _window_intervals(cand_cues, win_start, win_end)
        window_ious.append(_interval_iou(ref_ivs, cand_ivs))
    return _score_window_ious(window_ious)


def _verify_cross_lingual_iou(
    ref_cues: list[SubtitleCue],
    cand_cues: list[SubtitleCue],
    centers: list[float],
) -> SyncCheckResult:
    """Verify cross-lingual or VAD reference alignment using cue ratio and temporal IoU."""
    ratio = len(cand_cues) / max(1, len(ref_cues))
    if not (_CROSS_LINGUAL_MIN_RATIO <= ratio <= _CROSS_LINGUAL_MAX_RATIO):
        return SyncCheckResult(
            status="unsynced",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason=(
                f"Cross-lingual cue ratio {ratio:.2f} outside "
                f"[{_CROSS_LINGUAL_MIN_RATIO:.2f}, {_CROSS_LINGUAL_MAX_RATIO:.2f}]"
            ),
        )

    window_ious: list[float] = []
    for center in centers:
        win_start = max(0.0, center - _WINDOW_HALF_SEC)
        win_end = center + _WINDOW_HALF_SEC
        ref_ivs = _window_intervals(ref_cues, win_start, win_end)
        cand_ivs = _window_intervals(cand_cues, win_start, win_end)
        window_ious.append(_interval_iou(ref_ivs, cand_ivs))

    return _score_window_ious(window_ious)


def verify_cues_against_reference(
    ref_cues: list[SubtitleCue],
    cand_cues: list[SubtitleCue],
    *,
    duration_sec: float = 0.0,
    max_offset_sec: float = 1.5,
    max_shift_sec: float = 15.0,
    cross_lingual_ref: bool = False,
) -> SyncCheckResult:
    """Verify candidate SRT timing against reference cues without running GPU ASR."""
    if not cand_cues:
        return SyncCheckResult(
            status="unsynced",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="Candidate SRT has no cues",
        )
    if not ref_cues:
        return SyncCheckResult(
            status="unverifiable",
            median_offset_sec=0.0,
            offset_spread_sec=0.0,
            matched_windows=0,
            avg_similarity=0.0,
            reason="Reference SRT has no cues",
        )

    centers = _select_anchor_centers(cand_cues, duration_sec)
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
    for center in centers:
        matched = match_window_dialogue(ref_cues, cand_cues, center)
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
    if result.status == "unsynced" and cross_lingual_ref:
        return _verify_cross_lingual_iou(ref_cues, cand_cues, centers)
    return result


__all__ = [
    "NON_LATIN_SCRIPT_RE",
    "SyncCheckResult",
    "analyze_srt_quality",
    "build_target_srt_path",
    "build_vad_reference_cues",
    "compute_sync_consensus",
    "count_non_latin_chars",
    "match_window_dialogue",
    "parse_srt",
    "parse_srt_bytes",
    "parse_srt_text",
    "sync_cues_with_alass",
    "verify_cues_against_reference",
    "verify_windowed_cross_lingual_iou",
]
