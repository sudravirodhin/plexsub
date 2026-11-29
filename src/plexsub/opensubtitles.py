"""OpenSubtitles REST v1 client, 64-bit moviehash, query parser, scorer, and ad stripper."""

from __future__ import annotations

import logging
import math
import re
import struct
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from plexsub.config import Config
from plexsub.models import SubtitleCandidate, SubtitleCue

logger = logging.getLogger(__name__)

_HASH_CHUNK_BYTES = 65536
_HASH_STRUCT = struct.Struct("<8192Q")
_HASH_MASK = 0xFFFFFFFFFFFFFFFF

_EXTRA_FILENAME_RE = re.compile(
    r"\b(?:sample\d*|ncop\d*|nced\d*|outtakes?|opening|ending|trailer|featurette)\b",
    re.IGNORECASE,
)

_AD_CUE_RE = re.compile(
    r"opensubtitles\.(?:org|com)"
    r"|\bsubtitles\s+by\b"
    r"|\bsynced\s+and\s+corrected\s+by\b"
    r"|\badvertise\s+your\s+product\b"
    r"|\baddic7ed\b"
    r"|\bsubscene\b"
    r"|\byify(?:subtitles)?\b"
    r"|\bpodnapisi\b"
    r"|\bsubdl\b",
    re.IGNORECASE,
)

_SEASON_DIR_RE = re.compile(
    r"^(?:season|series|staffel|s)\s*0*(\d{1,3})$",
    re.IGNORECASE,
)
_SPECIALS_DIR_RE = re.compile(r"^specials$", re.IGNORECASE)

_GENERIC_DIR_NAMES = frozenset(
    {
        "movies",
        "movie",
        "films",
        "film",
        "tv",
        "tv shows",
        "tvshows",
        "shows",
        "series",
        "anime",
        "media",
        "videos",
        "video",
        "downloads",
        "download",
        "inbox",
        "library",
        "root",
    }
)
_GENERIC_STEMS = frozenset(
    {
        "movie",
        "film",
        "video",
        "feature",
        "main",
        "disc1",
        "disc2",
        "disk1",
        "disk2",
        "part1",
        "part2",
        "title00",
        "title01",
    }
)

_SXXEXX_RE = re.compile(
    r"(?<![A-Za-z0-9])S(\d{1,3})[\s._-]*E(\d{1,4})"
    r"(?:(?:[\s._-]*-?[\s._-]*E|-)(\d{1,3}))?(?:v\d+)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_NXNN_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,2})x(\d{1,3})(?:v\d+)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EP_ONLY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Ep(?:isode)?\.?\s*0*(\d{1,4})|E(\d{2,4}))(?:v\d+)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_DASH_EP_RE = re.compile(
    r"(?:^|\s)-\s*(\d{1,4})(?:v\d+)?(?=$|\s+(?:\[|\(|-|\d{3,4}p))",
    re.IGNORECASE,
)
_LEADING_EP_RE = re.compile(
    r"^\s*(?:\[[^\]]*\]\s*)?(\d{1,4})(?:v\d+)?(?=$|\s*[-.)\]]|\s+)",
    re.IGNORECASE,
)
_PREFIX_SEASON_RE = re.compile(
    r"(?:\bseason\s*|\bS)0*(\d{1,2})\s*$",
    re.IGNORECASE,
)

_EPISODE_FILLER_TOKENS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "and",
        "part",
        "pt",
        "fs",
        "nf",
        "amzn",
        "web",
        "v2",
        "kingturd",
        "proper",
        "repack",
    }
)
_LEADING_YEAR_RE = re.compile(r"^(?:19|20)\d{2}(?=$|[\s._-])")
_TRAILING_SEGMENT_SUFFIX_RE = re.compile(r"-\d{1,3}$")

_BRACKET_BLOCK_RE = re.compile(r"\[[^\]]*\]")
_PAREN_BLOCK_RE = re.compile(r"\([^)]*\)")
_LEADING_INDEX_RE = re.compile(
    r"^\s*(?:0?\d\.\s*(?=[A-Za-z])|\d{1,2}\)\s*(?=[A-Za-z]))"
)
_YEAR_PARENS_RE = re.compile(r"[\[(]((?:19|20)\d{2})[\])]")
_YEAR_BARE_RE = re.compile(r"(?<![A-Za-z0-9])((?:19|20)\d{2})(?![A-Za-z0-9])")

_SOURCE_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bluray",
        re.compile(
            r"(?<![a-z0-9])(?:blu[\s._-]*ray|bd[\s._-]*rip|br[\s._-]*rip"
            r"|bd[\s._-]*remux|bdrip|brrip|bluray)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "web",
        re.compile(
            r"(?<![a-z0-9])(?:web[\s._-]*dl|web[\s._-]*rip|webdl|webrip)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "hdtv",
        re.compile(r"(?<![a-z0-9])(?:hd[\s._-]*tv|hdtv|pdtv)(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "dvdrip",
        re.compile(
            r"(?<![a-z0-9])(?:dvd[\s._-]*rip|dvdrip|dvdscr|dvd)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    ("xvid", re.compile(r"(?<![a-z0-9])xvid(?![a-z0-9])", re.IGNORECASE)),
    ("divx", re.compile(r"(?<![a-z0-9])divx(?![a-z0-9])", re.IGNORECASE)),
    (
        "x264",
        re.compile(r"(?<![a-z0-9])(?:x264|h[\s._-]*264|avc)(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "x265",
        re.compile(r"(?<![a-z0-9])(?:x265|h[\s._-]*265|hevc)(?![a-z0-9])", re.IGNORECASE),
    ),
)

_UPPER_WEB_RE = re.compile(r"(?<![A-Za-z0-9])WEB(?![A-Za-z0-9])")
_BRACKETED_WEB_RE = re.compile(
    r"[\[(][^\]\)]*(?<![a-z0-9])web(?![a-z0-9])[^\]\)]*[\])]",
    re.IGNORECASE,
)
_ANY_WEB_RE = re.compile(r"(?<![a-z0-9])web(?![a-z0-9])", re.IGNORECASE)

_CUT_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "directors_cut",
        re.compile(r"(?<![a-z0-9])director(?:'?s)?[\s._-]+cut(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "extended",
        re.compile(
            r"(?<![a-z0-9])extended(?:[\s._-]+(?:cut|edition|version))?(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "unrated",
        re.compile(
            r"(?<![a-z0-9])unrated(?:[\s._-]+(?:cut|edition|version))?(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "special_edition",
        re.compile(r"(?<![a-z0-9])special[\s._-]+edition(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "theatrical",
        re.compile(
            r"(?<![a-z0-9])theatrical(?:[\s._-]+(?:cut|edition|version))?(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
)

_TECH_TRUNCATE_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"director(?:'?s)?[\s._-]+cut"
    r"|special[\s._-]+edition"
    r"|(?:extended|unrated|theatrical)(?:[\s._-]+(?:cut|edition|version))?"
    r"|(?:2160|1080|720|480)p|4k"
    r"|blu[\s._-]*ray|bd[\s._-]*rip|br[\s._-]*rip|bd[\s._-]*remux|bdrip|brrip|bluray"
    r"|web[\s._-]*dl|web[\s._-]*rip|webdl|webrip"
    r"|hd[\s._-]*tv|hdtv|pdtv|dvd[\s._-]*rip|dvdrip|dvdscr|dvd"
    r"|xvid|divx|x264|x265|h[\s._-]*264|h[\s._-]*265|hevc|avc"
    r"|remux|proper|repack|remastered|10bit|8bit|hdr10?|ac3|dts|aac|flac|ddp?\d"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)


class QuotaExhaustedError(RuntimeError):
    """Raised when OpenSubtitles download quota is exhausted or below reserve."""

    def __init__(
        self,
        message: str = "OpenSubtitles download quota exhausted",
        remaining: int | None = None,
    ) -> None:
        super().__init__(message)
        self.remaining: int | None = remaining


@dataclass(frozen=True, slots=True)
class MediaQuery:
    """Parsed movie or TV metadata extracted from a media file path."""

    title: str
    year: int | None = None
    season: int | None = None
    episode: int | None = None
    episode_end: int | None = None
    episode_title: str = ""
    is_tv: bool = False
    source_tags: frozenset[str] = field(default_factory=frozenset)
    cut_tags: frozenset[str] = field(default_factory=frozenset)
    raw_tokens: frozenset[str] = field(default_factory=frozenset)


def compute_opensubtitles_hash(media_path: Path) -> str:
    """Compute the standard 64-bit OpenSubtitles moviehash as 16 lowercase hex chars."""
    file_size = media_path.stat().st_size
    if file_size < _HASH_CHUNK_BYTES:
        raise ValueError(
            f"File size ({file_size} bytes) is below minimum {_HASH_CHUNK_BYTES} bytes "
            f"for OpenSubtitles hash: {media_path}"
        )

    with media_path.open("rb") as fh:
        head = fh.read(_HASH_CHUNK_BYTES)
        fh.seek(file_size - _HASH_CHUNK_BYTES)
        tail = fh.read(_HASH_CHUNK_BYTES)

    if len(head) < _HASH_CHUNK_BYTES or len(tail) < _HASH_CHUNK_BYTES:
        raise ValueError(f"Could not read 64 KiB boundary chunks from {media_path}")

    total = file_size + sum(_HASH_STRUCT.unpack(head)) + sum(_HASH_STRUCT.unpack(tail))
    return f"{total & _HASH_MASK:016x}"


def is_skip_extra_filename(media_path: Path) -> bool:
    """Return True if the filename stem indicates a sample, OP/ED, trailer, or extra."""
    normalized_stem = media_path.stem.replace("_", " ")
    return _EXTRA_FILENAME_RE.search(normalized_stem) is not None


def _extract_source_tags(text: str, *, tail_text: str = "") -> frozenset[str]:
    tags: set[str] = set()
    for tag, pattern in _SOURCE_TAG_PATTERNS:
        if pattern.search(text):
            tags.add(tag)

    if (
        _UPPER_WEB_RE.search(text)
        or _BRACKETED_WEB_RE.search(text)
        or (tail_text and _ANY_WEB_RE.search(tail_text))
    ):
        tags.add("web")

    return frozenset(tags)


def _extract_cut_tags(text: str) -> frozenset[str]:
    return frozenset(tag for tag, pattern in _CUT_TAG_PATTERNS if pattern.search(text))


def _parse_parent_context(media_path: Path) -> tuple[int | None, str]:
    """Return (parent_season, show_or_movie_dir_name) inferred from parent folders."""
    parent = media_path.parent
    parent_name = parent.name
    if not parent_name or parent_name in (".", ".."):
        return None, ""

    season_match = _SEASON_DIR_RE.match(parent_name)
    if season_match is not None:
        dir_season = int(season_match.group(1))
        show_dir = parent.parent.name
        return dir_season, _usable_dir_name(show_dir)

    if _SPECIALS_DIR_RE.match(parent_name):
        show_dir = parent.parent.name
        return 0, _usable_dir_name(show_dir)

    return None, _usable_dir_name(parent_name)


def _usable_dir_name(dir_name: str) -> str:
    cleaned = dir_name.strip()
    if not cleaned or cleaned in (".", ".."):
        return ""
    if cleaned.lower() in _GENERIC_DIR_NAMES or cleaned.startswith("pytest-"):
        return ""
    return cleaned


def _extract_episode_info(
    spaced_stem: str, parent_season: int | None
) -> tuple[bool, int | None, int | None, int | None, str, str, str]:
    """Identify TV markers; return (is_tv, season, ep, ep_end, prefix, tail, after_ep)."""
    match = _SXXEXX_RE.search(spaced_stem)
    if match is not None:
        ep_end = int(match.group(3)) if match.group(3) else None
        return (
            True,
            int(match.group(1)),
            int(match.group(2)),
            ep_end,
            spaced_stem[: match.start()],
            spaced_stem[match.start() :],
            spaced_stem[match.end() :],
        )

    match = _NXNN_RE.search(spaced_stem)
    if match is not None:
        return (
            True,
            int(match.group(1)),
            int(match.group(2)),
            None,
            spaced_stem[: match.start()],
            spaced_stem[match.start() :],
            spaced_stem[match.end() :],
        )

    match = _EP_ONLY_RE.search(spaced_stem)
    if match is not None:
        ep_str = match.group(1) or match.group(2)
        prefix = spaced_stem[: match.start()]
        season, cleaned_prefix = _resolve_episode_only_season(prefix, parent_season)
        return (
            True,
            season,
            int(ep_str),
            None,
            cleaned_prefix,
            spaced_stem[match.start() :],
            spaced_stem[match.end() :],
        )

    match = _DASH_EP_RE.search(spaced_stem)
    if match is not None:
        ep_num = int(match.group(1))
        if not (1900 <= ep_num <= 2099):
            prefix = spaced_stem[: match.start()]
            season, cleaned_prefix = _resolve_episode_only_season(prefix, parent_season)
            return (
                True,
                season,
                ep_num,
                None,
                cleaned_prefix,
                spaced_stem[match.start() :],
                spaced_stem[match.end() :],
            )

    if parent_season is not None:
        match = _LEADING_EP_RE.match(spaced_stem)
        if match is not None:
            ep_num = int(match.group(1))
            if not (1900 <= ep_num <= 2099):
                return (
                    True,
                    parent_season,
                    ep_num,
                    None,
                    "",
                    spaced_stem[match.start() :],
                    spaced_stem[match.end() :],
                )

    return False, None, None, None, spaced_stem, "", ""


def _resolve_episode_only_season(prefix: str, parent_season: int | None) -> tuple[int, str]:
    """Extract season from prefix tail (e.g. 'Show S2'), parent folder, or default 1."""
    stripped = re.sub(r"[\s._-]+$", "", prefix)
    season_match = _PREFIX_SEASON_RE.search(stripped)
    if season_match is not None:
        return int(season_match.group(1)), stripped[: season_match.start()]
    if parent_season is not None:
        return parent_season, prefix
    return 1, prefix


def _extract_year(text: str) -> tuple[int | None, str, str]:
    """Extract release year and return (year, text_before_year, text_from_year)."""
    paren_matches = list(_YEAR_PARENS_RE.finditer(text))
    for match in reversed(paren_matches):
        year_val = int(match.group(1))
        if 1900 <= year_val <= 2035:
            return year_val, text[: match.start()], text[match.start() :]

    bare_matches = list(_YEAR_BARE_RE.finditer(text))
    for match in reversed(bare_matches):
        year_val = int(match.group(1))
        if 1900 <= year_val <= 2035 and text[: match.start()].strip(" ._-"):
            return year_val, text[: match.start()], text[match.start() :]

    return None, text, ""


def _clean_title_fragment(
    raw: str,
    *,
    strip_leading_index: bool,
    empty_if_starts_with_tech: bool = False,
) -> str:
    """Clean brackets, leading collection numbers, release/cut tags, and dots."""
    text = _BRACKET_BLOCK_RE.sub(" ", raw)
    text = _PAREN_BLOCK_RE.sub(" ", text)

    if strip_leading_index:
        text = _LEADING_INDEX_RE.sub("", text)

    tech_match = _TECH_TRUNCATE_RE.search(text)
    upper_web_match = _UPPER_WEB_RE.search(text)
    earliest_tech: re.Match[str] | None = None
    for candidate_match in (tech_match, upper_web_match):
        if candidate_match is not None and (
            earliest_tech is None or candidate_match.start() < earliest_tech.start()
        ):
            earliest_tech = candidate_match

    if earliest_tech is not None:
        if text[: earliest_tech.start()].strip(" ._-"):
            text = text[: earliest_tech.start()]
        elif empty_if_starts_with_tech:
            return ""

    text = text.strip()
    if " " not in text and "." in text:
        text = text.replace(".", " ")
    else:
        text = re.sub(r"\.{2,}", " ", text)
        text = text.strip(".")

    text = re.sub(r"\s*[-–:|]+\s*$", "", text)
    text = re.sub(r"^\s*[-–:|]+\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_episode_title(after_ep_marker: str) -> str:
    """Extract normalized TV episode title suffix while returning '' for tech-only tails."""
    frag = after_ep_marker.strip(" ._-")
    if not frag:
        return ""
    frag = _LEADING_YEAR_RE.sub("", frag).strip(" ._-")
    if not frag:
        return ""
    cleaned = _clean_title_fragment(
        frag,
        strip_leading_index=False,
        empty_if_starts_with_tech=True,
    )
    if not cleaned:
        return ""
    cleaned = _TRAILING_SEGMENT_SUFFIX_RE.sub("", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_media_query(media_path: Path) -> MediaQuery:
    """Parse movie or TV episode metadata, source tags, and cut tags from a media path."""
    raw_stem = media_path.stem
    spaced_stem = raw_stem.replace("_", " ")
    raw_tokens = frozenset(re.findall(r"[a-z0-9]+", raw_stem.lower()))
    cut_tags = _extract_cut_tags(spaced_stem)

    parent_season, dir_name = _parse_parent_context(media_path)
    is_tv, season, episode, episode_end, prefix, ep_tail, after_ep = _extract_episode_info(
        spaced_stem, parent_season
    )
    episode_title = _extract_episode_title(after_ep) if is_tv else ""

    year, pre_year_text, year_tail = _extract_year(prefix)
    if year is None and ep_tail:
        year, _, year_tail = _extract_year(ep_tail)

    source_tail = ep_tail or year_tail
    source_tags = _extract_source_tags(spaced_stem, tail_text=source_tail)

    title = _clean_title_fragment(pre_year_text, strip_leading_index=not is_tv)
    is_generic_stem = title.lower() in _GENERIC_STEMS if title else True

    if (not title or is_generic_stem) and dir_name:
        dir_spaced = dir_name.replace("_", " ")
        dir_year, dir_pre_year, _ = _extract_year(dir_spaced)
        if year is None and dir_year is not None:
            year = dir_year
        dir_title = _clean_title_fragment(dir_pre_year, strip_leading_index=False)
        if dir_title:
            title = dir_title

    if not title and ep_tail:
        fallback_tail = re.sub(r"^[\s._-]*", "", ep_tail)
        fallback_tail = _SXXEXX_RE.sub("", fallback_tail, count=1)
        fallback_tail = _NXNN_RE.sub("", fallback_tail, count=1)
        fallback_title = _clean_title_fragment(fallback_tail, strip_leading_index=False)
        if fallback_title:
            title = fallback_title

    return MediaQuery(
        title=title,
        year=year,
        season=season,
        episode=episode,
        episode_end=episode_end,
        episode_title=episode_title,
        is_tv=is_tv,
        source_tags=source_tags,
        cut_tags=cut_tags,
        raw_tokens=raw_tokens,
    )


def _as_optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"-?\d+", stripped):
            return int(stripped)
    return None


def _as_float(value: Any, *, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _extract_file_id(attributes: dict[str, Any]) -> str | None:
    files = attributes.get("files")
    if not isinstance(files, list):
        return None
    for entry in files:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("file_id")
        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            return str(raw_id)
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip()
    return None


def _normalize_for_match(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _safe_release_path(release: str) -> Path:
    sanitized = release.replace("/", " ").replace("\\", " ")
    return Path(f"{sanitized}.srt")


def _collect_candidate_titles(feature_details: dict[str, Any], release: str) -> list[str]:
    titles: list[str] = []
    for key in ("parent_title", "movie_name", "title"):
        raw_val = feature_details.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            cleaned = raw_val.strip()
            titles.append(cleaned)
            quoted = re.match(r'^"([^"]+)"', cleaned)
            if quoted is not None and quoted.group(1).strip():
                titles.append(quoted.group(1).strip())

    if release:
        parsed_release = parse_media_query(_safe_release_path(release))
        if parsed_release.title:
            titles.append(parsed_release.title)
        titles.append(release)

    return titles


def _normalize_episode_tokens(text: str) -> tuple[str, frozenset[str]]:
    """Normalize episode title into comparable string and non-filler word set."""
    all_words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [w for w in all_words if w not in _EPISODE_FILLER_TOKENS]
    tokens = filtered or all_words
    return " ".join(tokens), frozenset(tokens)


def _episode_title_similarity(title_a: str, title_b: str) -> float:
    """Compute fuzzy episode-title similarity in [0.0, 1.0] tolerating typos & pairs."""
    norm_a, set_a = _normalize_episode_tokens(title_a)
    norm_b, set_b = _normalize_episode_tokens(title_b)
    if not norm_a or not norm_b:
        return 0.0
    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    overlap = len(set_a & set_b) / max(1, min(len(set_a), len(set_b)))
    return max(seq_ratio, overlap)


def _episodes_disjoint(
    q_start: int,
    q_end: int | None,
    c_start: int,
    c_end: int | None,
) -> bool:
    q_hi = max(q_start, q_end if q_end is not None else q_start)
    c_hi = max(c_start, c_end if c_end is not None else c_start)
    return q_hi < c_start or c_hi < q_start


def score_candidate(
    raw_item: dict[str, Any],
    query: MediaQuery,
    *,
    prefer_non_sdh: bool = True,
    episode_title_min_similarity: float = 0.35,
) -> SubtitleCandidate | None:
    """Validate and score a single OpenSubtitles /subtitles JSON entry."""
    attrs = raw_item.get("attributes")
    if not isinstance(attrs, dict):
        return None

    if attrs.get("ai_translated") or attrs.get("machine_translated"):
        return None

    file_id = _extract_file_id(attrs)
    if file_id is None:
        return None

    raw_fd = attrs.get("feature_details")
    feature_details: dict[str, Any] = raw_fd if isinstance(raw_fd, dict) else {}

    cand_season = _as_optional_int(feature_details.get("season_number"))
    cand_episode = _as_optional_int(feature_details.get("episode_number"))

    if query.is_tv:
        if query.season is not None and cand_season is not None and cand_season != query.season:
            return None
        if query.episode is not None and cand_episode is not None and cand_episode != query.episode:
            return None

    release = str(attrs.get("release") or "").strip()
    language = str(attrs.get("language") or "").strip().lower()
    fps = _as_float(attrs.get("fps"), default=0.0)
    download_count = max(0, _as_optional_int(attrs.get("download_count")) or 0)
    from_trusted = bool(attrs.get("from_trusted"))
    hearing_impaired = bool(attrs.get("hearing_impaired"))
    moviehash_match = bool(attrs.get("moviehash_match"))

    score = 0.0
    if moviehash_match:
        score += 60.0

    norm_query_title = _normalize_for_match(query.title)
    if norm_query_title:
        cand_titles = _collect_candidate_titles(feature_details, release)
        best_ratio = max(
            (
                SequenceMatcher(None, norm_query_title, _normalize_for_match(cand)).ratio()
                for cand in cand_titles
                if _normalize_for_match(cand)
            ),
            default=0.0,
        )
        score += best_ratio * 30.0

    parsed_release = (
        parse_media_query(_safe_release_path(release)) if release else MediaQuery(title="")
    )

    cand_year = _as_optional_int(feature_details.get("year"))
    if cand_year is None:
        cand_year = parsed_release.year

    if query.year is not None and cand_year is not None:
        if cand_year == query.year:
            score += 15.0
        elif abs(cand_year - query.year) > 1:
            score -= 25.0

    eff_season = cand_season if cand_season is not None else parsed_release.season
    eff_episode = cand_episode if cand_episode is not None else parsed_release.episode
    if (
        query.is_tv
        and query.season is not None
        and query.episode is not None
        and eff_season == query.season
        and eff_episode == query.episode
    ):
        score += 20.0

    if query.is_tv and not moviehash_match:
        if parsed_release.is_tv:
            if (
                parsed_release.season is not None
                and query.season is not None
                and parsed_release.season != query.season
            ):
                score -= 45.0
            if (
                parsed_release.episode is not None
                and query.episode is not None
                and _episodes_disjoint(
                    query.episode,
                    query.episode_end,
                    parsed_release.episode,
                    parsed_release.episode_end,
                )
            ):
                score -= 45.0

        if parsed_release.episode_title:
            ref_ep = query.episode_title
            if not ref_ep:
                fd_title = str(feature_details.get("title") or "").strip()
                if fd_title and _normalize_for_match(fd_title) != norm_query_title:
                    ref_ep = fd_title
            if ref_ep:
                norm_ref, _ = _normalize_episode_tokens(ref_ep)
                norm_cand, _ = _normalize_episode_tokens(parsed_release.episode_title)
                if len(norm_ref) >= 3 and len(norm_cand) >= 3:
                    ep_sim = _episode_title_similarity(ref_ep, parsed_release.episode_title)
                    if ep_sim >= max(0.55, episode_title_min_similarity):
                        score += 15.0
                    elif ep_sim < episode_title_min_similarity:
                        score -= 75.0

    cand_source_tags = parsed_release.source_tags
    if query.source_tags & cand_source_tags:
        score += 10.0

    cut_search_parts = [release]
    for key in ("title", "movie_name"):
        val = feature_details.get(key)
        if isinstance(val, str) and val:
            cut_search_parts.append(val)
    cand_cut_tags = _extract_cut_tags(" ".join(cut_search_parts))

    if query.cut_tags:
        if query.cut_tags & cand_cut_tags:
            score += 12.0
        elif cand_cut_tags:
            score -= 10.0

    if from_trusted:
        score += 8.0

    if prefer_non_sdh and not hearing_impaired:
        score += 12.0

    score += min(15.0, math.log10(download_count + 1) * 4.0)

    return SubtitleCandidate(
        provider="opensubtitles",
        file_id=file_id,
        release=release,
        language=language,
        fps=fps,
        download_count=download_count,
        from_trusted=from_trusted,
        hearing_impaired=hearing_impaired,
        moviehash_match=moviehash_match,
        score=score,
    )


def strip_subtitle_ads(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Drop watermark/promo subtitle cues and re-index remaining cues 1..N."""
    kept: list[SubtitleCue] = []
    for cue in cues:
        collapsed = " ".join(cue.text.split())
        if _AD_CUE_RE.search(collapsed):
            continue
        kept.append(
            SubtitleCue(
                index=len(kept) + 1,
                start_sec=cue.start_sec,
                end_sec=cue.end_sec,
                text=cue.text,
            )
        )
    return kept


def _normalize_base_url(raw_base_url: str, fallback_api_url: str) -> str:
    cleaned = raw_base_url.strip().rstrip("/")
    if not cleaned:
        return fallback_api_url.rstrip("/")

    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"

    parts = urlsplit(cleaned)
    if parts.path in ("", "/"):
        return f"{cleaned}/api/v1"
    return cleaned


def _extract_remaining_downloads(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None

    containers: list[dict[str, Any]] = [payload]
    for nested_key in ("user", "data"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            containers.append(nested)

    for container in containers:
        rem = _as_optional_int(container.get("remaining_downloads"))
        if rem is not None:
            return rem

    for container in containers:
        allowed = _as_optional_int(container.get("allowed_downloads"))
        used = _as_optional_int(container.get("downloads_count"))
        if allowed is not None and used is not None:
            return max(0, allowed - used)

    return None


class OpenSubtitlesClient:
    """Synchronous OpenSubtitles REST v1 client with quota tracking."""

    def __init__(self, config: Config, client: httpx.Client | None = None) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                timeout=config.opensubtitles.timeout_sec,
                follow_redirects=True,
            )
        )
        self._base_url = config.opensubtitles.api_url.rstrip("/")
        self._token: str | None = None
        self._remaining_downloads: int | None = None

    def __enter__(self) -> OpenSubtitlesClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def remaining_downloads(self) -> int | None:
        """Latest known remaining daily download quota, or None if unknown."""
        return self._remaining_downloads

    @remaining_downloads.setter
    def remaining_downloads(self, value: int | None) -> None:
        self._remaining_downloads = value

    def has_quota_for_upgrade(self, *, reserve: int | None = None) -> bool:
        """Return True if known remaining quota stays above reserve after one download."""
        effective_reserve = (
            self._config.opensubtitles.quota_reserve if reserve is None else reserve
        )
        if self._remaining_downloads is None:
            return True
        return self._remaining_downloads > effective_reserve

    def _base_headers(self) -> dict[str, str]:
        return {
            "Api-Key": self._config.opensubtitles.api_key,
            "User-Agent": self._config.opensubtitles.user_agent,
            "Accept": "application/json",
        }

    def _auth_headers(self) -> dict[str, str]:
        headers = self._base_headers()
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def login(self) -> None:
        """Authenticate with OpenSubtitles REST v1, store Bearer token and quota."""
        cfg = self._config.opensubtitles
        if not cfg.api_key.strip() or not cfg.username.strip() or not cfg.password:
            raise ValueError("OpenSubtitles api_key, username, and password must be configured")

        login_url = f"{cfg.api_url.rstrip('/')}/login"
        response = self._client.post(
            login_url,
            headers=self._base_headers(),
            json={"username": cfg.username, "password": cfg.password},
            timeout=cfg.timeout_sec,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("OpenSubtitles login response must be a JSON object")

        token = payload.get("token")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("OpenSubtitles login response missing Bearer token")

        self._token = token.strip()
        raw_base = payload.get("base_url")
        if isinstance(raw_base, str) and raw_base.strip():
            self._base_url = _normalize_base_url(raw_base, cfg.api_url)
        else:
            self._base_url = cfg.api_url.rstrip("/")

        remaining = _extract_remaining_downloads(payload)
        if remaining is not None:
            self._remaining_downloads = remaining
            return

        try:
            info_resp = self._client.get(
                f"{self._base_url}/infos/user",
                headers=self._auth_headers(),
                timeout=cfg.timeout_sec,
            )
            info_resp.raise_for_status()
            self._remaining_downloads = _extract_remaining_downloads(info_resp.json())
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Failed to query OpenSubtitles user quota info: %s", exc)

    def logout(self) -> None:
        """Best-effort logout clearing the active Bearer token."""
        if self._token is None:
            return
        try:
            self._client.delete(
                f"{self._base_url}/logout",
                headers=self._auth_headers(),
                timeout=self._config.opensubtitles.timeout_sec,
            )
        except httpx.HTTPError as exc:
            logger.debug("Ignoring OpenSubtitles logout error: %s", exc)
        finally:
            self._token = None

    def close(self) -> None:
        """Best-effort logout and HTTP client cleanup without raising."""
        try:
            self.logout()
        except Exception as exc:
            logger.debug("Ignoring OpenSubtitles close logout error: %s", exc)
        if self._owns_client:
            self._client.close()

    def search(
        self,
        media_path: Path,
        *,
        language: str | None = None,
        moviehash: str | None = None,
    ) -> tuple[str | None, list[SubtitleCandidate]]:
        """Search OpenSubtitles and return (moviehash, score-ranked candidates)."""
        if self._token is None:
            self.login()

        cfg = self._config.opensubtitles
        target_lang = (language or self._config.subtitles.language).strip().lower()
        query = parse_media_query(media_path)

        resolved_hash = moviehash
        if resolved_hash is None:
            try:
                resolved_hash = compute_opensubtitles_hash(media_path)
            except (OSError, ValueError):
                resolved_hash = None

        params: dict[str, str | int] = {
            "languages": target_lang,
            "ai_translated": "exclude",
            "machine_translated": "exclude",
            "hearing_impaired": cfg.hearing_impaired,
        }
        if query.title:
            params["query"] = query.title
        if resolved_hash:
            params["moviehash"] = resolved_hash
        if query.year is not None:
            params["year"] = query.year
        if query.is_tv:
            if query.season is not None:
                params["season_number"] = query.season
            if query.episode is not None:
                params["episode_number"] = query.episode

        response = self._client.get(
            f"{self._base_url}/subtitles",
            params=params,
            headers=self._auth_headers(),
            timeout=cfg.timeout_sec,
        )
        response.raise_for_status()
        payload = response.json()
        raw_items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(raw_items, list):
            return resolved_hash, []

        prefer_non_sdh = cfg.hearing_impaired != "only"
        candidates: list[SubtitleCandidate] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            scored = score_candidate(
                item,
                query,
                prefer_non_sdh=prefer_non_sdh,
                episode_title_min_similarity=cfg.episode_title_min_similarity,
            )
            if scored is not None:
                candidates.append(scored)

        candidates.sort(
            key=lambda c: (c.score, c.moviehash_match, c.from_trusted, c.download_count),
            reverse=True,
        )
        return resolved_hash, candidates

    def download_srt(
        self,
        file_id: str,
        *,
        reserve: int | None = None,
    ) -> tuple[bytes, int | None]:
        """Request an OpenSubtitles download link and fetch raw SRT bytes."""
        effective_reserve = 0 if reserve is None else reserve
        if (
            self._remaining_downloads is not None
            and self._remaining_downloads <= effective_reserve
        ):
            raise QuotaExhaustedError(
                f"OpenSubtitles quota ({self._remaining_downloads}) at or below "
                f"reserve ({effective_reserve})",
                remaining=self._remaining_downloads,
            )

        if self._token is None:
            self.login()
            if (
                self._remaining_downloads is not None
                and self._remaining_downloads <= effective_reserve
            ):
                raise QuotaExhaustedError(
                    f"OpenSubtitles quota ({self._remaining_downloads}) at or below "
                    f"reserve ({effective_reserve})",
                    remaining=self._remaining_downloads,
                )

        cfg = self._config.opensubtitles
        numeric_file_id = int(file_id)
        response = self._client.post(
            f"{self._base_url}/download",
            headers=self._auth_headers(),
            json={"file_id": numeric_file_id},
            timeout=cfg.timeout_sec,
        )

        if response.status_code in (406, 429):
            rem = self._remaining_downloads
            try:
                err_payload = response.json()
            except ValueError:
                err_payload = None
            if isinstance(err_payload, dict):
                parsed_rem = _as_optional_int(err_payload.get("remaining"))
                if parsed_rem is not None:
                    rem = parsed_rem
                    self.remaining_downloads = parsed_rem
            raise QuotaExhaustedError(
                f"OpenSubtitles download rejected with HTTP {response.status_code}",
                remaining=rem,
            )

        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("OpenSubtitles download response must be a JSON object")

        parsed_rem = _as_optional_int(payload.get("remaining"))
        if parsed_rem is not None:
            self.remaining_downloads = parsed_rem

        link = payload.get("link")
        if not isinstance(link, str) or not link.strip():
            if self.remaining_downloads is not None and self.remaining_downloads <= 0:
                raise QuotaExhaustedError(
                    "OpenSubtitles download quota exhausted (remaining=0, no link)",
                    remaining=self.remaining_downloads,
                )
            raise ValueError("OpenSubtitles download response missing 'link'")

        dl_response = self._client.get(
            link.strip(),
            headers={"User-Agent": cfg.user_agent},
            timeout=cfg.timeout_sec,
        )
        dl_response.raise_for_status()
        return dl_response.content, self.remaining_downloads


__all__ = [
    "MediaQuery",
    "OpenSubtitlesClient",
    "QuotaExhaustedError",
    "compute_opensubtitles_hash",
    "is_skip_extra_filename",
    "parse_media_query",
    "score_candidate",
    "strip_subtitle_ads",
]
