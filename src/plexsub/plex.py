"""Plex Media Server adapter for library enumeration, path mapping, and stream checks."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from plexsub.config import Config
from plexsub.models import MediaItem

# Lazily populated in PlexClient.server to avoid importing plexapi on lightweight CLI runs.
PlexServer: Any = None

logger = logging.getLogger(__name__)

# ISO 639-1 <-> ISO 639-2/B/T language code groups; first entry is the canonical key.
_ISO_639_GROUPS: tuple[tuple[str, ...], ...] = (
    ("aa", "aar"),
    ("ab", "abk"),
    ("ae", "ave"),
    ("af", "afr"),
    ("ak", "aka"),
    ("am", "amh"),
    ("an", "arg"),
    ("ar", "ara"),
    ("as", "asm"),
    ("av", "ava"),
    ("ay", "aym"),
    ("az", "aze"),
    ("ba", "bak"),
    ("be", "bel"),
    ("bg", "bul"),
    ("bh", "bih"),
    ("bi", "bis"),
    ("bm", "bam"),
    ("bn", "ben"),
    ("bo", "tib", "bod"),
    ("br", "bre"),
    ("bs", "bos"),
    ("ca", "cat"),
    ("ce", "che"),
    ("ch", "cha"),
    ("co", "cos"),
    ("cr", "cre"),
    ("cs", "cze", "ces"),
    ("cu", "chu"),
    ("cv", "chv"),
    ("cy", "wel", "cym"),
    ("da", "dan"),
    ("de", "ger", "deu"),
    ("dv", "div"),
    ("dz", "dzo"),
    ("ee", "ewe"),
    ("el", "gre", "ell"),
    ("en", "eng"),
    ("eo", "epo"),
    ("es", "spa"),
    ("et", "est"),
    ("eu", "baq", "eus"),
    ("fa", "per", "fas"),
    ("ff", "ful"),
    ("fi", "fin"),
    ("fj", "fij"),
    ("fo", "fao"),
    ("fr", "fre", "fra"),
    ("fy", "fry"),
    ("ga", "gle"),
    ("gd", "gla"),
    ("gl", "glg"),
    ("gn", "grn"),
    ("gu", "guj"),
    ("gv", "glv"),
    ("ha", "hau"),
    ("he", "heb", "iw"),
    ("hi", "hin"),
    ("ho", "hmo"),
    ("hr", "hrv", "scr"),
    ("ht", "hat"),
    ("hu", "hun"),
    ("hy", "arm", "hye"),
    ("hz", "her"),
    ("ia", "ina"),
    ("id", "ind", "in"),
    ("ie", "ile"),
    ("ig", "ibo"),
    ("ii", "iii"),
    ("ik", "ipk"),
    ("io", "ido"),
    ("is", "ice", "isl"),
    ("it", "ita"),
    ("iu", "iku"),
    ("ja", "jpn"),
    ("jv", "jav"),
    ("ka", "geo", "kat"),
    ("kg", "kon"),
    ("ki", "kik"),
    ("kj", "kua"),
    ("kk", "kaz"),
    ("kl", "kal"),
    ("km", "khm"),
    ("kn", "kan"),
    ("ko", "kor"),
    ("kr", "kau"),
    ("ks", "kas"),
    ("ku", "kur"),
    ("kv", "kom"),
    ("kw", "cor"),
    ("ky", "kir"),
    ("la", "lat"),
    ("lb", "ltz"),
    ("lg", "lug"),
    ("li", "lim"),
    ("ln", "lin"),
    ("lo", "lao"),
    ("lt", "lit"),
    ("lu", "lub"),
    ("lv", "lav"),
    ("mg", "mlg"),
    ("mh", "mah"),
    ("mi", "mao", "mri"),
    ("mk", "mac", "mkd"),
    ("ml", "mal"),
    ("mn", "mon"),
    ("mr", "mar"),
    ("ms", "may", "msa"),
    ("mt", "mlt"),
    ("my", "bur", "mya"),
    ("na", "nau"),
    ("nb", "nob"),
    ("nd", "nde"),
    ("ne", "nep"),
    ("ng", "ndo"),
    ("nl", "dut", "nld"),
    ("nn", "nno"),
    ("no", "nor"),
    ("nr", "nbl"),
    ("nv", "nav"),
    ("ny", "nya"),
    ("oc", "oci"),
    ("oj", "oji"),
    ("om", "orm"),
    ("or", "ori"),
    ("os", "oss"),
    ("pa", "pan"),
    ("pi", "pli"),
    ("pl", "pol"),
    ("ps", "pus"),
    ("pt", "por"),
    ("qu", "que"),
    ("rm", "roh"),
    ("rn", "run"),
    ("ro", "rum", "ron"),
    ("ru", "rus"),
    ("rw", "kin"),
    ("sa", "san"),
    ("sc", "srd"),
    ("sd", "snd"),
    ("se", "sme"),
    ("sg", "sag"),
    ("si", "sin"),
    ("sk", "slo", "slk"),
    ("sl", "slv"),
    ("sm", "smo"),
    ("sn", "sna"),
    ("so", "som"),
    ("sq", "alb", "sqi"),
    ("sr", "srp", "scc"),
    ("ss", "ssw"),
    ("st", "sot"),
    ("su", "sun"),
    ("sv", "swe"),
    ("sw", "swa"),
    ("ta", "tam"),
    ("te", "tel"),
    ("tg", "tgk"),
    ("th", "tha"),
    ("ti", "tir"),
    ("tk", "tuk"),
    ("tl", "tgl"),
    ("tn", "tsn"),
    ("to", "ton"),
    ("tr", "tur"),
    ("ts", "tso"),
    ("tt", "tat"),
    ("tw", "twi"),
    ("ty", "tah"),
    ("ug", "uig"),
    ("uk", "ukr"),
    ("ur", "urd"),
    ("uz", "uzb"),
    ("ve", "ven"),
    ("vi", "vie"),
    ("vo", "vol"),
    ("wa", "wln"),
    ("wo", "wol"),
    ("xh", "xho"),
    ("yi", "yid", "ji"),
    ("yo", "yor"),
    ("za", "zha"),
    ("zh", "chi", "zho"),
    ("zu", "zul"),
)

_LANGUAGE_NAMES: dict[str, str] = {
    "arabic": "ar",
    "bulgarian": "bg",
    "catalan": "ca",
    "chinese": "zh",
    "croatian": "hr",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "estonian": "et",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "hungarian": "hu",
    "icelandic": "is",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "latvian": "lv",
    "lithuanian": "lt",
    "malay": "ms",
    "norwegian": "no",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "serbian": "sr",
    "slovak": "sk",
    "slovenian": "sl",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    alias: group[0] for group in _ISO_639_GROUPS for alias in group
} | _LANGUAGE_NAMES


def normalize_language(code: str) -> str:
    """Normalize a language tag or ISO 639-1/2 code to its canonical key."""
    cleaned = code.strip().lower().replace("_", "-")
    if not cleaned:
        return ""
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    primary = cleaned.split("-", 1)[0]
    return _LANGUAGE_ALIASES.get(primary, primary)


def _stream_matches_language(stream: Any, target_canonical: str) -> bool:
    if not target_canonical:
        return False
    for attr in ("languageCode", "languageTag", "language"):
        value = getattr(stream, attr, None)
        if isinstance(value, str) and normalize_language(value) == target_canonical:
            return True
    return False


def _is_forced_stream(stream: Any) -> bool:
    value = getattr(stream, "forced", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _get_streams(part: Any, method_name: str) -> list[Any]:
    attr = getattr(part, method_name, None)
    if callable(attr):
        result = attr()
        return list(result) if result is not None else []
    if isinstance(attr, (list, tuple)):
        return list(attr)
    return []


def _to_epoch(value: Any) -> int:
    if isinstance(value, datetime):
        return int(value.timestamp())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return 0


def _normalize_slashes(raw: str) -> str:
    slash = raw.replace("\\", "/")
    if slash.startswith("//"):
        return "//" + re.sub(r"/+", "/", slash[2:])
    return re.sub(r"/+", "/", slash)


def _is_root_prefix(norm_path: str) -> bool:
    return norm_path == "/" or (
        len(norm_path) == 3 and norm_path[0].isalpha() and norm_path[1:] == ":/"
    )


def _is_windows_style_path(raw: str, norm_path: str) -> bool:
    return "\\" in raw or (
        len(norm_path) >= 2 and norm_path[0].isalpha() and norm_path[1] == ":"
    )


class PlexClient:
    """Adapter around PlexServer for library scanning, resolving keys, and sidecars."""

    def __init__(self, config: Config, server: Any | None = None) -> None:
        self._config = config
        self._server: Any | None = server

    @property
    def server(self) -> Any:
        """Return the active PlexServer instance, connecting lazily on first use."""
        if self._server is None:
            global PlexServer
            if PlexServer is None:
                from plexapi.server import PlexServer as _PlexServer

                PlexServer = _PlexServer
            self._server = PlexServer(
                self._config.plex.url, self._config.plex.token
            )
        return self._server

    def map_path(self, plex_path: str) -> Path:
        """Map a Plex-reported path using the longest matching path_map prefix."""
        norm_plex = _normalize_slashes(plex_path)
        best_score = -1
        best_target = ""
        best_remainder = ""

        for src_prefix, target_prefix in self._config.plex.path_map.items():
            norm_src = _normalize_slashes(src_prefix)
            if not norm_src:
                continue
            is_root = _is_root_prefix(norm_src)
            if not is_root:
                norm_src = norm_src.rstrip("/")

            case_insensitive = _is_windows_style_path(
                src_prefix, norm_src
            ) or _is_windows_style_path(plex_path, norm_plex)
            cmp_plex = norm_plex.lower() if case_insensitive else norm_plex
            cmp_src = norm_src.lower() if case_insensitive else norm_src

            matched = False
            remainder = ""
            if is_root:
                if cmp_plex.startswith(cmp_src):
                    matched = True
                    remainder = norm_plex[len(norm_src) :]
            elif cmp_plex == cmp_src or cmp_plex.startswith(cmp_src + "/"):
                matched = True
                remainder = norm_plex[len(norm_src) :].lstrip("/")

            if matched and len(norm_src) > best_score:
                best_score = len(norm_src)
                best_target = target_prefix
                best_remainder = remainder

        if best_score < 0:
            return Path(plex_path)

        rel_parts = [part for part in best_remainder.split("/") if part]
        return Path(best_target).joinpath(*rel_parts)

    def has_embedded_target_sub(
        self,
        part: Any,
        language: str | None = None,
        ignore_forced: bool | None = None,
    ) -> bool:
        """Return True if part has a non-ignored embedded subtitle stream in target language."""
        lang = self._config.subtitles.language if language is None else language
        skip_forced = (
            self._config.subtitles.ignore_forced_embedded
            if ignore_forced is None
            else ignore_forced
        )
        target = normalize_language(lang)
        for stream in _get_streams(part, "subtitleStreams"):
            if skip_forced and _is_forced_stream(stream):
                continue
            if _stream_matches_language(stream, target):
                return True
        return False

    def audio_stream_index(self, part: Any, language: str | None = None) -> int:
        """Return 0-based index among part.audioStreams() matching target language, else 0."""
        lang = self._config.subtitles.language if language is None else language
        target = normalize_language(lang)
        for idx, stream in enumerate(_get_streams(part, "audioStreams")):
            if _stream_matches_language(stream, target):
                return idx
        return 0

    def check_sidecar_exists(
        self,
        media_path: Path,
        language: str | None = None,
        naming_suffix: str | None = None,
    ) -> Path | None:
        """Return an existing sidecar subtitle path for media_path, or None."""
        lang = self._config.subtitles.language if language is None else language
        suffix_template = (
            self._config.subtitles.naming_suffix
            if naming_suffix is None
            else naming_suffix
        )
        rendered_suffix = suffix_template.replace("{lang}", lang).lstrip(".")
        raw_suffixes = [
            rendered_suffix,
            f"{lang}.srt".lstrip("."),
            f"{lang}.default.srt".lstrip("."),
            "srt",
        ]
        seen: set[str] = set()
        for suffix in raw_suffixes:
            if not suffix or suffix in seen:
                continue
            seen.add(suffix)
            candidate = media_path.with_name(f"{media_path.stem}.{suffix}")
            if candidate.is_file():
                return candidate

        parent = media_path.parent
        target_canon = normalize_language(lang)
        if not target_canon:
            return None

        stem_prefix = f"{media_path.stem}."
        stem_prefix_lower = stem_prefix.lower()
        try:
            with os.scandir(parent) as entries:
                srt_entries = [
                    entry
                    for entry in entries
                    if entry.is_file()
                    and len(entry.name) > 4
                    and entry.name.lower().endswith(".srt")
                    and entry.name.lower().startswith(stem_prefix_lower)
                ]
        except OSError:
            return None

        srt_entries.sort(key=lambda e: e.name.lower())
        for entry in srt_entries:
            remainder = entry.name[len(stem_prefix) : -4]
            if not remainder:
                continue
            tokens = [tok for tok in remainder.split(".") if tok]
            if not tokens:
                continue
            if self._config.subtitles.ignore_forced_embedded and any(
                tok.lower() == "forced" for tok in tokens
            ):
                continue
            if normalize_language(tokens[0]) == target_canon:
                return Path(entry.path)
        return None

    def iter_library_items(
        self, library_name: str, added_after: int | None = None
    ) -> list[MediaItem]:
        """Enumerate movies or episodes in a Plex library section."""
        section = self.server.library.section(library_name)
        section_type_raw = getattr(section, "type", None) or getattr(
            section, "TYPE", None
        )
        section_type = (
            section_type_raw.lower() if isinstance(section_type_raw, str) else ""
        )

        if section_type == "movie":
            raw_items = list(section.all())
            default_media_type = "movie"
        elif section_type == "show":
            search_episodes = getattr(section, "searchEpisodes", None)
            if callable(search_episodes):
                raw_items = list(search_episodes())
            else:
                raw_items = [ep for show in section.all() for ep in show.episodes()]
            default_media_type = "episode"
        else:
            logger.warning(
                "Unsupported Plex library section type %r for %r",
                section_type_raw,
                library_name,
            )
            return []

        items: list[MediaItem] = []
        for raw_item in raw_items:
            added_at = _to_epoch(getattr(raw_item, "addedAt", None))
            if added_after is not None and added_at <= added_after:
                continue
            media_item = self._build_media_item(
                raw_item,
                library_name=library_name,
                default_media_type=default_media_type,
            )
            if media_item is not None:
                items.append(media_item)
        return items

    def resolve_rating_key(self, rating_key: str) -> list[MediaItem]:
        """Fetch a ratingKey and expand show/season containers into leaf MediaItems."""
        item = self.server.fetchItem(int(rating_key))
        if item is None:
            return []

        raw_type = getattr(item, "type", None) or getattr(item, "TYPE", None)
        item_type = raw_type.lower() if isinstance(raw_type, str) else ""

        if item_type in {"movie", "episode"}:
            resolved = self._build_media_item(item, fallback_rating_key=rating_key)
            return [resolved] if resolved is not None else []

        if item_type in {"show", "season"}:
            parent_lib = getattr(item, "librarySectionTitle", None)
            fallback_lib = parent_lib if isinstance(parent_lib, str) else ""
            results: list[MediaItem] = []
            for episode in item.episodes():
                ep_lib = getattr(episode, "librarySectionTitle", None)
                resolved_lib = ep_lib if isinstance(ep_lib, str) else fallback_lib
                resolved = self._build_media_item(
                    episode,
                    library_name=resolved_lib,
                    default_media_type="episode",
                )
                if resolved is not None:
                    results.append(resolved)
            return results

        return []

    def refresh_item(self, rating_key: str) -> None:
        """Trigger Plex metadata refresh for the given ratingKey."""
        item = self.server.fetchItem(int(rating_key))
        item.refresh()

    def _first_media_part(self, item: Any) -> Any | None:
        media_list = getattr(item, "media", None)
        if media_list is None or isinstance(media_list, (str, bytes)):
            return None
        for media in media_list:
            parts = getattr(media, "parts", None)
            if parts is None or isinstance(parts, (str, bytes)):
                continue
            for part in parts:
                part_file = getattr(part, "file", None)
                if isinstance(part_file, str) and part_file.strip():
                    return part
        return None

    def _build_media_item(
        self,
        item: Any,
        *,
        library_name: str | None = None,
        fallback_rating_key: str = "",
        default_media_type: str = "",
    ) -> MediaItem | None:
        part = self._first_media_part(item)
        if part is None:
            logger.warning(
                "Skipping Plex item %r with no media file part",
                getattr(item, "ratingKey", fallback_rating_key),
            )
            return None

        plex_file_path = str(part.file)
        local_file_path = self.map_path(plex_file_path)

        local_size = 0
        file_mtime = 0
        try:
            stat_result = local_file_path.stat()
            local_size = int(stat_result.st_size)
            file_mtime = int(stat_result.st_mtime)
        except OSError:
            pass

        raw_part_size = getattr(part, "size", None)
        if (
            isinstance(raw_part_size, int)
            and not isinstance(raw_part_size, bool)
            and raw_part_size > 0
        ):
            file_size = raw_part_size
        else:
            file_size = local_size

        raw_rating_key = getattr(item, "ratingKey", None)
        if isinstance(raw_rating_key, (int, str)) and not isinstance(
            raw_rating_key, bool
        ):
            resolved_rating_key = str(raw_rating_key)
        else:
            resolved_rating_key = fallback_rating_key

        if library_name is not None:
            resolved_library = library_name
        else:
            raw_lib = getattr(item, "librarySectionTitle", None)
            resolved_library = raw_lib if isinstance(raw_lib, str) else ""

        raw_type = getattr(item, "type", None) or getattr(item, "TYPE", None)
        media_type = (
            raw_type.lower() if isinstance(raw_type, str) else default_media_type
        )

        raw_title = getattr(item, "title", None)
        title = raw_title if isinstance(raw_title, str) else ""

        return MediaItem(
            rating_key=resolved_rating_key,
            library_name=resolved_library,
            media_type=media_type,
            title=title,
            plex_file_path=plex_file_path,
            local_file_path=local_file_path,
            file_size=file_size,
            file_mtime=file_mtime,
            added_at=_to_epoch(getattr(item, "addedAt", None)),
            audio_stream_index=self.audio_stream_index(part),
            has_embedded_target_sub=self.has_embedded_target_sub(part),
        )


__all__ = ["PlexClient", "normalize_language"]
