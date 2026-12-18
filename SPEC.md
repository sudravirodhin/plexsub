# `plexsub` Technical Specification

## 1. Overview
`plexsub` is a local Python 3.11+ CLI and webhook service that generates sidecar `.srt` subtitles for Plex Media Server libraries using `faster-whisper` (CTranslate2) and an optional Ollama post-processing pass.

It supports two core ingestion workflows backed by a shared SQLite WAL job queue and single-concurrency GPU worker:
1. **Sync All (`plexsub sync --all`)**: Full library sweep with skip guards and watermark initialization.
2. **New Items Only**:
   - **Real-time (`plexsub serve`)**: Plex Pass `library.new` webhook receiver (`POST /webhook/plex`) with optional startup `--catchup`.
   - **Incremental (`plexsub sync --new`)**: Watermark-based (`addedAt > last_added_at`) polling pass for cron safety nets or offline recovery.

## 2. Dependencies (`pyproject.toml`)
- Package manager / build: `uv` + `hatchling` (PEP 621, `src/plexsub` layout).
- Runtime dependencies:
  - `typer>=0.12.0`
  - `rich>=13.7.0`
  - `pydantic>=2.7.0`
  - `PlexAPI>=4.18.3`
  - `faster-whisper>=1.2.1`
  - `fastapi>=0.115.0`
  - `uvicorn[standard]>=0.30.0`
  - `python-multipart>=0.0.9`
  - `httpx>=0.27.0`
- Dev dependencies:
  - `pytest>=8.2.0`
  - `pytest-asyncio>=0.23.0`
  - `ruff>=0.6.0`
  - `mypy>=1.11.0`
- Entrypoint: `plexsub = "plexsub.cli:app"`

## 3. Shared Data Contracts (`src/plexsub/models.py`)
All modules MUST depend on these exact types to guarantee parallel compatibility:

```python
from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

class JobStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"

@dataclass(frozen=True, slots=True)
class MediaItem:
    rating_key: str
    library_name: str
    media_type: str          # "movie" | "episode"
    title: str
    plex_file_path: str      # Raw path reported by Plex
    local_file_path: Path    # Mapped path on local filesystem
    file_size: int
    file_mtime: int
    added_at: int            # Unix epoch seconds
    audio_stream_index: int  # 0-based audio stream index matching target lang or 0
    has_embedded_target_sub: bool

@dataclass(frozen=True, slots=True)
class JobRecord:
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
    index: int               # 1-based SRT cue number
    start_sec: float
    end_sec: float
    text: str

@dataclass(frozen=True, slots=True)
class Watermark:
    library_name: str
    last_added_at: int
    last_run_at: int
```

## 4. Configuration Schema (`src/plexsub/config.py`)
Loaded via `tomllib` and validated with Pydantic v2 (`Config.load(path: Path)`). Supports env overrides `PLEXSUB_CONFIG`, `PLEXSUB_PLEX_TOKEN` (with fallback to shared `PLEX_TOKEN`), `PLEXSUB_WEBHOOK_SECRET`, `PLEXSUB_OPENSUBTITLES_API_KEY`, `PLEXSUB_OPENSUBTITLES_USERNAME`, and `PLEXSUB_OPENSUBTITLES_PASSWORD`.

```toml
[plex]
url = "http://127.0.0.1:32400"
token = "YOUR_X_PLEX_TOKEN"
libraries = ["Movies", "TV Shows"]

[plex.path_map]
"/data/movies" = "/mnt/media/movies"
"/data/tv" = "/mnt/media/tv"

[subtitles]
language = "en"
skip_if_embedded = true
ignore_forced_embedded = true
skip_if_sidecar_exists = true
extract_embedded = true
verify_existing_sync = true
sync_max_offset_sec = 0.75
sync_max_shift_sec = 15.0
sync_backup_replaced = true
naming_suffix = "{lang}.srt"
max_line_chars = 42
max_lines = 2

[asr]
backend = "faster-whisper"    # "faster-whisper" | "whisper-cpp"
model = "deepdml/faster-whisper-large-v3-turbo-ct2"
device = "cuda"
compute_type = "float16"
beam_size = 5
vad_filter = true
vad_min_silence_ms = 500
model_idle_unload_sec = 300
whisper_cpp_bin = ""
whisper_cpp_model = ""
whisper_cpp_threads = 8
whisper_cpp_gpu_device = ""
whisper_cpp_vad_model = ""

[ollama]
enabled = false
url = "http://127.0.0.1:11434"
model = "qwen2.5:14b"
mode = "cleanup"              # "cleanup" | "translate" | "auto"
target_language = "en"
batch_cues = 40
timeout_sec = 120.0
think = false
temperature = 0.2

[opensubtitles]
enabled = false
api_url = "https://api.opensubtitles.com/api/v1"
api_key = ""
username = ""
password = ""
user_agent = "plexsub v0.1.0"
daily_upgrade_limit = 18
quota_reserve = 2
miss_cooldown_days = 30
hearing_impaired = "include"  # "exclude" | "include" | "only"
min_candidate_score = 25.0
episode_title_min_similarity = 0.35
min_duration_sec = 180.0
strip_ads = true
alass_bin = ""
timeout_sec = 30.0

[webhook]
host = "0.0.0.0"
port = 9191
secret_query_key = ""

[storage]
db_path = "./plexsub.db"
```

## 5. SQLite Schema & Queue Semantics (`src/plexsub/db.py`)
- Connection opens with `PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000; PRAGMA synchronous = NORMAL;`.
- Thread-safe access via per-operation lock or short-lived transactions.
- `init_schema()` idempotently adds missing analysis/provider columns via `ALTER TABLE jobs ADD COLUMN ...` so existing databases migrate seamlessly.

```sql
CREATE TABLE IF NOT EXISTS jobs (
    rating_key          TEXT PRIMARY KEY,
    library_name        TEXT NOT NULL,
    media_type          TEXT NOT NULL,
    title               TEXT NOT NULL,
    file_path           TEXT NOT NULL,
    file_size           INTEGER NOT NULL,
    file_mtime          INTEGER NOT NULL,
    added_at            INTEGER NOT NULL,
    status              TEXT NOT NULL,
    skip_reason         TEXT,
    srt_path            TEXT,
    attempts            INTEGER NOT NULL DEFAULT 0,
    last_error          TEXT,
    updated_at          INTEGER NOT NULL,
    sub_source          TEXT,
    asr_risk_score      REAL,
    asr_risk_reason     TEXT,
    sync_confidence     REAL,
    sync_offset_sec     REAL,
    provider_name       TEXT,
    provider_file_id    TEXT,
    provider_hash       TEXT,
    provider_checked_at INTEGER,
    provider_status     TEXT,
    duration_sec        REAL,
    audio_language      TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_added ON jobs(status, added_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_upgrade ON jobs(sub_source, provider_status, asr_risk_score DESC);

CREATE TABLE IF NOT EXISTS watermarks (
    library_name    TEXT PRIMARY KEY,
    last_added_at   INTEGER NOT NULL,
    last_run_at     INTEGER NOT NULL
);
```

### Required `JobStore` Methods
- `init_schema() -> None`
- `reset_stale_processing() -> int`: Sets all `processing` rows back to `pending` on startup.
- `enqueue(item: MediaItem, force: bool = False) -> str`: Returns `"enqueued" | "upgraded" | "unchanged"`.
  - If `rating_key` does not exist: insert `pending`.
  - If `force=True`: reset to `pending`, clear `skip_reason`/`last_error`.
  - If existing is `pending` or `processing`: no-op (`"unchanged"`).
  - If existing is `done` or `skipped` AND `(file_path, file_size, file_mtime)` changed: update metadata and reset to `pending` (`"upgraded"`).
  - Otherwise: no-op (`"unchanged"`).
- `claim_next_pending() -> JobRecord | None`: Atomically selects highest `added_at DESC` row with `status='pending'`, marks `status='processing'`, increments `attempts`, updates `updated_at`.
- `mark_done(rating_key: str, srt_path: str) -> None`
- `mark_skipped(rating_key: str, reason: str) -> None`
- `mark_failed(rating_key: str, error: str) -> None`
- `requeue_failed(max_attempts: int | None = None) -> int`
- `update_analysis(rating_key: str, *, sub_source=None, asr_risk_score=None, asr_risk_reason=None, sync_confidence=None, sync_offset_sec=None, duration_sec=None, audio_language=None) -> None`
- `record_provider_result(rating_key: str, *, provider_name: str, provider_status: str, ...) -> None`
- `list_all_jobs() -> list[JobRecord]`
- `list_upgrade_candidates(*, cooldown_sec: int, now: int | None = None) -> list[JobRecord]`
- `get_source_summary() -> dict[str, int]`
- `get_watermark(library_name: str) -> Watermark | None`
- `set_watermark(library_name: str, last_added_at: int) -> None`
- `get_status_summary() -> dict[str, int]` and `list_recent_errors(limit: int = 20) -> list[JobRecord]`

## 6. Module Specifications

### 6.1 Plex Adapter (`src/plexsub/plex.py`)
Class `PlexClient(config: Config)`:
- `map_path(plex_path: str) -> Path`: Longest-prefix match against `config.plex.path_map`, preserving POSIX/Windows separators cleanly.
- `iter_library_items(library_name: str, added_after: int | None = None) -> list[MediaItem]`:
  - Movie sections: iterate movies.
  - Show sections: iterate episodes (`section.searchEpisodes()` or `show.episodes()`).
  - If `added_after` is set, filter `int(item.addedAt.timestamp()) > added_after`.
- `resolve_rating_key(rating_key: str) -> list[MediaItem]`:
  - Fetch via `server.fetchItem(int(rating_key))`.
  - Expand `show` or `season` containers into leaf episodes; return single-element list for `movie`/`episode`; return `[]` for unsupported types.
- **Stream inspection**:
  - `has_embedded_target_sub`: Check `part.subtitleStreams()` matching `config.subtitles.language` via ISO 639-1 <-> ISO 639-2/B/T mapping (e.g., `en` <-> `eng`, `es` <-> `spa`, `fr` <-> `fre`/`fra`, `ja` <-> `jpn`, `de` <-> `ger`/`deu`). Ignore tracks with `stream.forced == True` when `ignore_forced_embedded=True`.
  - `audio_stream_index`: 0-based index among `part.audioStreams()` matching `config.subtitles.language`, falling back to `0`.
- `check_sidecar_exists(media_path: Path, language: str, naming_suffix: str) -> Path | None`:
  - Returns existing path if any of `<stem>.<naming_suffix>`, `<stem>.<lang>.srt`, `<stem>.<lang>.default.srt`, or `<stem>.srt` exists.
- `refresh_item(rating_key: str) -> None`: Calls `fetchItem(int(rating_key)).refresh()`.

### 6.2 ASR & SRT Engine (`src/plexsub/transcribe.py`)
Class `Transcriber(config: Config)`:
- Lazy `WhisperModel` instantiation on first `transcribe()` call.
- `maybe_unload_idle(now: float | None = None) -> bool`: Unloads model (`self._model = None`, `gc.collect()`, and `torch.cuda.empty_cache()` if `torch` is installed) when idle `>= model_idle_unload_sec`.
- `unload() -> None`: Explicit immediate unload.
- `transcribe(media_path: Path, audio_stream_index: int = 0) -> list[SubtitleCue]`:
  - Extracts/decodes the target audio stream (16 kHz mono float32 PCM via PyAV `av.open()` so multi-track MKVs respect `audio_stream_index` without spawning external `ffmpeg`).
  - Runs `model.transcribe(..., language=config.subtitles.language, beam_size=config.asr.beam_size, vad_filter=config.asr.vad_filter, vad_parameters={"min_silence_duration_ms": config.asr.vad_min_silence_ms}, condition_on_previous_text=False)`.
- Pure helper functions:
  - `format_timestamp(seconds: float) -> str` -> `HH:MM:SS,mmm`
  - `wrap_subtitle_text(text: str, max_chars: int = 42, max_lines: int = 2) -> str`
  - `render_srt(cues: list[SubtitleCue], max_chars: int = 42, max_lines: int = 2) -> str`
  - `write_srt_atomic(target_path: Path, content: str) -> None`: Writes UTF-8 (no BOM) to `<target>.tmp`, calls `f.flush()` + `os.fsync(f.fileno())`, then `os.replace()`.

### 6.3 Ollama Post-Processor (`src/plexsub/postprocess.py`)
Class `OllamaPostProcessor(config: Config)`:
- `process(cues: list[SubtitleCue], *, source_language: str | None = None, fail_on_translate_error: bool = False) -> list[SubtitleCue]`:
  - If `not config.ollama.enabled` or `not cues`: return `cues` unchanged.
  - Resolves effective mode: `"cleanup"` or `"translate"` directly, or for `"auto"`, selects `"translate"` when `source_language` differs from `target_language` (excluding `"und"`) or when cues contain substantial non-Latin script for Latin targets, and otherwise `"cleanup"`.
  - Chunks cues into batches of `config.ollama.batch_cues`.
  - Sends JSON payload `[{"id": cue.index, "text": cue.text}, ...]` to `{url}/api/chat` with `format: "json"`, `stream: false`, `think`, and `options.temperature`.
  - Validates returned JSON contains the exact same set of integer `id`s with non-empty strings.
  - Preserves original `start_sec`/`end_sec` strictly. Bisects batches on JSON/validation errors. When `fail_on_translate_error=True` and effective mode is `"translate"`, raises `OllamaTranslationError` on HTTP failures or if zero cues succeed (`LocalScanner` / `SubtitleWorker` fail the job without writing untranslated subtitles); otherwise logs warnings and falls back to raw cues per failed batch.

### 6.4 Webhook Server (`src/plexsub/webhook.py`)
Function `create_app(config: Config, on_new_rating_key: Callable[[str, str], None]) -> FastAPI`:
- Endpoint `POST /webhook/plex`:
  - If `config.webhook.secret_query_key` is non-empty, require `?token=<secret>` (return HTTP `403` on mismatch).
  - Accept `multipart/form-data` with form field `payload: str` (ignore optional `thumb` file upload). Return HTTP `400` if `payload` is missing or invalid JSON.
  - Check `data.get("event") == "library.new"`.
  - Extract `library_title = data.get("Metadata", {}).get("librarySectionTitle")` and `rating_key = data.get("Metadata", {}).get("ratingKey")`.
  - If `library_title` is in `config.plex.libraries` and `rating_key` is present, schedule `on_new_rating_key(str(rating_key), str(library_title))` via FastAPI `BackgroundTasks` and return HTTP `200 {"status": "accepted", "rating_key": ...}`.
  - Non-matching events/libraries return HTTP `200 {"status": "ignored"}`.
- Endpoint `GET /health` -> HTTP `200 {"status": "ok"}`.

### 6.5 Worker & CLI (`src/plexsub/worker.py`, `src/plexsub/cli.py`)
- `SubtitleWorker`:
  - Single-concurrency loop consuming `JobStore.claim_next_pending()`.
  - Evaluates guards in order before invoking `Transcriber`:
    1. `local_file_path.exists()` -> if missing, `mark_failed("File not found on disk: ...")`.
    2. Sidecar check (unless `force=True`) -> `mark_skipped("sidecar_exists")`.
    3. Embedded track check (unless `force=True`) -> `mark_skipped("embedded_exists")`.
  - On transcription success: optional `OllamaPostProcessor.process()` -> `write_srt_atomic()` -> `plex.refresh_item()` -> `mark_done()`.
  - Supports `drain_once(limit: int | None = None)` for CLI `sync`/`retry` and background thread mode (`start()` / `stop()`) with idle model unloading for `serve`.
- `cli.py` commands:
  - `plexsub sync --all [--library NAME ...] [--dry-run] [--force] [--limit N] [--config PATH]`
  - `plexsub sync --new [--since DURATION_OR_ISO] [--library NAME ...] [--dry-run] [--force] [--limit N] [--config PATH]`
  - `plexsub serve [--catchup] [--host HOST] [--port PORT] [--config PATH]`
  - `plexsub retry [--max-attempts N] [--limit N] [--config PATH]`
  - `plexsub status [--errors N] [--config PATH]`
  - `plexsub scan ROOT_DIR [--extract-only] [--check-existing / --no-check-existing] [--asr / --no-asr] [--force] [--dry-run] [--limit N] [--config PATH]`
  - `plexsub translate TARGET_PATH [--model NAME] [--target-lang LANG] [--only-non-latin / --all-srts] [--dry-run] [--config PATH]`
  - `plexsub analyze ROOT_DIR [--asr-since EPOCH] [--force] [--config PATH]`
  - `plexsub upgrade ROOT_DIR [--max-downloads N] [--priority risk|movies|anime|series] [--dry-run] [--config PATH]`
  - Mutually exclusive validation: `sync` requires exactly one of `--all` or `--new`.

### 6.6 Local Scanner, OpenSubtitles & Auto-Sync (`src/plexsub/local.py`, `src/plexsub/opensubtitles.py`, `src/plexsub/sync.py`)
- **`opensubtitles.py`**: Computes 64-bit OpenSubtitles `moviehash`, parses TV/movie/anime filenames (`MediaQuery`), excludes AI/machine-translated results, ranks `SubtitleCandidate` results, tracks remaining daily download quota (stopping cleanly when `<= quota_reserve` or `--max-downloads` reached), downloads SRT bytes, and strips ad/watermark cues (`strip_subtitle_ads()`).
- **`sync.py`**: Computes heuristic SRT quality risk (`analyze_srt_quality()` -> `QualityReport`), aligns downloaded or drifted SRTs against existing Whisper SRTs or PyAV Silero VAD spans via `alass` (`sync_cues_with_alass()`, `build_vad_reference_cues()`), and verifies alignment/dialogue agreement against reference cues (`verify_cues_against_reference()`, `verify_windowed_cross_lingual_iou()`).
- **`local.py`**:
  - `LocalScanner.scan()` audio-verifies (and shifts/`alass`-aligns when needed) extracted embedded tracks, existing sidecars/`Subs/` SRTs, and OpenSubtitles downloads via `verify_srt_sync()` before committing them (never assuming any source is in-sync unless `--no-check-existing` is explicitly passed), falling back seamlessly to ASR on misses/rejections/quota exhaustion, and caches provenance (`sub_source`, `asr_risk_score`, `sync_confidence`, `sync_offset_sec`) in `JobStore`.
  - `SubtitleUpgrader.analyze_library()` caches `sub_source` and `QualityReport` risk scores across `JobStore`.
  - `SubtitleUpgrader.upgrade()` upgrades `sub_source = 'asr'` items incrementally within daily quota (`daily_upgrade_limit`, `quota_reserve`, `miss_cooldown_days`), backing up replaced ASR files to `.asr.bak` and refusing uncommitted mismatches.