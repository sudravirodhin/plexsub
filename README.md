# plexsub

Local Python 3.11+ CLI, Plex Pass webhook daemon, and OpenSubtitles + `alass` incremental upgrader for generating synced sidecar `.srt` subtitles using `faster-whisper` or `whisper.cpp` (with optional Ollama cleanup/translation).

## Features

- **Plex Pass Webhook + Polling (`serve`, `sync`)**: Dispatches new library additions from Plex webhooks and catches missed items via monotonic per-library watermarks.
- **Local Directory Scanner (`scan`)**: Discovers media files recursively, extracts embedded text subtitle tracks, verifies existing sidecar sync via windowed ASR spot-checks, promotes `./Subs/` SRTs, tries OpenSubtitles first when enabled, and falls back to local ASR.
- **Quota-Bounded OpenSubtitles + `alass` Upgrader (`analyze`, `upgrade`)**: Scores existing ASR subtitles for risk heuristics, enforces daily quota reserves + miss cooldowns, aligns candidate SRTs against local reference cues with `alass`, and verifies timing before swapping sidecars (creating `.asr.bak` backups).
- **Dual ASR Backends (`faster-whisper` & `whisper.cpp`)**: Supports CTranslate2 CUDA/CPU (`faster-whisper`) or Vulkan/CLI `whisper.cpp` paired with Python Silero VAD segmentation and lazy model idle unloading.
- **Optional Ollama Post-Processing (`translate`, pipeline `cleanup`/`auto`)**: Cleans target-language cues or automatically translates non-target/non-Latin cues into target-language UTF-8 `.srt` files (`<= 2 lines x 42 chars`), automatically bisecting batches on malformed JSON/count responses, splitting overflow cues, and failing closed when inline ASR translation cannot complete.
- **Resumable SQLite WAL Store**: Tracks per-item job status, cached stream metadata (`duration_sec`, `audio_language`), analysis scores, and OpenSubtitles outcomes atomically.

## Requirements

- **Python**: `3.11+`
- **Package manager**: [`uv`](https://docs.astral.sh/uv/)
- **Optional binaries / services**:
  - [`whisper.cpp`](https://github.com/ggml-org/whisper.cpp) (`whisper-server` / `whisper-cli`) + GGML model when `[asr].backend = "whisper-cpp"`
  - [`alass`](https://github.com/kaegi/alass) (`alass-cli`) for automatic candidate subtitle alignment in `[opensubtitles]`
  - [Ollama](https://ollama.com/) when `[ollama].enabled = true` or running `plexsub translate`
  - OpenSubtitles REST v1 credentials for `[opensubtitles]`

## Installation & Configuration

```bash
git clone https://github.com/sudravirodhin/plexsub.git
cd plexsub
uv sync
cp config.example.toml config.toml
```

Edit `config.toml` with your Plex URL/token, path mappings, ASR backend settings, and optional Ollama or OpenSubtitles credentials. Supported environment overrides:

- `PLEXSUB_CONFIG`
- `PLEXSUB_PLEX_TOKEN`
- `PLEXSUB_WEBHOOK_SECRET`
- `PLEXSUB_OPENSUBTITLES_API_KEY`
- `PLEXSUB_OPENSUBTITLES_USERNAME`
- `PLEXSUB_OPENSUBTITLES_PASSWORD`

See [`config.example.toml`](config.example.toml) and [`SPEC.md`](SPEC.md) for all configuration keys and defaults.

## CLI Reference

| Command | Description |
|---|---|
| `plexsub sync (--all \| --new [--since EXPR]) [--library NAME] [--dry-run] [--force] [--limit N]` | Poll Plex libraries and process missing subtitles |
| `plexsub serve [--catchup] [--host HOST] [--port PORT]` | Run the FastAPI webhook daemon and single-concurrency ASR worker |
| `plexsub scan ROOT_DIR [--extract-only] [--check-existing/--no-check-existing] [--asr/--no-asr] [--force] [--dry-run] [--limit N]` | Scan local folders, extract embedded subs, verify sync, or run OpenSubtitles/ASR |
| `plexsub translate TARGET_PATH [--model NAME] [--target-lang LANG] [--only-non-latin/--all-srts] [--dry-run]` | Translate SRT files via Ollama with line-length cue splitting |
| `plexsub analyze ROOT_DIR [--asr-since EPOCH] [--force]` | Classify subtitle sources and cache quality risk scores in SQLite |
| `plexsub upgrade ROOT_DIR [--max-downloads N] [--priority risk\|movies\|anime\|series] [--dry-run]` | Incrementally upgrade ASR subtitles via OpenSubtitles + `alass` within quota limits |
| `plexsub retry [--max-attempts N] [--limit N]` | Requeue failed jobs and drain pending work |
| `plexsub status [--errors N]` | Display queue totals, library watermarks, subtitle source breakdown, and recent errors |

## Development & Verification

```bash
uv sync --all-extras
uv run ruff check src tests scripts/refresh_cache.py
uv run mypy --no-error-summary src
uv run pytest -q --tb=short --no-header
```

Unit tests are hermetic and mock Plex, Ollama, OpenSubtitles, external binaries, and GPU/media probing.

## License

[MIT](LICENSE)

---

## Development Methodology & AI Disclosure

> **Disclosure — AI-Assisted Development:**  
> AI / LLMs were used in the development of this tool. I'm a developer by trade and worked on this with an LLM in my free time alongside testing and polish. Included here for transparency — the full source, spec, and test suite are open to inspect.
