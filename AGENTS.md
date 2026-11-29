# AGENTS.md — `plexsub`

Local Python 3.11+ CLI, Plex Pass webhook daemon, and OpenSubtitles + `alass` incremental upgrader generating synced sidecar `.srt` subtitles via `faster-whisper`/`whisper.cpp` and optional Ollama post-processing.

---

## 1. Token-Efficiency & Reuse Rules (PRIORITY #1)

1. **Read `.cache/` FIRST**: Open `.cache/codebase_index.md` before scanning `src/` or `tests/`.
2. **Scope searches strictly**: Search only inside `src/`, `tests/`, `scripts/`, and `.cache/`. Never dump full `SPEC.md` or read ignored trees (`.venv/`, `models/`, `tools/`, `plexsub.db*`, `uv.lock`).
3. **Read targeted line ranges**: Use `StartLine`/`EndLine` slices from `.cache/codebase_index.md` or `rg` hits; skip full-file reads unless `< 200` lines.
4. **Reuse Before Creating**: Check **Shared Helpers** in `.cache/codebase_index.md` before writing new helpers or wrappers. Reuse/extend existing canonical functions (`sync.parse_srt`, `transcribe.write_srt_atomic`, `plex.normalize_language`) and avoid duplicating cross-cutting formatting, I/O, or validation logic across modules.
5. **Batch parallel calls**: Group independent searches, reads, and edits into a single turn; never repeat unchanged reads.
6. **Refresh cache after source edits**: Run `uv run python scripts/refresh_cache.py`. Update `.cache/runtime_limits.md` or `.cache/api_index.md` when config, limits, or endpoints change.

## 2. Cache Index

| Cache File | Purpose | Open When |
|---|---|---|
| `.cache/codebase_index.md` | Module map, exports (`sym:Line`), **Shared Helpers**, **Duplicate Radar** | **Start of every code/audit task** |
| `.cache/runtime_limits.md` | Vulkan 2 GiB cap, `whisper.cpp`/Qwen VRAM rules, SQLite WAL, PyAV & Windows safety | Editing ASR, Ollama, PyAV, OpenSubtitles, DB, or CLI runners |
| `.cache/api_index.md` | Line directory into `SPEC.md`, `config.example.toml`, HTTP routes, and CLI commands | Checking contracts, config keys, endpoints, or CLI flags |

## 3. Commands (Token-Efficient Defaults)
Always use `uv` (never raw `pip`) and quiet flags. On PowerShell 5.1 chain with `; if ($LASTEXITCODE -eq 0) { ... }` (never `&&`).

- **Install/sync deps**: `uv sync --all-extras --quiet`
- **Refresh codebase cache**: `uv run python scripts/refresh_cache.py`
- **Scoped test / typecheck / lint** (during iteration):
  - `uv run pytest -q --tb=short --no-header tests/test_<mod>.py`
  - `uv run mypy --no-error-summary src/plexsub/<mod>.py`
  - `uv run ruff check src/plexsub/<mod>.py tests/test_<mod>.py`
- **Full verification gate** (final step only):
  `uv run ruff check src tests; if ($LASTEXITCODE -eq 0) { uv run mypy --no-error-summary src }; if ($LASTEXITCODE -eq 0) { uv run pytest -q --tb=short --no-header }`

## 4. Hard Invariants & Maintenance Protocol

- **Types & Style**: Python 3.11+, strict PEP 484 annotations, zero `TODO`/stub functions, zero `# type: ignore` unless strictly required by untyped third-party stubs.
- **Contract Stability**: `models.py` and `config.py` are shared contracts — update `SPEC.md`, `config.example.toml`, and all callers together. Safe defaults must keep existing `config.toml` valid.
- **Atomic Sidecars**: Never write directly to `<stem>.<lang>.srt`. Write UTF-8 (no BOM) to `<target>.tmp`, `flush()`, `os.fsync()`, then `os.replace()`.
- **Queue & GPU Discipline**: SQLite runs in WAL mode (`busy_timeout=5000`); backward-compatible DB changes use idempotent `ALTER TABLE` checks in `JobStore.init_schema()`. Only one transcription runs at a time; lazy `WhisperModel` unloads after `model_idle_unload_sec`.
- **Hermetic Tests**: Unit tests MUST NOT hit real GPUs, Plex, Ollama, OpenSubtitles, or media files (`httpx.MockTransport`, `MagicMock`, `monkeypatch`, `tmp_path` only). Never pass `-vv` unless debugging a failure.
- **Dependency Updates**: Pin floor versions in `pyproject.toml`, run `uv lock`, and re-run the full verification gate.
- **Sub-agent returns**: Cap reports to `<= 15` lines (modified files, exact pass/fail counts, blockers only).
