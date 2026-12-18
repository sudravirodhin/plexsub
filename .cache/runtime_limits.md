# Runtime Limits, Concurrency & Hardware Hazards
Audited: `pyproject.toml`, `src/plexsub/{transcribe,postprocess,db,local,opensubtitles,sync,webhook}.py`, Windows AMD Vulkan & local Ollama notes.

## 1. GPU, Vulkan & Ollama VRAM Invariants
- **GPU Selection**: Set `GGML_VK_VISIBLE_DEVICES=<idx>` on multi-GPU hosts to target the discrete GPU instead of an integrated GPU.
- **Windows AMD Vulkan 2 GiB Buffer Cap**: `maxBufferSize = maxMemoryAllocationSize = 2,048 MiB` (`vulkaninfo`). Any single GGML Whisper weights >2 GiB (e.g. FP16 `ggml-large-v3.bin` at `3,094 MiB`) deadlocks `whisper_model_load`. Use `q8_0` quantized weights (`large-v3-turbo-q8_0` `833.7 MiB`, `large-v3-q8_0` `1,579.8 MiB`).
- **VRAM Contention**: Co-resident large Ollama models (e.g., 24B–27B Q4, `~17 GB`) slow Whisper transcription significantly. Run ASR and Ollama translation sequentially and run `ollama stop <model>` between stages.
- **`whisper.cpp` Engine Rules**:
  - **NEVER pass `--vad`** to `whisper-cli.exe` / `whisper-server.exe` — breaks cartoon/fast speech segmentation and stretches SRT cues to `25s–889s`. Use Python Silero VAD `_compute_speech_windows()` (`<= 28s` windows, `min_speech_ms=200`, `min_silence_ms=400`) + persistent `whisper-server.exe` (`-mc 0 -sns -sow`).
  - Pass `stdout=DEVNULL, stderr=DEVNULL` when spawning `whisper-server.exe` on Windows (`stderr=PIPE` deadlocks).
  - `large-v3-turbo` ignores `-tr` translation — run Stage 2 `plexsub translate` on non-Latin SRTs afterward.
- **Ollama Reasoning Models & Auto Mode**: Defaults to `thinking=medium`, `temperature=1.0`. Must send `"think": false`, `"temperature": 0.2` in `/api/chat` to avoid slow thinking-token hangs and JSON schema drift. Validation errors (`JSONDecodeError`/`ValueError`/`TypeError`) automatically bisect `batch_cues` down to single cues; HTTP/network errors fall back immediately without splitting. With `mode = "auto"`, English/target-language cleanup stays fail-open while non-target/non-Latin inline ASR translation fails closed (`OllamaTranslationError` when `fail_on_translate_error=True`) so untranslated subtitles are never saved.
- **Cached media probes**: `duration_sec` and `audio_language` are cached in `jobs` by `LocalScanner.scan()` and `SubtitleUpgrader.upgrade()`, skipping `av.open()`/`probe_media_streams()` when on-disk `(file_size, file_mtime)` matches DB state.

## 2. Hard Limits Table
| Domain | Value / Floor | Cap / Hazard | Ref |
|---|---|---|---|
| Subtitle layout | `<= 2 lines x 42 chars` | Oversized lines split via `split_long_cues` (`min_part >= 1.0s`) | `transcribe.py`, `postprocess.py` |
| SQLite concurrency | `WAL`, `busy_timeout=5000` | Serialize writes with `RLock` + `BEGIN IMMEDIATE`; max 1 GPU job | `db.py` |
| Sidecar writes | `utf-8` (no BOM) | Must write `<target>.tmp`, `flush()`, `os.fsync()`, `os.replace()` | `transcribe.py` |
| PyAV `forced` flag | Bitmask test required | `av.stream.Disposition` is `IntFlag`; `.forced` alone is always truthy — use `bool(disp & forced_flag)` | `local.py` |
| Corrupt packets | Per-packet try/except | `_iter_audio_frames()` catches `av.FFmpegError` so corrupt `.avi` packets skip instead of aborting | `transcribe.py` |
| OpenSubtitles free quota | `20` downloads / UTC day | Resets `00:00 UTC`; default `daily_upgrade_limit=18`, `quota_reserve=2`; `GET /subtitles` is free | `opensubtitles.py`, `config.py` |
| OpenSubtitles min file size | `65,536 B` | `compute_opensubtitles_hash()` raises `ValueError` below 64 KiB; catch gracefully in search | `opensubtitles.py` |
| `alass` alignment | `< 0.1s` SRT-to-SRT | Does not spawn `ffmpeg` for `.srt` ref -> `.srt` alignment; `.bat` needs `cmd /c` on Windows | `sync.py` |

## 3. Windows Safety & Shell Rules
- **NEVER run `uvicorn --reload`** or `CTRL_C_EVENT` reloaders inside `run_command` (broadcasts `SIGINT` to every process sharing the Windows console).
- **PowerShell 5.1**: Lacks `&&`. Chain commands via `; if ($LASTEXITCODE -eq 0) { ... }`. Pipe multi-line Python via `@' ... '@ | uv run python -u -`. Invoke `python` via `uv run python`, never `python3`.
- **Keep secrets out of output**: Never print `config.toml` tokens, API keys, or passwords in shell logs or reports.
