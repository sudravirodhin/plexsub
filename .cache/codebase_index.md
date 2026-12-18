# Codebase Index
Auto-generated map of `14` source files (8,713 LOC). Read target `sym:Line` slices instead of whole files; reuse **Shared Helpers** before adding new utilities.

## 1. Shared Helpers & Canonical Utilities
- `src/plexsub/config.py` (167L): `PlexConfig:13`, `SubtitlesConfig:22`, `AsrConfig:39`, `OllamaConfig:57`, `OpenSubtitlesConfig:71`, `WebhookConfig:92`, `StorageConfig:100`, `Config:106`
- `src/plexsub/db.py` (731L): `JobStore:92`
- `src/plexsub/models.py` (126L): `JobStatus:10`, `MediaItem:21`, `JobRecord:38`, `QualityReport:70`, `SubtitleCandidate:84`, `SubtitleCue:100`, `Watermark:110`
- `src/plexsub/sync.py` (753L): `SyncCheckResult:61`, `parse_srt_text:94`, `parse_srt_bytes:142`, `parse_srt:147`, `count_non_latin_chars:152`, `build_target_srt_path:157`, `compute_sync_consensus:219`, `analyze_srt_quality:285`, `sync_cues_with_alass:377`, `build_vad_reference_cues:423`, `match_window_dialogue:478`, `verify_windowed_cross_lingual_iou:624`, `verify_cues_against_reference:678`

## 2. Duplicate Symbol Radar (Consolidation Candidates)
- *(no non-lifecycle cross-module symbol duplicates detected)*

## 3. Module Map
- `scripts/refresh_cache.py` (342L): `load_ignore_globs:101`, `is_excluded:115`, `extract_module_info:157`, `detect_src_dirs:178`, `render_markdown:198`, `main:267`
- `src/plexsub/__init__.py` (5L)
- `src/plexsub/cli.py` (983L): `parse_since:76`, `sync:255`, `serve:354`, `retry:431`, `status:473`, `scan:559`, `translate:691`, `analyze:812`, `upgrade:882`
- `src/plexsub/config.py` (167L): `PlexConfig:13`, `SubtitlesConfig:22`, `AsrConfig:39`, `OllamaConfig:57`, `OpenSubtitlesConfig:71`, `WebhookConfig:92`, `StorageConfig:100`, `Config:106`
- `src/plexsub/db.py` (731L): `JobStore:92`
- `src/plexsub/local.py` (1989L): `MediaProbe:83`, `ScanOutcome:95`, `UpgradeOutcome:105`, `UpgradeSummary:117`, `discover_videos:172`, `find_existing_target_sidecar:295`, `find_subdir_target_srt:363`, `probe_media_streams:426`, `clean_ass_dialogue:488`, `extract_embedded_subtitles:519`, `shift_cues:582`, `backup_file:607`, `verify_srt_sync:633`, `LocalScanner:782`, `SubtitleUpgrader:1517`
- `src/plexsub/models.py` (126L): `JobStatus:10`, `MediaItem:21`, `JobRecord:38`, `QualityReport:70`, `SubtitleCandidate:84`, `SubtitleCue:100`, `Watermark:110`
- `src/plexsub/opensubtitles.py` (1159L): `QuotaExhaustedError:240`, `MediaQuery:253`, `compute_opensubtitles_hash:268`, `is_skip_extra_filename:289`, `parse_media_query:510`, `score_candidate:660`, `strip_subtitle_ads:816`, `OpenSubtitlesClient:872`
- `src/plexsub/plex.py` (652L): `normalize_language:256`, `PlexClient:325`
- `src/plexsub/postprocess.py` (377L): `OllamaTranslationError:66`, `OllamaPostProcessor:224`
- `src/plexsub/sync.py` (753L): `SyncCheckResult:61`, `parse_srt_text:94`, `parse_srt_bytes:142`, `parse_srt:147`, `count_non_latin_chars:152`, `build_target_srt_path:157`, `compute_sync_consensus:219`, `analyze_srt_quality:285`, `sync_cues_with_alass:377`, `build_vad_reference_cues:423`, `match_window_dialogue:478`, `verify_windowed_cross_lingual_iou:624`, `verify_cues_against_reference:678`
- `src/plexsub/transcribe.py` (1087L): `format_timestamp:51`, `wrap_subtitle_text:60`, `split_long_cues:123`, `render_srt:206`, `write_srt_atomic:226`, `Transcriber:495`
- `src/plexsub/webhook.py` (99L): `create_app:50`
- `src/plexsub/worker.py` (243L): `SubtitleWorker:23`
