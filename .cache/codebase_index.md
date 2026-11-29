# Codebase Index
Auto-generated map of `14` source files (7,998 LOC). Read target `sym:Line` slices instead of whole files; reuse **Shared Helpers** before adding new utilities.

## 1. Shared Helpers & Canonical Utilities
- `src/plexsub/config.py` (164L): `PlexConfig:13`, `SubtitlesConfig:22`, `AsrConfig:39`, `OllamaConfig:57`, `OpenSubtitlesConfig:71`, `WebhookConfig:92`, `StorageConfig:100`, `Config:106`
- `src/plexsub/db.py` (673L): `JobStore:92`
- `src/plexsub/models.py` (126L): `JobStatus:10`, `MediaItem:21`, `JobRecord:38`, `QualityReport:70`, `SubtitleCandidate:84`, `SubtitleCue:100`, `Watermark:110`
- `src/plexsub/sync.py` (740L): `SyncCheckResult:57`, `parse_srt_text:90`, `parse_srt_bytes:138`, `parse_srt:143`, `count_non_latin_chars:148`, `build_target_srt_path:153`, `compute_sync_consensus:215`, `analyze_srt_quality:281`, `sync_cues_with_alass:373`, `build_vad_reference_cues:419`, `match_window_dialogue:465`, `verify_windowed_cross_lingual_iou:611`, `verify_cues_against_reference:665`

## 2. Duplicate Symbol Radar (Consolidation Candidates)
- *(no non-lifecycle cross-module symbol duplicates detected)*

## 3. Module Map
- `scripts/refresh_cache.py` (342L): `load_ignore_globs:101`, `is_excluded:115`, `extract_module_info:157`, `detect_src_dirs:178`, `render_markdown:198`, `main:267`
- `src/plexsub/__init__.py` (5L)
- `src/plexsub/cli.py` (948L): `parse_since:59`, `sync:236`, `serve:335`, `retry:412`, `status:454`, `scan:540`, `translate:672`, `analyze:788`, `upgrade:858`
- `src/plexsub/config.py` (164L): `PlexConfig:13`, `SubtitlesConfig:22`, `AsrConfig:39`, `OllamaConfig:57`, `OpenSubtitlesConfig:71`, `WebhookConfig:92`, `StorageConfig:100`, `Config:106`
- `src/plexsub/db.py` (673L): `JobStore:92`
- `src/plexsub/local.py` (1712L): `MediaProbe:74`, `ScanOutcome:86`, `UpgradeOutcome:96`, `UpgradeSummary:108`, `discover_videos:163`, `find_existing_target_sidecar:183`, `find_subdir_target_srt:232`, `probe_media_streams:276`, `clean_ass_dialogue:338`, `extract_embedded_subtitles:369`, `shift_cues:432`, `backup_file:457`, `verify_srt_sync:477`, `LocalScanner:593`, `SubtitleUpgrader:1254`
- `src/plexsub/models.py` (126L): `JobStatus:10`, `MediaItem:21`, `JobRecord:38`, `QualityReport:70`, `SubtitleCandidate:84`, `SubtitleCue:100`, `Watermark:110`
- `src/plexsub/opensubtitles.py` (1159L): `QuotaExhaustedError:240`, `MediaQuery:253`, `compute_opensubtitles_hash:268`, `is_skip_extra_filename:289`, `parse_media_query:510`, `score_candidate:660`, `strip_subtitle_ads:816`, `OpenSubtitlesClient:872`
- `src/plexsub/plex.py` (635L): `normalize_language:254`, `PlexClient:323`
- `src/plexsub/postprocess.py` (251L): `OllamaPostProcessor:140`
- `src/plexsub/sync.py` (740L): `SyncCheckResult:57`, `parse_srt_text:90`, `parse_srt_bytes:138`, `parse_srt:143`, `count_non_latin_chars:148`, `build_target_srt_path:153`, `compute_sync_consensus:215`, `analyze_srt_quality:281`, `sync_cues_with_alass:373`, `build_vad_reference_cues:419`, `match_window_dialogue:465`, `verify_windowed_cross_lingual_iou:611`, `verify_cues_against_reference:665`
- `src/plexsub/transcribe.py` (911L): `format_timestamp:39`, `wrap_subtitle_text:48`, `split_long_cues:111`, `render_srt:194`, `write_srt_atomic:214`, `Transcriber:461`
- `src/plexsub/webhook.py` (99L): `create_app:50`
- `src/plexsub/worker.py` (233L): `SubtitleWorker:23`
