"""Single-concurrency subtitle processing worker for CLI drain and daemon mode."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Literal

from plexsub.config import Config
from plexsub.db import JobStore
from plexsub.models import JobRecord
from plexsub.plex import PlexClient
from plexsub.postprocess import OllamaPostProcessor
from plexsub.sync import build_target_srt_path
from plexsub.transcribe import Transcriber, render_srt, write_srt_atomic

logger = logging.getLogger(__name__)

JobOutcome = Literal["done", "skipped", "failed"]


class SubtitleWorker:
    """Single-concurrency queue worker for transcription, post-processing, and SRT output."""

    def __init__(
        self,
        config: Config,
        store: JobStore,
        plex: PlexClient,
        transcriber: Transcriber,
        postprocessor: OllamaPostProcessor,
    ) -> None:
        self._config = config
        self._store = store
        self._plex = plex
        self._transcriber = transcriber
        self._postprocessor = postprocessor

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._work_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def drain_once(self, limit: int | None = None, force: bool = False) -> dict[str, int]:
        """Process pending jobs until empty or limit reached.

        Returns counts: {'done', 'skipped', 'failed'}.
        """
        counts: dict[str, int] = {"done": 0, "skipped": 0, "failed": 0}
        processed = 0
        while limit is None or processed < limit:
            outcome = self._process_next_pending(force=force)
            if outcome is None:
                break
            counts[outcome] += 1
            processed += 1
        return counts

    def start(self) -> None:
        """Start background single-concurrency daemon thread."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                name="plexsub-worker",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal shutdown, join worker thread, and unload ASR model."""
        with self._lifecycle_lock:
            self._stop_event.set()
            self._wake_event.set()
            thread = self._thread

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if thread.is_alive():
                logger.warning(
                    "SubtitleWorker thread did not terminate within %.2fs timeout",
                    timeout,
                )
            else:
                with self._lifecycle_lock:
                    if self._thread is thread:
                        self._thread = None

        self._transcriber.unload()

    def notify_new_work(self) -> None:
        """Wake sleeping daemon worker immediately after webhook enqueue."""
        self._wake_event.set()

    def _run_loop(self) -> None:
        """Run single-concurrency worker loop until shutdown is requested."""
        while not self._stop_event.is_set():
            # Clear before claiming so notify_new_work() arriving concurrently is not lost.
            self._wake_event.clear()

            try:
                outcome = self._process_next_pending(force=False)
            except Exception:
                logger.exception("Unexpected error in worker loop")
                outcome = None

            if outcome is not None:
                continue

            if self._work_lock.acquire(blocking=False):
                try:
                    self._transcriber.maybe_unload_idle()
                except Exception:
                    logger.exception("Error while checking idle ASR model unload")
                finally:
                    self._work_lock.release()

            if self._stop_event.is_set():
                break

            self._wake_event.wait(timeout=self._idle_poll_timeout())

    def _idle_poll_timeout(self) -> float:
        """Return wakeup poll interval scaled to model_idle_unload_sec."""
        idle_sec = self._config.asr.model_idle_unload_sec
        if idle_sec <= 0.0:
            return 0.5
        return min(30.0, max(0.01, idle_sec / 2.0))

    def _process_next_pending(self, *, force: bool) -> JobOutcome | None:
        """Claim and execute one pending job under the single-concurrency lock."""
        with self._work_lock:
            job = self._store.claim_next_pending()
            if job is None:
                return None
            return self._process_job(job, force=force)

    def _process_job(self, job: JobRecord, *, force: bool) -> JobOutcome:
        """Evaluate guards, transcribe audio, post-process cues, and write sidecar."""
        try:
            local_path = Path(job.file_path)

            # Guard 1: local media file must exist on disk.
            if not local_path.exists():
                self._store.mark_failed(job.rating_key, f"File not found on disk: {local_path}")
                return "failed"

            # Guard 2: skip if an existing sidecar satisfies target naming rules.
            if not force and self._config.subtitles.skip_if_sidecar_exists:
                existing_sidecar = self._plex.check_sidecar_exists(
                    local_path,
                    language=self._config.subtitles.language,
                    naming_suffix=self._config.subtitles.naming_suffix,
                )
                if existing_sidecar is not None:
                    self._store.mark_skipped(job.rating_key, "sidecar_exists")
                    return "skipped"

            # Guard 3: inspect Plex item metadata for embedded subtitles and audio track index.
            has_embedded, audio_stream_index = self._resolve_media_details(job, local_path)
            if not force and self._config.subtitles.skip_if_embedded and has_embedded:
                self._store.mark_skipped(job.rating_key, "embedded_exists")
                return "skipped"

            cues = self._transcriber.transcribe(local_path, audio_stream_index=audio_stream_index)
            raw_detected = getattr(self._transcriber, "last_detected_language", None)
            detected_lang = (
                raw_detected.strip()
                if isinstance(raw_detected, str) and raw_detected.strip()
                else None
            )
            processed_cues = self._postprocessor.process(
                cues,
                source_language=detected_lang,
                fail_on_translate_error=True,
            )
            srt_content = render_srt(
                processed_cues,
                max_chars=self._config.subtitles.max_line_chars,
                max_lines=self._config.subtitles.max_lines,
            )
            target_srt = build_target_srt_path(
                local_path,
                self._config.subtitles.language,
                self._config.subtitles.naming_suffix,
            )
            write_srt_atomic(target_srt, srt_content)

            try:
                self._plex.refresh_item(job.rating_key)
            except Exception as exc:
                logger.warning(
                    "Failed to refresh Plex item rating_key=%s after writing %s: %s",
                    job.rating_key,
                    target_srt,
                    exc,
                )

            self._store.mark_done(job.rating_key, str(target_srt))
            return "done"
        except Exception as exc:
            logger.exception("Job failed for rating_key=%s (%s)", job.rating_key, job.file_path)
            error_msg = str(exc) or type(exc).__name__
            self._store.mark_failed(job.rating_key, error_msg)
            return "failed"

    def _resolve_media_details(self, job: JobRecord, local_path: Path) -> tuple[bool, int]:
        """Resolve (has_embedded_target_sub, audio_stream_index) from Plex metadata."""
        try:
            items = self._plex.resolve_rating_key(job.rating_key)
        except Exception as exc:
            logger.warning(
                "Plex lookup failed for rating_key=%s (%s); defaulting audio_stream_index=0",
                job.rating_key,
                exc,
            )
            return False, 0

        if not items:
            logger.warning(
                "Plex returned no media items for rating_key=%s; defaulting audio_stream_index=0",
                job.rating_key,
            )
            return False, 0

        matched = next(
            (
                item
                for item in items
                if str(item.local_file_path) == job.file_path or item.local_file_path == local_path
            ),
            items[0],
        )
        return matched.has_embedded_target_sub, matched.audio_stream_index


__all__ = ["SubtitleWorker"]
