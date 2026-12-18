"""Hermetic unit tests for SubtitleWorker."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from plexsub.config import Config
from plexsub.db import JobStore
from plexsub.models import JobStatus, MediaItem, SubtitleCue
from plexsub.plex import PlexClient
from plexsub.postprocess import OllamaPostProcessor, OllamaTranslationError
from plexsub.transcribe import Transcriber
from plexsub.worker import SubtitleWorker


@pytest.fixture
def job_store(sample_config: Config) -> Iterator[JobStore]:
    """Return an initialized SQLite JobStore in tmp_path."""
    store = JobStore(sample_config.storage.db_path)
    store.init_schema()
    yield store
    store.close()


def _make_mocks(
    *,
    cues: list[SubtitleCue] | None = None,
    resolved_items: list[MediaItem] | None = None,
    sidecar_path: Path | None = None,
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """Create mocked PlexClient, Transcriber, and OllamaPostProcessor."""
    plex = MagicMock(spec=PlexClient)
    plex.check_sidecar_exists.return_value = sidecar_path
    plex.resolve_rating_key.return_value = resolved_items if resolved_items is not None else []

    transcriber = MagicMock(spec=Transcriber)
    transcriber.transcribe.return_value = cues if cues is not None else []
    transcriber.maybe_unload_idle.return_value = False
    transcriber.last_detected_language = None

    postprocessor = MagicMock(spec=OllamaPostProcessor)
    postprocessor.process.side_effect = lambda items, **_kwargs: items
    return plex, transcriber, postprocessor


def test_drain_once_empty_queue(
    sample_config: Config,
    job_store: JobStore,
) -> None:
    """Empty queue returns zero counts without calling downstream services."""
    plex, transcriber, postprocessor = _make_mocks()
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 0, "skipped": 0, "failed": 0}
    plex.check_sidecar_exists.assert_not_called()
    transcriber.transcribe.assert_not_called()


def test_drain_once_happy_path_writes_srt_and_refreshes_plex(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Successful job writes atomic SRT, refreshes Plex, and marks done."""
    resolved = MediaItem(
        rating_key=sample_media_item.rating_key,
        library_name=sample_media_item.library_name,
        media_type=sample_media_item.media_type,
        title=sample_media_item.title,
        plex_file_path=sample_media_item.plex_file_path,
        local_file_path=sample_media_item.local_file_path,
        file_size=sample_media_item.file_size,
        file_mtime=sample_media_item.file_mtime,
        added_at=sample_media_item.added_at,
        audio_stream_index=2,
        has_embedded_target_sub=False,
    )
    cleaned_cues = [
        SubtitleCue(index=1, start_sec=0.5, end_sec=2.25, text="Hello world!"),
        SubtitleCue(index=2, start_sec=3.0, end_sec=5.5, text="Testing subtitles!"),
    ]
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[resolved],
    )
    postprocessor.process.side_effect = None
    postprocessor.process.return_value = cleaned_cues

    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    plex.check_sidecar_exists.assert_called_once_with(
        sample_media_item.local_file_path,
        language="en",
        naming_suffix="{lang}.srt",
    )
    plex.resolve_rating_key.assert_called_once_with("101")
    transcriber.transcribe.assert_called_once_with(
        sample_media_item.local_file_path,
        audio_stream_index=2,
    )
    postprocessor.process.assert_called_once_with(
        sample_cues,
        source_language=None,
        fail_on_translate_error=True,
    )
    plex.refresh_item.assert_called_once_with("101")

    expected_srt = sample_media_item.local_file_path.with_name("Example.en.srt")
    assert expected_srt.exists()
    assert not expected_srt.with_name(f"{expected_srt.name}.tmp").exists()
    srt_text = expected_srt.read_text(encoding="utf-8")
    assert "Hello world!" in srt_text
    assert "Testing subtitles!" in srt_text

    job = job_store.get_job("101")
    assert job is not None
    assert job.status == JobStatus.DONE
    assert job.srt_path == str(expected_srt)


def test_target_srt_respects_custom_language_and_leading_dot_suffix(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Target sidecar path strips leading dots and formats {lang}."""
    sample_config.subtitles.language = "es"
    sample_config.subtitles.naming_suffix = ".{lang}.forced.srt"
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
    )
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    expected_srt = sample_media_item.local_file_path.with_name("Example.es.forced.srt")
    assert expected_srt.exists()
    job = job_store.get_job("101")
    assert job is not None
    assert job.srt_path == str(expected_srt)


def test_guard_missing_file_marks_failed_even_with_force(
    tmp_path: Path,
    sample_config: Config,
    job_store: JobStore,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """Missing media file on disk fails before sidecar/Plex checks even when force=True."""
    missing = tmp_path / "movies" / "Missing.mkv"
    item = make_media_item(rating_key="201", local_file_path=missing)
    plex, transcriber, postprocessor = _make_mocks()
    job_store.enqueue(item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once(force=True)

    assert counts == {"done": 0, "skipped": 0, "failed": 1}
    plex.check_sidecar_exists.assert_not_called()
    plex.resolve_rating_key.assert_not_called()
    transcriber.transcribe.assert_not_called()

    job = job_store.get_job("201")
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert job.last_error == f"File not found on disk: {missing}"


def test_guard_sidecar_exists_skips_unless_forced(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Existing sidecar skips before Plex metadata resolution unless force=True."""
    sidecar = sample_media_item.local_file_path.with_name("Example.en.srt")
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
        sidecar_path=sidecar,
    )
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once(force=False)
    assert counts == {"done": 0, "skipped": 1, "failed": 0}
    plex.resolve_rating_key.assert_not_called()
    transcriber.transcribe.assert_not_called()

    skipped_job = job_store.get_job("101")
    assert skipped_job is not None
    assert skipped_job.status == JobStatus.SKIPPED
    assert skipped_job.skip_reason == "sidecar_exists"

    # Re-enqueue with force=True bypasses the sidecar guard.
    job_store.enqueue(sample_media_item, force=True)
    forced_counts = worker.drain_once(force=True)
    assert forced_counts == {"done": 1, "skipped": 0, "failed": 0}
    transcriber.transcribe.assert_called_once()


def test_guard_sidecar_disabled_in_config_transcribes(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Disabling skip_if_sidecar_exists bypasses check_sidecar_exists."""
    sample_config.subtitles.skip_if_sidecar_exists = False
    sidecar = sample_media_item.local_file_path.with_name("Example.en.srt")
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
        sidecar_path=sidecar,
    )
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    plex.check_sidecar_exists.assert_not_called()
    transcriber.transcribe.assert_called_once()


def test_guard_embedded_sub_skips_unless_forced_or_disabled(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    make_media_item: Callable[..., MediaItem],
    sample_cues: list[SubtitleCue],
) -> None:
    """Embedded target subtitle skips transcription unless force=True or skip_if_embedded=False."""
    embedded_item = make_media_item(
        rating_key=sample_media_item.rating_key,
        local_file_path=sample_media_item.local_file_path,
        audio_stream_index=1,
        has_embedded_target_sub=True,
    )
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[embedded_item],
    )
    job_store.enqueue(embedded_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()
    assert counts == {"done": 0, "skipped": 1, "failed": 0}
    transcriber.transcribe.assert_not_called()
    job = job_store.get_job("101")
    assert job is not None
    assert job.status == JobStatus.SKIPPED
    assert job.skip_reason == "embedded_exists"

    # Re-enqueue and run with force=True -> transcribes using resolved audio_stream_index.
    job_store.enqueue(embedded_item, force=True)
    forced_counts = worker.drain_once(force=True)
    assert forced_counts == {"done": 1, "skipped": 0, "failed": 0}
    transcriber.transcribe.assert_called_once_with(
        sample_media_item.local_file_path,
        audio_stream_index=1,
    )

    # With skip_if_embedded=False and force=False -> also transcribes.
    sample_config.subtitles.skip_if_embedded = False
    job_store.enqueue(embedded_item, force=True)
    disabled_counts = worker.drain_once(force=False)
    assert disabled_counts == {"done": 1, "skipped": 0, "failed": 0}


def test_resolve_rating_key_matches_job_path_or_falls_back_to_first(
    tmp_path: Path,
    sample_config: Config,
    job_store: JobStore,
    make_media_item: Callable[..., MediaItem],
    sample_cues: list[SubtitleCue],
) -> None:
    """Multi-part lookup picks matching local_file_path or falls back to items[0]."""
    part1_path = tmp_path / "movies" / "Part1.mkv"
    part2_path = tmp_path / "movies" / "Part2.mkv"
    part1_path.parent.mkdir(parents=True, exist_ok=True)
    part1_path.write_bytes(b"p1")
    part2_path.write_bytes(b"p2")

    part1 = make_media_item(
        rating_key="301",
        local_file_path=part1_path,
        audio_stream_index=0,
        has_embedded_target_sub=True,
    )
    part2 = make_media_item(
        rating_key="301",
        local_file_path=part2_path,
        audio_stream_index=3,
        has_embedded_target_sub=False,
    )
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[part1, part2],
    )
    job_store.enqueue(part2)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()
    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    transcriber.transcribe.assert_called_once_with(part2_path, audio_stream_index=3)

    # When no item path matches, falls back to items[0].
    other_path = tmp_path / "movies" / "Other.mkv"
    other_path.write_bytes(b"other")
    other_job_item = make_media_item(rating_key="302", local_file_path=other_path)
    fallback_item = make_media_item(
        rating_key="302",
        local_file_path=tmp_path / "movies" / "Different.mkv",
        audio_stream_index=4,
        has_embedded_target_sub=False,
    )
    plex.resolve_rating_key.return_value = [fallback_item]
    job_store.enqueue(other_job_item)

    counts2 = worker.drain_once()
    assert counts2 == {"done": 1, "skipped": 0, "failed": 0}
    transcriber.transcribe.assert_called_with(other_path, audio_stream_index=4)


def test_resolve_rating_key_empty_or_error_falls_back_gracefully(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Empty list or exception from resolve_rating_key logs warning and defaults to stream 0."""
    plex, transcriber, postprocessor = _make_mocks(cues=sample_cues, resolved_items=[])
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    with caplog.at_level(logging.WARNING):
        counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    transcriber.transcribe.assert_called_once_with(
        sample_media_item.local_file_path,
        audio_stream_index=0,
    )
    assert "no media items" in caplog.text

    caplog.clear()
    plex.resolve_rating_key.side_effect = RuntimeError("Plex unavailable")
    job_store.enqueue(sample_media_item, force=True)

    with caplog.at_level(logging.WARNING):
        counts2 = worker.drain_once()

    assert counts2 == {"done": 1, "skipped": 0, "failed": 0}
    assert "Plex lookup failed" in caplog.text


def test_refresh_item_failure_still_marks_done(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Plex refresh error logs warning without failing the job after SRT is written."""
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
    )
    plex.refresh_item.side_effect = ConnectionError("Plex unreachable")
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    with caplog.at_level(logging.WARNING):
        counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    assert "Failed to refresh Plex item" in caplog.text
    job = job_store.get_job("101")
    assert job is not None
    assert job.status == JobStatus.DONE
    assert job.srt_path is not None
    assert Path(job.srt_path).exists()


def test_drain_once_limit_and_error_isolation(
    tmp_path: Path,
    sample_config: Config,
    job_store: JobStore,
    make_media_item: Callable[..., MediaItem],
    sample_cues: list[SubtitleCue],
) -> None:
    """Failed job marks failed and does not abort drain_once; limit caps processed jobs."""
    movies = tmp_path / "movies"
    movies.mkdir(parents=True, exist_ok=True)
    items = []
    for idx, key in enumerate(["401", "402", "403"], start=1):
        media = movies / f"Movie{idx}.mkv"
        media.write_bytes(b"video")
        item = make_media_item(
            rating_key=key,
            local_file_path=media,
            added_at=1_700_000_000 + idx,
        )
        items.append(item)
        job_store.enqueue(item)

    plex, transcriber, postprocessor = _make_mocks(cues=sample_cues)
    transcriber.transcribe.side_effect = [
        RuntimeError("CUDA out of memory"),
        sample_cues,
        sample_cues,
    ]
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    assert worker.drain_once(limit=0) == {"done": 0, "skipped": 0, "failed": 0}

    counts = worker.drain_once(limit=2)
    assert counts == {"done": 1, "skipped": 0, "failed": 1}

    job1 = job_store.get_job("401")
    job2 = job_store.get_job("402")
    job3 = job_store.get_job("403")
    assert job3 is not None and job3.status == JobStatus.FAILED
    assert job3.last_error == "CUDA out of memory"
    assert job2 is not None and job2.status == JobStatus.DONE
    assert job1 is not None and job1.status == JobStatus.PENDING

    remaining = worker.drain_once()
    assert remaining == {"done": 1, "skipped": 0, "failed": 0}
    job1_done = job_store.get_job("401")
    assert job1_done is not None and job1_done.status == JobStatus.DONE


def test_exception_without_message_uses_type_name(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
) -> None:
    """Empty exception message falls back to exception class name in mark_failed."""
    plex, transcriber, postprocessor = _make_mocks(resolved_items=[sample_media_item])
    transcriber.transcribe.side_effect = RuntimeError()
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 0, "skipped": 0, "failed": 1}
    job = job_store.get_job("101")
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert job.last_error == "RuntimeError"


def test_daemon_worker_lifecycle_idle_unload_and_wakeup(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Daemon worker polls idle unload, wakes on notify_new_work, and unloads on stop."""
    sample_config.asr.model_idle_unload_sec = 0.04
    idle_called = threading.Event()
    transcribed_event = threading.Event()

    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
    )

    def _idle_side_effect(now: float | None = None) -> bool:
        idle_called.set()
        return False

    def _transcribe_side_effect(media_path: Path, audio_stream_index: int = 0) -> list[SubtitleCue]:
        transcribed_event.set()
        return sample_cues

    transcriber.maybe_unload_idle.side_effect = _idle_side_effect
    transcriber.transcribe.side_effect = _transcribe_side_effect

    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)
    worker.start()
    worker.start()  # Idempotent when already running

    try:
        assert idle_called.wait(timeout=2.0), "Expected idle model check while queue is empty"

        job_store.enqueue(sample_media_item)
        worker.notify_new_work()

        assert transcribed_event.wait(timeout=2.0), "Expected notify_new_work to wake worker"
        deadline = time.monotonic() + 2.0
        job = job_store.get_job("101")
        while job is not None and job.status != JobStatus.DONE and time.monotonic() < deadline:
            time.sleep(0.01)
            job = job_store.get_job("101")
        assert job is not None and job.status == JobStatus.DONE
    finally:
        worker.stop(timeout=2.0)

    assert transcriber.maybe_unload_idle.call_count >= 1
    transcriber.unload.assert_called_once()

    # Stopping again when already stopped is safe and calls unload idempotently.
    worker.stop(timeout=1.0)
    assert transcriber.unload.call_count == 2


def test_daemon_worker_enforces_single_concurrency(
    tmp_path: Path,
    sample_config: Config,
    job_store: JobStore,
    make_media_item: Callable[..., MediaItem],
    sample_cues: list[SubtitleCue],
) -> None:
    """Only one transcription runs at a time even across daemon and drain_once calls."""
    sample_config.asr.model_idle_unload_sec = 0.05
    movies = tmp_path / "movies"
    movies.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 4):
        media = movies / f"Concurrent{idx}.mkv"
        media.write_bytes(b"video")
        job_store.enqueue(
            make_media_item(
                rating_key=f"50{idx}",
                local_file_path=media,
                added_at=1_700_000_000 + idx,
            )
        )

    plex, transcriber, postprocessor = _make_mocks(cues=sample_cues)
    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    all_done = threading.Event()
    completed = 0

    def _slow_transcribe(media_path: Path, audio_stream_index: int = 0) -> list[SubtitleCue]:
        nonlocal active, max_active, completed
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with counter_lock:
            active -= 1
            completed += 1
            if completed == 3:
                all_done.set()
        return sample_cues

    transcriber.transcribe.side_effect = _slow_transcribe
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)
    worker.start()
    try:
        # Interleave drain_once while daemon thread is running.
        worker.drain_once()
        assert all_done.wait(timeout=2.0)
    finally:
        worker.stop(timeout=2.0)

    assert max_active == 1


def test_srt_wrapping_uses_config_limits(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
) -> None:
    """render_srt receives max_line_chars and max_lines from Config."""
    sample_config.subtitles.max_line_chars = 12
    sample_config.subtitles.max_lines = 2
    long_cues = [
        SubtitleCue(
            index=1,
            start_sec=0.0,
            end_sec=3.0,
            text="One two three four five six seven",
        )
    ]
    plex, transcriber, postprocessor = _make_mocks(
        cues=long_cues,
        resolved_items=[sample_media_item],
    )
    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 1, "skipped": 0, "failed": 0}
    srt_path = sample_media_item.local_file_path.with_name("Example.en.srt")
    lines = [
        line
        for line in srt_path.read_text(encoding="utf-8").splitlines()
        if line and not line.isdigit() and "-->" not in line
    ]
    assert len(lines) <= 2


def test_zero_idle_unload_and_worker_restart(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Worker handles model_idle_unload_sec=0.0 safely and supports stop followed by start."""
    sample_config.asr.model_idle_unload_sec = 0.0
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
    )
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    worker.start()
    worker.stop(timeout=2.0)

    job_store.enqueue(sample_media_item)
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        job = job_store.get_job("101")
        while job is not None and job.status != JobStatus.DONE and time.monotonic() < deadline:
            time.sleep(0.01)
            job = job_store.get_job("101")
        assert job is not None and job.status == JobStatus.DONE
    finally:
        worker.stop(timeout=2.0)

    assert transcriber.unload.call_count == 2


def test_worker_translation_error_fails_without_writing_srt(
    sample_config: Config,
    job_store: JobStore,
    sample_media_item: MediaItem,
    sample_cues: list[SubtitleCue],
) -> None:
    """Strict Ollama translation error marks the job failed without writing an SRT."""
    plex, transcriber, postprocessor = _make_mocks(
        cues=sample_cues,
        resolved_items=[sample_media_item],
    )
    transcriber.last_detected_language = "ja"
    postprocessor.process.side_effect = OllamaTranslationError("refusing untranslated")

    job_store.enqueue(sample_media_item)
    worker = SubtitleWorker(sample_config, job_store, plex, transcriber, postprocessor)

    counts = worker.drain_once()

    assert counts == {"done": 0, "skipped": 0, "failed": 1}
    postprocessor.process.assert_called_once_with(
        sample_cues,
        source_language="ja",
        fail_on_translate_error=True,
    )
    expected_srt = sample_media_item.local_file_path.with_name("Example.en.srt")
    assert not expected_srt.exists()
    assert not expected_srt.with_name(f"{expected_srt.name}.tmp").exists()
    job = job_store.get_job(sample_media_item.rating_key)
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert job.last_error == "refusing untranslated"
