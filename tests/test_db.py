"""Hermetic unit tests for plexsub.db.JobStore."""

from __future__ import annotations

import itertools
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from plexsub.db import JobStore
from plexsub.models import JobStatus, MediaItem


def test_store_pragmas_schema_idempotency_and_context_manager(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    db_path = tmp_path / "nested" / "plexsub.db"

    with JobStore(db_path) as store:
        assert db_path.exists()

        # Verify SQLite connection pragmas
        with sqlite3.connect(db_path) as raw_conn:
            journal_mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(journal_mode).lower() == "wal"

        busy_timeout = store._conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        synchronous = store._conn.execute("PRAGMA synchronous;").fetchone()[0]
        assert int(busy_timeout) == 5000
        assert int(synchronous) == 1  # NORMAL

        assert store.enqueue(make_media_item(rating_key="1")) == "enqueued"
        # Calling init_schema directly again must be safe and preserve existing data
        store.init_schema()
        assert store.get_job("1") is not None

        # Calling close multiple times is idempotent
        store.close()
        store.close()

    with pytest.raises(sqlite3.ProgrammingError):
        store.get_status_summary()


def test_store_supports_in_memory_str_path(
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(":memory:") as store:
        assert store.enqueue(make_media_item(rating_key="mem-1")) == "enqueued"
        record = store.get_job("mem-1")
        assert record is not None
        assert record.status is JobStatus.PENDING


def test_enqueue_stores_local_file_path_and_dedups(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    local_path = tmp_path / "movies" / "Mapped Movie.mkv"
    item = make_media_item(
        rating_key="10",
        plex_file_path="/data/movies/Mapped Movie.mkv",
        local_file_path=local_path,
        file_size=2048,
        file_mtime=1_700_000_500,
        added_at=1_700_000_600,
    )

    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.enqueue(item) == "enqueued"
        saved = store.get_job("10")
        assert saved is not None
        assert saved.file_path == str(local_path)
        assert saved.status is JobStatus.PENDING
        assert saved.attempts == 0

        # Duplicate while pending -> unchanged
        assert store.enqueue(item) == "unchanged"

        # Duplicate while processing -> unchanged
        claimed = store.claim_next_pending()
        assert claimed is not None
        assert store.enqueue(item) == "unchanged"


@pytest.mark.parametrize(
    ("new_suffix", "new_size", "new_mtime"),
    [
        ("Movie.v2.mkv", None, None),
        (None, 9999, None),
        (None, None, 1_700_009_999),
    ],
)
@pytest.mark.parametrize("initial_status", [JobStatus.DONE, JobStatus.SKIPPED])
def test_enqueue_detects_upgrade_for_done_and_skipped(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
    initial_status: JobStatus,
    new_suffix: str | None,
    new_size: int | None,
    new_mtime: int | None,
) -> None:
    orig_path = tmp_path / "movies" / "Movie.mkv"
    orig_item = make_media_item(
        rating_key="20",
        local_file_path=orig_path,
        file_size=1024,
        file_mtime=1_700_000_000,
    )

    resolved_path = tmp_path / "movies" / new_suffix if new_suffix is not None else orig_path
    resolved_size = new_size if new_size is not None else 1024
    resolved_mtime = new_mtime if new_mtime is not None else 1_700_000_000
    upgraded_item = make_media_item(
        rating_key="20",
        local_file_path=resolved_path,
        file_size=resolved_size,
        file_mtime=resolved_mtime,
    )

    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.enqueue(orig_item) == "enqueued"
        assert store.claim_next_pending() is not None
        if initial_status is JobStatus.DONE:
            store.mark_done("20", str(orig_path.with_suffix(".en.srt")))
        else:
            store.mark_skipped("20", "embedded_sub")

        # Same metadata -> unchanged
        assert store.enqueue(orig_item) == "unchanged"

        # Changed file signature -> upgraded
        assert store.enqueue(upgraded_item) == "upgraded"
        job = store.get_job("20")
        assert job is not None
        assert job.status is JobStatus.PENDING
        assert job.file_path == str(resolved_path)
        assert job.file_size == resolved_size
        assert job.file_mtime == resolved_mtime
        assert job.skip_reason is None
        assert job.srt_path is None
        assert job.last_error is None
        assert job.attempts == 0


def test_enqueue_failed_item_unchanged_without_force_and_reset_with_force(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    item = make_media_item(rating_key="30")
    changed_item = make_media_item(rating_key="30", file_size=4096)

    with JobStore(tmp_path / "plexsub.db") as store:
        store.enqueue(item)
        store.claim_next_pending()
        store.mark_failed("30", "decode error")

        # Failed does not auto-upgrade without force
        assert store.enqueue(item) == "unchanged"
        assert store.enqueue(changed_item) == "unchanged"

        # force=True resets status and clears skip_reason/last_error/srt_path
        assert store.enqueue(changed_item, force=True) == "enqueued"
        job = store.get_job("30")
        assert job is not None
        assert job.status is JobStatus.PENDING
        assert job.last_error is None
        assert job.skip_reason is None
        assert job.srt_path is None
        assert job.file_size == 4096
        assert job.attempts == 0


def test_enqueue_force_on_done_and_skipped_resets_to_pending(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    done_item = make_media_item(rating_key="31")
    skipped_item = make_media_item(rating_key="32")

    with JobStore(tmp_path / "plexsub.db") as store:
        store.enqueue(done_item)
        store.claim_next_pending()
        store.mark_done("31", "/movies/a.en.srt")

        store.enqueue(skipped_item)
        store.claim_next_pending()
        store.mark_skipped("32", "sidecar_exists")

        assert store.enqueue(done_item, force=True) == "enqueued"
        assert store.enqueue(skipped_item, force=True) == "enqueued"

        job31 = store.get_job("31")
        job32 = store.get_job("32")
        assert job31 is not None and job31.status is JobStatus.PENDING and job31.srt_path is None
        assert job32 is not None and job32.status is JobStatus.PENDING and job32.skip_reason is None


def test_claim_next_pending_orders_by_added_at_desc_and_updates_fields(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.claim_next_pending() is None

        store.enqueue(make_media_item(rating_key="old", added_at=100))
        store.enqueue(make_media_item(rating_key="mid", added_at=200))
        store.enqueue(make_media_item(rating_key="new", added_at=300))

        first = store.claim_next_pending()
        second = store.claim_next_pending()
        third = store.claim_next_pending()
        fourth = store.claim_next_pending()

        assert first is not None and first.rating_key == "new"
        assert first.status is JobStatus.PROCESSING
        assert first.attempts == 1
        assert second is not None and second.rating_key == "mid"
        assert third is not None and third.rating_key == "old"
        assert fourth is None


def test_claim_next_pending_concurrent_threads_no_double_claim(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    db_path = tmp_path / "concurrent.db"
    total_jobs = 30
    with JobStore(db_path) as seed_store:
        for i in range(total_jobs):
            seed_store.enqueue(make_media_item(rating_key=f"k-{i}", added_at=1000 + i))

    claimed_keys: list[str] = []
    list_lock = threading.Lock()
    barrier = threading.Barrier(6)

    def _worker() -> None:
        with JobStore(db_path) as worker_store:
            barrier.wait()
            while True:
                job = worker_store.claim_next_pending()
                if job is None:
                    return
                with list_lock:
                    claimed_keys.append(job.rating_key)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(claimed_keys) == total_jobs
    assert len(set(claimed_keys)) == total_jobs


def test_terminal_states_and_reset_stale_processing(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        for key, added in [("done", 1), ("skip", 2), ("fail", 3), ("stale", 4), ("pend", 5)]:
            store.enqueue(make_media_item(rating_key=key, added_at=added))

        # Claim top 4: pend, stale, fail, skip; leave "done" to claim last
        for _ in range(5):
            store.claim_next_pending()

        store.mark_done("done", "/movies/done.en.srt")
        store.mark_skipped("skip", "embedded_sub")
        store.mark_failed("fail", "whisper crash")
        # Leave "stale" and "pend" as processing, plus missing key no-op
        store.mark_done("missing-key", "/movies/nope.srt")

        reset_count = store.reset_stale_processing()
        assert reset_count == 2

        stale_job = store.get_job("stale")
        pend_job = store.get_job("pend")
        assert stale_job is not None
        assert stale_job.status is JobStatus.PENDING
        assert stale_job.attempts == 1
        assert pend_job is not None
        assert pend_job.status is JobStatus.PENDING

        assert store.reset_stale_processing() == 0


def test_requeue_failed_respects_max_attempts(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        store.enqueue(make_media_item(rating_key="a1", added_at=10))
        store.enqueue(make_media_item(rating_key="a2", added_at=20))
        store.enqueue(make_media_item(rating_key="a3", added_at=30))

        # a3 -> 1 attempt failed
        assert store.claim_next_pending() is not None
        store.mark_failed("a3", "err1")

        # a2 -> 2 attempts failed
        assert store.claim_next_pending() is not None
        store.mark_failed("a2", "err2-first")
        assert store.requeue_failed() == 2  # requeues both a3 and a2

        # Claim both (newest added_at first: a3 then a2)
        c1 = store.claim_next_pending()
        c2 = store.claim_next_pending()
        assert c1 is not None and c1.rating_key == "a3" and c1.attempts == 2
        assert c2 is not None and c2.rating_key == "a2" and c2.attempts == 2
        store.mark_failed("a3", "err-a3-2")
        store.mark_failed("a2", "err-a2-2")

        # Claim a1 -> 1 attempt failed
        c3 = store.claim_next_pending()
        assert c3 is not None and c3.rating_key == "a1" and c3.attempts == 1
        store.mark_failed("a1", "err-a1-1")

        # Now failed attempts: a1=1, a2=2, a3=2
        assert store.requeue_failed(max_attempts=0) == 0
        assert store.requeue_failed(max_attempts=2) == 1  # only a1 (attempts < 2)

        a1 = store.get_job("a1")
        a2 = store.get_job("a2")
        assert a1 is not None
        assert a1.status is JobStatus.PENDING
        assert a1.last_error is None
        assert a1.attempts == 1
        assert a2 is not None
        assert a2.status is JobStatus.FAILED
        assert a2.last_error == "err-a2-2"

        # Unbounded requeue requeues remaining 2 failed jobs
        assert store.requeue_failed(max_attempts=None) == 2


def test_watermarks_crud(tmp_path: Path) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.get_watermark("Movies") is None

        store.set_watermark("Movies", 1_700_000_100)
        store.set_watermark("TV Shows", 1_700_000_200)

        wm_movies = store.get_watermark("Movies")
        wm_tv = store.get_watermark("TV Shows")
        assert wm_movies is not None
        assert wm_movies.library_name == "Movies"
        assert wm_movies.last_added_at == 1_700_000_100
        assert wm_movies.last_run_at > 0
        assert wm_tv is not None and wm_tv.last_added_at == 1_700_000_200

        store.set_watermark("Movies", 1_700_000_999)
        updated = store.get_watermark("Movies")
        assert updated is not None
        assert updated.last_added_at == 1_700_000_999


def test_status_summary_and_list_recent_errors(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = itertools.count(1000)
    monkeypatch.setattr("plexsub.db._now_ts", lambda: next(ticks))

    with JobStore(tmp_path / "plexsub.db") as store:
        empty_summary = store.get_status_summary()
        assert empty_summary == {
            "pending": 0,
            "processing": 0,
            "done": 0,
            "skipped": 0,
            "failed": 0,
        }
        assert store.list_recent_errors() == []

        for idx in range(5):
            store.enqueue(make_media_item(rating_key=f"item-{idx}", added_at=100 + idx))

        c4 = store.claim_next_pending()  # item-4
        c3 = store.claim_next_pending()  # item-3
        c2 = store.claim_next_pending()  # item-2
        c1 = store.claim_next_pending()  # item-1
        assert c4 and c3 and c2 and c1

        store.mark_done("item-4", "/movies/4.en.srt")
        store.mark_skipped("item-3", "sidecar_exists")
        store.mark_failed("item-2", "first error")
        store.mark_failed("item-1", "second error")
        # item-0 stays pending; claim one more? No, leave item-0 pending and reset nothing.
        # Add one processing row:
        store.enqueue(make_media_item(rating_key="item-5", added_at=200))
        assert store.claim_next_pending() is not None  # item-5 processing

        summary = store.get_status_summary()
        assert summary == {
            "pending": 1,
            "processing": 1,
            "done": 1,
            "skipped": 1,
            "failed": 2,
        }

        errors = store.list_recent_errors()
        assert [e.rating_key for e in errors] == ["item-1", "item-2"]
        assert errors[0].last_error == "second error"
        assert store.list_recent_errors(limit=1) == [errors[0]]
        assert store.list_recent_errors(limit=0) == []


def test_transaction_rollback_on_exception(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        with pytest.raises(RuntimeError, match="boom"):
            with store._transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO watermarks (library_name, last_added_at, last_run_at)
                    VALUES ('Movies', 123, 456)
                    """
                )
                raise RuntimeError("boom")

        assert store.get_watermark("Movies") is None
        assert store.enqueue(make_media_item(rating_key="ok")) == "enqueued"


def test_init_schema_migrates_legacy_14_column_jobs_table_idempotently(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.db"

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE jobs (
                rating_key      TEXT PRIMARY KEY,
                library_name    TEXT NOT NULL,
                media_type      TEXT NOT NULL,
                title           TEXT NOT NULL,
                file_path       TEXT NOT NULL,
                file_size       INTEGER NOT NULL,
                file_mtime      INTEGER NOT NULL,
                added_at        INTEGER NOT NULL,
                status          TEXT NOT NULL,
                skip_reason     TEXT,
                srt_path        TEXT,
                attempts        INTEGER NOT NULL DEFAULT 0,
                last_error      TEXT,
                updated_at      INTEGER NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_jobs_status_added ON jobs(status, added_at DESC)")
        conn.execute(
            """
            INSERT INTO jobs (
                rating_key, library_name, media_type, title, file_path,
                file_size, file_mtime, added_at, status, skip_reason,
                srt_path, attempts, last_error, updated_at
            )
            VALUES (
                'legacy-1', 'Movies', 'movie', 'Old Movie', '/movies/Old.mkv',
                4096, 1700000000, 1700000100, 'done', NULL,
                '/movies/Old.en.srt', 1, NULL, 1700000200
            )
            """
        )
        conn.execute(
            """
            INSERT INTO jobs (
                rating_key, library_name, media_type, title, file_path,
                file_size, file_mtime, added_at, status, skip_reason,
                srt_path, attempts, last_error, updated_at
            )
            VALUES (
                'legacy-2', 'Movies', 'movie', 'Broken Movie', '/movies/Broken.mkv',
                2048, 1700000050, 1700000150, 'failed', NULL,
                NULL, 2, 'decode fail', 1700000250
            )
            """
        )
        conn.commit()

    with JobStore(db_path) as store:
        cols = {
            str(row["name"]): str(row["type"])
            for row in store._conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        expected_new = {
            "sub_source": "TEXT",
            "asr_risk_score": "REAL",
            "asr_risk_reason": "TEXT",
            "sync_confidence": "REAL",
            "sync_offset_sec": "REAL",
            "provider_name": "TEXT",
            "provider_file_id": "TEXT",
            "provider_hash": "TEXT",
            "provider_checked_at": "INTEGER",
            "provider_status": "TEXT",
            "duration_sec": "REAL",
            "audio_language": "TEXT",
        }
        for col_name, col_type in expected_new.items():
            assert cols[col_name] == col_type

        idx_row = store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_jobs_upgrade'"
        ).fetchone()
        assert idx_row is not None

        # Calling init_schema again is safe and preserves rows
        store.init_schema()

        job1 = store.get_job("legacy-1")
        job2 = store.get_job("legacy-2")
        assert job1 is not None
        assert job1.status is JobStatus.DONE
        assert job1.srt_path == "/movies/Old.en.srt"
        assert job1.sub_source is None
        assert job1.asr_risk_score is None
        assert job1.provider_checked_at is None
        assert job1.duration_sec is None
        assert job1.audio_language is None
        assert job2 is not None
        assert job2.status is JobStatus.FAILED
        assert job2.last_error == "decode fail"


def test_update_analysis_partial_updates_and_preserves_updated_at(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = itertools.count(5000, 100)
    monkeypatch.setattr("plexsub.db._now_ts", lambda: next(ticks))

    with JobStore(tmp_path / "plexsub.db") as store:
        store.enqueue(make_media_item(rating_key="a1"))
        store.claim_next_pending()
        store.mark_done("a1", "/movies/Example.en.srt")

        initial = store.get_job("a1")
        assert initial is not None
        original_updated_at = initial.updated_at

        # No-op when all optional kwargs are None
        store.update_analysis("a1")
        after_noop = store.get_job("a1")
        assert after_noop == initial

        # Partial update 1: ASR quality analysis
        store.update_analysis(
            "a1",
            sub_source="asr",
            asr_risk_score=0.65,
            asr_risk_reason="word_loop,micro_cues",
        )
        mid = store.get_job("a1")
        assert mid is not None
        assert mid.updated_at == original_updated_at
        assert mid.sub_source == "asr"
        assert mid.asr_risk_score == pytest.approx(0.65)
        assert mid.asr_risk_reason == "word_loop,micro_cues"
        assert mid.sync_confidence is None
        assert mid.sync_offset_sec is None

        # Partial update 2: sync & media probe metadata preserve earlier fields & updated_at
        store.update_analysis(
            "a1",
            sync_confidence=0.95,
            sync_offset_sec=0.0,
            duration_sec=1420.5,
            audio_language="ja",
        )
        final = store.get_job("a1")
        assert final is not None
        assert final.updated_at == original_updated_at
        assert final.sub_source == "asr"
        assert final.asr_risk_score == pytest.approx(0.65)
        assert final.asr_risk_reason == "word_loop,micro_cues"
        assert final.sync_confidence == pytest.approx(0.95)
        assert final.sync_offset_sec == 0.0
        assert final.duration_sec == pytest.approx(1420.5)
        assert final.audio_language == "ja"


def test_record_provider_result_and_list_upgrade_candidates_cooldown_and_ordering(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = itertools.count(10_000, 10)
    monkeypatch.setattr("plexsub.db._now_ts", lambda: next(ticks))

    def _seed_done(
        store: JobStore,
        key: str,
        file_name: str,
        *,
        sub_source: str | None = "asr",
        risk: float | None = None,
    ) -> int:
        path = tmp_path / "movies" / file_name
        store.enqueue(make_media_item(rating_key=key, local_file_path=path))
        store.claim_next_pending()
        store.mark_done(key, str(path.with_suffix(".en.srt")))
        store.update_analysis(key, sub_source=sub_source, asr_risk_score=risk)
        job = store.get_job(key)
        assert job is not None
        return job.updated_at

    with JobStore(tmp_path / "plexsub.db") as store:
        # Eligible candidates:
        u_high = _seed_done(store, "k-high", "z_high.mkv", risk=0.9)
        _seed_done(store, "k-null-risk-a", "a_null.mkv", risk=None)
        _seed_done(store, "k-zero-risk-b", "b_zero.mkv", risk=0.0)
        _seed_done(store, "k-pending", "c_pending.mkv", risk=0.5)
        _seed_done(store, "k-expired-nomatch", "d_expired.mkv", risk=0.7)
        _seed_done(store, "k-null-check-mismatch", "e_nullcheck.mkv", risk=0.4)
        _seed_done(store, "k-boundary-mismatch", "f_boundary.mkv", risk=0.8)

        # Excluded candidates:
        _seed_done(store, "k-fresh-nomatch", "g_fresh.mkv", risk=0.99)
        _seed_done(store, "k-fresh-mismatch", "h_fresh_mis.mkv", risk=0.95)
        _seed_done(store, "k-applied", "i_applied.mkv", risk=0.85)
        _seed_done(store, "k-embedded", "j_embedded.mkv", sub_source="embedded", risk=0.9)
        _seed_done(store, "k-none-source", "k_unknown.mkv", sub_source=None, risk=0.9)

        store.enqueue(
            make_media_item(
                rating_key="k-skipped",
                local_file_path=tmp_path / "movies" / "l_skipped.mkv",
            )
        )
        store.claim_next_pending()
        store.mark_skipped("k-skipped", "embedded_sub")
        store.update_analysis("k-skipped", sub_source="asr", asr_risk_score=1.0)

        # Record provider states (now = 20_000, cooldown = 1_000 => cutoff = 19_000)
        store.record_provider_result(
            "k-pending",
            provider_name="opensubtitles",
            provider_status="pending",
            provider_hash="hash-pend",
            checked_at=19_999,
        )
        store.record_provider_result(
            "k-expired-nomatch",
            provider_name="opensubtitles",
            provider_status="no_match",
            provider_hash="hash-exp",
            checked_at=18_500,
        )
        store.record_provider_result(
            "k-boundary-mismatch",
            provider_name="opensubtitles",
            provider_status="rejected_mismatch",
            provider_hash="hash-bound",
            checked_at=19_000,  # <= cutoff
        )
        store.record_provider_result(
            "k-fresh-nomatch",
            provider_name="opensubtitles",
            provider_status="no_match",
            checked_at=19_001,  # > cutoff
        )
        store.record_provider_result(
            "k-fresh-mismatch",
            provider_name="opensubtitles",
            provider_status="rejected_mismatch",
            checked_at=19_500,
        )
        store.record_provider_result(
            "k-applied",
            provider_name="opensubtitles",
            provider_status="applied",
            provider_file_id="os-777",
            provider_hash="hash-app",
            sub_source="opensubtitles",
            sync_confidence=0.98,
            sync_offset_sec=0.12,
            asr_risk_score=0.0,
            asr_risk_reason="",
            checked_at=15_000,
        )
        # Manually insert a rejected_mismatch with NULL provider_checked_at
        with store._transaction(immediate=True) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET provider_name = 'opensubtitles',
                    provider_status = 'rejected_mismatch',
                    provider_checked_at = NULL
                WHERE rating_key = 'k-null-check-mismatch'
                """
            )

        # Verify record_provider_result kept original updated_at and default checked_at works
        store.record_provider_result(
            "k-high",
            provider_name="opensubtitles",
            provider_status="pending",
        )
        high_job = store.get_job("k-high")
        assert high_job is not None
        assert high_job.updated_at == u_high
        assert high_job.provider_checked_at is not None
        assert high_job.asr_risk_score == pytest.approx(0.9)

        applied_job = store.get_job("k-applied")
        assert applied_job is not None
        assert applied_job.provider_file_id == "os-777"
        assert applied_job.sub_source == "opensubtitles"
        assert applied_job.sync_confidence == pytest.approx(0.98)
        assert applied_job.sync_offset_sec == pytest.approx(0.12)
        assert applied_job.asr_risk_score == 0.0
        assert applied_job.asr_risk_reason == ""

        candidates = store.list_upgrade_candidates(cooldown_sec=1000, now=20_000)
        assert [c.rating_key for c in candidates] == [
            "k-high",                 # 0.9
            "k-boundary-mismatch",    # 0.8
            "k-expired-nomatch",      # 0.7
            "k-pending",              # 0.5
            "k-null-check-mismatch",  # 0.4
            "k-null-risk-a",          # NULL -> 0.0, a_null.mkv
            "k-zero-risk-b",          # 0.0, b_zero.mkv
        ]


def test_list_all_jobs_and_get_source_summary(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.list_all_jobs() == []
        assert store.get_source_summary() == {}

        store.enqueue(
            make_media_item(
                rating_key="k2",
                local_file_path=tmp_path / "movies" / "B.mkv",
            )
        )
        store.enqueue(
            make_media_item(
                rating_key="k1",
                local_file_path=tmp_path / "movies" / "A.mkv",
            )
        )
        store.enqueue(
            make_media_item(
                rating_key="k3",
                local_file_path=tmp_path / "movies" / "C.mkv",
            )
        )
        store.enqueue(
            make_media_item(
                rating_key="k4",
                local_file_path=tmp_path / "movies" / "D.mkv",
            )
        )

        store.update_analysis("k1", sub_source="asr")
        store.update_analysis("k2", sub_source="asr")
        store.update_analysis("k3", sub_source="opensubtitles")
        # k4 keeps sub_source = None -> counted under 'unknown'

        all_jobs = store.list_all_jobs()
        assert [job.rating_key for job in all_jobs] == ["k1", "k2", "k3", "k4"]
        assert store.get_source_summary() == {
            "asr": 2,
            "opensubtitles": 1,
            "unknown": 1,
        }


def test_reset_existing_to_pending_clears_analysis_and_provider_fields(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    path_v1 = tmp_path / "movies" / "Movie.mkv"
    path_v2 = tmp_path / "movies" / "Movie.v2.mkv"
    item_force = make_media_item(rating_key="r-force", local_file_path=path_v1, file_size=100)
    item_upgrade_v1 = make_media_item(rating_key="r-upg", local_file_path=path_v1, file_size=100)
    item_upgrade_v2 = make_media_item(rating_key="r-upg", local_file_path=path_v2, file_size=200)

    with JobStore(tmp_path / "plexsub.db") as store:
        for item in (item_force, item_upgrade_v1):
            store.enqueue(item)
            claimed = store.claim_next_pending()
            assert claimed is not None
            store.mark_done(item.rating_key, "/movies/Movie.en.srt")
            store.update_analysis(
                item.rating_key,
                sub_source="asr",
                asr_risk_score=0.55,
                asr_risk_reason="word_loop",
                sync_confidence=0.88,
                sync_offset_sec=-0.25,
                duration_sec=1420.5,
                audio_language="ja",
            )
            store.record_provider_result(
                item.rating_key,
                provider_name="opensubtitles",
                provider_status="no_match",
                provider_hash="deadbeef",
                provider_file_id="os-1",
                checked_at=123456,
            )

        assert store.enqueue(item_force, force=True) == "enqueued"
        assert store.enqueue(item_upgrade_v2) == "upgraded"

        for key in ("r-force", "r-upg"):
            reset_job = store.get_job(key)
            assert reset_job is not None
            assert reset_job.status is JobStatus.PENDING
            assert reset_job.sub_source is None
            assert reset_job.asr_risk_score is None
            assert reset_job.asr_risk_reason is None
            assert reset_job.sync_confidence is None
            assert reset_job.sync_offset_sec is None
            assert reset_job.provider_name is None
            assert reset_job.provider_file_id is None
            assert reset_job.provider_hash is None
            assert reset_job.provider_checked_at is None
            assert reset_job.provider_status is None
            assert reset_job.duration_sec is None
            assert reset_job.audio_language is None


def test_enqueue_many_and_update_analyses_batch(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = itertools.count(9000, 50)
    monkeypatch.setattr("plexsub.db._now_ts", lambda: next(ticks))

    with JobStore(tmp_path / "plexsub.db") as store:
        assert store.enqueue_many([]) == {"enqueued": 0, "upgraded": 0, "unchanged": 0}
        assert store.update_analyses_batch([]) == 0

        item1 = make_media_item(rating_key="b1", file_size=100)
        item2 = make_media_item(rating_key="b2", file_size=200)
        assert store.enqueue_many([item1, item2, item1]) == {
            "enqueued": 2,
            "upgraded": 0,
            "unchanged": 1,
        }

        store.claim_next_pending()
        store.mark_done("b1", "/movies/b1.en.srt")
        orig_b1 = store.get_job("b1")
        assert orig_b1 is not None

        applied = store.update_analyses_batch(
            [
                ("b1", "asr", 0.7, "word_loop"),
                ("b2", "human_existing", 0.0, "clean"),
            ]
        )
        assert applied == 2
        updated_b1 = store.get_job("b1")
        assert updated_b1 is not None
        assert updated_b1.updated_at == orig_b1.updated_at
        assert updated_b1.sub_source == "asr"
        assert updated_b1.asr_risk_score == pytest.approx(0.7)

        upgraded_b1 = make_media_item(rating_key="b1", file_size=999)
        assert store.enqueue_many([upgraded_b1, item2]) == {
            "enqueued": 0,
            "upgraded": 1,
            "unchanged": 1,
        }
