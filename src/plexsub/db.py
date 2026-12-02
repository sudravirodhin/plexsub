"""SQLite WAL queue, dedup/upgrade tracking, and watermark persistence."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType

from plexsub.models import JobRecord, JobStatus, MediaItem, Watermark

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("sub_source", "TEXT"),
    ("asr_risk_score", "REAL"),
    ("asr_risk_reason", "TEXT"),
    ("sync_confidence", "REAL"),
    ("sync_offset_sec", "REAL"),
    ("provider_name", "TEXT"),
    ("provider_file_id", "TEXT"),
    ("provider_hash", "TEXT"),
    ("provider_checked_at", "INTEGER"),
    ("provider_status", "TEXT"),
    ("duration_sec", "REAL"),
    ("audio_language", "TEXT"),
)


def _now_ts() -> int:
    """Return current Unix epoch timestamp in integer seconds."""
    return int(time.time())


def _opt_str(row: sqlite3.Row, key: str) -> str | None:
    val = row[key]
    return str(val) if val is not None else None


def _opt_float(row: sqlite3.Row, key: str) -> float | None:
    val = row[key]
    return float(val) if val is not None else None


def _opt_int(row: sqlite3.Row, key: str) -> int | None:
    val = row[key]
    return int(val) if val is not None else None


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    """Convert a SQLite row from the jobs table into a JobRecord."""
    return JobRecord(
        rating_key=str(row["rating_key"]),
        library_name=str(row["library_name"]),
        media_type=str(row["media_type"]),
        title=str(row["title"]),
        file_path=str(row["file_path"]),
        file_size=int(row["file_size"]),
        file_mtime=int(row["file_mtime"]),
        added_at=int(row["added_at"]),
        status=JobStatus(str(row["status"])),
        skip_reason=_opt_str(row, "skip_reason"),
        srt_path=_opt_str(row, "srt_path"),
        attempts=int(row["attempts"]),
        last_error=_opt_str(row, "last_error"),
        updated_at=int(row["updated_at"]),
        sub_source=_opt_str(row, "sub_source"),
        asr_risk_score=_opt_float(row, "asr_risk_score"),
        asr_risk_reason=_opt_str(row, "asr_risk_reason"),
        sync_confidence=_opt_float(row, "sync_confidence"),
        sync_offset_sec=_opt_float(row, "sync_offset_sec"),
        provider_name=_opt_str(row, "provider_name"),
        provider_file_id=_opt_str(row, "provider_file_id"),
        provider_hash=_opt_str(row, "provider_hash"),
        provider_checked_at=_opt_int(row, "provider_checked_at"),
        provider_status=_opt_str(row, "provider_status"),
        duration_sec=_opt_float(row, "duration_sec"),
        audio_language=_opt_str(row, "audio_language"),
    )


def _row_to_watermark(row: sqlite3.Row) -> Watermark:
    """Convert a SQLite row from the watermarks table into a Watermark."""
    return Watermark(
        library_name=str(row["library_name"]),
        last_added_at=int(row["last_added_at"]),
        last_run_at=int(row["last_run_at"]),
    )


class JobStore:
    """Thread-safe SQLite WAL persistence store for subtitle jobs and watermarks."""

    def __init__(self, db_path: Path | str) -> None:
        raw_path = str(db_path)
        if raw_path != ":memory:" and not raw_path.startswith("file:"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        # Configure busy_timeout before switching journal_mode so concurrent openers wait cleanly.
        self._conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self.init_schema()

    def __enter__(self) -> JobStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed JobStore.")

    @contextmanager
    def _transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._ensure_open()
            begin_stmt = "BEGIN IMMEDIATE" if immediate else "BEGIN"
            self._conn.execute(begin_stmt)
            try:
                yield self._conn
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    def init_schema(self) -> None:
        """Create tables and indexes idempotently and migrate missing columns."""
        with self._transaction(immediate=True) as conn:
            conn.execute(
                """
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
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_status_added
                ON jobs(status, added_at DESC)
                """
            )
            existing_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            for col_name, col_type in _MIGRATION_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_upgrade
                ON jobs(sub_source, provider_status, asr_risk_score DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watermarks (
                    library_name    TEXT PRIMARY KEY,
                    last_added_at   INTEGER NOT NULL,
                    last_run_at     INTEGER NOT NULL
                )
                """
            )

    def reset_stale_processing(self) -> int:
        """Reset all processing jobs back to pending on startup."""
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    updated_at = ?
                WHERE status = ?
                """,
                (JobStatus.PENDING.value, now, JobStatus.PROCESSING.value),
            )
            return cursor.rowcount

    def _reset_existing_to_pending(
        self,
        conn: sqlite3.Connection,
        item: MediaItem,
        now: int,
    ) -> None:
        conn.execute(
            """
            UPDATE jobs
            SET library_name = ?,
                media_type = ?,
                title = ?,
                file_path = ?,
                file_size = ?,
                file_mtime = ?,
                added_at = ?,
                status = ?,
                skip_reason = NULL,
                srt_path = NULL,
                attempts = 0,
                last_error = NULL,
                updated_at = ?,
                sub_source = NULL,
                asr_risk_score = NULL,
                asr_risk_reason = NULL,
                sync_confidence = NULL,
                sync_offset_sec = NULL,
                provider_name = NULL,
                provider_file_id = NULL,
                provider_hash = NULL,
                provider_checked_at = NULL,
                provider_status = NULL,
                duration_sec = NULL,
                audio_language = NULL
            WHERE rating_key = ?
            """,
            (
                item.library_name,
                item.media_type,
                item.title,
                str(item.local_file_path),
                item.file_size,
                item.file_mtime,
                item.added_at,
                JobStatus.PENDING.value,
                now,
                item.rating_key,
            ),
        )

    def _enqueue_one(
        self,
        conn: sqlite3.Connection,
        item: MediaItem,
        *,
        force: bool,
        now: int,
    ) -> str:
        file_path_str = str(item.local_file_path)
        existing = conn.execute(
            """
            SELECT status, file_path, file_size, file_mtime
            FROM jobs
            WHERE rating_key = ?
            """,
            (item.rating_key,),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO jobs (
                    rating_key,
                    library_name,
                    media_type,
                    title,
                    file_path,
                    file_size,
                    file_mtime,
                    added_at,
                    status,
                    skip_reason,
                    srt_path,
                    attempts,
                    last_error,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, NULL, ?)
                """,
                (
                    item.rating_key,
                    item.library_name,
                    item.media_type,
                    item.title,
                    file_path_str,
                    item.file_size,
                    item.file_mtime,
                    item.added_at,
                    JobStatus.PENDING.value,
                    now,
                ),
            )
            return "enqueued"

        if force:
            self._reset_existing_to_pending(conn, item, now)
            return "enqueued"

        existing_status = str(existing["status"])
        if existing_status in (JobStatus.PENDING.value, JobStatus.PROCESSING.value):
            return "unchanged"

        if existing_status in (JobStatus.DONE.value, JobStatus.SKIPPED.value):
            existing_sig = (
                str(existing["file_path"]),
                int(existing["file_size"]),
                int(existing["file_mtime"]),
            )
            incoming_sig = (file_path_str, item.file_size, item.file_mtime)
            if existing_sig != incoming_sig:
                self._reset_existing_to_pending(conn, item, now)
                return "upgraded"

        return "unchanged"

    def enqueue(self, item: MediaItem, force: bool = False) -> str:
        """Insert or upgrade a media item job; returns enqueued, upgraded, or unchanged."""
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            return self._enqueue_one(conn, item, force=force, now=now)

    def enqueue_many(self, items: Iterable[MediaItem], force: bool = False) -> dict[str, int]:
        """Batch-enqueue media items in a single transaction; returns status counts."""
        outcomes: dict[str, int] = {"enqueued": 0, "upgraded": 0, "unchanged": 0}
        item_list = list(items)
        if not item_list:
            return outcomes

        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            for item in item_list:
                result = self._enqueue_one(conn, item, force=force, now=now)
                outcomes[result] = outcomes.get(result, 0) + 1
        return outcomes

    def claim_next_pending(self) -> JobRecord | None:
        """Atomically claim the newest pending job by added_at DESC."""
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT rating_key
                FROM jobs
                WHERE status = ?
                ORDER BY added_at DESC, rowid ASC
                LIMIT 1
                """,
                (JobStatus.PENDING.value,),
            ).fetchone()
            if row is None:
                return None

            rating_key = str(row["rating_key"])
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    attempts = attempts + 1,
                    updated_at = ?
                WHERE rating_key = ?
                """,
                (JobStatus.PROCESSING.value, now, rating_key),
            )
            claimed = conn.execute(
                "SELECT * FROM jobs WHERE rating_key = ?",
                (rating_key,),
            ).fetchone()
            return _row_to_job(claimed) if claimed is not None else None

    def _set_job_outcome(
        self,
        rating_key: str,
        *,
        status: JobStatus,
        skip_reason: str | None,
        srt_path: str | None,
        last_error: str | None,
    ) -> None:
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    skip_reason = ?,
                    srt_path = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE rating_key = ?
                """,
                (status.value, skip_reason, srt_path, last_error, now, rating_key),
            )

    def mark_done(self, rating_key: str, srt_path: str) -> None:
        """Mark a job as completed with its generated sidecar path."""
        self._set_job_outcome(
            rating_key,
            status=JobStatus.DONE,
            skip_reason=None,
            srt_path=srt_path,
            last_error=None,
        )

    def mark_skipped(self, rating_key: str, reason: str) -> None:
        """Mark a job as skipped with an explanatory reason."""
        self._set_job_outcome(
            rating_key,
            status=JobStatus.SKIPPED,
            skip_reason=reason,
            srt_path=None,
            last_error=None,
        )

    def mark_failed(self, rating_key: str, error: str) -> None:
        """Mark a job as failed and record the error message."""
        self._set_job_outcome(
            rating_key,
            status=JobStatus.FAILED,
            skip_reason=None,
            srt_path=None,
            last_error=error,
        )

    def requeue_failed(self, max_attempts: int | None = None) -> int:
        """Requeue failed jobs to pending, optionally bounded by max_attempts."""
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            if max_attempts is None:
                cursor = conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        last_error = NULL,
                        updated_at = ?
                    WHERE status = ?
                    """,
                    (JobStatus.PENDING.value, now, JobStatus.FAILED.value),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        last_error = NULL,
                        updated_at = ?
                    WHERE status = ?
                      AND attempts < ?
                    """,
                    (JobStatus.PENDING.value, now, JobStatus.FAILED.value, max_attempts),
                )
            return cursor.rowcount

    def get_watermark(self, library_name: str) -> Watermark | None:
        """Fetch the incremental polling watermark for a library, if present."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                """
                SELECT library_name, last_added_at, last_run_at
                FROM watermarks
                WHERE library_name = ?
                """,
                (library_name,),
            ).fetchone()
            return _row_to_watermark(row) if row is not None else None

    def set_watermark(self, library_name: str, last_added_at: int) -> None:
        """Insert or update the incremental polling watermark for a library."""
        now = _now_ts()
        with self._transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO watermarks (library_name, last_added_at, last_run_at)
                VALUES (?, ?, ?)
                ON CONFLICT(library_name) DO UPDATE SET
                    last_added_at = excluded.last_added_at,
                    last_run_at = excluded.last_run_at
                """,
                (library_name, last_added_at, now),
            )

    def get_status_summary(self) -> dict[str, int]:
        """Return counts for all five JobStatus values."""
        summary: dict[str, int] = {status.value: 0 for status in JobStatus}
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status"
            ).fetchall()
            for row in rows:
                summary[str(row["status"])] = int(row["cnt"])
        return summary

    def list_recent_errors(self, limit: int = 20) -> list[JobRecord]:
        """Return the most recently updated failed jobs."""
        if limit <= 0:
            return []
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT *
                FROM jobs
                WHERE status = ?
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (JobStatus.FAILED.value, limit),
            ).fetchall()
            return [_row_to_job(row) for row in rows]

    def get_job(self, rating_key: str) -> JobRecord | None:
        """Fetch a single job record by rating_key, if present."""
        with self._lock:
            self._ensure_open()
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE rating_key = ?",
                (rating_key,),
            ).fetchone()
            return _row_to_job(row) if row is not None else None

    @staticmethod
    def _apply_field_updates(
        conn: sqlite3.Connection,
        rating_key: str,
        fields: Mapping[str, str | float | int | None],
    ) -> bool:
        """Apply non-None column updates on ``conn`` without altering updated_at."""
        non_null = [(col, val) for col, val in fields.items() if val is not None]
        if not non_null:
            return False
        assignments = ", ".join(f"{col} = ?" for col, _ in non_null)
        params: list[str | float | int] = [val for _, val in non_null]
        params.append(rating_key)
        conn.execute(
            f"UPDATE jobs SET {assignments} WHERE rating_key = ?",
            params,
        )
        return True

    def _update_fields(
        self,
        rating_key: str,
        fields: Mapping[str, str | float | int | None],
    ) -> None:
        """Update non-None columns on a job row without modifying updated_at."""
        non_null = {col: val for col, val in fields.items() if val is not None}
        if not non_null:
            return
        with self._transaction(immediate=True) as conn:
            self._apply_field_updates(conn, rating_key, non_null)

    def update_analyses_batch(
        self,
        updates: Sequence[tuple[str, str | None, float | None, str | None]],
    ) -> int:
        """Batch-update analysis fields across multiple jobs in a single transaction."""
        if not updates:
            return 0
        applied = 0
        with self._transaction(immediate=True) as conn:
            for rating_key, sub_source, asr_risk_score, asr_risk_reason in updates:
                if self._apply_field_updates(
                    conn,
                    rating_key,
                    {
                        "sub_source": sub_source,
                        "asr_risk_score": asr_risk_score,
                        "asr_risk_reason": asr_risk_reason,
                    },
                ):
                    applied += 1
        return applied

    def update_analysis(
        self,
        rating_key: str,
        *,
        sub_source: str | None = None,
        asr_risk_score: float | None = None,
        asr_risk_reason: str | None = None,
        sync_confidence: float | None = None,
        sync_offset_sec: float | None = None,
        duration_sec: float | None = None,
        audio_language: str | None = None,
    ) -> None:
        """Update non-None analysis fields on a job without altering updated_at."""
        self._update_fields(
            rating_key,
            {
                "sub_source": sub_source,
                "asr_risk_score": asr_risk_score,
                "asr_risk_reason": asr_risk_reason,
                "sync_confidence": sync_confidence,
                "sync_offset_sec": sync_offset_sec,
                "duration_sec": duration_sec,
                "audio_language": audio_language,
            },
        )

    def record_provider_result(
        self,
        rating_key: str,
        *,
        provider_name: str,
        provider_status: str,
        provider_hash: str | None = None,
        provider_file_id: str | None = None,
        sub_source: str | None = None,
        sync_confidence: float | None = None,
        sync_offset_sec: float | None = None,
        asr_risk_score: float | None = None,
        asr_risk_reason: str | None = None,
        checked_at: int | None = None,
    ) -> None:
        """Record subtitle provider lookup/application state without altering updated_at."""
        resolved_checked_at = checked_at if checked_at is not None else _now_ts()
        self._update_fields(
            rating_key,
            {
                "provider_name": provider_name,
                "provider_status": provider_status,
                "provider_checked_at": resolved_checked_at,
                "provider_hash": provider_hash,
                "provider_file_id": provider_file_id,
                "sub_source": sub_source,
                "sync_confidence": sync_confidence,
                "sync_offset_sec": sync_offset_sec,
                "asr_risk_score": asr_risk_score,
                "asr_risk_reason": asr_risk_reason,
            },
        )

    def list_all_jobs(self) -> list[JobRecord]:
        """Return all persisted jobs ordered by file_path ascending."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY file_path ASC, rating_key ASC"
            ).fetchall()
            return [_row_to_job(row) for row in rows]

    def list_upgrade_candidates(
        self,
        *,
        cooldown_sec: int,
        now: int | None = None,
    ) -> list[JobRecord]:
        """Return done ASR jobs eligible for provider upgrade, highest risk first."""
        cutoff = (now if now is not None else _now_ts()) - cooldown_sec
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT *
                FROM jobs
                WHERE status = ?
                  AND sub_source = 'asr'
                  AND (
                      provider_status IS NULL
                      OR provider_status = 'pending'
                      OR (
                          provider_status IN ('no_match', 'rejected_mismatch')
                          AND (provider_checked_at IS NULL OR provider_checked_at <= ?)
                      )
                  )
                ORDER BY COALESCE(asr_risk_score, 0.0) DESC, file_path ASC
                """,
                (JobStatus.DONE.value, cutoff),
            ).fetchall()
            return [_row_to_job(row) for row in rows]

    def get_source_summary(self) -> dict[str, int]:
        """Return job counts grouped by subtitle source (or 'unknown')."""
        summary: dict[str, int] = {}
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT COALESCE(sub_source, 'unknown') AS source, COUNT(*) AS cnt
                FROM jobs
                GROUP BY COALESCE(sub_source, 'unknown')
                ORDER BY source ASC
                """
            ).fetchall()
            for row in rows:
                summary[str(row["source"])] = int(row["cnt"])
        return summary


__all__ = ["JobStore"]
