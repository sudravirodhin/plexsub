"""Unit tests for plexsub.cli."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

import plexsub.cli as cli_mod
from plexsub.cli import app, parse_since
from plexsub.config import Config
from plexsub.db import JobStore
from plexsub.models import MediaItem

runner = CliRunner()


def _write_config_toml(tmp_path: Path, db_path: Path | None = None) -> Path:
    """Write a minimal valid config.toml into tmp_path and return its path."""
    resolved_db = db_path or (tmp_path / "plexsub.db")
    cfg_path = tmp_path / "config.toml"
    movies_dir = (tmp_path / "movies").as_posix()
    tv_dir = (tmp_path / "tv").as_posix()
    cfg_path.write_text(
        "\n".join(
            [
                "[plex]",
                'url = "http://127.0.0.1:32400"',
                'token = "test-token"',
                'libraries = ["Movies", "TV Shows"]',
                "",
                "[plex.path_map]",
                f'"/data/movies" = "{movies_dir}"',
                f'"/data/tv" = "{tv_dir}"',
                "",
                "[asr]",
                'device = "cpu"',
                'compute_type = "int8"',
                "",
                "[webhook]",
                'host = "0.0.0.0"',
                "port = 9191",
                "",
                "[storage]",
                f'db_path = "{resolved_db.as_posix()}"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return cfg_path


class _StubRuntime:
    """Test double bundle for PlexClient, Transcriber, OllamaPostProcessor, and SubtitleWorker."""

    def __init__(self) -> None:
        self.plex = MagicMock()
        self.plex.iter_library_items.return_value = []
        self.plex.resolve_rating_key.return_value = []

        self.transcriber = MagicMock()
        self.postprocessor = MagicMock()

        self.worker = MagicMock()
        self.worker.drain_once.return_value = {"done": 0, "skipped": 0, "failed": 0}
        self.worker_init_calls: list[dict[str, Any]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Patch runtime dependencies on plexsub.cli."""
        monkeypatch.setattr(cli_mod, "PlexClient", lambda config: self.plex)
        monkeypatch.setattr(cli_mod, "Transcriber", lambda config: self.transcriber)
        monkeypatch.setattr(
            cli_mod, "OllamaPostProcessor", lambda config: self.postprocessor
        )

        def _make_worker(
            config: Config,
            store: JobStore,
            plex: Any,
            transcriber: Any,
            postprocessor: Any,
        ) -> MagicMock:
            self.worker_init_calls.append(
                {
                    "config": config,
                    "store": store,
                    "plex": plex,
                    "transcriber": transcriber,
                    "postprocessor": postprocessor,
                }
            )
            return self.worker

        monkeypatch.setattr(cli_mod, "SubtitleWorker", _make_worker)


# ---------------------------------------------------------------------------
# parse_since tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "expected_offset"),
    [
        ("0s", 0),
        ("90s", 90),
        ("30m", 30 * 60),
        ("24h", 24 * 3600),
        (" 7D ", 7 * 86400),
        ("2w", 2 * 604800),
    ],
)
def test_parse_since_relative_durations(
    monkeypatch: pytest.MonkeyPatch, expr: str, expected_offset: int
) -> None:
    """Relative durations subtract exact seconds from current epoch time."""
    monkeypatch.setattr(cli_mod.time, "time", lambda: 1_700_000_000.9)
    assert parse_since(expr) == 1_700_000_000 - expected_offset


def test_parse_since_iso8601_formats() -> None:
    """ISO-8601 strings with Z, explicit offset, naive datetime, and date-only parse to UTC."""
    expected_dt = int(datetime(2025, 1, 15, 12, 30, 0, tzinfo=UTC).timestamp())
    assert parse_since("2025-01-15T12:30:00Z") == expected_dt
    assert parse_since("2025-01-15T14:30:00+02:00") == expected_dt
    assert parse_since("2025-01-15T12:30:00") == expected_dt

    expected_date = int(datetime(2025, 1, 15, 0, 0, 0, tzinfo=UTC).timestamp())
    assert parse_since("2025-01-15") == expected_date


@pytest.mark.parametrize("bad", ["", "   ", "-5h", "1.5h", "10y", "not-a-date", "24"])
def test_parse_since_invalid_raises_value_error(bad: str) -> None:
    """Malformed durations or timestamps raise ValueError."""
    with pytest.raises(ValueError):
        parse_since(bad)


# ---------------------------------------------------------------------------
# Validation & config error tests
# ---------------------------------------------------------------------------


def test_sync_requires_exactly_one_of_all_or_new(tmp_path: Path) -> None:
    """sync rejects missing or combined --all and --new flags with exit code 2."""
    cfg_path = _write_config_toml(tmp_path)

    res_neither = runner.invoke(app, ["sync", "--config", str(cfg_path)])
    assert res_neither.exit_code == 2

    res_both = runner.invoke(app, ["sync", "--all", "--new", "--config", str(cfg_path)])
    assert res_both.exit_code == 2


def test_sync_rejects_since_with_all_and_invalid_since(tmp_path: Path) -> None:
    """sync rejects --since combined with --all and invalid --since strings."""
    cfg_path = _write_config_toml(tmp_path)

    res_all_since = runner.invoke(
        app, ["sync", "--all", "--since", "24h", "--config", str(cfg_path)]
    )
    assert res_all_since.exit_code == 2

    res_bad_since = runner.invoke(
        app, ["sync", "--new", "--since", "bogus", "--config", str(cfg_path)]
    )
    assert res_bad_since.exit_code == 2


def test_missing_or_invalid_config_exits_nonzero(tmp_path: Path) -> None:
    """Missing or corrupt TOML config exits cleanly with non-zero status."""
    missing = tmp_path / "does_not_exist.toml"
    res_missing = runner.invoke(app, ["status", "--config", str(missing)])
    assert res_missing.exit_code == 1
    assert "Configuration error" in res_missing.output

    broken = tmp_path / "broken.toml"
    broken.write_text("[plex\nbad = ???", encoding="utf-8")
    res_broken = runner.invoke(app, ["status", "--config", str(broken)])
    assert res_broken.exit_code == 1
    assert "Configuration error" in res_broken.output


# ---------------------------------------------------------------------------
# sync command tests
# ---------------------------------------------------------------------------


def test_sync_all_enqueues_updates_watermarks_and_drains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """sync --all enqueues items, sets per-library watermarks (now on empty), and drains."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    movie_1 = make_media_item(rating_key="101", library_name="Movies", added_at=1_700_000_100)
    movie_2 = make_media_item(
        rating_key="102",
        library_name="Movies",
        title="Second Movie",
        plex_file_path="/data/movies/Second.mkv",
        local_file_path=tmp_path / "movies" / "Second.mkv",
        added_at=1_700_000_500,
    )

    runtime = _StubRuntime()
    runtime.plex.iter_library_items.side_effect = (
        lambda lib, added_after=None: [movie_1, movie_2] if lib == "Movies" else []
    )
    runtime.worker.drain_once.return_value = {"done": 2, "skipped": 0, "failed": 0}
    runtime.install(monkeypatch)
    monkeypatch.setattr(cli_mod.time, "time", lambda: 1_700_009_999.0)

    res = runner.invoke(app, ["sync", "--all", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "enqueued=2" in res.output
    assert "done=2" in res.output

    runtime.plex.iter_library_items.assert_any_call("Movies", added_after=None)
    runtime.plex.iter_library_items.assert_any_call("TV Shows", added_after=None)
    runtime.worker.drain_once.assert_called_once_with(limit=None, force=False)
    runtime.transcriber.unload.assert_called_once()

    store = JobStore(db_path)
    try:
        summary = store.get_status_summary()
        assert summary["pending"] == 2
        movies_wm = store.get_watermark("Movies")
        tv_wm = store.get_watermark("TV Shows")
        assert movies_wm is not None and movies_wm.last_added_at == 1_700_000_500
        assert tv_wm is not None and tv_wm.last_added_at == 1_700_009_999
    finally:
        store.close()


def test_sync_library_filter_force_and_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """sync --library restricts scanned libraries and forwards --force and --limit."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)
    item = make_media_item(rating_key="201", library_name="Movies", added_at=1_700_000_200)

    runtime = _StubRuntime()
    runtime.plex.iter_library_items.return_value = [item]
    runtime.install(monkeypatch)

    res = runner.invoke(
        app,
        [
            "sync",
            "--all",
            "--library",
            "Movies",
            "--force",
            "--limit",
            "3",
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 0, res.output
    runtime.plex.iter_library_items.assert_called_once_with("Movies", added_after=None)
    runtime.worker.drain_once.assert_called_once_with(limit=3, force=True)


def test_sync_new_uses_watermark_and_does_not_invent_empty_watermark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """sync --new reads existing watermarks and leaves empty libraries' watermarks unchanged."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.set_watermark("Movies", 1_700_000_000)
    store.close()

    new_movie = make_media_item(rating_key="301", library_name="Movies", added_at=1_700_000_800)

    runtime = _StubRuntime()
    runtime.plex.iter_library_items.side_effect = (
        lambda lib, added_after=None: [new_movie] if lib == "Movies" else []
    )
    runtime.install(monkeypatch)

    res = runner.invoke(app, ["sync", "--new", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output

    runtime.plex.iter_library_items.assert_any_call("Movies", added_after=1_700_000_000)
    runtime.plex.iter_library_items.assert_any_call("TV Shows", added_after=None)

    store = JobStore(db_path)
    try:
        movies_wm = store.get_watermark("Movies")
        assert movies_wm is not None and movies_wm.last_added_at == 1_700_000_800
        assert store.get_watermark("TV Shows") is None
    finally:
        store.close()


def test_sync_new_with_since_overrides_watermark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sync --new --since passes parsed timestamp instead of stored watermark."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.set_watermark("Movies", 1_600_000_000)
    store.close()

    runtime = _StubRuntime()
    runtime.install(monkeypatch)
    monkeypatch.setattr(cli_mod.time, "time", lambda: 1_700_010_000.0)

    res = runner.invoke(
        app, ["sync", "--new", "--since", "1h", "--library", "Movies", "--config", str(cfg_path)]
    )
    assert res.exit_code == 0, res.output
    runtime.plex.iter_library_items.assert_called_once_with(
        "Movies", added_after=1_700_010_000 - 3600
    )


def test_sync_dry_run_does_not_create_db_or_run_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """sync --dry-run previews items without creating DB files or calling worker."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)
    item = make_media_item(rating_key="401", title="Dry Run Film")

    runtime = _StubRuntime()
    runtime.plex.iter_library_items.side_effect = (
        lambda lib, added_after=None: [item] if lib == "Movies" else []
    )
    runtime.install(monkeypatch)

    res = runner.invoke(app, ["sync", "--all", "--dry-run", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "Dry Run Film" in res.output
    assert "1 item(s) would be queued" in res.output
    assert not db_path.exists()
    runtime.worker.drain_once.assert_not_called()
    runtime.transcriber.unload.assert_not_called()


def test_sync_dry_run_new_reads_existing_watermark_without_mutating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """sync --new --dry-run reads existing DB watermark without adding jobs or altering DB."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.set_watermark("Movies", 1_700_000_050)
    store.close()

    item = make_media_item(rating_key="402", title="Preview New", added_at=1_700_000_900)
    runtime = _StubRuntime()
    runtime.plex.iter_library_items.side_effect = (
        lambda lib, added_after=None: [item] if lib == "Movies" else []
    )
    runtime.install(monkeypatch)

    res = runner.invoke(
        app,
        ["sync", "--new", "--dry-run", "--limit", "2", "--config", str(cfg_path)],
    )
    assert res.exit_code == 0, res.output
    assert "Preview New" in res.output
    assert "(process limit: 2)" in res.output
    runtime.plex.iter_library_items.assert_any_call("Movies", added_after=1_700_000_050)
    runtime.worker.drain_once.assert_not_called()

    store = JobStore(db_path)
    try:
        assert store.get_status_summary()["pending"] == 0
        wm = store.get_watermark("Movies")
        assert wm is not None and wm.last_added_at == 1_700_000_050
    finally:
        store.close()


def test_sync_unloads_transcriber_on_worker_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """sync always unloads transcriber and closes store even if drain_once fails."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    runtime = _StubRuntime()
    runtime.worker.drain_once.side_effect = RuntimeError("gpu failure")
    runtime.install(monkeypatch)

    res = runner.invoke(app, ["sync", "--all", "--config", str(cfg_path)])
    assert res.exit_code != 0
    runtime.transcriber.unload.assert_called_once()


# ---------------------------------------------------------------------------
# serve command tests
# ---------------------------------------------------------------------------


def test_serve_starts_worker_runs_uvicorn_and_stops_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """serve initializes store, wires webhook app, starts worker, runs uvicorn, and stops worker."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    runtime = _StubRuntime()
    runtime.install(monkeypatch)

    fake_fastapi = object()
    captured_callback: list[Callable[[str, str], None]] = []

    def _fake_create_app(
        config: Config, on_new_rating_key: Callable[[str, str], None]
    ) -> object:
        captured_callback.append(on_new_rating_key)
        return fake_fastapi

    uvicorn_calls: list[tuple[object, str, int]] = []

    def _fake_uvicorn_run(app_obj: object, host: str, port: int) -> None:
        uvicorn_calls.append((app_obj, host, port))

    monkeypatch.setattr(cli_mod, "create_app", _fake_create_app)
    monkeypatch.setattr(cli_mod.uvicorn, "run", _fake_uvicorn_run)

    res = runner.invoke(app, ["serve", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert len(captured_callback) == 1
    assert uvicorn_calls == [(fake_fastapi, "0.0.0.0", 9191)]
    runtime.worker.start.assert_called_once()
    runtime.worker.stop.assert_called_once()


def test_serve_catchup_and_webhook_callback_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """serve --catchup scans watermarks before start; webhook callback enqueues & notifies."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.set_watermark("Movies", 1_700_000_100)
    store.close()

    catchup_item = make_media_item(
        rating_key="501", library_name="Movies", added_at=1_700_000_500
    )
    webhook_newer = make_media_item(
        rating_key="502",
        library_name="Movies",
        title="Webhook New",
        plex_file_path="/data/movies/WebhookNew.mkv",
        local_file_path=tmp_path / "movies" / "WebhookNew.mkv",
        added_at=1_700_000_900,
    )
    webhook_older = make_media_item(
        rating_key="503",
        library_name="Movies",
        title="Webhook Older",
        plex_file_path="/data/movies/WebhookOlder.mkv",
        local_file_path=tmp_path / "movies" / "WebhookOlder.mkv",
        added_at=1_700_000_200,
    )

    runtime = _StubRuntime()
    runtime.plex.iter_library_items.side_effect = (
        lambda lib, added_after=None: [catchup_item] if lib == "Movies" else []
    )
    runtime.plex.resolve_rating_key.side_effect = lambda rk: {
        "502": [webhook_newer],
        "503": [webhook_older],
        "999": [],
    }.get(rk, [])
    runtime.install(monkeypatch)

    fake_fastapi = object()
    uvicorn_calls: list[tuple[str, int]] = []

    def _fake_create_app(
        config: Config, on_new_rating_key: Callable[[str, str], None]
    ) -> object:
        # Simulate webhook calls while server is running (before store.close in finally)
        on_new_rating_key("502", "library.new")
        on_new_rating_key("503", "library.new")
        on_new_rating_key("999", "library.new")
        return fake_fastapi

    def _fake_uvicorn_run(app_obj: object, host: str, port: int) -> None:
        uvicorn_calls.append((host, port))
        raise RuntimeError("stop server")

    monkeypatch.setattr(cli_mod, "create_app", _fake_create_app)
    monkeypatch.setattr(cli_mod.uvicorn, "run", _fake_uvicorn_run)

    res = runner.invoke(
        app,
        [
            "serve",
            "--catchup",
            "--host",
            "127.0.0.1",
            "--port",
            "9999",
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code != 0
    assert uvicorn_calls == [("127.0.0.1", 9999)]
    runtime.plex.iter_library_items.assert_any_call("Movies", added_after=1_700_000_100)
    # Only 502 and 503 returned items; 999 returned [] so notify_new_work called twice
    assert runtime.worker.notify_new_work.call_count == 2
    runtime.worker.stop.assert_called_once()

    store = JobStore(db_path)
    try:
        assert store.get_status_summary()["pending"] == 3
        wm = store.get_watermark("Movies")
        # Watermark must not regress from 1_700_000_900 back to 1_700_000_200
        assert wm is not None and wm.last_added_at == 1_700_000_900
    finally:
        store.close()


# ---------------------------------------------------------------------------
# retry command tests
# ---------------------------------------------------------------------------


def test_retry_requeues_failed_and_drains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """retry requeues eligible failed jobs and calls worker.drain_once(limit=...)."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    item_1 = make_media_item(rating_key="601")
    item_2 = make_media_item(
        rating_key="602",
        plex_file_path="/data/movies/Two.mkv",
        local_file_path=tmp_path / "movies" / "Two.mkv",
    )
    store.enqueue(item_1)
    store.enqueue(item_2)
    store.claim_next_pending()
    store.mark_failed("601", "boom 1")
    store.claim_next_pending()
    store.mark_failed("602", "boom 2")
    store.claim_next_pending()  # only 601/602 failed; 601 has 1 attempt
    store.close()

    runtime = _StubRuntime()
    runtime.worker.drain_once.return_value = {"done": 2, "skipped": 0, "failed": 0}
    runtime.install(monkeypatch)

    res = runner.invoke(
        app,
        ["retry", "--max-attempts", "3", "--limit", "5", "--config", str(cfg_path)],
    )
    assert res.exit_code == 0, res.output
    assert "requeued=2" in res.output
    assert "done=2" in res.output
    runtime.worker.drain_once.assert_called_once_with(limit=5)
    runtime.transcriber.unload.assert_called_once()


def test_retry_skips_drain_when_nothing_to_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """retry skips worker.drain_once when no failed or pending jobs exist."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    runtime = _StubRuntime()
    runtime.install(monkeypatch)

    res = runner.invoke(app, ["retry", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "No failed or pending jobs to retry." in res.output
    runtime.worker.drain_once.assert_not_called()
    runtime.transcriber.unload.assert_called_once()


def test_retry_drains_existing_pending_jobs_even_if_zero_requeued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """retry drains pending jobs even when requeue_failed returns 0."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.enqueue(make_media_item(rating_key="603"))
    store.close()

    runtime = _StubRuntime()
    runtime.worker.drain_once.return_value = {"done": 1, "skipped": 0, "failed": 0}
    runtime.install(monkeypatch)

    res = runner.invoke(app, ["retry", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "requeued=0" in res.output
    assert "done=1" in res.output
    runtime.worker.drain_once.assert_called_once_with(limit=None)
    runtime.transcriber.unload.assert_called_once()


# ---------------------------------------------------------------------------
# status command tests
# ---------------------------------------------------------------------------


def test_status_empty_db_via_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """status renders queue summary, never watermarks, and empty error notice."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)
    monkeypatch.setenv("PLEXSUB_CONFIG", str(cfg_path))

    res = runner.invoke(app, ["status"])
    assert res.exit_code == 0, res.output
    assert "Queue Status" in res.output
    assert "Library Watermarks" in res.output
    assert "Movies" in res.output
    assert "never" in res.output
    assert "No recent failed jobs." in res.output


def test_status_populated_db_and_errors_limit(
    tmp_path: Path,
    make_media_item: Callable[..., MediaItem],
) -> None:
    """status renders non-zero counts, UTC watermarks, and honors --errors limit."""
    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)

    store = JobStore(db_path)
    store.init_schema()
    store.set_watermark("Movies", 1_700_000_000)
    done_item = make_media_item(rating_key="701", title="Finished Movie")
    err_1 = make_media_item(
        rating_key="702",
        title="Broken Movie One",
        plex_file_path="/data/movies/Broken1.mkv",
        local_file_path=tmp_path / "movies" / "Broken1.mkv",
    )
    err_2 = make_media_item(
        rating_key="703",
        title="Broken Movie Two",
        plex_file_path="/data/movies/Broken2.mkv",
        local_file_path=tmp_path / "movies" / "Broken2.mkv",
    )
    store.enqueue(done_item)
    store.enqueue(err_1)
    store.enqueue(err_2)
    store.claim_next_pending()
    store.mark_done("701", str(tmp_path / "movies" / "Finished.en.srt"))
    store.claim_next_pending()
    store.mark_failed("702", "Decoder crash A")
    store.claim_next_pending()
    store.mark_failed("703", "Decoder crash B")
    store.close()

    res_all = runner.invoke(app, ["status", "--errors", "5", "--config", str(cfg_path)])
    assert res_all.exit_code == 0, res_all.output
    assert "Recent Errors" in res_all.output
    assert "Broken Movie One" in res_all.output
    assert "Decoder crash A" in res_all.output
    assert "Broken Movie Two" in res_all.output
    assert "2023-11-14 22:13:20 UTC" in res_all.output

    res_one = runner.invoke(app, ["status", "--errors", "1", "--config", str(cfg_path)])
    assert res_one.exit_code == 0, res_one.output
    assert "Recent Errors" in res_one.output
    assert res_one.output.count("Decoder crash") == 1

    res_zero = runner.invoke(app, ["status", "--errors", "0", "--config", str(cfg_path)])
    assert res_zero.exit_code == 0, res_zero.output
    assert "Recent Errors" not in res_zero.output
    assert "No recent failed jobs." not in res_zero.output


# ---------------------------------------------------------------------------
# scan command tests
# ---------------------------------------------------------------------------


def test_scan_missing_root_exits_nonzero(tmp_path: Path) -> None:
    cfg_path = _write_config_toml(tmp_path)
    missing = tmp_path / "does_not_exist"
    res = runner.invoke(app, ["scan", str(missing), "--config", str(cfg_path)])
    assert res.exit_code == 2
    assert "does not exist" in res.output


def test_scan_dry_run_and_extract_only_and_asr_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.local import ScanOutcome

    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)
    media_root = tmp_path / "media"
    media_root.mkdir()
    vid = media_root / "Episode.mkv"
    vid.write_bytes(b"video")

    scan_calls: list[dict[str, Any]] = []

    class _FakeScanner:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def scan(
            self,
            root: Path,
            *,
            check_existing: bool = True,
            run_asr: bool = True,
            force: bool = False,
            dry_run: bool = False,
            limit: int | None = None,
            progress_cb: Any = None,
        ) -> list[ScanOutcome]:
            scan_calls.append(
                {
                    "root": root,
                    "check_existing": check_existing,
                    "run_asr": run_asr,
                    "force": force,
                    "dry_run": dry_run,
                    "limit": limit,
                }
            )
            action = "dry_run" if dry_run else ("needs_asr" if not run_asr else "transcribed")
            outcome = ScanOutcome(vid, action, None, "test detail")
            if progress_cb is not None:
                progress_cb(1, 1, outcome)
            return [outcome]

    runtime = _StubRuntime()
    runtime.install(monkeypatch)
    monkeypatch.setattr(cli_mod, "LocalScanner", _FakeScanner)

    res_dry = runner.invoke(app, ["scan", str(media_root), "--dry-run", "--config", str(cfg_path)])
    assert res_dry.exit_code == 0, res_dry.output
    assert "Scanned 1 video(s)." in res_dry.output
    assert "Scan Summary" in res_dry.output
    assert "Dry Run Details" in res_dry.output
    assert not db_path.exists()

    res_extract = runner.invoke(
        app,
        [
            "scan",
            str(media_root),
            "--extract-only",
            "--no-check-existing",
            "--force",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_extract.exit_code == 0, res_extract.output
    assert scan_calls[-1] == {
        "root": media_root,
        "check_existing": False,
        "run_asr": False,
        "force": True,
        "dry_run": False,
        "limit": None,
    }

    res_asr = runner.invoke(
        app,
        ["scan", str(media_root), "--limit", "5", "--config", str(cfg_path)],
    )
    assert res_asr.exit_code == 0, res_asr.output
    assert scan_calls[-1]["run_asr"] is True
    assert scan_calls[-1]["limit"] == 5
    assert runtime.transcriber.unload.call_count == 3


# ---------------------------------------------------------------------------
# translate command tests
# ---------------------------------------------------------------------------


def test_translate_filters_non_latin_backups_and_splits_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.models import SubtitleCue

    cfg_path = _write_config_toml(tmp_path)
    sub_dir = tmp_path / "srts"
    sub_dir.mkdir()

    en_srt = sub_dir / "English.en.srt"
    en_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nAlready English.\n", encoding="utf-8")

    ko_srt = sub_dir / "Korean.en.srt"
    ko_srt.write_text(
        "1\n00:00:01,000 --> 00:00:09,000\n"
        "한국어 자막은 같은 시간 동안 훨씬 더 많은 내용을 담을 수 있어서 영어 번역이 길어집니다.\n",
        encoding="utf-8",
    )

    res_dry = runner.invoke(
        app,
        ["translate", str(sub_dir), "--dry-run", "--config", str(cfg_path)],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Korean.en.srt" in res_dry.output
    assert "English.en.srt" not in res_dry.output

    class _FakePostProcessor:
        def __init__(self, cfg: Config) -> None:
            assert cfg.ollama.enabled is True
            assert cfg.ollama.mode == "translate"
            assert cfg.ollama.model == "gemma3:12b"
            assert cfg.ollama.target_language == "English"

        def process(self, cues: list[SubtitleCue]) -> list[SubtitleCue]:
            from plexsub.transcribe import split_long_cues

            return split_long_cues(
                [
                    SubtitleCue(
                        index=cues[0].index,
                        start_sec=cues[0].start_sec,
                        end_sec=cues[0].end_sec,
                        text=(
                            "Korean dialogue packs much more information into short bursts "
                            "so this translation splits cleanly."
                        ),
                    )
                ],
                max_chars=42,
                max_lines=2,
            )

    monkeypatch.setattr(cli_mod, "OllamaPostProcessor", _FakePostProcessor)

    res_run = runner.invoke(
        app,
        [
            "translate",
            str(sub_dir),
            "--model",
            "gemma3:12b",
            "--target-lang",
            "English",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert "Translated 1/1 SRT file(s)." in res_run.output
    assert (sub_dir / "Korean.en.srt.bak").is_file()
    updated = ko_srt.read_text(encoding="utf-8")
    assert updated.count("-->") >= 2
    assert "Already English." in en_srt.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# analyze & upgrade & status provenance tests
# ---------------------------------------------------------------------------


def test_analyze_and_upgrade_cli_and_status_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.local import UpgradeOutcome, UpgradeSummary
    from plexsub.models import MediaItem

    db_path = tmp_path / "plexsub.db"
    cfg_path = _write_config_toml(tmp_path, db_path=db_path)
    media_root = tmp_path / "Plex"
    movies_dir = media_root / "Movies"
    movies_dir.mkdir(parents=True)
    vid = movies_dir / "SampleFilm.2020.mkv"
    vid.write_bytes(b"video-data")
    srt = movies_dir / "SampleFilm.2020.en.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:30,000\nLong cue.\n", encoding="utf-8")

    store = JobStore(db_path)
    store.init_schema()
    store.enqueue(MediaItem("k1", "Local", "movie", vid.stem, str(vid), vid, 10, 10, 10, 0, False))
    store.mark_done("k1", str(srt))
    store.close()

    class _FakeOsClient:
        def __init__(self, _cfg: Config) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_clients: list[_FakeOsClient] = []

    def _make_os_client(cfg: Config) -> _FakeOsClient:
        client = _FakeOsClient(cfg)
        fake_clients.append(client)
        return client

    monkeypatch.setattr(cli_mod, "OpenSubtitlesClient", _make_os_client)

    res_an = runner.invoke(
        app,
        ["analyze", str(media_root), "--asr-since", "100", "--config", str(cfg_path)],
    )
    assert res_an.exit_code == 0, res_an.output
    assert "Analyzed 1 job(s)" in res_an.output
    assert "Subtitle Provenance" in res_an.output
    assert "Top Highest-Risk ASR Subtitles" in res_an.output
    assert fake_clients[-1].closed is True

    res_status = runner.invoke(app, ["status", "--config", str(cfg_path)])
    assert res_status.exit_code == 0, res_status.output
    assert "Subtitle Sources" in res_status.output
    assert "asr" in res_status.output

    upgrade_calls: list[dict[str, Any]] = []

    class _FakeUpgrader:
        def __init__(self, *_a: Any) -> None:
            pass

        def upgrade(
            self,
            root: Path,
            *,
            max_downloads: int | None = None,
            priority: str = "risk",
            dry_run: bool = False,
            progress_cb: Any = None,
        ) -> UpgradeSummary:
            upgrade_calls.append(
                {
                    "root": root,
                    "max_downloads": max_downloads,
                    "priority": priority,
                    "dry_run": dry_run,
                }
            )
            out = UpgradeOutcome(vid, "dry_run_match", None, "SampleFilm (score=90.0)")
            if progress_cb is not None:
                progress_cb(1, 1, out)
            return UpgradeSummary(outcomes=[out], downloads_used=1, remaining_quota=19)

    monkeypatch.setattr(cli_mod, "SubtitleUpgrader", _FakeUpgrader)
    res_up = runner.invoke(
        app,
        [
            "upgrade",
            str(media_root),
            "--max-downloads",
            "5",
            "--priority",
            "movies",
            "--dry-run",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_up.exit_code == 0, res_up.output
    assert "Upgrade Summary" in res_up.output
    assert "dry_run_match" in res_up.output
    assert upgrade_calls == [
        {"root": media_root, "max_downloads": 5, "priority": "movies", "dry_run": True}
    ]
    assert fake_clients[-1].closed is True

    res_bad_prio = runner.invoke(
        app,
        ["upgrade", str(media_root), "--priority", "bogus", "--config", str(cfg_path)],
    )
    assert res_bad_prio.exit_code == 2


def test_cli_lazy_imports_defer_heavy_dependencies() -> None:
    """Importing plexsub.cli and core helpers avoids loading ML/AV/web/Plex frameworks."""
    probe_script = (
        "import sys, plexsub.cli, plexsub.local, plexsub.transcribe, plexsub.plex; "
        "heavy = ('faster_whisper', 'ctranslate2', 'av', 'fastapi', 'uvicorn', 'plexapi'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Heavy modules loaded on startup: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
