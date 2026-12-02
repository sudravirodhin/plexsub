"""Typer CLI entrypoint for plexsub."""

from __future__ import annotations

import importlib
import logging
import re
import sqlite3
import sys
import time
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from plexsub.config import Config
from plexsub.db import JobStore
from plexsub.models import JobStatus, MediaItem

if TYPE_CHECKING:
    from plexsub.local import LocalScanner, ScanOutcome, SubtitleUpgrader, UpgradeOutcome
    from plexsub.opensubtitles import OpenSubtitlesClient
    from plexsub.plex import PlexClient
    from plexsub.postprocess import OllamaPostProcessor
    from plexsub.transcribe import Transcriber
    from plexsub.worker import SubtitleWorker

logger = logging.getLogger(__name__)

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "uvicorn": ("uvicorn", None),
    "LocalScanner": ("plexsub.local", "LocalScanner"),
    "ScanOutcome": ("plexsub.local", "ScanOutcome"),
    "SubtitleUpgrader": ("plexsub.local", "SubtitleUpgrader"),
    "UpgradeOutcome": ("plexsub.local", "UpgradeOutcome"),
    "backup_file": ("plexsub.local", "backup_file"),
    "parse_srt": ("plexsub.local", "parse_srt"),
    "OpenSubtitlesClient": ("plexsub.opensubtitles", "OpenSubtitlesClient"),
    "PlexClient": ("plexsub.plex", "PlexClient"),
    "OllamaPostProcessor": ("plexsub.postprocess", "OllamaPostProcessor"),
    "count_non_latin_chars": ("plexsub.sync", "count_non_latin_chars"),
    "Transcriber": ("plexsub.transcribe", "Transcriber"),
    "render_srt": ("plexsub.transcribe", "render_srt"),
    "write_srt_atomic": ("plexsub.transcribe", "write_srt_atomic"),
    "create_app": ("plexsub.webhook", "create_app"),
    "SubtitleWorker": ("plexsub.worker", "SubtitleWorker"),
}


def _cli_attr(name: str) -> Any:
    """Resolve lazy CLI dependencies via module attributes so test patches apply."""
    return getattr(sys.modules[__name__], name)

app = typer.Typer(
    name="plexsub",
    help="Generate Plex sidecar SRT subtitles via faster-whisper.",
    no_args_is_help=True,
)

_DURATION_RE = re.compile(r"^(\d+)\s*([smhdw])$", re.IGNORECASE)
_DURATION_UNITS: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
}


def parse_since(value: str) -> int:
    """Parse a relative duration (30m, 24h, 7d, 2w, 90s) or ISO-8601 string into epoch seconds."""
    raw = value.strip()
    if not raw:
        raise ValueError("--since value must not be empty.")

    match = _DURATION_RE.fullmatch(raw)
    if match is not None:
        amount = int(match.group(1))
        unit = match.group(2).lower()
        return int(time.time()) - amount * _DURATION_UNITS[unit]

    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --since value {value!r}: expected duration like '24h' or ISO-8601 timestamp."
        ) from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def _make_console(*, stderr: bool = False) -> Console:
    """Create a Rich Console, avoiding cramped 80-col wrapping on non-TTY streams."""
    stream = sys.stderr if stderr else sys.stdout
    is_tty = getattr(stream, "isatty", lambda: False)()
    return Console(stderr=stderr) if is_tty else Console(stderr=stderr, width=160)


def _load_config(config_path: Path | None) -> Config:
    """Load validated Config or exit cleanly on configuration errors."""
    try:
        return Config.load(config_path)
    except (FileNotFoundError, OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        _make_console(stderr=True).print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


def _build_worker(
    config: Config, store: JobStore
) -> tuple[PlexClient, Transcriber, SubtitleWorker]:
    """Instantiate PlexClient, Transcriber, OllamaPostProcessor, and SubtitleWorker."""
    plex: PlexClient = _cli_attr("PlexClient")(config)
    transcriber: Transcriber = _cli_attr("Transcriber")(config)
    postprocessor: OllamaPostProcessor = _cli_attr("OllamaPostProcessor")(config)
    worker: SubtitleWorker = _cli_attr("SubtitleWorker")(
        config, store, plex, transcriber, postprocessor
    )
    return plex, transcriber, worker


def _advance_library_watermark(
    store: JobStore,
    library_name: str,
    items: list[MediaItem],
    *,
    set_now_if_empty: bool,
) -> None:
    """Advance per-library watermark monotonically from scanned items or current time."""
    if items:
        candidate = max(item.added_at for item in items)
    elif set_now_if_empty:
        candidate = int(time.time())
    else:
        return

    existing = store.get_watermark(library_name)
    new_wm = (
        max(existing.last_added_at, candidate) if existing is not None else candidate
    )
    store.set_watermark(library_name, new_wm)


def _enqueue_libraries(
    store: JobStore,
    plex: PlexClient,
    libraries: list[str],
    *,
    all_items: bool,
    since_epoch: int | None,
    force: bool,
) -> dict[str, int]:
    """Scan libraries, enqueue discovered items, and update per-library watermarks."""
    outcomes: dict[str, int] = {"enqueued": 0, "upgraded": 0, "unchanged": 0}
    for lib_name in libraries:
        if all_items:
            added_after: int | None = None
        elif since_epoch is not None:
            added_after = since_epoch
        else:
            existing = store.get_watermark(lib_name)
            added_after = existing.last_added_at if existing is not None else None

        items = plex.iter_library_items(lib_name, added_after=added_after)
        lib_outcomes = store.enqueue_many(items, force=force)
        for key, count in lib_outcomes.items():
            outcomes[key] = outcomes.get(key, 0) + count

        _advance_library_watermark(
            store,
            lib_name,
            items,
            set_now_if_empty=all_items,
        )
    return outcomes


def _read_watermark_readonly(db_path: Path, library_name: str) -> int | None:
    """Read an existing watermark without creating a missing SQLite database."""
    if not db_path.exists():
        return None
    store = JobStore(db_path)
    try:
        wm = store.get_watermark(library_name)
        return wm.last_added_at if wm is not None else None
    except sqlite3.OperationalError:
        return None
    finally:
        store.close()


def _format_timestamp(epoch: int) -> str:
    """Format Unix epoch seconds as a readable UTC timestamp."""
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _render_dry_run(
    console: Console, items: list[MediaItem], limit: int | None
) -> None:
    """Render dry-run preview table without touching queue state."""
    if not items:
        console.print("Dry run: 0 item(s) would be queued.")
        return

    table = Table(title="Dry Run Preview")
    table.add_column("Library")
    table.add_column("Type")
    table.add_column("Title", overflow="fold")
    table.add_column("Path", overflow="fold")
    for item in items:
        table.add_row(
            item.library_name,
            item.media_type,
            item.title,
            str(item.local_file_path),
        )
    console.print(table)
    limit_note = f" (process limit: {limit})" if limit is not None else ""
    console.print(f"Dry run: {len(items)} item(s) would be queued.{limit_note}")


def _render_drain_summary(
    console: Console,
    counts: dict[str, int],
    *,
    enqueue_counts: dict[str, int] | None = None,
    requeued: int | None = None,
) -> None:
    """Print concise summary of queue ingestion and worker drain counts."""
    parts: list[str] = []
    if enqueue_counts is not None:
        parts.append(
            f"enqueued={enqueue_counts.get('enqueued', 0)} "
            f"upgraded={enqueue_counts.get('upgraded', 0)} "
            f"unchanged={enqueue_counts.get('unchanged', 0)}"
        )
    if requeued is not None:
        parts.append(f"requeued={requeued}")
    parts.append(
        f"done={counts.get('done', 0)} "
        f"skipped={counts.get('skipped', 0)} "
        f"failed={counts.get('failed', 0)}"
    )
    console.print(" | ".join(parts))


@app.command()
def sync(
    all_items: Annotated[
        bool,
        typer.Option("--all", help="Scan all items across selected libraries."),
    ] = False,
    new_only: Annotated[
        bool,
        typer.Option("--new", help="Scan items added since last watermark or --since."),
    ] = False,
    since: Annotated[
        str | None,
        typer.Option(
            "--since",
            help="Relative duration (e.g. 24h, 7d) or ISO-8601 timestamp (requires --new).",
        ),
    ] = None,
    library: Annotated[
        list[str] | None,
        typer.Option("--library", help="Library name(s) to sync (repeatable)."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview items to queue without modifying DB or running worker.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Force regeneration even if sidecar/embedded subtitles exist or already done.",
        ),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Maximum number of jobs to process."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Sync Plex libraries and process pending subtitle jobs."""
    if all_items == new_only:
        raise typer.BadParameter("Specify exactly one of --all or --new.")
    if all_items and since is not None:
        raise typer.BadParameter("--since cannot be used with --all.", param_hint="'--since'")

    since_epoch: int | None = None
    if since is not None:
        try:
            since_epoch = parse_since(since)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="'--since'") from exc

    config = _load_config(config_path)
    console = _make_console()
    target_libraries = list(library) if library else list(config.plex.libraries)

    if dry_run:
        plex: PlexClient = _cli_attr("PlexClient")(config)
        preview_items: list[MediaItem] = []
        for lib_name in target_libraries:
            if all_items:
                added_after: int | None = None
            elif since_epoch is not None:
                added_after = since_epoch
            else:
                added_after = _read_watermark_readonly(config.storage.db_path, lib_name)
            preview_items.extend(
                plex.iter_library_items(lib_name, added_after=added_after)
            )
        _render_dry_run(console, preview_items, limit)
        return

    store = JobStore(config.storage.db_path)
    transcriber: Transcriber | None = None
    try:
        store.init_schema()
        plex, transcriber, worker = _build_worker(config, store)
        enqueue_counts = _enqueue_libraries(
            store,
            plex,
            target_libraries,
            all_items=all_items,
            since_epoch=since_epoch,
            force=force,
        )
        store.reset_stale_processing()
        counts = worker.drain_once(limit=limit, force=force)
        _render_drain_summary(console, counts, enqueue_counts=enqueue_counts)
    finally:
        if transcriber is not None:
            transcriber.unload()
        store.close()


@app.command()
def serve(
    catchup: Annotated[
        bool,
        typer.Option(
            "--catchup",
            help="Scan libraries since stored watermarks before starting server.",
        ),
    ] = False,
    host: Annotated[
        str | None,
        typer.Option("--host", help="Bind host override."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", min=1, max=65535, help="Bind port override."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Start the Plex webhook HTTP server and background subtitle worker."""
    config = _load_config(config_path)
    bind_host = host if host is not None else config.webhook.host
    bind_port = port if port is not None else config.webhook.port

    store = JobStore(config.storage.db_path)
    worker: SubtitleWorker | None = None
    worker_started = False
    try:
        store.init_schema()
        store.reset_stale_processing()
        plex, _transcriber, worker = _build_worker(config, store)

        if catchup:
            _enqueue_libraries(
                store,
                plex,
                list(config.plex.libraries),
                all_items=False,
                since_epoch=None,
                force=False,
            )

        def on_new_rating_key(rating_key: str, event: str) -> None:
            items = plex.resolve_rating_key(rating_key)
            logger.info(
                "Webhook event %s resolved ratingKey=%s (%d items)",
                event,
                rating_key,
                len(items),
            )
            if not items:
                return

            store.enqueue_many(items)
            by_library: dict[str, list[MediaItem]] = {}
            for item in items:
                by_library.setdefault(item.library_name, []).append(item)

            for lib_name, lib_items in by_library.items():
                _advance_library_watermark(
                    store, lib_name, lib_items, set_now_if_empty=False
                )
            worker.notify_new_work()

        fastapi_app = _cli_attr("create_app")(config, on_new_rating_key)
        worker.start()
        worker_started = True
        _cli_attr("uvicorn").run(fastapi_app, host=bind_host, port=bind_port)
    finally:
        if worker is not None and worker_started:
            worker.stop()
        store.close()


@app.command()
def retry(
    max_attempts: Annotated[
        int | None,
        typer.Option(
            "--max-attempts",
            min=1,
            help="Only requeue failed jobs with fewer than N attempts.",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Maximum number of jobs to process."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Requeue failed jobs and process pending work."""
    config = _load_config(config_path)
    console = _make_console()
    store = JobStore(config.storage.db_path)
    transcriber: Transcriber | None = None
    try:
        store.init_schema()
        store.reset_stale_processing()
        requeued = store.requeue_failed(max_attempts=max_attempts)
        pending_count = store.get_status_summary().get(JobStatus.PENDING.value, 0)
        _plex, transcriber, worker = _build_worker(config, store)

        if requeued > 0 or pending_count > 0:
            counts = worker.drain_once(limit=limit)
            _render_drain_summary(console, counts, requeued=requeued)
        else:
            console.print("No failed or pending jobs to retry.")
    finally:
        if transcriber is not None:
            transcriber.unload()
        store.close()


@app.command()
def status(
    errors: Annotated[
        int,
        typer.Option(
            "--errors",
            min=0,
            help="Maximum number of recent failed jobs to display.",
        ),
    ] = 20,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Display queue status summary, library watermarks, and recent errors."""
    config = _load_config(config_path)
    console = _make_console()
    store = JobStore(config.storage.db_path)
    try:
        store.init_schema()
        summary = store.get_status_summary()

        status_table = Table(title="Queue Status")
        status_table.add_column("Status")
        status_table.add_column("Count", justify="right")
        ordered_keys = [s.value for s in JobStatus]
        seen: set[str] = set()
        for key in [*ordered_keys, *summary.keys()]:
            if key in seen:
                continue
            seen.add(key)
            status_table.add_row(key, str(summary.get(key, 0)))
        console.print(status_table)

        wm_table = Table(title="Library Watermarks")
        wm_table.add_column("Library")
        wm_table.add_column("Last Added At")
        wm_table.add_column("Last Run At")
        for lib_name in config.plex.libraries:
            wm = store.get_watermark(lib_name)
            if wm is None:
                wm_table.add_row(lib_name, "never", "never")
            else:
                wm_table.add_row(
                    lib_name,
                    _format_timestamp(wm.last_added_at),
                    _format_timestamp(wm.last_run_at),
                )
        console.print(wm_table)

        source_summary = store.get_source_summary()
        if any(k != "unknown" for k in source_summary):
            src_table = Table(title="Subtitle Sources", min_width=24)
            src_table.add_column("Source")
            src_table.add_column("Count", justify="right")
            for src_key, count in sorted(source_summary.items()):
                src_table.add_row(src_key, str(count))
            console.print(src_table)

        if errors > 0:
            recent_errors = store.list_recent_errors(limit=errors)
            if recent_errors:
                err_table = Table(title="Recent Errors")
                err_table.add_column("Rating Key")
                err_table.add_column("Library")
                err_table.add_column("Title", overflow="fold")
                err_table.add_column("Attempts", justify="right")
                err_table.add_column("Last Error", overflow="fold")
                err_table.add_column("Updated")
                for rec in recent_errors:
                    err_table.add_row(
                        rec.rating_key,
                        rec.library_name,
                        rec.title,
                        str(rec.attempts),
                        rec.last_error or "-",
                        _format_timestamp(rec.updated_at),
                    )
                console.print(err_table)
            else:
                console.print("No recent failed jobs.")
    finally:
        store.close()


@app.command()
def scan(
    root_dir: Annotated[
        Path,
        typer.Argument(help="Root directory of media files to scan recursively."),
    ],
    extract_only: Annotated[
        bool,
        typer.Option(
            "--extract-only",
            help="Extract embedded/subdir subtitles and check existing SRTs without full ASR.",
        ),
    ] = False,
    check_existing: Annotated[
        bool | None,
        typer.Option(
            "--check-existing/--no-check-existing",
            help="Verify sync of existing sidecar SRTs via windowed ASR spot-checks.",
        ),
    ] = None,
    asr: Annotated[
        bool,
        typer.Option(
            "--asr/--no-asr",
            help="Run ASR on videos missing subtitles or with unsynced sidecar SRTs.",
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Re-verify and re-process files even if already completed in JobStore.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview actions across discovered media without writing files or DB.",
        ),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Maximum number of files to run full ASR on."),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Scan a local media folder to extract, verify/sync, and generate sidecar SRTs."""
    if not root_dir.exists():
        _make_console(stderr=True).print(
            f"[red]Scan error:[/red] path does not exist: {root_dir}"
        )
        raise typer.Exit(code=2)

    config = _load_config(config_path)
    console = _make_console()
    effective_check = (
        config.subtitles.verify_existing_sync
        if check_existing is None
        else check_existing
    )
    run_asr = False if extract_only else asr

    store = JobStore(":memory:" if dry_run else config.storage.db_path)
    transcriber: Transcriber | None = None
    os_client: OpenSubtitlesClient | None = None
    try:
        store.init_schema()
        transcriber = _cli_attr("Transcriber")(config)
        postprocessor: OllamaPostProcessor = _cli_attr("OllamaPostProcessor")(config)
        if not dry_run and config.opensubtitles.enabled:
            os_client = _cli_attr("OpenSubtitlesClient")(config)
        scanner: LocalScanner = _cli_attr("LocalScanner")(
            config,
            store,
            transcriber,
            postprocessor,
            opensubtitles=os_client,
        )

        def _on_progress(idx: int, total: int, outcome: ScanOutcome) -> None:
            if outcome.action != "already_done":
                console.print(
                    f"[{idx}/{total}] {outcome.action}: "
                    f"{outcome.video_path.name} ({outcome.detail})"
                )

        outcomes = scanner.scan(
            root_dir,
            check_existing=effective_check,
            run_asr=run_asr,
            force=force,
            dry_run=dry_run,
            limit=limit,
            progress_cb=None if dry_run else _on_progress,
        )

        counts = Counter(outcome.action for outcome in outcomes)
        console.print(f"Scanned {len(outcomes)} video(s).")
        summary_table = Table(title="Scan Summary")
        summary_table.add_column("Action")
        summary_table.add_column("Count", justify="right")
        for action, count in sorted(counts.items()):
            summary_table.add_row(action, str(count))
        console.print(summary_table)

        notable = [
            outcome
            for outcome in outcomes
            if outcome.action in {"shifted", "failed", "dry_run"}
            or (outcome.action == "needs_asr" and "unsynced" in outcome.detail)
        ]
        if notable:
            title = "Dry Run Details" if dry_run else "Sync & Failure Details"
            detail_table = Table(title=title)
            detail_table.add_column("Video", overflow="fold")
            detail_table.add_column("Action")
            detail_table.add_column("Detail", overflow="fold")
            for outcome in notable[:100]:
                detail_table.add_row(outcome.video_path.name, outcome.action, outcome.detail)
            console.print(detail_table)
    finally:
        if os_client is not None:
            os_client.close()
        if transcriber is not None:
            transcriber.unload()
        store.close()


@app.command()
def translate(
    target_path: Annotated[
        Path,
        typer.Argument(help="SRT file or root folder to search for SRT files."),
    ],
    model: Annotated[
        str | None,
        typer.Option("--model", help="Ollama model override for translation."),
    ] = None,
    target_lang: Annotated[
        str | None,
        typer.Option("--target-lang", help="Target subtitle language override."),
    ] = None,
    only_non_latin: Annotated[
        bool,
        typer.Option(
            "--only-non-latin/--all-srts",
            help="Translate only SRTs containing non-Latin script characters (>=30 chars).",
        ),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview matching SRT files without translating."),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Translate SRT files into target language via Ollama with overflow cue splitting."""
    if not target_path.exists():
        _make_console(stderr=True).print(
            f"[red]Translate error:[/red] path does not exist: {target_path}"
        )
        raise typer.Exit(code=2)

    config = _load_config(config_path)
    console = _make_console()

    if target_path.is_file():
        candidates = [target_path]
    else:
        candidates = sorted(
            (
                p
                for p in target_path.rglob("*.srt")
                if p.is_file()
                and "plex versions" not in {part.lower() for part in p.parts}
                and not p.name.lower().endswith(".bak")
            ),
            key=lambda p: str(p).lower(),
        )

    count_non_latin_fn = _cli_attr("count_non_latin_chars")
    matched: list[tuple[Path, int]] = []
    for srt_file in candidates:
        raw_text = srt_file.read_text(encoding="utf-8-sig", errors="replace")
        non_latin_count = count_non_latin_fn(raw_text)
        if only_non_latin and non_latin_count < 30:
            continue
        matched.append((srt_file, non_latin_count))

    if not matched:
        console.print("No matching SRT files found to translate.")
        return

    if dry_run:
        table = Table(title=f"Translate Preview ({len(matched)} files)")
        table.add_column("SRT File", overflow="fold")
        table.add_column("Non-Latin Chars", justify="right")
        for srt_file, nl_count in matched:
            table.add_row(srt_file.name, str(nl_count))
        console.print(table)
        return

    translate_cfg = config.model_copy(
        update={
            "ollama": config.ollama.model_copy(
                update={
                    "enabled": True,
                    "mode": "translate",
                    "model": model or config.ollama.model,
                    "target_language": target_lang or config.ollama.target_language,
                }
            )
        }
    )
    postprocessor: OllamaPostProcessor = _cli_attr("OllamaPostProcessor")(translate_cfg)
    parse_srt_fn = _cli_attr("parse_srt")
    backup_file_fn = _cli_attr("backup_file")
    render_srt_fn = _cli_attr("render_srt")
    write_srt_atomic_fn = _cli_attr("write_srt_atomic")

    translated_files = 0
    for idx, (srt_file, _nl_count) in enumerate(matched, start=1):
        cues = parse_srt_fn(srt_file)
        if not cues:
            console.print(f"[{idx}/{len(matched)}] skipped empty: {srt_file.name}")
            continue
        out_cues = postprocessor.process(cues)
        if out_cues == cues:
            console.print(f"[{idx}/{len(matched)}] unchanged (fallback): {srt_file.name}")
            continue
        if config.subtitles.sync_backup_replaced:
            backup_file_fn(srt_file)
        rendered = render_srt_fn(
            out_cues,
            max_chars=config.subtitles.max_line_chars,
            max_lines=config.subtitles.max_lines,
        )
        write_srt_atomic_fn(srt_file, rendered)
        translated_files += 1
        console.print(
            f"[{idx}/{len(matched)}] translated {len(cues)} -> {len(out_cues)} cues: "
            f"{srt_file.name}"
        )

    console.print(f"Translated {translated_files}/{len(matched)} SRT file(s).")


@app.command()
def analyze(
    root_dir: Annotated[
        Path,
        typer.Argument(help="Root directory of scanned media jobs to analyze and cache."),
    ],
    asr_since: Annotated[
        int | None,
        typer.Option(
            "--asr-since",
            help="Epoch timestamp cutoff; done jobs updated before it are tagged human_existing.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Reclassify sub_source and recompute SRT risk scores for matching jobs.",
        ),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Analyze cached JobStore media files and persist SRT quality risk scores."""
    if not root_dir.exists():
        _make_console(stderr=True).print(
            f"[red]Analyze error:[/red] path does not exist: {root_dir}"
        )
        raise typer.Exit(code=2)

    config = _load_config(config_path)
    console = _make_console()
    store = JobStore(config.storage.db_path)
    os_client: OpenSubtitlesClient | None = None
    try:
        store.init_schema()
        os_client = _cli_attr("OpenSubtitlesClient")(config)
        upgrader: SubtitleUpgrader = _cli_attr("SubtitleUpgrader")(config, store, os_client)
        counts = upgrader.analyze_library(root_dir, asr_since=asr_since, force=force)
        total_analyzed = sum(counts.values())
        console.print(f"Analyzed {total_analyzed} job(s) under {root_dir}.")

        prov_table = Table(title="Subtitle Provenance", min_width=25)
        prov_table.add_column("Source")
        prov_table.add_column("Count", justify="right")
        for src_name, cnt in sorted(counts.items()):
            prov_table.add_row(src_name, str(cnt))
        console.print(prov_table)

        top_candidates = store.list_upgrade_candidates(cooldown_sec=0)[:15]
        if top_candidates:
            risk_table = Table(title="Top Highest-Risk ASR Subtitles")
            risk_table.add_column("Risk", justify="right")
            risk_table.add_column("File", overflow="fold")
            risk_table.add_column("Reason", overflow="fold")
            for rec in top_candidates:
                risk_table.add_row(
                    f"{(rec.asr_risk_score or 0.0):.1f}",
                    Path(rec.file_path).name,
                    rec.asr_risk_reason or "-",
                )
            console.print(risk_table)
    finally:
        if os_client is not None:
            os_client.close()
        store.close()


@app.command()
def upgrade(
    root_dir: Annotated[
        Path,
        typer.Argument(help="Root directory of analyzed ASR jobs to upgrade incrementally."),
    ],
    max_downloads: Annotated[
        int | None,
        typer.Option(
            "--max-downloads",
            min=0,
            help="Maximum OpenSubtitles downloads to consume in this run.",
        ),
    ] = None,
    priority: Annotated[
        str,
        typer.Option(
            "--priority",
            help="Candidate priority order: risk, movies, anime, or series.",
        ),
    ] = "risk",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Search and score candidates without spending download credits or editing files.",
        ),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Path to config TOML file."),
    ] = None,
) -> None:
    """Incrementally upgrade ASR subtitles via OpenSubtitles + auto-sync verification."""
    if not root_dir.exists():
        _make_console(stderr=True).print(
            f"[red]Upgrade error:[/red] path does not exist: {root_dir}"
        )
        raise typer.Exit(code=2)

    priority_norm = priority.strip().lower()
    if priority_norm not in {"risk", "movies", "anime", "series"}:
        raise typer.BadParameter(
            "Expected one of: risk, movies, anime, series.",
            param_hint="'--priority'",
        )

    config = _load_config(config_path)
    console = _make_console()
    err_console = _make_console(stderr=True)
    store = JobStore(config.storage.db_path)
    os_client: OpenSubtitlesClient | None = None
    try:
        store.init_schema()
        os_client = _cli_attr("OpenSubtitlesClient")(config)
        upgrader: SubtitleUpgrader = _cli_attr("SubtitleUpgrader")(config, store, os_client)

        def _on_progress(idx: int, total: int, outcome: UpgradeOutcome) -> None:
            console.print(
                f"[{idx}/{total}] {outcome.action}: "
                f"{outcome.video_path.name} ({outcome.detail})"
            )

        summary = upgrader.upgrade(
            root_dir,
            max_downloads=max_downloads,
            priority=priority_norm,  # type: ignore[arg-type]
            dry_run=dry_run,
            progress_cb=_on_progress,
        )
        counts = Counter(outcome.action for outcome in summary.outcomes)
        table = Table(title="Upgrade Summary")
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        for action, count in sorted(counts.items()):
            table.add_row(action, str(count))
        table.add_row("downloads_used", str(summary.downloads_used))
        table.add_row(
            "remaining_quota",
            str(summary.remaining_quota) if summary.remaining_quota is not None else "unknown",
        )
        console.print(table)
    except ValueError as exc:
        err_console.print(f"[red]Upgrade configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if os_client is not None:
            os_client.close()
        store.close()


def __getattr__(name: str) -> Any:
    spec = _LAZY_IMPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = ["app", "parse_since"]
