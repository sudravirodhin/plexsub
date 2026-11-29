"""Shared pytest fixtures for plexsub unit tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from plexsub.config import (
    AsrConfig,
    Config,
    OllamaConfig,
    OpenSubtitlesConfig,
    PlexConfig,
    StorageConfig,
    SubtitlesConfig,
    WebhookConfig,
)
from plexsub.models import MediaItem, SubtitleCue


@pytest.fixture
def sample_config(tmp_path: Path) -> Config:
    """Return a hermetic Config rooted in a temporary directory."""
    return Config(
        plex=PlexConfig(
            url="http://127.0.0.1:32400",
            token="test-token",
            libraries=["Movies", "TV Shows"],
            path_map={
                "/data/movies": str(tmp_path / "movies"),
                "/data/tv": str(tmp_path / "tv"),
            },
        ),
        subtitles=SubtitlesConfig(),
        asr=AsrConfig(device="cpu", compute_type="int8", model_idle_unload_sec=60.0),
        ollama=OllamaConfig(enabled=False),
        opensubtitles=OpenSubtitlesConfig(enabled=False),
        webhook=WebhookConfig(secret_query_key=""),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )


@pytest.fixture
def make_media_item(tmp_path: Path) -> Callable[..., MediaItem]:
    """Factory fixture building MediaItem instances with sensible defaults."""

    def _factory(
        *,
        rating_key: str = "101",
        library_name: str = "Movies",
        media_type: str = "movie",
        title: str = "Example Movie",
        plex_file_path: str = "/data/movies/Example.mkv",
        local_file_path: Path | None = None,
        file_size: int = 1024,
        file_mtime: int = 1_700_000_000,
        added_at: int = 1_700_000_100,
        audio_stream_index: int = 0,
        has_embedded_target_sub: bool = False,
    ) -> MediaItem:
        resolved_local = local_file_path or (tmp_path / "movies" / "Example.mkv")
        return MediaItem(
            rating_key=rating_key,
            library_name=library_name,
            media_type=media_type,
            title=title,
            plex_file_path=plex_file_path,
            local_file_path=resolved_local,
            file_size=file_size,
            file_mtime=file_mtime,
            added_at=added_at,
            audio_stream_index=audio_stream_index,
            has_embedded_target_sub=has_embedded_target_sub,
        )

    return _factory


@pytest.fixture
def sample_media_item(
    tmp_path: Path, make_media_item: Callable[..., MediaItem]
) -> MediaItem:
    """Return a MediaItem backed by a dummy file on disk."""
    media_file = tmp_path / "movies" / "Example.mkv"
    media_file.parent.mkdir(parents=True, exist_ok=True)
    media_file.write_bytes(b"fake-media")
    return make_media_item(local_file_path=media_file)


@pytest.fixture
def sample_cues() -> list[SubtitleCue]:
    """Return deterministic SubtitleCue items for ASR and post-processing tests."""
    return [
        SubtitleCue(index=1, start_sec=0.5, end_sec=2.25, text="Hello world."),
        SubtitleCue(index=2, start_sec=3.0, end_sec=5.5, text="Testing subtitles."),
    ]
