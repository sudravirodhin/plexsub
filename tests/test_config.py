"""Tests for shared models and TOML/env config loading."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from pydantic import ValidationError

from plexsub.config import Config
from plexsub.models import JobStatus, MediaItem, SubtitleCue


def test_models_are_frozen_and_status_values_match_spec(tmp_path: Path) -> None:
    assert [s.value for s in JobStatus] == [
        "pending",
        "processing",
        "done",
        "skipped",
        "failed",
    ]
    item = MediaItem(
        rating_key="1",
        library_name="Movies",
        media_type="movie",
        title="Test",
        plex_file_path="/data/movies/test.mkv",
        local_file_path=tmp_path / "test.mkv",
        file_size=123,
        file_mtime=456,
        added_at=789,
        audio_stream_index=0,
        has_embedded_target_sub=False,
    )
    with pytest.raises(FrozenInstanceError):
        item.title = "Mutated"  # type: ignore[misc]

    cue = SubtitleCue(index=1, start_sec=0.0, end_sec=1.5, text="Hi")
    assert cue.index == 1


def test_load_example_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PLEXSUB_PLEX_TOKEN", raising=False)
    monkeypatch.delenv("PLEX_TOKEN", raising=False)
    example_path = Path(__file__).resolve().parent.parent / "config.example.toml"
    cfg = Config.load(example_path)
    assert cfg.plex.url == "http://127.0.0.1:32400"
    assert cfg.plex.libraries == ["Movies", "TV Shows"]
    assert cfg.subtitles.language == "en"
    assert cfg.asr.beam_size == 5
    assert cfg.ollama.url == "http://127.0.0.1:11434"
    assert cfg.ollama.enabled is False
    assert cfg.webhook.port == 9191
    assert cfg.storage.db_path == Path("./plexsub.db")


def test_load_defaults_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text("", encoding="utf-8")

    monkeypatch.setenv("PLEXSUB_CONFIG", str(cfg_file))
    monkeypatch.setenv("PLEXSUB_PLEX_TOKEN", "env-plex-token")
    monkeypatch.setenv("PLEXSUB_WEBHOOK_SECRET", "env-secret")

    cfg = Config.load()
    assert cfg.plex.token == "env-plex-token"
    assert cfg.webhook.secret_query_key == "env-secret"
    assert cfg.subtitles.max_line_chars == 42
    assert cfg.subtitles.extract_embedded is True
    assert cfg.subtitles.verify_existing_sync is True
    assert cfg.asr.backend == "faster-whisper"
    assert cfg.asr.whisper_cpp_gpu_device is None


def test_load_whisper_cpp_and_sync_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "whisper_cpp.toml"
    cfg_file.write_text(
        '[subtitles]\n'
        'extract_embedded = false\n'
        'sync_max_offset_sec = 1.25\n'
        '[asr]\n'
        'backend = "whisper-cpp"\n'
        'whisper_cpp_bin = "./tools/whisper-cpp/whisper-cli.exe"\n'
        'whisper_cpp_model = "./models/ggml-large-v3-turbo-q8_0.bin"\n'
        'whisper_cpp_threads = 12\n'
        'whisper_cpp_gpu_device = "1"\n',
        encoding="utf-8",
    )
    cfg = Config.load(cfg_file)
    assert cfg.subtitles.extract_embedded is False
    assert cfg.subtitles.sync_max_offset_sec == 1.25
    assert cfg.asr.backend == "whisper-cpp"
    assert cfg.asr.whisper_cpp_bin == "./tools/whisper-cpp/whisper-cli.exe"
    assert cfg.asr.whisper_cpp_model == "./models/ggml-large-v3-turbo-q8_0.bin"
    assert cfg.asr.whisper_cpp_threads == 12
    assert cfg.asr.whisper_cpp_gpu_device == "1"
    assert cfg.ollama.think is False
    assert cfg.ollama.temperature == 0.2


def test_load_ollama_think_and_temperature(tmp_path: Path) -> None:
    cfg_file = tmp_path / "ollama_opts.toml"
    cfg_file.write_text(
        '[ollama]\n'
        'model = "qwen3:14b"\n'
        'think = true\n'
        'temperature = 0.5\n',
        encoding="utf-8",
    )
    cfg = Config.load(cfg_file)
    assert cfg.ollama.model == "qwen3:14b"
    assert cfg.ollama.think is True
    assert cfg.ollama.temperature == 0.5


def test_load_ollama_auto_mode(tmp_path: Path) -> None:
    cfg_file = tmp_path / "ollama_auto.toml"
    cfg_file.write_text(
        '[ollama]\n'
        'enabled = true\n'
        'model = "qwen4-35b-a3b:latest"\n'
        'mode = "auto"\n',
        encoding="utf-8",
    )
    cfg = Config.load(cfg_file)
    assert cfg.ollama.enabled is True
    assert cfg.ollama.model == "qwen4-35b-a3b:latest"
    assert cfg.ollama.mode == "auto"


def test_load_plex_token_fallback_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text('[plex]\ntoken = "toml-token"\n', encoding="utf-8")

    monkeypatch.delenv("PLEXSUB_PLEX_TOKEN", raising=False)
    monkeypatch.setenv("PLEX_TOKEN", "shared-plex-token")
    cfg = Config.load(cfg_file)
    assert cfg.plex.token == "shared-plex-token"

    monkeypatch.setenv("PLEXSUB_PLEX_TOKEN", "explicit-override-token")
    cfg = Config.load(cfg_file)
    assert cfg.plex.token == "explicit-override-token"


def test_load_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Config.load(tmp_path / "does-not-exist.toml")


def test_invalid_ollama_mode_rejected(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.toml"
    cfg_file.write_text('[ollama]\nmode = "summarize"\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        Config.load(cfg_file)


def test_opensubtitles_config_defaults_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "os.toml"
    cfg_file.write_text("", encoding="utf-8")

    monkeypatch.setenv("PLEXSUB_OPENSUBTITLES_API_KEY", "os-key")
    monkeypatch.setenv("PLEXSUB_OPENSUBTITLES_USERNAME", "os-user")
    monkeypatch.setenv("PLEXSUB_OPENSUBTITLES_PASSWORD", "os-pass")

    cfg = Config.load(cfg_file)
    assert cfg.opensubtitles.enabled is False
    assert cfg.opensubtitles.api_key == "os-key"
    assert cfg.opensubtitles.username == "os-user"
    assert cfg.opensubtitles.password == "os-pass"
    assert cfg.opensubtitles.daily_upgrade_limit == 18
    assert cfg.opensubtitles.quota_reserve == 2
    assert cfg.opensubtitles.miss_cooldown_days == 30
    assert cfg.opensubtitles.episode_title_min_similarity == 0.35

    override_file = tmp_path / "os_override.toml"
    override_file.write_text(
        "[opensubtitles]\nepisode_title_min_similarity = 0.45\n",
        encoding="utf-8",
    )
    cfg_override = Config.load(override_file)
    assert cfg_override.opensubtitles.episode_title_min_similarity == 0.45
