"""TOML and environment configuration loader for plexsub."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PlexConfig(BaseModel):
    """Plex Media Server connection and library path mapping settings."""

    url: str = "http://127.0.0.1:32400"
    token: str = ""
    libraries: list[str] = Field(default_factory=lambda: ["Movies", "TV Shows"])
    path_map: dict[str, str] = Field(default_factory=dict)


class SubtitlesConfig(BaseModel):
    """Subtitle extraction, skip-guard, and formatting rules."""

    language: str = "en"
    skip_if_embedded: bool = True
    ignore_forced_embedded: bool = True
    skip_if_sidecar_exists: bool = True
    extract_embedded: bool = True
    verify_existing_sync: bool = True
    sync_max_offset_sec: float = Field(default=0.75, gt=0.0)
    sync_max_shift_sec: float = Field(default=15.0, gt=0.0)
    sync_backup_replaced: bool = True
    naming_suffix: str = "{lang}.srt"
    max_line_chars: int = Field(default=42, ge=1)
    max_lines: int = Field(default=2, ge=1)


class AsrConfig(BaseModel):
    """ASR inference backend and VRAM lifecycle settings."""

    backend: Literal["faster-whisper", "whisper-cpp"] = "faster-whisper"
    model: str = "deepdml/faster-whisper-large-v3-turbo-ct2"
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = Field(default=5, ge=1)
    vad_filter: bool = True
    vad_min_silence_ms: int = Field(default=500, ge=0)
    model_idle_unload_sec: float = Field(default=300.0, ge=0.0)
    whisper_cpp_bin: str = ""
    whisper_cpp_model: str = ""
    whisper_cpp_threads: int = Field(default=8, ge=1)
    whisper_cpp_gpu_device: str | None = None
    whisper_cpp_vad_model: str = ""


class OllamaConfig(BaseModel):
    """Optional Ollama post-processing settings."""

    enabled: bool = False
    url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:14b"
    mode: Literal["cleanup", "translate", "auto"] = "cleanup"
    target_language: str = "en"
    batch_cues: int = Field(default=40, ge=1)
    timeout_sec: float = Field(default=120.0, gt=0.0)
    think: bool = False
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class OpenSubtitlesConfig(BaseModel):
    """OpenSubtitles REST v1 search, auto-sync, and incremental upgrade settings."""

    enabled: bool = False
    api_url: str = "https://api.opensubtitles.com/api/v1"
    api_key: str = ""
    username: str = ""
    password: str = ""
    user_agent: str = "plexsub v0.1.0"
    daily_upgrade_limit: int = Field(default=18, ge=0)
    quota_reserve: int = Field(default=2, ge=0)
    miss_cooldown_days: int = Field(default=30, ge=0)
    hearing_impaired: Literal["exclude", "include", "only"] = "include"
    min_candidate_score: float = Field(default=25.0, ge=0.0)
    episode_title_min_similarity: float = Field(default=0.35, ge=0.0, le=1.0)
    min_duration_sec: float = Field(default=180.0, ge=0.0)
    strip_ads: bool = True
    alass_bin: str = ""
    timeout_sec: float = Field(default=30.0, gt=0.0)


class WebhookConfig(BaseModel):
    """FastAPI webhook server bind and auth settings."""

    host: str = "0.0.0.0"
    port: int = Field(default=9191, ge=1, le=65535)
    secret_query_key: str = ""


class StorageConfig(BaseModel):
    """SQLite queue and watermark persistence settings."""

    db_path: Path = Path("./plexsub.db")


class Config(BaseModel):
    """Root validated application configuration."""

    plex: PlexConfig = Field(default_factory=PlexConfig)
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    opensubtitles: OpenSubtitlesConfig = Field(default_factory=OpenSubtitlesConfig)
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        """Load TOML config from path or PLEXSUB_CONFIG, applying secret env overrides."""
        resolved_path = path
        if resolved_path is None:
            env_config = os.environ.get("PLEXSUB_CONFIG", "").strip()
            resolved_path = Path(env_config) if env_config else Path("config.toml")

        with resolved_path.open("rb") as fh:
            raw = tomllib.load(fh)

        plex_token = (
            os.environ.get("PLEXSUB_PLEX_TOKEN", "").strip()
            or os.environ.get("PLEX_TOKEN", "").strip()
        )
        if plex_token:
            plex_section = raw.setdefault("plex", {})
            if isinstance(plex_section, dict):
                plex_section["token"] = plex_token

        webhook_secret = os.environ.get("PLEXSUB_WEBHOOK_SECRET", "")
        if webhook_secret:
            webhook_section = raw.setdefault("webhook", {})
            if isinstance(webhook_section, dict):
                webhook_section["secret_query_key"] = webhook_secret

        os_env_map = (
            ("PLEXSUB_OPENSUBTITLES_API_KEY", "api_key"),
            ("PLEXSUB_OPENSUBTITLES_USERNAME", "username"),
            ("PLEXSUB_OPENSUBTITLES_PASSWORD", "password"),
        )
        for env_key, cfg_key in os_env_map:
            val = os.environ.get(env_key, "")
            if val:
                os_section = raw.setdefault("opensubtitles", {})
                if isinstance(os_section, dict):
                    os_section[cfg_key] = val

        return cls.model_validate(raw)


__all__ = [
    "AsrConfig",
    "Config",
    "OllamaConfig",
    "OpenSubtitlesConfig",
    "PlexConfig",
    "StorageConfig",
    "SubtitlesConfig",
    "WebhookConfig",
]
