"""PyAV audio decoding, lazy faster-whisper / whisper.cpp ASR, and atomic SRT rendering."""

from __future__ import annotations

import atexit
import gc
import importlib
import io
import json
import logging
import math
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import wave
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import numpy.typing as npt

from plexsub.config import Config
from plexsub.models import SubtitleCue
from plexsub.plex import normalize_language

logger = logging.getLogger(__name__)

_TARGET_SAMPLE_RATE = 16_000
_BLANK_AUDIO_MARKERS = {"[BLANK_AUDIO]", "(blank audio)", "[SILENCE]"}

# Lazily populated to avoid importing faster_whisper/ctranslate2/PyAV on CLI startup.
WhisperModel: Any = None
VadOptions: Any = None
get_speech_timestamps: Any = None


def _get_av() -> Any:
    """Resolve PyAV lazily via module attributes so monkeypatches to ``av`` apply."""
    mod: Any = sys.modules[__name__]
    return mod.av


def format_timestamp(seconds: float) -> str:
    """Format a timestamp in seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    total_ms = round(max(0.0, seconds) * 1000)
    total_seconds, millis = divmod(total_ms, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def wrap_subtitle_text(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    """Wrap subtitle text at word boundaries up to ``max_lines`` lines."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")

    normalized = " ".join(text.split())
    if not normalized:
        return ""

    lines = textwrap.wrap(
        normalized,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(lines) <= max_lines:
        return "\n".join(lines)

    head = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    return "\n".join([*head, tail])


def _partition_wrapped_lines(
    lines: list[str],
    num_parts: int,
    max_lines: int,
    *,
    evenly: bool,
) -> list[str]:
    """Partition wrapped lines into ``num_parts`` groups, preferring sentence breaks."""
    groups: list[str] = []
    pos = 0
    total = len(lines)
    for rem in range(num_parts, 0, -1):
        rem_lines = total - pos
        if rem == 1:
            groups.append("\n".join(lines[pos:]))
            break
        min_take = max(1, rem_lines - (rem - 1) * max_lines) if not evenly else 1
        ideal = max(min_take, math.ceil(rem_lines / rem))
        max_take = min(total - pos - (rem - 1), ideal if evenly else max_lines)

        chosen = min(max_take, ideal)
        best_punct = -1
        for take in range(max_take, min_take - 1, -1):
            last_line = lines[pos + take - 1].rstrip()
            if last_line.endswith((".", "?", "!", ";")):
                chosen = take
                break
            if best_punct < 0 and last_line.endswith(","):
                best_punct = take
        else:
            if best_punct >= 0:
                chosen = best_punct

        groups.append("\n".join(lines[pos : pos + chosen]))
        pos += chosen
    return groups


def split_long_cues(
    cues: list[SubtitleCue],
    max_chars: int = 42,
    max_lines: int = 2,
    *,
    min_part_duration_sec: float = 1.0,
) -> list[SubtitleCue]:
    """Split overflowing cues into time-proportional sequential sub-cues."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")

    out: list[SubtitleCue] = []
    for cue in cues:
        normalized = " ".join(cue.text.split())
        if not normalized:
            continue
        start_sec = max(0.0, cue.start_sec)
        end_sec = max(start_sec, cue.end_sec)
        lines = textwrap.wrap(
            normalized,
            width=max_chars,
            break_long_words=False,
            break_on_hyphens=False,
        )
        if len(lines) <= max_lines:
            out.append(
                SubtitleCue(
                    index=len(out) + 1,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text="\n".join(lines),
                )
            )
            continue

        duration = max(0.0, end_sec - start_sec)
        max_parts = (
            max(1, int(duration // min_part_duration_sec))
            if min_part_duration_sec > 0.0
            else len(lines)
        )
        desired_parts = math.ceil(len(lines) / max_lines)
        num_parts = min(max_parts, desired_parts)
        if num_parts <= 1:
            out.append(
                SubtitleCue(
                    index=len(out) + 1,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=normalized,
                )
            )
            continue

        parts = _partition_wrapped_lines(
            lines,
            num_parts,
            max_lines,
            evenly=(num_parts < desired_parts),
        )
        weights = [max(1, len(part.replace("\n", ""))) for part in parts]
        total_weight = sum(weights)
        cursor = start_sec
        for idx, (part_text, weight) in enumerate(zip(parts, weights, strict=True)):
            part_end = (
                end_sec
                if idx == len(parts) - 1
                else cursor + duration * (weight / total_weight)
            )
            out.append(
                SubtitleCue(
                    index=len(out) + 1,
                    start_sec=cursor,
                    end_sec=part_end,
                    text=part_text,
                )
            )
            cursor = part_end
    return out


def render_srt(
    cues: list[SubtitleCue],
    max_chars: int = 42,
    max_lines: int = 2,
) -> str:
    """Render subtitle cues into standard UTF-8 SRT text."""
    blocks: list[str] = []
    for cue in cues:
        wrapped = wrap_subtitle_text(cue.text, max_chars=max_chars, max_lines=max_lines)
        if not wrapped:
            continue
        start_ts = format_timestamp(cue.start_sec)
        end_ts = format_timestamp(max(cue.start_sec, cue.end_sec))
        blocks.append(f"{cue.index}\n{start_ts} --> {end_ts}\n{wrapped}")

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def write_srt_atomic(target_path: Path, content: str) -> None:
    """Write SRT content as UTF-8 (no BOM) atomically via fsync and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _clear_cuda_cache() -> None:
    """Release cached CUDA memory when PyTorch with CUDA support is installed."""
    try:
        torch_mod: Any = importlib.import_module("torch")
    except ImportError:
        return

    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return

    is_available = getattr(cuda, "is_available", None)
    if callable(is_available) and not is_available():
        return

    empty_cache = getattr(cuda, "empty_cache", None)
    if callable(empty_cache):
        empty_cache()


def _pcm_to_wav_bytes(pcm: npt.NDArray[np.float32]) -> bytes:
    """Encode 16 kHz mono float32 PCM samples as 16-bit PCM WAV bytes."""
    clipped = np.clip(pcm, -1.0, 1.0)
    int16_pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_TARGET_SAMPLE_RATE)
        wf.writeframes(int16_pcm.tobytes())
    return buf.getvalue()


def _write_pcm_wav(pcm: npt.NDArray[np.float32], wav_path: Path) -> None:
    """Write 16 kHz mono float32 PCM samples as a 16-bit PCM WAV file."""
    wav_path.write_bytes(_pcm_to_wav_bytes(pcm))


def _compute_speech_windows(
    pcm: npt.NDArray[np.float32],
    *,
    threshold: float = 0.30,
    min_speech_ms: int = 200,
    min_silence_ms: int = 400,
    speech_pad_ms: int = 350,
    max_window_sec: float = 28.0,
    max_gap_sec: float = 4.0,
) -> list[tuple[int, int]]:
    """Detect speech segments via Silero VAD and group into bounded original-audio windows."""
    if pcm.size == 0:
        return []

    global VadOptions, get_speech_timestamps
    if VadOptions is None or get_speech_timestamps is None:
        from faster_whisper.vad import (
            VadOptions as _VadOptions,
        )
        from faster_whisper.vad import (
            get_speech_timestamps as _get_speech_timestamps,
        )

        if VadOptions is None:
            VadOptions = _VadOptions
        if get_speech_timestamps is None:
            get_speech_timestamps = _get_speech_timestamps

    speech = get_speech_timestamps(
        pcm,
        VadOptions(
            threshold=threshold,
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
            max_speech_duration_s=max_window_sec,
        ),
    )
    if not speech:
        return []

    total_samples = int(pcm.size)
    max_gap_samples = int(max_gap_sec * _TARGET_SAMPLE_RATE)
    max_win_samples = int(max_window_sec * _TARGET_SAMPLE_RATE)
    windows: list[list[int]] = []
    for seg in speech:
        start_sample = max(0, min(total_samples, int(seg["start"])))
        end_sample = max(start_sample, min(total_samples, int(seg["end"])))
        if end_sample <= start_sample:
            continue
        if not windows:
            windows.append([start_sample, end_sample])
            continue
        prev_start, prev_end = windows[-1]
        if (start_sample - prev_end) <= max_gap_samples and (
            end_sample - prev_start
        ) <= max_win_samples:
            windows[-1][1] = max(prev_end, end_sample)
        else:
            windows.append([start_sample, end_sample])

    return [(w[0], w[1]) for w in windows]


def _iter_audio_frames(container: Any, target_stream: Any) -> Iterator[Any]:
    """Yield decoded audio frames, tolerating isolated corrupt packets during demux."""
    if not hasattr(container, "demux"):
        yield from container.decode(target_stream)
        return

    av_mod = _get_av()
    for packet in container.demux(target_stream):
        try:
            decoded = packet.decode()
        except av_mod.FFmpegError:
            continue
        yield from decoded


def _append_f32_bytes(buf: bytearray, arr: npt.NDArray[np.float32]) -> None:
    """Append 1D float32 samples directly into ``buf`` as little-endian bytes."""
    if arr.size == 0:
        return
    contig = np.ascontiguousarray(arr, dtype="<f4")
    buf.extend(memoryview(contig).cast("B"))


def _slice_window_chunk(
    arr: npt.NDArray[np.float32],
    chunk_start: float,
    win_start: float,
    win_end: float | None,
) -> tuple[npt.NDArray[np.float32] | None, float, bool]:
    """Slice resampled PCM chunk to [win_start, win_end] and return (chunk, next_t, stop)."""
    chunk_dur = arr.size / _TARGET_SAMPLE_RATE
    chunk_end = chunk_start + chunk_dur

    if chunk_end <= win_start:
        return None, chunk_end, False
    if win_end is not None and chunk_start >= win_end:
        return None, chunk_end, True

    left_idx = 0
    if chunk_start < win_start:
        left_idx = min(arr.size, int(round((win_start - chunk_start) * _TARGET_SAMPLE_RATE)))

    right_idx = arr.size
    reached_end = False
    if win_end is not None and chunk_end > win_end:
        right_idx = max(left_idx, int(round((win_end - chunk_start) * _TARGET_SAMPLE_RATE)))
        reached_end = True

    sliced = arr[left_idx:right_idx]
    return (sliced if sliced.size > 0 else None), chunk_end, reached_end


def _decode_audio_pcm(
    media_path: Path,
    audio_stream_index: int = 0,
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> npt.NDArray[np.float32]:
    """Decode the selected audio stream (or time window) to 16 kHz mono float32 PCM."""
    if duration_sec is not None and duration_sec <= 0.0:
        return np.empty(0, dtype=np.float32)

    windowed = start_sec is not None or duration_sec is not None
    win_start = max(0.0, 0.0 if start_sec is None else start_sec)
    win_end = None if duration_sec is None else (win_start + duration_sec)

    av_mod = _get_av()
    buf = bytearray()
    with av_mod.open(str(media_path)) as container:
        audio_streams = container.streams.audio
        if not audio_streams:
            raise ValueError(f"No audio streams found in media file: {media_path}")
        if audio_stream_index < 0 or audio_stream_index >= len(audio_streams):
            raise ValueError(
                f"Audio stream index {audio_stream_index} out of range "
                f"(found {len(audio_streams)} audio streams) in {media_path}"
            )

        target_stream = audio_streams[audio_stream_index]
        resampler = av_mod.AudioResampler(
            format="flt",
            layout="mono",
            rate=_TARGET_SAMPLE_RATE,
        )

        time_base = getattr(target_stream, "time_base", None)
        if windowed and win_start > 1.0 and time_base is not None and hasattr(container, "seek"):
            try:
                seek_target = max(0.0, win_start - 1.5)
                seek_pts = int(seek_target / float(time_base))
                container.seek(seek_pts, stream=target_stream, backward=True, any_frame=False)
            except Exception:
                logger.debug(
                    "Audio seek failed for %s at %.2fs; decoding sequentially",
                    media_path,
                    win_start,
                )

        cursor_sec = 0.0
        stop_decode = False

        def _drain_resampler(resampled_frames: Iterable[Any]) -> bool:
            nonlocal cursor_sec
            for resampled in resampled_frames:
                arr = np.asarray(resampled.to_ndarray(), dtype="<f4").reshape(-1)
                if arr.size == 0:
                    continue
                if not windowed:
                    _append_f32_bytes(buf, arr)
                    continue
                sliced, cursor_sec, reached_end = _slice_window_chunk(
                    arr, cursor_sec, win_start, win_end
                )
                if sliced is not None:
                    _append_f32_bytes(buf, sliced)
                if reached_end:
                    return True
            return False

        for frame in _iter_audio_frames(container, target_stream):
            if windowed:
                frame_pts = getattr(frame, "pts", None)
                if frame_pts is not None and time_base is not None:
                    cursor_sec = float(frame_pts * time_base)
            if _drain_resampler(resampler.resample(frame)):
                stop_decode = True
                break

        if not stop_decode:
            _drain_resampler(resampler.resample(None))

    if not buf:
        return np.empty(0, dtype=np.float32)

    pcm = np.frombuffer(buf, dtype="<f4").astype(np.float32, copy=False)
    if duration_sec is not None:
        max_samples = max(0, int(round(duration_sec * _TARGET_SAMPLE_RATE)))
        if pcm.size > max_samples:
            pcm = pcm[:max_samples]
    return pcm


@dataclass
class _MediaAudioCache:
    """Transient per-video PCM and VAD span cache released immediately after each file."""

    media_path: Path
    pcm_by_stream: dict[int, npt.NDArray[np.float32]] = field(default_factory=dict)
    vad_by_stream: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)


class Transcriber:
    """Lazy-loading ASR transcriber supporting faster-whisper and whisper.cpp Vulkan."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._model: Any = None
        self._last_used_at: float | None = None
        self._wcpp_proc: subprocess.Popen[bytes] | None = None
        self._wcpp_base_url: str | None = None
        self._wcpp_client: httpx.Client | None = None
        self._wcpp_atexit_registered = False
        self._media_cache: _MediaAudioCache | None = None
        self._last_detected_language: str | None = None

    @property
    def last_detected_language(self) -> str | None:
        """Return the normalized language detected during the most recent transcribe() call."""
        return self._last_detected_language

    def begin_media_cache(self, media_path: Path) -> None:
        """Enable transient PCM and Silero VAD caching scoped to ``media_path``."""
        self._media_cache = _MediaAudioCache(media_path=media_path)

    def clear_media_cache(self) -> None:
        """Release any cached per-video PCM buffer and VAD spans."""
        self._media_cache = None

    def get_or_decode_pcm(
        self, media_path: Path, audio_stream_index: int = 0
    ) -> npt.NDArray[np.float32]:
        """Decode full 16 kHz mono PCM, reusing the active per-video cache when scoped."""
        cache = self._media_cache
        if cache is not None and cache.media_path == media_path:
            cached = cache.pcm_by_stream.get(audio_stream_index)
            if cached is not None:
                return cached
            pcm = _decode_audio_pcm(media_path, audio_stream_index=audio_stream_index)
            cache.pcm_by_stream[audio_stream_index] = pcm
            return pcm
        return _decode_audio_pcm(media_path, audio_stream_index=audio_stream_index)

    def get_or_compute_speech_windows(
        self,
        pcm: npt.NDArray[np.float32],
        *,
        media_path: Path | None = None,
        audio_stream_index: int = 0,
        min_silence_ms: int = 400,
    ) -> list[tuple[int, int]]:
        """Run Silero VAD, reusing cached windows when scoped to the same video/stream."""
        cache = self._media_cache
        if cache is not None and media_path is not None and cache.media_path == media_path:
            key = (audio_stream_index, min_silence_ms)
            cached = cache.vad_by_stream.get(key)
            if cached is not None:
                return cached
            windows = _compute_speech_windows(pcm, min_silence_ms=min_silence_ms)
            cache.vad_by_stream[key] = windows
            return windows
        return _compute_speech_windows(pcm, min_silence_ms=min_silence_ms)

    def _get_window_pcm(
        self,
        media_path: Path,
        *,
        audio_stream_index: int,
        start_sec: float,
        duration_sec: float,
    ) -> npt.NDArray[np.float32]:
        if duration_sec <= 0.0:
            return np.empty(0, dtype=np.float32)
        cache = self._media_cache
        if (
            cache is not None
            and cache.media_path == media_path
            and audio_stream_index in cache.pcm_by_stream
        ):
            full_pcm = cache.pcm_by_stream[audio_stream_index]
            start_idx = max(0, int(round(start_sec * _TARGET_SAMPLE_RATE)))
            max_samples = max(0, int(round(duration_sec * _TARGET_SAMPLE_RATE)))
            end_idx = min(full_pcm.size, start_idx + max_samples)
            if end_idx <= start_idx:
                return np.empty(0, dtype=np.float32)
            return full_pcm[start_idx:end_idx]
        return _decode_audio_pcm(
            media_path,
            audio_stream_index=audio_stream_index,
            start_sec=start_sec,
            duration_sec=duration_sec,
        )

    def _ensure_model(self) -> Any:
        if self._model is None:
            global WhisperModel
            if WhisperModel is None:
                from faster_whisper import WhisperModel as _WhisperModel

                WhisperModel = _WhisperModel
            logger.info(
                "Loading faster-whisper model %s (device=%s, compute_type=%s)",
                self._config.asr.model,
                self._config.asr.device,
                self._config.asr.compute_type,
            )
            self._model = WhisperModel(
                self._config.asr.model,
                device=self._config.asr.device,
                compute_type=self._config.asr.compute_type,
            )
            self._last_used_at = time.monotonic()
        return self._model

    def _stop_whisper_server(self) -> None:
        if self._wcpp_client is not None:
            try:
                self._wcpp_client.close()
            except Exception:
                pass
            self._wcpp_client = None

        proc = self._wcpp_proc
        self._wcpp_proc = None
        self._wcpp_base_url = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

    def unload(self) -> None:
        """Immediately release loaded models/servers and reclaim memory/VRAM."""
        self.clear_media_cache()
        self._stop_whisper_server()
        self._model = None
        self._last_used_at = None
        self._last_detected_language = None
        gc.collect()
        _clear_cuda_cache()

    def maybe_unload_idle(self, now: float | None = None) -> bool:
        """Unload the model when idle duration meets or exceeds the configured threshold."""
        has_loaded = self._model is not None or self._wcpp_proc is not None
        if not has_loaded or self._last_used_at is None:
            return False

        current = time.monotonic() if now is None else now
        if (current - self._last_used_at) >= self._config.asr.model_idle_unload_sec:
            logger.info(
                "Unloading idle ASR backend after %.1fs",
                current - self._last_used_at,
            )
            self.unload()
            return True
        return False

    def _transcribe_with_faster_whisper(
        self,
        pcm: npt.NDArray[np.float32],
        *,
        language: str | None,
        task: Literal["transcribe", "translate"],
    ) -> list[SubtitleCue]:
        model = self._ensure_model()
        fw_kwargs: dict[str, Any] = {
            "language": language,
            "beam_size": self._config.asr.beam_size,
            "vad_filter": self._config.asr.vad_filter,
            "vad_parameters": {
                "min_silence_duration_ms": self._config.asr.vad_min_silence_ms
            },
            "condition_on_previous_text": False,
        }
        if task != "transcribe":
            fw_kwargs["task"] = task

        try:
            segments, _info = model.transcribe(pcm, **fw_kwargs)
            raw_lang = getattr(_info, "language", None)
            if isinstance(raw_lang, str) and raw_lang.strip():
                self._last_detected_language = normalize_language(raw_lang) or None
            cues: list[SubtitleCue] = []
            for segment in segments:
                text = str(segment.text).strip()
                if not text:
                    continue
                start_sec = max(0.0, float(segment.start))
                end_sec = max(start_sec, float(segment.end))
                cues.append(
                    SubtitleCue(
                        index=len(cues) + 1,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        text=text,
                    )
                )
            return cues
        finally:
            self._last_used_at = time.monotonic()

    def _resolve_whisper_server_bin(self) -> Path | None:
        bin_raw = self._config.asr.whisper_cpp_bin.strip()
        if not bin_raw:
            return None
        bin_path = Path(bin_raw)
        if bin_path.name.lower() == "whisper-server.exe" and bin_path.is_file():
            return bin_path
        sibling = bin_path.with_name("whisper-server.exe")
        if sibling.is_file():
            return sibling
        return None

    def _ensure_whisper_server(
        self, server_path: Path, model_path: Path
    ) -> tuple[str, httpx.Client]:
        if (
            self._wcpp_proc is not None
            and self._wcpp_proc.poll() is None
            and self._wcpp_base_url is not None
            and self._wcpp_client is not None
        ):
            return self._wcpp_base_url, self._wcpp_client

        self._stop_whisper_server()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])

        env = os.environ.copy()
        gpu_dev = self._config.asr.whisper_cpp_gpu_device
        if gpu_dev is not None and gpu_dev.strip() != "":
            env["GGML_VK_VISIBLE_DEVICES"] = gpu_dev.strip()

        cmd = [
            str(server_path),
            "-m",
            str(model_path),
            "-t",
            str(self._config.asr.whisper_cpp_threads),
            "-bs",
            str(self._config.asr.beam_size),
            "-mc",
            "0",
            "-sns",
            "-sow",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        base_url = f"http://127.0.0.1:{port}"
        client = httpx.Client(timeout=120.0)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"whisper-server exited prematurely with code {proc.returncode}"
                    )
                try:
                    resp = client.get(f"{base_url}/")
                    if resp.status_code < 500:
                        break
                except httpx.HTTPError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("whisper-server did not become ready within 30s")
        except BaseException:
            client.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5.0)
            raise

        self._wcpp_proc = proc
        self._wcpp_base_url = base_url
        self._wcpp_client = client
        self._last_used_at = time.monotonic()
        if not self._wcpp_atexit_registered:
            atexit.register(self._stop_whisper_server)
            self._wcpp_atexit_registered = True
        return base_url, client

    def _transcribe_with_whisper_server(
        self,
        server_path: Path,
        model_path: Path,
        pcm: npt.NDArray[np.float32],
        *,
        language: str | None,
        task: Literal["transcribe", "translate"],
        media_path: Path | None = None,
        audio_stream_index: int = 0,
        cache_vad: bool = False,
    ) -> list[SubtitleCue]:
        base_url, client = self._ensure_whisper_server(server_path, model_path)
        if self._config.asr.vad_filter and pcm.size > int(30.0 * _TARGET_SAMPLE_RATE):
            min_sil = min(400, self._config.asr.vad_min_silence_ms or 400)
            if cache_vad:
                windows = self.get_or_compute_speech_windows(
                    pcm,
                    media_path=media_path,
                    audio_stream_index=audio_stream_index,
                    min_silence_ms=min_sil,
                )
            else:
                windows = _compute_speech_windows(pcm, min_silence_ms=min_sil)
            if not windows:
                return []
        else:
            windows = [(0, int(pcm.size))]

        cues: list[SubtitleCue] = []
        lang_counts: Counter[str] = Counter()
        try:
            for start_sample, end_sample in windows:
                wav_bytes = _pcm_to_wav_bytes(pcm[start_sample:end_sample])
                form_data: dict[str, str] = {
                    "response_format": "verbose_json",
                    "language": language or "auto",
                    "temperature": "0.0",
                }
                if task == "translate":
                    form_data["translate"] = "true"
                resp = client.post(
                    f"{base_url}/inference",
                    files={"file": ("chunk.wav", wav_bytes, "audio/wav")},
                    data=form_data,
                )
                resp.raise_for_status()
                payload = resp.json()
                raw_segments = payload.get("segments", [])
                segments = raw_segments if isinstance(raw_segments, list) else []
                raw_lang = payload.get("language")
                if isinstance(raw_lang, str) and raw_lang.strip():
                    canon_lang = normalize_language(raw_lang)
                    if canon_lang:
                        lang_counts[canon_lang] += max(1, len(segments))
                win_start = start_sample / _TARGET_SAMPLE_RATE
                win_end = end_sample / _TARGET_SAMPLE_RATE
                for seg in segments:
                    if not isinstance(seg, dict):
                        continue
                    text = str(seg.get("text", "")).strip()
                    if not text or text in _BLANK_AUDIO_MARKERS:
                        continue
                    seg_start = max(win_start, win_start + float(seg.get("start", 0.0)))
                    seg_end = min(
                        win_end,
                        max(seg_start, win_start + float(seg.get("end", 0.0))),
                    )
                    cues.append(
                        SubtitleCue(
                            index=len(cues) + 1,
                            start_sec=seg_start,
                            end_sec=seg_end,
                            text=text,
                        )
                    )
            if lang_counts:
                self._last_detected_language = lang_counts.most_common(1)[0][0]
            return cues
        finally:
            self._last_used_at = time.monotonic()

    def _transcribe_with_whisper_cpp(
        self,
        pcm: npt.NDArray[np.float32],
        *,
        language: str | None,
        task: Literal["transcribe", "translate"],
        media_path: Path | None = None,
        audio_stream_index: int = 0,
        cache_vad: bool = False,
    ) -> list[SubtitleCue]:
        bin_raw = self._config.asr.whisper_cpp_bin.strip()
        model_raw = self._config.asr.whisper_cpp_model.strip()
        if not bin_raw:
            raise ValueError("asr.whisper_cpp_bin must be configured for whisper-cpp backend")
        if not model_raw:
            raise ValueError("asr.whisper_cpp_model must be configured for whisper-cpp backend")

        bin_path = Path(bin_raw)
        model_path = Path(model_raw)
        if not bin_path.is_file():
            raise FileNotFoundError(f"whisper.cpp binary not found: {bin_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"whisper.cpp model not found: {model_path}")

        server_path = self._resolve_whisper_server_bin()
        if server_path is not None:
            return self._transcribe_with_whisper_server(
                server_path,
                model_path,
                pcm,
                language=language,
                task=task,
                media_path=media_path,
                audio_stream_index=audio_stream_index,
                cache_vad=cache_vad,
            )

        env = os.environ.copy()
        gpu_dev = self._config.asr.whisper_cpp_gpu_device
        if gpu_dev is not None and gpu_dev.strip() != "":
            env["GGML_VK_VISIBLE_DEVICES"] = gpu_dev.strip()

        with tempfile.TemporaryDirectory(prefix="plexsub_wcpp_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            wav_path = tmp_path / "audio.wav"
            out_prefix = tmp_path / "out"
            _write_pcm_wav(pcm, wav_path)

            cmd = [
                str(bin_path),
                "-m",
                str(model_path),
                "-f",
                str(wav_path),
                "-l",
                language or "auto",
                "-t",
                str(self._config.asr.whisper_cpp_threads),
                "-bs",
                str(self._config.asr.beam_size),
                "-mc",
                "0",
                "-sns",
                "-sow",
                "-oj",
                "-of",
                str(out_prefix),
                "-np",
            ]
            if task == "translate":
                cmd.append("-tr")

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-500:]
                raise RuntimeError(
                    f"whisper-cli failed with exit code {proc.returncode}: {stderr_tail}"
                )

            json_path = tmp_path / "out.json"
            if not json_path.is_file():
                raise RuntimeError(f"whisper-cli did not produce expected JSON file: {json_path}")

            data = json.loads(json_path.read_text(encoding="utf-8"))
            result_meta = data.get("result")
            if isinstance(result_meta, dict):
                raw_lang = result_meta.get("language")
                if isinstance(raw_lang, str) and raw_lang.strip():
                    self._last_detected_language = normalize_language(raw_lang) or None
            entries = data.get("transcription", [])
            cues: list[SubtitleCue] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                text = str(entry.get("text", "")).strip()
                if not text or text in _BLANK_AUDIO_MARKERS:
                    continue
                offsets = entry.get("offsets", {})
                if not isinstance(offsets, dict):
                    continue
                start_sec = max(0.0, float(offsets.get("from", 0)) / 1000.0)
                end_sec = max(start_sec, float(offsets.get("to", 0)) / 1000.0)
                cues.append(
                    SubtitleCue(
                        index=len(cues) + 1,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        text=text,
                    )
                )
            self._last_used_at = time.monotonic()
            return cues

    def transcribe(
        self,
        media_path: Path,
        audio_stream_index: int = 0,
        *,
        task: Literal["transcribe", "translate"] = "transcribe",
        language_override: str | None = None,
    ) -> list[SubtitleCue]:
        """Decode ``audio_stream_index`` from ``media_path`` and transcribe it to cues."""
        self._last_detected_language = None
        pcm = self.get_or_decode_pcm(media_path, audio_stream_index=audio_stream_index)
        if pcm.size == 0:
            return []

        raw_lang = (
            self._config.subtitles.language
            if language_override is None
            else language_override
        )
        effective_lang = raw_lang.strip() or None
        if self._config.asr.backend == "whisper-cpp":
            return self._transcribe_with_whisper_cpp(
                pcm,
                language=effective_lang,
                task=task,
                media_path=media_path,
                audio_stream_index=audio_stream_index,
                cache_vad=True,
            )
        return self._transcribe_with_faster_whisper(
            pcm, language=effective_lang, task=task
        )

    def transcribe_window(
        self,
        media_path: Path,
        start_sec: float,
        duration_sec: float,
        *,
        audio_stream_index: int = 0,
        task: Literal["transcribe", "translate"] = "transcribe",
        language_override: str | None = None,
    ) -> list[SubtitleCue]:
        """Decode a time window from ``media_path``, transcribe it, and shift timestamps."""
        win_start = max(0.0, start_sec)
        pcm = self._get_window_pcm(
            media_path,
            audio_stream_index=audio_stream_index,
            start_sec=win_start,
            duration_sec=duration_sec,
        )
        if pcm.size == 0:
            return []

        raw_lang = (
            self._config.subtitles.language
            if language_override is None
            else language_override
        )
        effective_lang = raw_lang.strip() or None
        if self._config.asr.backend == "whisper-cpp":
            cues = self._transcribe_with_whisper_cpp(
                pcm,
                language=effective_lang,
                task=task,
                cache_vad=False,
            )
        else:
            cues = self._transcribe_with_faster_whisper(
                pcm, language=effective_lang, task=task
            )

        return [
            SubtitleCue(
                index=cue.index,
                start_sec=cue.start_sec + win_start,
                end_sec=cue.end_sec + win_start,
                text=cue.text,
            )
            for cue in cues
        ]


def __getattr__(name: str) -> Any:
    if name == "av":
        av_mod = importlib.import_module("av")
        globals()["av"] = av_mod
        return av_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Transcriber",
    "_compute_speech_windows",
    "format_timestamp",
    "render_srt",
    "split_long_cues",
    "wrap_subtitle_text",
    "write_srt_atomic",
]
