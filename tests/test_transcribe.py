"""Hermetic unit tests for plexsub.transcribe."""

from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import av
import numpy as np
import pytest

from plexsub import transcribe as transcribe_mod
from plexsub.config import AsrConfig, Config, SubtitlesConfig
from plexsub.models import SubtitleCue
from plexsub.transcribe import (
    Transcriber,
    format_timestamp,
    render_srt,
    split_long_cues,
    wrap_subtitle_text,
    write_srt_atomic,
)


def _make_stereo_audio_frame(sample_count: int = 960, sample_rate: int = 48_000) -> av.AudioFrame:
    pcm = np.zeros((2, sample_count), dtype=np.int16)
    frame = av.AudioFrame.from_ndarray(pcm, format="s16p", layout="stereo")
    frame.sample_rate = sample_rate
    return frame


class _FakeContainer:
    def __init__(
        self,
        audio_streams: list[Any],
        frames_by_stream: dict[Any, list[av.AudioFrame]],
    ) -> None:
        self.streams = SimpleNamespace(audio=audio_streams)
        self._frames_by_stream = frames_by_stream
        self.decoded_streams: list[Any] = []
        self.closed = False

    def __enter__(self) -> _FakeContainer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.closed = True

    def decode(self, stream: Any) -> list[av.AudioFrame]:
        self.decoded_streams.append(stream)
        return self._frames_by_stream.get(stream, [])


def test_format_timestamp_rounding_and_clamping() -> None:
    assert format_timestamp(0.0) == "00:00:00,000"
    assert format_timestamp(-5.25) == "00:00:00,000"
    assert format_timestamp(0.5) == "00:00:00,500"
    assert format_timestamp(61.25) == "00:01:01,250"
    assert format_timestamp(3661.5) == "01:01:01,500"
    # Never emits ,1000 on millisecond carry boundaries
    assert format_timestamp(0.9999) == "00:00:01,000"
    assert format_timestamp(59.9999) == "00:01:00,000"
    assert format_timestamp(3599.9999) == "01:00:00,000"
    assert format_timestamp(360000.0) == "100:00:00,000"


def test_wrap_subtitle_text_boundaries_and_overflow() -> None:
    assert wrap_subtitle_text("   \n\t  ") == ""
    assert wrap_subtitle_text("  Hello   world \n again  ") == "Hello world again"

    wrapped = wrap_subtitle_text(
        "This subtitle sentence wraps cleanly across two lines",
        max_chars=30,
        max_lines=2,
    )
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 30 for line in lines)
    assert wrapped.replace("\n", " ") == "This subtitle sentence wraps cleanly across two lines"

    # Overflow beyond max_lines preserves all words on the last line
    overflow = wrap_subtitle_text(
        "one two three four five six seven eight nine ten",
        max_chars=15,
        max_lines=2,
    )
    overflow_lines = overflow.splitlines()
    assert len(overflow_lines) == 2
    assert overflow_lines[0] == "one two three"
    assert overflow_lines[1] == "four five six seven eight nine ten"

    assert wrap_subtitle_text("one two three four", max_chars=7, max_lines=1) == (
        "one two three four"
    )

    with pytest.raises(ValueError, match="max_chars"):
        wrap_subtitle_text("hello", max_chars=0)
    with pytest.raises(ValueError, match="max_lines"):
        wrap_subtitle_text("hello", max_lines=0)


def test_render_srt_formatting_and_skipping_empty_cues(
    sample_cues: list[SubtitleCue],
) -> None:
    assert render_srt([]) == ""

    expected = (
        "1\n"
        "00:00:00,500 --> 00:00:02,250\n"
        "Hello world.\n\n"
        "2\n"
        "00:00:03,000 --> 00:00:05,500\n"
        "Testing subtitles.\n"
    )
    assert render_srt(sample_cues) == expected

    cues_with_edge_cases = [
        SubtitleCue(index=1, start_sec=5.0, end_sec=3.0, text="Clamped end."),
        SubtitleCue(index=2, start_sec=6.0, end_sec=7.0, text="   \n "),
    ]
    assert render_srt(cues_with_edge_cases) == (
        "1\n00:00:05,000 --> 00:00:05,000\nClamped end.\n"
    )


def test_write_srt_atomic_utf8_no_bom_fsync_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "nested" / "Movie.en.srt"
    content = "1\n00:00:00,500 --> 00:00:02,000\nCafé résumé — naïve\n"

    calls: list[tuple[str, Any]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        calls.append(("fsync", fd))
        real_fsync(fd)

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        calls.append(("replace", (Path(src), Path(dst))))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    write_srt_atomic(target, content)

    raw_bytes = target.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert raw_bytes == content.encode("utf-8")
    assert not target.with_name(f"{target.name}.tmp").exists()
    assert [name for name, _ in calls] == ["fsync", "replace"]
    assert calls[1][1] == (target.with_name("Movie.en.srt.tmp"), target)

    # Failure during replace removes orphaned .tmp file
    def fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_srt_atomic(target, "2\n00:00:01,000 --> 00:00:02,000\nUpdated\n")

    assert not target.with_name("Movie.en.srt.tmp").exists()
    assert target.read_bytes() == content.encode("utf-8")


def test_transcriber_lazy_load_multitrack_decode_and_segment_mapping(
    sample_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream0 = object()
    stream1 = object()
    container = _FakeContainer(
        audio_streams=[stream0, stream1],
        frames_by_stream={
            stream0: [_make_stereo_audio_frame(480, 48_000)],
            stream1: [_make_stereo_audio_frame(960, 48_000)],
        },
    )
    opened_paths: list[str] = []

    def fake_av_open(path: str) -> _FakeContainer:
        opened_paths.append(path)
        return container

    model_inits: list[tuple[str, dict[str, Any]]] = []
    transcribe_calls: list[tuple[np.ndarray[Any, Any], dict[str, Any]]] = []

    class FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            model_inits.append((model_name, kwargs))

        def transcribe(
            self,
            audio: np.ndarray[Any, Any],
            **kwargs: Any,
        ) -> tuple[Any, SimpleNamespace]:
            transcribe_calls.append((audio, kwargs))

            def _segment_gen() -> Any:
                yield SimpleNamespace(start=0.5, end=2.25, text="  Hello world. ")
                yield SimpleNamespace(start=2.5, end=3.0, text="   ")
                yield SimpleNamespace(start=-0.2, end=-0.5, text=" Clamped cue ")

            return _segment_gen(), SimpleNamespace(language="en")

    monkeypatch.setattr(transcribe_mod.av, "open", fake_av_open)
    monkeypatch.setattr(transcribe_mod, "WhisperModel", FakeWhisperModel)

    transcriber = Transcriber(sample_config)
    assert model_inits == []

    media_path = tmp_path / "movie.mkv"
    cues = transcriber.transcribe(media_path, audio_stream_index=1)

    assert opened_paths == [str(media_path)]
    assert container.closed is True
    assert container.decoded_streams == [stream1]
    assert len(model_inits) == 1
    assert model_inits[0] == (
        sample_config.asr.model,
        {"device": "cpu", "compute_type": "int8"},
    )

    assert len(transcribe_calls) == 1
    pcm, kwargs = transcribe_calls[0]
    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    # 960 samples @ 48 kHz -> ~320 samples @ 16 kHz mono
    assert 300 <= pcm.size <= 340
    assert kwargs == {
        "language": "en",
        "beam_size": sample_config.asr.beam_size,
        "vad_filter": sample_config.asr.vad_filter,
        "vad_parameters": {
            "min_silence_duration_ms": sample_config.asr.vad_min_silence_ms
        },
        "condition_on_previous_text": False,
    }

    assert cues == [
        SubtitleCue(index=1, start_sec=0.5, end_sec=2.25, text="Hello world."),
        SubtitleCue(index=2, start_sec=0.0, end_sec=0.0, text="Clamped cue"),
    ]

    # Second call reuses the already loaded model instance
    transcriber.transcribe(media_path, audio_stream_index=0)
    assert len(model_inits) == 1


def test_transcriber_invalid_stream_and_empty_audio_do_not_load_model(
    sample_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_created = False

    class FakeWhisperModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal model_created
            model_created = True

    monkeypatch.setattr(transcribe_mod, "WhisperModel", FakeWhisperModel)

    # No audio streams
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(audio_streams=[], frames_by_stream={}),
    )
    transcriber = Transcriber(sample_config)
    with pytest.raises(ValueError, match="No audio streams"):
        transcriber.transcribe(tmp_path / "silent.mkv", audio_stream_index=0)
    assert model_created is False

    # Out of range stream index
    stream0 = object()
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(audio_streams=[stream0], frames_by_stream={stream0: []}),
    )
    with pytest.raises(ValueError, match="out of range"):
        transcriber.transcribe(tmp_path / "one_track.mkv", audio_stream_index=1)
    assert model_created is False

    # Empty audio stream returns [] cleanly without invoking model
    assert transcriber.transcribe(tmp_path / "empty_track.mkv", audio_stream_index=0) == []
    assert model_created is False


def test_transcriber_idle_unload_and_cuda_cleanup(
    sample_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream0 = object()
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(
            audio_streams=[stream0],
            frames_by_stream={stream0: [_make_stereo_audio_frame(480, 48_000)]},
        ),
    )

    init_count = 0

    class FakeWhisperModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal init_count
            init_count += 1

        def transcribe(
            self,
            _pcm: np.ndarray[Any, Any],
            **_kwargs: Any,
        ) -> tuple[list[SimpleNamespace], SimpleNamespace]:
            return [SimpleNamespace(start=0.0, end=1.0, text="Hi")], SimpleNamespace()

    clock = {"now": 100.0}
    gc_calls = 0
    cuda_empty_calls = 0

    def fake_gc_collect() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return 0

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: _inc_cuda(),
        )
    )

    def _inc_cuda() -> None:
        nonlocal cuda_empty_calls
        cuda_empty_calls += 1

    monkeypatch.setattr(transcribe_mod, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(transcribe_mod.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(transcribe_mod.gc, "collect", fake_gc_collect)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    transcriber = Transcriber(sample_config)
    assert transcriber.maybe_unload_idle() is False

    transcriber.transcribe(tmp_path / "movie.mkv")
    assert init_count == 1

    # Not yet idle for 60.0s
    assert transcriber.maybe_unload_idle(now=159.9) is False
    assert gc_calls == 0

    # At exact threshold -> unloads
    assert transcriber.maybe_unload_idle(now=160.0) is True
    assert gc_calls == 1
    assert cuda_empty_calls == 1
    assert transcriber.maybe_unload_idle(now=200.0) is False

    # Next transcribe reloads model lazily
    clock["now"] = 210.0
    transcriber.transcribe(tmp_path / "movie.mkv")
    assert init_count == 2

    # CPU-only torch (is_available() == False) skips cuda.empty_cache()
    cpu_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: _inc_cuda(),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", cpu_torch)
    transcriber.unload()
    assert gc_calls == 2
    assert cuda_empty_calls == 1

    # Missing torch still unloads gracefully without error
    real_import = builtins.__import__

    def no_torch_import(
        name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, globals_dict, locals_dict, fromlist, level)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_torch_import)

    transcriber.unload()
    assert gc_calls == 3
    assert cuda_empty_calls == 1


def test_transcriber_whisper_cpp_backend_and_window_offset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = tmp_path / "whisper-cli.exe"
    bin_path.write_text("exe", encoding="utf-8")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model")

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        asr=AsrConfig(
            backend="whisper-cpp",
            whisper_cpp_bin=str(bin_path),
            whisper_cpp_model=str(model_path),
            whisper_cpp_threads=6,
            whisper_cpp_gpu_device="1",
            vad_filter=True,
            vad_min_silence_ms=450,
            beam_size=4,
        ),
    )

    def _make_timed_frame(pts_sec: float, samples: int = 16_000) -> av.AudioFrame:
        pcm = np.zeros((1, samples), dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        frame.sample_rate = 16_000
        frame.pts = int(pts_sec * 16_000)
        return frame

    time_base = av.Fraction(1, 16_000) if hasattr(av, "Fraction") else 1 / 16_000
    stream0 = SimpleNamespace(time_base=time_base)
    frames = [
        _make_timed_frame(0.0),
        _make_timed_frame(10.0),
        _make_timed_frame(11.0),
        _make_timed_frame(12.0),
    ]

    class _TimedFakeContainer:
        def __init__(self) -> None:
            self.streams = SimpleNamespace(audio=[stream0])
            self.seek_calls: list[int] = []

        def __enter__(self) -> _TimedFakeContainer:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def seek(self, pts: int, **_kwargs: Any) -> None:
            self.seek_calls.append(pts)

        def decode(self, _stream: Any) -> list[av.AudioFrame]:
            return frames

    fake_container = _TimedFakeContainer()
    monkeypatch.setattr(transcribe_mod.av, "open", lambda _p: fake_container)

    captured_calls: list[tuple[list[str], str | None]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        env = kwargs.get("env", {})
        captured_calls.append((cmd, env.get("GGML_VK_VISIBLE_DEVICES")))
        of_idx = cmd.index("-of")
        out_json = Path(f"{cmd[of_idx + 1]}.json")
        payload = {
            "transcription": [
                {"offsets": {"from": 200, "to": 1400}, "text": "  First line. "},
                {"offsets": {"from": 1500, "to": 2000}, "text": "[BLANK_AUDIO]"},
                {"offsets": {"from": 2100, "to": 3200}, "text": "Second line."},
            ]
        }
        out_json.write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(transcribe_mod.subprocess, "run", fake_run)

    transcriber = Transcriber(cfg)
    cues = transcriber.transcribe_window(
        tmp_path / "ep.mkv",
        start_sec=10.5,
        duration_sec=2.0,
        task="translate",
        language_override="ja",
    )

    assert len(fake_container.seek_calls) == 1
    assert len(captured_calls) == 1
    cmd, vk_dev = captured_calls[0]
    assert vk_dev == "1"
    assert "-tr" in cmd
    assert "-sns" in cmd
    assert "-sow" in cmd
    assert "--vad" not in cmd
    assert cmd[cmd.index("-mc") + 1] == "0"
    assert cmd[cmd.index("-l") + 1] == "ja"
    assert cmd[cmd.index("-t") + 1] == "6"
    assert cmd[cmd.index("-bs") + 1] == "4"
    assert cues == [
        SubtitleCue(index=1, start_sec=10.7, end_sec=11.9, text="First line."),
        SubtitleCue(index=2, start_sec=12.6, end_sec=13.7, text="Second line."),
    ]


def test_transcriber_whisper_cpp_failure_raises_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = tmp_path / "whisper-cli.exe"
    bin_path.write_text("exe", encoding="utf-8")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model")

    cfg = Config(
        asr=AsrConfig(
            backend="whisper-cpp",
            whisper_cpp_bin=str(bin_path),
            whisper_cpp_model=str(model_path),
        )
    )
    stream0 = object()
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(
            audio_streams=[stream0],
            frames_by_stream={stream0: [_make_stereo_audio_frame(480, 48_000)]},
        ),
    )
    monkeypatch.setattr(
        transcribe_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="vulkan init failed"),
    )

    transcriber = Transcriber(cfg)
    with pytest.raises(RuntimeError, match="whisper-cli failed"):
        transcriber.transcribe(tmp_path / "movie.mkv")


def test_split_long_cues_proportional_and_min_duration() -> None:
    short = SubtitleCue(index=1, start_sec=0.0, end_sec=2.0, text="Short line.")
    long_text = (
        "This dense Korean sentence translated into an especially long English "
        "subtitle line that would otherwise overflow the screen. Let us split it cleanly."
    )
    long_cue = SubtitleCue(index=2, start_sec=10.0, end_sec=19.0, text=long_text)
    brief_long = SubtitleCue(
        index=3,
        start_sec=20.0,
        end_sec=21.2,
        text="Too fast to split across multiple screens without flickering badly on screen.",
    )

    result = split_long_cues([short, long_cue, brief_long], max_chars=42, max_lines=2)
    assert result[0] == SubtitleCue(index=1, start_sec=0.0, end_sec=2.0, text="Short line.")

    # Long 9-second cue splits cleanly into <= 2-line chunks with contiguous timing
    middle = [c for c in result if 10.0 <= c.start_sec < 19.0]
    assert len(middle) >= 2
    assert middle[0].start_sec == pytest.approx(10.0)
    assert middle[-1].end_sec == pytest.approx(19.0)
    for idx, cue in enumerate(middle):
        lines = cue.text.splitlines()
        assert len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)
        if idx > 0:
            assert cue.start_sec == pytest.approx(middle[idx - 1].end_sec)

    # 1.2s cue cannot split into two >= 1.0s parts, so stays a single cue
    assert result[-1].start_sec == pytest.approx(20.0)
    assert result[-1].end_sec == pytest.approx(21.2)
    assert [c.index for c in result] == list(range(1, len(result) + 1))


def test_compute_speech_windows_groups_adjacent_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pcm = np.zeros(60 * 16_000, dtype=np.float32)
    monkeypatch.setattr(
        transcribe_mod,
        "get_speech_timestamps",
        lambda _pcm, _opts: [
            {"start": 1 * 16_000, "end": 4 * 16_000},
            {"start": 6 * 16_000, "end": 10 * 16_000},
            {"start": 35 * 16_000, "end": 40 * 16_000},
        ],
    )
    windows = transcribe_mod._compute_speech_windows(pcm)
    assert windows == [
        (1 * 16_000, 10 * 16_000),
        (35 * 16_000, 40 * 16_000),
    ]


def test_transcriber_whisper_server_lifecycle_and_vad_chunking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    cli_bin = tmp_path / "whisper-cli.exe"
    cli_bin.write_text("cli", encoding="utf-8")
    srv_bin = tmp_path / "whisper-server.exe"
    srv_bin.write_text("srv", encoding="utf-8")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model")

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        asr=AsrConfig(
            backend="whisper-cpp",
            whisper_cpp_bin=str(cli_bin),
            whisper_cpp_model=str(model_path),
            whisper_cpp_gpu_device="1",
            vad_filter=True,
        ),
    )

    # Return 40s of 16kHz audio so VAD windowing engages (>30s)
    stream0 = object()
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(
            audio_streams=[stream0],
            frames_by_stream={stream0: [_make_stereo_audio_frame(40 * 48_000, 48_000)]},
        ),
    )
    monkeypatch.setattr(
        transcribe_mod,
        "_compute_speech_windows",
        lambda _pcm, **_kw: [(10 * 16_000, 15 * 16_000), (25 * 16_000, 30 * 16_000)],
    )

    popen_calls: list[tuple[list[str], str | None]] = []
    fake_proc = SimpleNamespace(
        returncode=None,
        poll=MagicMock(return_value=None),
        terminate=MagicMock(),
        wait=MagicMock(return_value=0),
        kill=MagicMock(),
    )

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        popen_calls.append((cmd, kwargs.get("env", {}).get("GGML_VK_VISIBLE_DEVICES")))
        return fake_proc

    inference_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal inference_requests
        if request.url.path == "/":
            return httpx.Response(200, text="ok")
        if request.url.path == "/inference":
            inference_requests += 1
            return httpx.Response(
                200,
                json={
                    "segments": [
                        {"start": 0.5, "end": 2.0, "text": f"Chunk {inference_requests}"},
                        {"start": 2.5, "end": 3.0, "text": "[BLANK_AUDIO]"},
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.Client
    monkeypatch.setattr(transcribe_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        transcribe_mod.httpx,
        "Client",
        lambda **_kw: real_client_cls(transport=transport),
    )

    transcriber = Transcriber(cfg)
    cues_1 = transcriber.transcribe(tmp_path / "ep1.mp4")
    cues_2 = transcriber.transcribe(tmp_path / "ep2.mp4")

    # Persistent server started only once across two transcodes
    assert len(popen_calls) == 1
    cmd, vk_dev = popen_calls[0]
    assert vk_dev == "1"
    assert Path(cmd[0]) == srv_bin
    assert "-mc" in cmd and cmd[cmd.index("-mc") + 1] == "0"
    assert "-sns" in cmd and "-sow" in cmd
    assert inference_requests == 4  # 2 windows x 2 files

    assert cues_1 == [
        SubtitleCue(index=1, start_sec=10.5, end_sec=12.0, text="Chunk 1"),
        SubtitleCue(index=2, start_sec=25.5, end_sec=27.0, text="Chunk 2"),
    ]
    assert len(cues_2) == 2

    transcriber.unload()
    fake_proc.terminate.assert_called_once()


def test_iter_audio_frames_tolerates_corrupt_packet_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good_frame = _make_stereo_audio_frame(480, 48_000)

    class _BadPacket:
        def decode(self) -> list[Any]:
            raise av.FFmpegError(1094995529, "Invalid data")

    class _GoodPacket:
        def decode(self) -> list[Any]:
            return [good_frame]

    class _DemuxContainer:
        def __init__(self) -> None:
            self.streams = SimpleNamespace(audio=[object()])

        def __enter__(self) -> _DemuxContainer:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def demux(self, _stream: Any) -> list[Any]:
            return [_BadPacket(), _GoodPacket()]

    monkeypatch.setattr(transcribe_mod.av, "open", lambda _p: _DemuxContainer())
    pcm = transcribe_mod._decode_audio_pcm(tmp_path / "corrupt.avi", 0)
    assert pcm.size > 0


def test_decode_audio_pcm_bytearray_multi_frame_and_window_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream0 = object()
    frames = [_make_stereo_audio_frame(480, 48_000) for _ in range(50)]
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(audio_streams=[stream0], frames_by_stream={stream0: frames}),
    )
    full_pcm = transcribe_mod._decode_audio_pcm(tmp_path / "multi.mkv", 0)
    assert full_pcm.dtype == np.float32
    assert full_pcm.ndim == 1
    assert 7_800 <= full_pcm.size <= 8_200

    # Windowed decode clips accurately to duration_sec
    win_pcm = transcribe_mod._decode_audio_pcm(
        tmp_path / "multi.mkv", 0, start_sec=0.05, duration_sec=0.10
    )
    assert win_pcm.dtype == np.float32
    assert win_pcm.ndim == 1
    assert win_pcm.size == 1600


def test_transcriber_last_detected_language_and_unload_reset(
    sample_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    stream0 = object()
    monkeypatch.setattr(
        transcribe_mod.av,
        "open",
        lambda _p: _FakeContainer(
            audio_streams=[stream0],
            frames_by_stream={stream0: [_make_stereo_audio_frame(40 * 48_000, 48_000)]},
        ),
    )

    # 1. faster-whisper exposes info.language normalized via normalize_language()
    class _LangWhisperModel:
        def __init__(self, _model_name: str, **_kwargs: Any) -> None:
            pass

        def transcribe(self, _audio: Any, **_kwargs: Any) -> tuple[Any, SimpleNamespace]:
            return iter([SimpleNamespace(start=0.5, end=2.0, text="こんにちは")]), SimpleNamespace(
                language="jpn"
            )

    monkeypatch.setattr(transcribe_mod, "WhisperModel", _LangWhisperModel)
    fw_transcriber = Transcriber(sample_config)
    fw_transcriber.transcribe(tmp_path / "fw.mkv")
    assert fw_transcriber.last_detected_language == "ja"
    fw_transcriber.unload()
    assert fw_transcriber.last_detected_language is None

    # 2. whisper-server tallies majority language across VAD chunks weighted by segments
    cli_bin = tmp_path / "whisper-cli.exe"
    cli_bin.write_text("cli", encoding="utf-8")
    srv_bin = tmp_path / "whisper-server.exe"
    srv_bin.write_text("srv", encoding="utf-8")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model")

    srv_cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        asr=AsrConfig(
            backend="whisper-cpp",
            whisper_cpp_bin=str(cli_bin),
            whisper_cpp_model=str(model_path),
            vad_filter=True,
        ),
    )
    monkeypatch.setattr(
        transcribe_mod,
        "_compute_speech_windows",
        lambda _pcm, **_kw: [(0, 5 * 16_000), (10 * 16_000, 15 * 16_000)],
    )
    fake_proc = SimpleNamespace(
        returncode=None,
        poll=MagicMock(return_value=None),
        terminate=MagicMock(),
        wait=MagicMock(return_value=0),
        kill=MagicMock(),
    )
    monkeypatch.setattr(transcribe_mod.subprocess, "Popen", lambda *_a, **_kw: fake_proc)

    chunk_idx = 0

    def _srv_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chunk_idx
        if request.url.path == "/":
            return httpx.Response(200, text="ok")
        if request.url.path == "/inference":
            chunk_idx += 1
            if chunk_idx == 1:
                return httpx.Response(
                    200,
                    json={
                        "language": "en",
                        "segments": [{"start": 0.1, "end": 1.0, "text": "Intro"}],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "language": "ja",
                    "segments": [
                        {"start": 0.1, "end": 1.0, "text": "一つ"},
                        {"start": 1.2, "end": 2.0, "text": "二つ"},
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_srv_handler)
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        transcribe_mod.httpx,
        "Client",
        lambda **_kw: real_client_cls(transport=transport),
    )

    srv_transcriber = Transcriber(srv_cfg)
    srv_transcriber.transcribe(tmp_path / "srv.mkv")
    assert srv_transcriber.last_detected_language == "ja"
    srv_transcriber.unload()
    assert srv_transcriber.last_detected_language is None

    # 3. whisper-cli JSON fallback reads result.language
    srv_bin.unlink()

    def _cli_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        out_json = Path(f"{cmd[cmd.index('-of') + 1]}.json")
        out_json.write_text(
            json.dumps(
                {
                    "result": {"language": "spa"},
                    "transcription": [
                        {"offsets": {"from": 100, "to": 1200}, "text": "Hola amigo."}
                    ],
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(transcribe_mod.subprocess, "run", _cli_run)
    cli_transcriber = Transcriber(srv_cfg)
    cli_transcriber.transcribe(tmp_path / "cli.mkv")
    assert cli_transcriber.last_detected_language == "es"
    cli_transcriber.unload()
    assert cli_transcriber.last_detected_language is None
