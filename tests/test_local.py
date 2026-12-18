"""Hermetic unit tests for plexsub.local."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from plexsub import local as local_mod
from plexsub.config import Config, StorageConfig, SubtitlesConfig
from plexsub.db import JobStore
from plexsub.local import (
    LocalScanner,
    MediaProbe,
    clean_ass_dialogue,
    discover_videos,
    extract_embedded_subtitles,
    find_existing_target_sidecar,
    find_subdir_target_srt,
    parse_srt,
    probe_media_streams,
    shift_cues,
    verify_srt_sync,
)
from plexsub.models import SubtitleCue
from plexsub.postprocess import OllamaPostProcessor


def test_discover_videos_excludes_plex_versions_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "Movies").mkdir()
    a = tmp_path / "Movies" / "Alpha.mkv"
    b = tmp_path / "Movies" / "Beta.mp4"
    ignored_txt = tmp_path / "Movies" / "notes.txt"
    pv_dir = tmp_path / "Movies" / "Plex Versions" / "Optimized for TV"
    pv_dir.mkdir(parents=True)
    pv_vid = pv_dir / "Alpha.mp4"

    for p in (b, a, ignored_txt, pv_vid):
        p.write_bytes(b"data")

    assert discover_videos(tmp_path) == [a, b]
    assert discover_videos(tmp_path, include_plex_versions=True) == [a, b, pv_vid]


def test_find_existing_target_sidecar_and_subdir_srt(tmp_path: Path) -> None:
    movie_dir = tmp_path / "Barbie (2023)"
    movie_dir.mkdir()
    video = movie_dir / "Barbie.2023.mkv"
    video.write_bytes(b"v")

    # Foreign sidecars ignored
    (movie_dir / "Barbie.2023.da-DK.srt").write_text("1\n", encoding="utf-8")
    (movie_dir / "Barbie.2023.en.forced.srt").write_text("1\n", encoding="utf-8")
    assert find_existing_target_sidecar(video, "en", "{lang}.srt") is None

    # Subdir SRT promoted cleanly while ignoring Portuguese or forced
    subs_dir = movie_dir / "Subs"
    subs_dir.mkdir()
    (subs_dir / "1_Portuguese.srt").write_text("1\n", encoding="utf-8")
    (subs_dir / "2_Eng_forced.srt").write_text("1\n", encoding="utf-8")
    eng_sub = subs_dir / "3_English.srt"
    eng_sub.write_text("1\n", encoding="utf-8")
    assert find_subdir_target_srt(video, "en") == eng_sub

    # BCP-47 sidecar alongside video matches
    us_srt = movie_dir / "Barbie.2023.en-US.srt"
    us_srt.write_text("1\n", encoding="utf-8")
    assert find_existing_target_sidecar(video, "en", "{lang}.srt") == us_srt


def test_clean_ass_dialogue_and_parse_srt_quirks(tmp_path: Path) -> None:
    assert clean_ass_dialogue(r"{\p1}m 0 0 l 100 100{\p0}") == ""
    assert (
        clean_ass_dialogue(r"{\fad(100,200)\pos(10,20)}Hello\N{\i1}world!{\i0}")
        == "Hello\nworld!"
    )

    weird_srt = tmp_path / "weird.srt"
    weird_srt.write_bytes(
        (
            "\ufeff1\r\n"
            "\n"
            "1\n"
            "00:00:26,150 --> 00:00:29,026\n"
            "\n"
            "2\n"
            "00:00:46,838 --> 00:00:49,338\n"
            "First line\n"
            "Second line\n"
        ).encode("utf-8")
    )
    cues = parse_srt(weird_srt)
    assert len(cues) == 1
    assert cues[0].start_sec == pytest.approx(46.838)
    assert cues[0].end_sec == pytest.approx(49.338)
    assert cues[0].text == "First line\nSecond line"

    shifted = shift_cues(cues, -50.0)
    assert shifted[0].start_sec == 0.0
    assert shifted[0].end_sec == pytest.approx(0.1)


def test_probe_and_extract_embedded_subtitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import av.stream as av_stream

    class _FakeSubStream:
        def __init__(
            self,
            index: int,
            codec: str,
            lang: str,
            title: str = "",
            forced: bool = False,
            disp: Any = None,
        ) -> None:
            self.index = index
            self.codec_context = SimpleNamespace(name=codec)
            self.metadata = {"language": lang, "title": title}
            self.disposition = (
                disp if disp is not None else SimpleNamespace(forced=forced)
            )
            self.time_base = 1 / 1000

    class _FakeAudioStream:
        def __init__(self, lang: str) -> None:
            self.metadata = {"language": lang}

    s_bitmap = _FakeSubStream(1, "hdmv_pgs_subtitle", "eng")
    s_forced = _FakeSubStream(
        4,
        "ass",
        "eng",
        title="English Forced",
        disp=av_stream.Disposition.forced,
    )
    s_signs = _FakeSubStream(
        2,
        "ass",
        "eng",
        title="Signs & Songs",
        disp=av_stream.Disposition.default,
    )
    s_dialog = _FakeSubStream(
        3,
        "ass",
        "eng",
        title="Full Subtitles",
        disp=av_stream.Disposition.default,
    )
    a_jp = _FakeAudioStream("jpn")

    pkt1 = SimpleNamespace(
        dts=1000,
        pts=1000,
        duration=2500,
        decode=lambda: [
            SimpleNamespace(dialogue=rb"{\i1}Good morning\Nfriend!", text=b"", ass=b"")
        ],
    )
    pkt2 = SimpleNamespace(
        dts=4000,
        pts=4000,
        duration=0,
        decode=lambda: [
            SimpleNamespace(dialogue=rb"{\p1}m 0 0 l 10 10{\p0}", text=b"", ass=b""),
            SimpleNamespace(dialogue=b"", text=b"How are you?", ass=b""),
        ],
    )

    class _FakeContainer:
        duration = 120_000_000

        def __init__(self) -> None:
            self.streams = _FakeStreams()

        def __enter__(self) -> _FakeContainer:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def demux(self, _stream: Any) -> list[Any]:
            return [pkt1, pkt2]

    class _FakeStreams:
        audio = [a_jp]
        subtitles = [s_bitmap, s_forced, s_signs, s_dialog]

        def __getitem__(self, idx: int) -> Any:
            return {3: s_dialog}[idx]

    monkeypatch.setattr(local_mod.av, "open", lambda _p: _FakeContainer())

    probe = probe_media_streams(tmp_path / "anime.mkv", "en")
    assert probe == MediaProbe(
        duration_sec=120.0,
        audio_stream_index=0,
        audio_language="ja",
        embedded_text_sub_index=3,
        embedded_text_sub_codec="ass",
        has_bitmap_sub=True,
    )

    cues = extract_embedded_subtitles(tmp_path / "anime.mkv", 3)
    assert cues == [
        SubtitleCue(index=1, start_sec=1.0, end_sec=3.5, text="Good morning\nfriend!"),
        SubtitleCue(index=2, start_sec=4.0, end_sec=6.0, text="How are you?"),
    ]


def test_verify_srt_sync_in_sync_constant_offset_and_unsynced(tmp_path: Path) -> None:
    existing = [
        SubtitleCue(index=1, start_sec=100.0, end_sec=103.0, text="We should head back to town."),
        SubtitleCue(
            index=2, start_sec=105.0, end_sec=108.0, text="Before the storm hits tonight."
        ),
        SubtitleCue(
            index=3, start_sec=300.0, end_sec=303.0, text="Did you check the engine room?"
        ),
        SubtitleCue(
            index=4, start_sec=305.0, end_sec=308.0, text="Everything looks completely stable."
        ),
        SubtitleCue(
            index=5, start_sec=500.0, end_sec=503.0, text="Let us finish the mission now."
        ),
        SubtitleCue(index=6, start_sec=505.0, end_sec=508.0, text="Pack up all the equipment."),
    ]

    def _mock_transcriber(shift: float, mismatch: bool = False) -> MagicMock:
        mock = MagicMock()

        def _win(
            _path: Path, start_sec: float, duration_sec: float, **_kw: Any
        ) -> list[SubtitleCue]:
            out: list[SubtitleCue] = []
            for cue in existing:
                if start_sec - 10.0 <= cue.start_sec <= start_sec + duration_sec + 10.0:
                    text = "completely unrelated dialogue words here" if mismatch else cue.text
                    out.append(
                        SubtitleCue(
                            index=len(out) + 1,
                            start_sec=cue.start_sec + shift,
                            end_sec=cue.end_sec + shift,
                            text=text,
                        )
                    )
            return out

        mock.transcribe_window.side_effect = _win
        return mock

    res_ok = verify_srt_sync(
        tmp_path / "m.mkv", existing, _mock_transcriber(0.2), duration_sec=600.0
    )
    assert res_ok.status == "in_sync"

    res_shift = verify_srt_sync(
        tmp_path / "m.mkv", existing, _mock_transcriber(4.5), duration_sec=600.0
    )
    assert res_shift.status == "constant_offset"
    assert res_shift.median_offset_sec == pytest.approx(4.5, abs=0.1)

    res_bad = verify_srt_sync(
        tmp_path / "m.mkv", existing, _mock_transcriber(0.0, mismatch=True), duration_sec=600.0
    )
    assert res_bad.status == "unsynced"

    # Two in-sync windows plus one outlier window still classifies as in_sync
    outlier_mock = MagicMock()

    def _win_outlier(
        _path: Path, start_sec: float, duration_sec: float, **_kw: Any
    ) -> list[SubtitleCue]:
        out: list[SubtitleCue] = []
        for cue in existing:
            if start_sec - 10.0 <= cue.start_sec <= start_sec + duration_sec + 10.0:
                offset = 12.0 if cue.start_sec >= 450.0 else 0.15
                out.append(
                    SubtitleCue(
                        index=len(out) + 1,
                        start_sec=cue.start_sec + offset,
                        end_sec=cue.end_sec + offset,
                        text=cue.text,
                    )
                )
        return out

    outlier_mock.transcribe_window.side_effect = _win_outlier
    res_outlier = verify_srt_sync(
        tmp_path / "m.mkv", existing, outlier_mock, duration_sec=600.0
    )
    assert res_outlier.status == "in_sync"
    assert res_outlier.matched_windows == 3


def test_local_scanner_end_to_end_resumable_and_bak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_root = tmp_path / "Plex"
    media_root.mkdir()

    v_emb = media_root / "AnimeEp.mkv"
    v_shift = media_root / "OldMovie.mkv"
    v_asr = media_root / "RawShow.mkv"
    for v in (v_emb, v_shift, v_asr):
        v.write_bytes(b"video-bytes")

    # Existing SRT on v_shift shifted by +5.0s relative to audio
    old_srt = media_root / "OldMovie.en.srt"
    old_srt.write_text(
        "1\n00:01:40,000 --> 00:01:43,000\nWe should head back to town now.\n\n"
        "2\n00:01:45,000 --> 00:01:48,000\nBefore the heavy storm hits tonight.\n",
        encoding="utf-8",
    )

    probes = {
        v_emb: MediaProbe(120.0, 0, "ja", 2, "ass", False),
        v_shift: MediaProbe(200.0, 0, "en", None, None, False),
        v_asr: MediaProbe(120.0, 0, "ja", None, None, False),
    }
    monkeypatch.setattr(local_mod, "probe_media_streams", lambda p, *_a, **_kw: probes[p])
    monkeypatch.setattr(
        local_mod,
        "extract_embedded_subtitles",
        lambda _p, _idx: [SubtitleCue(1, 1.0, 3.0, "Extracted line.")],
    )

    transcriber = MagicMock()

    def _window_for_path(path: Path, **_kw: Any) -> list[SubtitleCue]:
        if path == v_emb:
            return [SubtitleCue(1, 1.0, 3.0, "Extracted line.")]
        return [
            SubtitleCue(1, 105.0, 108.0, "We should head back to town now."),
            SubtitleCue(2, 110.0, 113.0, "Before the heavy storm hits tonight."),
        ]

    transcriber.transcribe_window.side_effect = _window_for_path
    transcriber.transcribe.return_value = [
        SubtitleCue(1, 2.0, 4.0, "Translated anime line."),
    ]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, transcriber, OllamaPostProcessor(cfg))

        # Pass 1 (run_asr=False): verifies embedded, shifts OldMovie, marks RawShow needs_asr
        first = scanner.scan(media_root, run_asr=False)
        by_name = {o.video_path.name: o for o in first}
        assert by_name["AnimeEp.mkv"].action == "extracted_embedded"
        assert (media_root / "AnimeEp.en.srt").is_file()
        job_emb = store.get_job(local_mod._local_rating_key(v_emb))
        assert job_emb is not None
        assert job_emb.sub_source == "human_embedded"
        assert job_emb.sync_confidence is not None
        assert by_name["OldMovie.mkv"].action == "shifted"
        assert (media_root / "OldMovie.en.srt.bak").is_file()
        assert "00:01:45,000" in old_srt.read_text(encoding="utf-8")
        assert by_name["RawShow.mkv"].action == "needs_asr"

        # Second pass with run_asr=True skips cached AnimeEp/OldMovie and transcribes RawShow
        second = scanner.scan(media_root, run_asr=True)
        by_name_2 = {o.video_path.name: o for o in second}
        assert by_name_2["AnimeEp.mkv"].action == "already_done"
        assert by_name_2["OldMovie.mkv"].action == "already_done"
        assert by_name_2["RawShow.mkv"].action == "transcribed"
        assert (media_root / "RawShow.en.srt").is_file()
        transcriber.transcribe.assert_called_once_with(
            v_asr,
            audio_stream_index=0,
            task="translate",
            language_override="ja",
        )
    finally:
        store.close()


def test_local_scanner_rejects_sparse_embedded_credits_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_root = tmp_path / "Anime"
    media_root.mkdir()
    ep = media_root / "Trigun_01.mkv"
    ep.write_bytes(b"video-bytes")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(1440.0, 0, "en", 3, "srt", False),
    )
    monkeypatch.setattr(
        local_mod,
        "extract_embedded_subtitles",
        lambda _p, _idx: [
            SubtitleCue(i, float(i * 5), float(i * 5 + 3), f"Credit {i}")
            for i in range(1, 16)
        ],
    )

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, MagicMock(), OllamaPostProcessor(cfg))
        outcomes = scanner.scan(media_root, run_asr=False)
        assert len(outcomes) == 1
        assert outcomes[0].action == "needs_asr"
        assert not (media_root / "Trigun_01.en.srt").exists()
    finally:
        store.close()


def test_local_scanner_limit_stops_immediately_after_nth_asr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_root = tmp_path / "Series"
    media_root.mkdir()
    ep1 = media_root / "Ep01.mkv"
    ep2 = media_root / "Ep02.mkv"
    ep1.write_bytes(b"v1")
    ep2.write_bytes(b"v2")

    probed: list[Path] = []

    def _probe(path: Path, *_a: Any, **_kw: Any) -> MediaProbe:
        probed.append(path)
        return MediaProbe(1200.0, 0, "en", None, None, False)

    monkeypatch.setattr(local_mod, "probe_media_streams", _probe)
    transcriber = MagicMock()
    transcriber.transcribe.return_value = [SubtitleCue(1, 1.0, 2.5, "Line one.")]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, transcriber, OllamaPostProcessor(cfg))
        outcomes = scanner.scan(media_root, run_asr=True, limit=1)
        assert len(outcomes) == 1
        assert outcomes[0].action == "transcribed"
        assert probed == [ep1]
        assert transcriber.transcribe.call_count == 1
    finally:
        store.close()


def test_local_scanner_opensubtitles_first_and_fallback_to_asr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.config import OpenSubtitlesConfig
    from plexsub.models import SubtitleCandidate

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    v_ok = media_root / "Verified.2020.mkv"
    v_bad = media_root / "WrongSub.2021.mkv"
    v_ok.write_bytes(b"ok")
    v_bad.write_bytes(b"bad")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(6000.0, 0, "en", None, None, False),
    )

    cues_ok = [
        SubtitleCue(1, 100.0, 103.0, "We should head back to town now."),
        SubtitleCue(2, 300.0, 303.0, "Before the heavy storm arrives tonight."),
        SubtitleCue(3, 500.0, 503.0, "Let us pack all the supplies carefully."),
    ]
    cues_wrong = [
        SubtitleCue(1, 100.0, 103.0, "Completely different dialogue from another movie."),
        SubtitleCue(2, 300.0, 303.0, "Unrelated words everywhere in this script."),
        SubtitleCue(3, 500.0, 503.0, "Nothing matches the actual spoken audio."),
    ]

    def _srt_bytes(cues: list[SubtitleCue]) -> bytes:
        from plexsub.transcribe import render_srt

        return render_srt(cues).encode("utf-8")

    os_client = MagicMock()
    os_client.has_quota_for_upgrade.return_value = True
    os_client.search.side_effect = lambda p, **_kw: (
        "hash_ok" if p == v_ok else "hash_bad",
        [
            SubtitleCandidate(
                provider="opensubtitles",
                file_id="111" if p == v_ok else "222",
                release="Release",
                language="en",
                fps=23.976,
                download_count=500,
                from_trusted=True,
                hearing_impaired=False,
                moviehash_match=True,
                score=95.0,
            )
        ],
    )
    os_client.download_srt.side_effect = lambda fid, **_kw: (
        (_srt_bytes(cues_ok), 19) if fid == "111" else (_srt_bytes(cues_wrong), 18)
    )

    transcriber = MagicMock()

    def _win(path: Path, start_sec: float, duration_sec: float, **_kw: Any) -> list[SubtitleCue]:
        return [
            cue
            for cue in cues_ok
            if start_sec - 10.0 <= cue.start_sec <= start_sec + duration_sec + 10.0
        ]

    transcriber.transcribe_window.side_effect = _win
    transcriber.transcribe.return_value = [
        SubtitleCue(1, 5.0, 8.0, "Whisper fallback dialogue for wrong subtitle file."),
    ]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        opensubtitles=OpenSubtitlesConfig(enabled=True, api_key="k", username="u", password="p"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(
            cfg,
            store,
            transcriber,
            OllamaPostProcessor(cfg),
            opensubtitles=os_client,
        )
        outcomes = scanner.scan(media_root, run_asr=True)
        by_name = {o.video_path.name: o for o in outcomes}

        assert by_name["Verified.2020.mkv"].action == "downloaded_opensubtitles"
        assert by_name["WrongSub.2021.mkv"].action == "transcribed"
        assert transcriber.transcribe.call_count == 1

        job_ok = store.get_job(local_mod._local_rating_key(v_ok))
        assert job_ok is not None
        assert job_ok.sub_source == "opensubtitles"
        assert job_ok.provider_status == "upgraded"
        assert job_ok.asr_risk_score == 0.0

        job_bad = store.get_job(local_mod._local_rating_key(v_bad))
        assert job_bad is not None
        assert job_bad.sub_source == "asr"
        assert job_bad.provider_status == "rejected_mismatch"
    finally:
        store.close()


def test_subtitle_upgrader_analyze_upgrade_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.config import OpenSubtitlesConfig
    from plexsub.local import SubtitleUpgrader
    from plexsub.models import MediaItem, SubtitleCandidate

    movies_dir = tmp_path / "Movies"
    anime_dir = tmp_path / "Anime"
    movies_dir.mkdir()
    anime_dir.mkdir()

    v_movie = movies_dir / "HighRisk.2020.mkv"
    v_human = movies_dir / "ExistingHuman.2019.mkv"
    v_sample = anime_dir / "Show_NCOP.mkv"
    v_reject = anime_dir / "MismatchShow - 01.mkv"
    for v in (v_movie, v_human, v_sample, v_reject):
        v.write_bytes(b"video-data")

    movie_srt = movies_dir / "HighRisk.2020.en.srt"
    movie_srt.write_text(
        "1\n00:01:40,000 --> 00:02:10,000\n"
        "We should head back to town now because the storm is coming.\n\n"
        "2\n00:05:00,000 --> 00:05:04,000\n"
        "Everything looks completely stable inside the engine room.\n\n"
        "3\n00:08:20,000 --> 00:08:24,000\n"
        "Let us finish packing all of the supplies before midnight.\n",
        encoding="utf-8",
    )
    human_srt = movies_dir / "ExistingHuman.2019.en.srt"
    human_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nClean human.\n", encoding="utf-8")
    sample_srt = anime_dir / "Show_NCOP.en.srt"
    sample_srt.write_text("", encoding="utf-8")
    reject_srt = anime_dir / "MismatchShow - 01.en.srt"
    reject_srt.write_text(
        "1\n00:01:40,000 --> 00:01:43,000\nFirst original dialogue line.\n\n"
        "2\n00:05:00,000 --> 00:05:03,000\nSecond original dialogue line.\n",
        encoding="utf-8",
    )

    cfg = Config(
        opensubtitles=OpenSubtitlesConfig(
            enabled=True,
            api_key="k",
            username="u",
            password="p",
            daily_upgrade_limit=18,
            quota_reserve=2,
        ),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        for rk, v, srt, ts in (
            ("m1", v_movie, movie_srt, 2_000),
            ("m2", v_human, human_srt, 500),
            ("a1", v_sample, sample_srt, 2_000),
            ("a2", v_reject, reject_srt, 2_000),
        ):
            store.enqueue(
                MediaItem(rk, "Local", "movie", v.stem, str(v), v, 10, 10, 10, 0, False)
            )
            store.mark_done(rk, str(srt))
            with store._transaction(immediate=True) as conn:
                conn.execute("UPDATE jobs SET updated_at = ? WHERE rating_key = ?", (ts, rk))

        os_client = MagicMock()
        os_client.remaining_downloads = 10
        os_client.has_quota_for_upgrade.side_effect = (
            lambda reserve=None: (os_client.remaining_downloads or 0) > 2
        )

        upgrader = SubtitleUpgrader(cfg, store, os_client)
        counts = upgrader.analyze_library(tmp_path, asr_since=1_000)
        assert counts == {"asr": 2, "human_existing": 1, "skip_extra": 1}

        m1_rec = store.get_job("m1")
        assert (
            m1_rec is not None
            and m1_rec.asr_risk_score is not None
            and m1_rec.asr_risk_score > 0.0
        )

        monkeypatch.setattr(
            local_mod,
            "probe_media_streams",
            lambda *_a, **_kw: MediaProbe(6000.0, 0, "en", None, None, False),
        )
        os_client.search.side_effect = lambda p, **_kw: (
            "h_val",
            [
                SubtitleCandidate(
                    provider="opensubtitles",
                    file_id="fid_m1" if p == v_movie else "fid_a2",
                    release=p.stem,
                    language="en",
                    fps=23.976,
                    download_count=1000,
                    from_trusted=True,
                    hearing_impaired=False,
                    moviehash_match=True,
                    score=90.0,
                )
            ],
        )

        good_dl = (
            b"1\n00:01:40,000 --> 00:01:44,000\n"
            b"We should head back to town now because the storm is coming.\n\n"
            b"2\n00:05:00,000 --> 00:05:04,000\n"
            b"Everything looks completely stable inside the engine room.\n\n"
            b"3\n00:08:20,000 --> 00:08:24,000\n"
            b"Let us finish packing all of the supplies before midnight.\n"
        )
        bad_dl = (
            b"1\n00:01:40,000 --> 00:01:43,000\n"
            b"Completely unrelated script about aliens on Mars.\n\n"
            b"2\n00:05:00,000 --> 00:05:03,000\n"
            b"Zero overlapping words whatsoever.\n"
        )

        def _dl(fid: str, **_kw: Any) -> tuple[bytes, int]:
            os_client.remaining_downloads -= 1
            return (good_dl if fid == "fid_m1" else bad_dl), os_client.remaining_downloads

        os_client.download_srt.side_effect = _dl

        # Dry run spends 0 download credits and previews eligible high-risk item first
        dry = upgrader.upgrade(tmp_path, dry_run=True)
        assert dry.downloads_used == 2
        assert os_client.download_srt.call_count == 0
        assert dry.outcomes[0].video_path == v_movie
        assert dry.outcomes[0].action == "dry_run_match"

        # Live upgrade commits v_movie (.asr.bak created) and rejects v_reject
        live = upgrader.upgrade(tmp_path, priority="risk")
        assert live.downloads_used == 2
        by_name = {o.video_path.name: o for o in live.outcomes}
        assert by_name["HighRisk.2020.mkv"].action == "upgraded"
        assert by_name["MismatchShow - 01.mkv"].action == "rejected"
        assert (movies_dir / "HighRisk.2020.en.srt.asr.bak").is_file()
        assert "First original dialogue line." in reject_srt.read_text(encoding="utf-8")

        job_m1 = store.get_job("m1")
        job_a2 = store.get_job("a2")
        assert job_m1 is not None and job_m1.sub_source == "opensubtitles"
        assert job_a2 is not None and job_a2.provider_status == "rejected_mismatch"
    finally:
        store.close()


def test_subtitle_upgrader_caches_probe_metadata_and_skips_reprobe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.config import OpenSubtitlesConfig
    from plexsub.local import SubtitleUpgrader
    from plexsub.models import MediaItem

    video = tmp_path / "Movies" / "CachedProbe.2021.mkv"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video-data")
    srt = tmp_path / "Movies" / "CachedProbe.2021.en.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nLine.\n", encoding="utf-8")

    stat = video.stat()
    cfg = Config(
        opensubtitles=OpenSubtitlesConfig(
            enabled=True,
            api_key="k",
            username="u",
            password="p",
            daily_upgrade_limit=10,
            quota_reserve=0,
            miss_cooldown_days=0,
        ),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )

    probe_calls: list[Path] = []

    def _fake_probe(path: Path, *_a: Any, **_kw: Any) -> MediaProbe:
        probe_calls.append(path)
        return MediaProbe(2400.0, 0, "ja", None, None, False)

    monkeypatch.setattr(local_mod, "probe_media_streams", _fake_probe)

    os_client = MagicMock()
    os_client.remaining_downloads = 10
    os_client.has_quota_for_upgrade.return_value = True
    os_client.search.return_value = ("hash123", [])

    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        store.enqueue(
            MediaItem(
                "c1",
                "Local",
                "movie",
                video.stem,
                str(video),
                video,
                stat.st_size,
                int(stat.st_mtime),
                1000,
                0,
                False,
            )
        )
        store.mark_done("c1", str(srt))
        store.update_analysis("c1", sub_source="asr", asr_risk_score=20.0)

        upgrader = SubtitleUpgrader(cfg, store, os_client)

        # 1) dry_run probes once on cache miss without mutating persisted probe fields.
        upgrader.upgrade(tmp_path, dry_run=True)
        assert len(probe_calls) == 1
        after_dry = store.get_job("c1")
        assert after_dry is not None and after_dry.duration_sec is None

        # 2) Live run probes once and caches duration_sec + audio_language.
        upgrader.upgrade(tmp_path, dry_run=False)
        assert len(probe_calls) == 2
        after_live = store.get_job("c1")
        assert after_live is not None
        assert after_live.duration_sec == pytest.approx(2400.0)
        assert after_live.audio_language == "ja"

        # 3) Next run skips probe_media_streams entirely when stat matches DB row.
        upgrader.upgrade(tmp_path, dry_run=False)
        assert len(probe_calls) == 2

        # 4) Changing file size invalidates cached stat match and triggers re-probe.
        video.write_bytes(b"video-data-changed-size")
        upgrader.upgrade(tmp_path, dry_run=False)
        assert len(probe_calls) == 3

        # 5) LocalScanner.scan also persists duration_sec and audio_language on probe.
        video2 = tmp_path / "Movies" / "Scanned.2022.mkv"
        video2.write_bytes(b"v2")
        video2.with_name("Scanned.2022.en.srt").write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nLine.\n", encoding="utf-8"
        )
        scanner = LocalScanner(cfg, store, MagicMock(), OllamaPostProcessor(cfg))
        scanner.scan(tmp_path / "Movies", check_existing=False, run_asr=False)
        scanned_job = store.get_job(local_mod._local_rating_key(video2))
        assert scanned_job is not None
        assert scanned_job.duration_sec == pytest.approx(2400.0)
        assert scanned_job.audio_language == "ja"
    finally:
        store.close()


def test_verify_srt_sync_cross_lingual_iou_fallback_and_english_guard(
    tmp_path: Path,
) -> None:
    en_cues = [
        SubtitleCue(1, 100.0, 104.0, "We should head back to town now."),
        SubtitleCue(2, 300.0, 304.0, "Before the heavy storm hits tonight."),
        SubtitleCue(3, 500.0, 504.0, "Pack up all the supplies quickly."),
    ]

    # Foreign-language ASR cues overlapping the same timestamps -> cross-lingual IoU passes.
    ja_aligned = MagicMock()
    ja_aligned.transcribe_window.side_effect = lambda _p, start_sec, duration_sec, **_kw: [
        SubtitleCue(1, cue.start_sec + 0.1, cue.end_sec - 0.1, "日本語の台詞です。")
        for cue in en_cues
        if start_sec <= cue.start_sec <= start_sec + duration_sec
    ]
    res_ok = verify_srt_sync(
        tmp_path / "ja.mkv",
        en_cues,
        ja_aligned,
        duration_sec=600.0,
        task="translate",
        language_override="ja",
    )
    assert res_ok.status == "in_sync"
    assert res_ok.matched_windows == 3

    # Foreign-language ASR cues shifted far outside overlap -> cross-lingual IoU rejects.
    ja_drifted = MagicMock()
    ja_drifted.transcribe_window.side_effect = lambda _p, start_sec, duration_sec, **_kw: [
        SubtitleCue(1, cue.start_sec + 18.0, cue.end_sec + 18.0, "日本語の台詞です。")
        for cue in en_cues
        if start_sec <= cue.start_sec + 18.0 <= start_sec + duration_sec
    ]
    res_bad_ja = verify_srt_sync(
        tmp_path / "ja.mkv",
        en_cues,
        ja_drifted,
        duration_sec=600.0,
        task="translate",
        language_override="ja",
    )
    assert res_bad_ja.status == "unsynced"

    # English audio with same timestamps but completely different words MUST NOT pass via IoU.
    en_mismatch = MagicMock()
    en_mismatch.transcribe_window.side_effect = lambda _p, start_sec, duration_sec, **_kw: [
        SubtitleCue(1, cue.start_sec, cue.end_sec, "Completely unrelated dialogue script.")
        for cue in en_cues
        if start_sec <= cue.start_sec <= start_sec + duration_sec
    ]
    res_bad_en = verify_srt_sync(
        tmp_path / "en.mkv",
        en_cues,
        en_mismatch,
        duration_sec=600.0,
        task="transcribe",
    )
    assert res_bad_en.status == "unsynced"


def test_local_scanner_embedded_constant_offset_and_unsynced_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media_root = tmp_path / "Movies"
    media_root.mkdir()
    v_offset = media_root / "OffsetEmbedded.mkv"
    v_bad = media_root / "BadEmbedded.mkv"
    v_offset.write_bytes(b"offset")
    v_bad.write_bytes(b"bad")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(580.0, 0, "en", 2, "srt", False),
    )

    emb_cues = [
        SubtitleCue(1, 100.0, 103.0, "We should head back to town right now."),
        SubtitleCue(2, 300.0, 303.0, "Everything looks stable in the engine room."),
        SubtitleCue(3, 500.0, 503.0, "Let us finish packing all supplies soon."),
    ]
    monkeypatch.setattr(local_mod, "extract_embedded_subtitles", lambda _p, _idx: emb_cues)

    transcriber = MagicMock()

    def _win(path: Path, start_sec: float, duration_sec: float, **_kw: Any) -> list[SubtitleCue]:
        if path == v_offset:
            return [
                SubtitleCue(1, c.start_sec + 4.0, c.end_sec + 4.0, c.text)
                for c in emb_cues
                if start_sec - 10.0 <= c.start_sec + 4.0 <= start_sec + duration_sec + 10.0
            ]
        return [
            SubtitleCue(1, c.start_sec, c.end_sec, "Unrelated dialogue from a different show.")
            for c in emb_cues
            if start_sec - 10.0 <= c.start_sec <= start_sec + duration_sec + 10.0
        ]

    transcriber.transcribe_window.side_effect = _win
    transcriber.transcribe.return_value = [
        SubtitleCue(1, 10.0, 13.0, "Actual ASR fallback subtitle line."),
    ]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, transcriber, OllamaPostProcessor(cfg))

        # Pass 1 (run_asr=False): shifts OffsetEmbedded, leaves BadEmbedded unwritten as needs_asr
        first = scanner.scan(media_root, run_asr=False)
        by_name_1 = {o.video_path.name: o for o in first}
        assert by_name_1["OffsetEmbedded.mkv"].action == "shifted"
        assert (media_root / "OffsetEmbedded.en.srt").is_file()
        assert "00:01:44,000" in (media_root / "OffsetEmbedded.en.srt").read_text(encoding="utf-8")

        job_off = store.get_job(local_mod._local_rating_key(v_offset))
        assert job_off is not None
        assert job_off.sub_source == "human_embedded"
        assert job_off.sync_confidence is not None
        assert job_off.sync_offset_sec == pytest.approx(4.0, abs=0.1)

        assert by_name_1["BadEmbedded.mkv"].action == "needs_asr"
        assert "unsynced" in by_name_1["BadEmbedded.mkv"].detail
        assert not (media_root / "BadEmbedded.en.srt").exists()

        # Pass 2 (run_asr=True): BadEmbedded falls back to ASR and commits ASR SRT
        second = scanner.scan(media_root, run_asr=True)
        by_name_2 = {o.video_path.name: o for o in second}
        assert by_name_2["OffsetEmbedded.mkv"].action == "already_done"
        assert by_name_2["BadEmbedded.mkv"].action == "transcribed"
        assert "Actual ASR fallback subtitle line." in (
            media_root / "BadEmbedded.en.srt"
        ).read_text(encoding="utf-8")
        job_bad = store.get_job(local_mod._local_rating_key(v_bad))
        assert job_bad is not None and job_bad.sub_source == "asr"
    finally:
        store.close()


def test_local_scanner_embedded_rescued_by_alass_and_opensubtitles_raw_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.config import OpenSubtitlesConfig
    from plexsub.models import SubtitleCandidate
    from plexsub.transcribe import render_srt

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    v_emb_rescue = media_root / "EmbeddedAlassRescue.mkv"
    v_os_raw = media_root / "OpenSubtitlesRawFallback.mkv"
    v_os_fail = media_root / "OpenSubtitlesAllFail.mkv"
    for v in (v_emb_rescue, v_os_raw, v_os_fail):
        v.write_bytes(b"video-bytes")

    fake_alass = tmp_path / "alass.exe"
    fake_alass.write_bytes(b"fake-alass")

    probes = {
        v_emb_rescue: MediaProbe(580.0, 0, "en", 2, "srt", False),
        v_os_raw: MediaProbe(600.0, 0, "en", None, None, False),
        v_os_fail: MediaProbe(600.0, 0, "en", None, None, False),
    }
    monkeypatch.setattr(local_mod, "probe_media_streams", lambda p, *_a, **_kw: probes[p])

    true_cues = [
        SubtitleCue(1, 100.0, 103.0, "We should head back to town right now."),
        SubtitleCue(2, 300.0, 303.0, "Everything looks stable in the engine room."),
        SubtitleCue(3, 500.0, 503.0, "Let us finish packing all supplies soon."),
    ]
    # Non-uniform drift across windows (fails raw verify_srt_sync, rescued by alass)
    drifted_emb = [
        SubtitleCue(1, 70.0, 73.0, true_cues[0].text),
        SubtitleCue(2, 320.0, 323.0, true_cues[1].text),
        SubtitleCue(3, 540.0, 543.0, true_cues[2].text),
    ]
    monkeypatch.setattr(local_mod, "extract_embedded_subtitles", lambda _p, _idx: drifted_emb)
    monkeypatch.setattr(
        local_mod,
        "build_vad_reference_cues",
        lambda *_a, **_kw: [SubtitleCue(1, 100.0, 103.0, "speech")],
    )

    def _fake_alass(
        _ref: list[SubtitleCue], cand: list[SubtitleCue], _bin: Path
    ) -> list[SubtitleCue]:
        if cand == drifted_emb:
            return true_cues
        # Simulate noisy VAD degrading OpenSubtitles download by shifting it +30s
        return [
            SubtitleCue(c.index, c.start_sec + 30.0, c.end_sec + 30.0, c.text)
            for c in cand
        ]

    monkeypatch.setattr(local_mod, "sync_cues_with_alass", _fake_alass)

    wrong_cues = [
        SubtitleCue(1, 100.0, 103.0, "Unrelated dialogue from another film."),
        SubtitleCue(2, 300.0, 303.0, "Nothing here matches spoken audio."),
        SubtitleCue(3, 500.0, 503.0, "Completely different story altogether."),
    ]
    os_client = MagicMock()
    os_client.has_quota_for_upgrade.return_value = True
    os_client.search.side_effect = lambda p, **_kw: (
        f"hash_{p.stem}",
        [
            SubtitleCandidate(
                provider="opensubtitles",
                file_id="fid_raw" if p == v_os_raw else "fid_fail",
                release=p.stem,
                language="en",
                fps=23.976,
                download_count=200,
                from_trusted=True,
                hearing_impaired=False,
                moviehash_match=True,
                score=95.0,
            )
        ],
    )
    os_client.download_srt.side_effect = lambda fid, **_kw: (
        (render_srt(true_cues).encode("utf-8"), 19)
        if fid == "fid_raw"
        else (render_srt(wrong_cues).encode("utf-8"), 18)
    )

    transcriber = MagicMock()
    transcriber.transcribe_window.side_effect = lambda _p, start_sec, duration_sec, **_kw: [
        c
        for c in true_cues
        if start_sec - 10.0 <= c.start_sec <= start_sec + duration_sec + 10.0
    ]
    transcriber.transcribe.return_value = [
        SubtitleCue(1, 5.0, 8.0, "Full ASR fallback subtitle."),
    ]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        opensubtitles=OpenSubtitlesConfig(
            enabled=True,
            api_key="k",
            username="u",
            password="p",
            alass_bin=str(fake_alass),
        ),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(
            cfg,
            store,
            transcriber,
            OllamaPostProcessor(cfg),
            opensubtitles=os_client,
        )
        outcomes = scanner.scan(media_root, run_asr=True)
        by_name = {o.video_path.name: o for o in outcomes}

        # Case A: drifted embedded track rescued by alass and re-verified
        assert by_name["EmbeddedAlassRescue.mkv"].action == "shifted"
        assert "alass-synced" in by_name["EmbeddedAlassRescue.mkv"].detail
        assert "00:01:40,000" in (media_root / "EmbeddedAlassRescue.en.srt").read_text(
            encoding="utf-8"
        )
        job_emb = store.get_job(local_mod._local_rating_key(v_emb_rescue))
        assert job_emb is not None
        assert job_emb.sub_source == "human_embedded"
        assert job_emb.sync_confidence is not None

        # Case B: alass degraded already-synced OpenSubtitles download; raw verify saved it
        assert by_name["OpenSubtitlesRawFallback.mkv"].action == "downloaded_opensubtitles"
        assert "00:01:40,000" in (media_root / "OpenSubtitlesRawFallback.en.srt").read_text(
            encoding="utf-8"
        )

        # Case C: both alass and raw verify fail -> rejected and falls back to ASR
        assert by_name["OpenSubtitlesAllFail.mkv"].action == "transcribed"
        job_fail = store.get_job(local_mod._local_rating_key(v_os_fail))
        assert job_fail is not None
        assert job_fail.provider_status == "rejected_mismatch"
        assert job_fail.sub_source == "asr"
    finally:
        store.close()


def test_local_scanner_reuses_per_video_vad_window_and_pcm_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    import numpy as np

    from plexsub import transcribe as transcribe_mod
    from plexsub.config import AsrConfig, OpenSubtitlesConfig
    from plexsub.models import SubtitleCandidate
    from plexsub.transcribe import Transcriber, render_srt

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    video = media_root / "FallbackChain.2022.mkv"
    video.write_bytes(b"video-bytes")

    cli_bin = tmp_path / "whisper-cli.exe"
    cli_bin.write_text("cli", encoding="utf-8")
    srv_bin = tmp_path / "whisper-server.exe"
    srv_bin.write_text("srv", encoding="utf-8")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model")
    alass_bin = tmp_path / "alass.exe"
    alass_bin.write_bytes(b"alass")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(580.0, 0, "en", 2, "srt", False),
    )

    # Embedded SRT fails initial sync check and alass retry (non-uniformly shifted wrong cues)
    bad_emb = [
        SubtitleCue(1, 100.0, 103.0, "Completely wrong embedded dialogue line one."),
        SubtitleCue(2, 300.0, 303.0, "Completely wrong embedded dialogue line two."),
        SubtitleCue(3, 500.0, 503.0, "Completely wrong embedded dialogue line three."),
    ]
    bad_os = [
        SubtitleCue(1, 100.0, 103.0, "Completely wrong opensubtitles dialogue line one."),
        SubtitleCue(2, 300.0, 303.0, "Completely wrong opensubtitles dialogue line two."),
        SubtitleCue(3, 500.0, 503.0, "Completely wrong opensubtitles dialogue line three."),
    ]
    monkeypatch.setattr(local_mod, "extract_embedded_subtitles", lambda _p, _idx: bad_emb)
    monkeypatch.setattr(local_mod, "sync_cues_with_alass", lambda _ref, cand, _bin: list(cand))

    decode_calls: list[tuple[float | None, float | None]] = []
    vad_sizes: list[int] = []

    def _fake_decode(
        _path: Path,
        audio_stream_index: int = 0,
        *,
        start_sec: float | None = None,
        duration_sec: float | None = None,
    ) -> Any:
        decode_calls.append((start_sec, duration_sec))
        total_sec = 120.0 if duration_sec is None else duration_sec
        return np.zeros(int(total_sec * 16_000), dtype=np.float32)

    def _fake_vad(pcm: Any, **_kw: Any) -> list[tuple[int, int]]:
        vad_sizes.append(int(pcm.size))
        return [(10 * 16_000, 14 * 16_000), (20 * 16_000, 24 * 16_000)]

    monkeypatch.setattr(transcribe_mod, "_decode_audio_pcm", _fake_decode)
    monkeypatch.setattr(transcribe_mod, "_compute_speech_windows", _fake_vad)

    fake_proc = SimpleNamespace(
        returncode=None,
        poll=MagicMock(return_value=None),
        terminate=MagicMock(),
        wait=MagicMock(return_value=0),
        kill=MagicMock(),
    )
    monkeypatch.setattr(transcribe_mod.subprocess, "Popen", lambda *_a, **_kw: fake_proc)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/":
            return httpx.Response(200, text="ok")
        if request.url.path == "/inference":
            return httpx.Response(
                200,
                json={
                    "segments": [
                        {"start": 0.5, "end": 2.5, "text": "Actual spoken words here."}
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_client_cls = httpx.Client
    monkeypatch.setattr(
        transcribe_mod.httpx,
        "Client",
        lambda **_kw: real_client_cls(transport=transport),
    )

    os_client = MagicMock()
    os_client.has_quota_for_upgrade.return_value = True
    os_client.search.return_value = (
        "hash_x",
        [
            SubtitleCandidate(
                provider="opensubtitles",
                file_id="fid_bad",
                release="Release",
                language="en",
                fps=23.976,
                download_count=100,
                from_trusted=True,
                hearing_impaired=False,
                moviehash_match=True,
                score=95.0,
            )
        ],
    )
    os_client.download_srt.return_value = (render_srt(bad_os).encode("utf-8"), 19)

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        asr=AsrConfig(
            backend="whisper-cpp",
            whisper_cpp_bin=str(cli_bin),
            whisper_cpp_model=str(model_path),
            vad_filter=True,
        ),
        opensubtitles=OpenSubtitlesConfig(
            enabled=True,
            api_key="k",
            username="u",
            password="p",
            alass_bin=str(alass_bin),
        ),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    transcriber = Transcriber(cfg)
    win_spy = MagicMock(wraps=transcriber.transcribe_window)
    monkeypatch.setattr(transcriber, "transcribe_window", win_spy)
    try:
        scanner = LocalScanner(
            cfg, store, transcriber, OllamaPostProcessor(cfg), opensubtitles=os_client
        )
        outcomes = scanner.scan(media_root, run_asr=True)
        assert len(outcomes) == 1
        assert outcomes[0].action == "transcribed"

        # 3 initial window decodes + 1 full-movie decode reused by alass, OpenSubtitles & full ASR
        full_decodes = [call for call in decode_calls if call == (None, None)]
        assert len(full_decodes) == 1
        assert len(decode_calls) == 4
        # Full-movie Silero VAD runs once and is reused by whisper-server full ASR
        full_vad_calls = [s for s in vad_sizes if s == 120 * 16_000]
        window_vad_calls = [s for s in vad_sizes if s == 60 * 16_000]
        assert len(full_vad_calls) == 1
        assert len(window_vad_calls) == 3
        # 3 windows transcribed once across 4 verify passes (raw/alass emb, alass/raw OS)
        assert win_spy.call_count == 3
        # Transient per-video caches are freed immediately after scan completes
        assert scanner._video_cache is None
        assert transcriber._media_cache is None
    finally:
        transcriber.unload()
        store.close()


def test_local_scanner_caches_vad_ref_across_alass_and_opensubtitles_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.config import OpenSubtitlesConfig
    from plexsub.models import SubtitleCandidate
    from plexsub.transcribe import render_srt

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    video = media_root / "ReuseVad.2023.mkv"
    video.write_bytes(b"video-bytes")
    alass_bin = tmp_path / "alass.exe"
    alass_bin.write_bytes(b"alass")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(580.0, 0, "en", 2, "srt", False),
    )
    bad_cues = [
        SubtitleCue(1, 100.0, 103.0, "Wrong embedded dialogue line one."),
        SubtitleCue(2, 300.0, 303.0, "Wrong embedded dialogue line two."),
        SubtitleCue(3, 500.0, 503.0, "Wrong embedded dialogue line three."),
    ]
    monkeypatch.setattr(local_mod, "extract_embedded_subtitles", lambda _p, _idx: bad_cues)

    vad_ref_calls = 0

    def _fake_vad_ref(*_a: Any, **_kw: Any) -> list[SubtitleCue]:
        nonlocal vad_ref_calls
        vad_ref_calls += 1
        return [SubtitleCue(1, 100.0, 103.0, "speech")]

    monkeypatch.setattr(local_mod, "build_vad_reference_cues", _fake_vad_ref)
    monkeypatch.setattr(local_mod, "sync_cues_with_alass", lambda _ref, cand, _bin: list(cand))

    os_client = MagicMock()
    os_client.has_quota_for_upgrade.return_value = True
    os_client.search.return_value = (
        "hash_v",
        [
            SubtitleCandidate(
                provider="opensubtitles",
                file_id="fid_1",
                release="Release",
                language="en",
                fps=23.976,
                download_count=100,
                from_trusted=True,
                hearing_impaired=False,
                moviehash_match=True,
                score=95.0,
            )
        ],
    )
    os_client.download_srt.return_value = (render_srt(bad_cues).encode("utf-8"), 19)

    transcriber = MagicMock()
    transcriber.transcribe_window.return_value = [
        SubtitleCue(1, 100.0, 103.0, "Unrelated spoken dialogue.")
    ]
    transcriber.transcribe.return_value = [SubtitleCue(1, 5.0, 8.0, "Fallback ASR line.")]

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        opensubtitles=OpenSubtitlesConfig(
            enabled=True,
            api_key="k",
            username="u",
            password="p",
            alass_bin=str(alass_bin),
        ),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(
            cfg, store, transcriber, OllamaPostProcessor(cfg), opensubtitles=os_client
        )
        outcomes = scanner.scan(media_root, run_asr=True)
        assert outcomes[0].action == "transcribed"
        assert vad_ref_calls == 1
        assert transcriber.transcribe_window.call_count == 3
    finally:
        store.close()


def test_local_scanner_dry_run_caches_scandir_on_flat_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    for idx in range(200):
        stem = f"Film_{idx:03d}"
        (media_root / f"{stem}.mkv").write_bytes(b"v")
        (media_root / f"{stem}.da.srt").write_text("1\n", encoding="utf-8")
        (media_root / f"{stem}.en.forced.srt").write_text("1\n", encoding="utf-8")
        if idx % 20 == 0:
            (media_root / f"{stem}.en-US.srt").write_text("1\n", encoding="utf-8")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(1200.0, 0, "en", None, None, False),
    )

    scandir_calls = 0
    real_scandir = os.scandir

    def _counting_scandir(path: Any = ".") -> Any:
        nonlocal scandir_calls
        if Path(path) == media_root:
            scandir_calls += 1
        return real_scandir(path)

    iterdir_calls = 0
    real_iterdir = Path.iterdir

    def _counting_iterdir(self_path: Path) -> Any:
        nonlocal iterdir_calls
        iterdir_calls += 1
        return real_iterdir(self_path)

    scan_dir_calls = 0
    real_scan_dir = local_mod._scan_dir_listing

    def _counting_scan_dir(parent: Path) -> Any:
        nonlocal scan_dir_calls
        scan_dir_calls += 1
        return real_scan_dir(parent)

    monkeypatch.setattr(local_mod.os, "scandir", _counting_scandir)
    monkeypatch.setattr(Path, "iterdir", _counting_iterdir)
    monkeypatch.setattr(local_mod, "_scan_dir_listing", _counting_scan_dir)

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, MagicMock(), OllamaPostProcessor(cfg))
        outcomes = scanner.scan(media_root, dry_run=True)
        assert len(outcomes) == 200
        matched = [o for o in outcomes if o.srt_path is not None]
        assert len(matched) == 10
        assert iterdir_calls == 0
        assert scan_dir_calls == 1
        assert scandir_calls <= 3
    finally:
        store.close()


def test_subtitle_upgrader_analyze_skips_unchanged_rows_and_preserves_updated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.local import SubtitleUpgrader
    from plexsub.models import MediaItem

    media_root = tmp_path / "Movies"
    media_root.mkdir()
    vid = media_root / "Film.2021.mkv"
    vid.write_bytes(b"video-data")
    srt = media_root / "Film.2021.en.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nClean subtitle.\n", encoding="utf-8")

    store = JobStore(tmp_path / "plexsub.db")
    store.init_schema()
    try:
        store.enqueue(
            MediaItem("k1", "Local", "movie", vid.stem, str(vid), vid, 10, 10, 10, 0, False)
        )
        store.mark_done("k1", str(srt))
        initial = store.get_job("k1")
        assert initial is not None
        orig_updated_at = initial.updated_at

        cfg = Config(storage=StorageConfig(db_path=tmp_path / "plexsub.db"))
        upgrader = SubtitleUpgrader(cfg, store, MagicMock())
        batch_spy = MagicMock(wraps=store.update_analyses_batch)
        monkeypatch.setattr(store, "update_analyses_batch", batch_spy)

        counts_first = upgrader.analyze_library(media_root)
        assert counts_first == {"asr": 1}
        assert batch_spy.call_count == 1
        after_first = store.get_job("k1")
        assert after_first is not None and after_first.updated_at == orig_updated_at

        # Repeat analyze without changes skips SQLite writes altogether
        counts_second = upgrader.analyze_library(media_root)
        assert counts_second == {"asr": 1}
        assert batch_spy.call_count == 1
    finally:
        store.close()


def test_local_scanner_passes_detected_lang_and_fails_closed_on_translate_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plexsub.models import JobStatus
    from plexsub.postprocess import OllamaTranslationError

    media_root = tmp_path / "Anime"
    media_root.mkdir()
    ep = media_root / "ForeignFilm.mkv"
    ep.write_bytes(b"video-bytes")

    monkeypatch.setattr(
        local_mod,
        "probe_media_streams",
        lambda *_a, **_kw: MediaProbe(1440.0, 0, None, None, None, False),
    )
    transcriber = MagicMock()
    raw_cues = [SubtitleCue(1, 1.0, 3.0, "こんにちは")]
    transcriber.transcribe.return_value = raw_cues
    transcriber.last_detected_language = "ja"

    postprocessor = MagicMock(spec=OllamaPostProcessor)
    postprocessor.process.side_effect = OllamaTranslationError("Ollama unreachable")

    cfg = Config(
        subtitles=SubtitlesConfig(language="en"),
        storage=StorageConfig(db_path=tmp_path / "plexsub.db"),
    )
    store = JobStore(cfg.storage.db_path)
    store.init_schema()
    try:
        scanner = LocalScanner(cfg, store, transcriber, postprocessor)
        outcomes = scanner.scan(media_root, run_asr=True)
        assert len(outcomes) == 1
        assert outcomes[0].action == "failed"
        assert "Ollama unreachable" in outcomes[0].detail
        assert not (media_root / "ForeignFilm.en.srt").exists()
        postprocessor.process.assert_called_once_with(
            raw_cues,
            source_language="ja",
            fail_on_translate_error=True,
        )
        job = store.get_job(local_mod._local_rating_key(ep))
        assert job is not None
        assert job.status == JobStatus.FAILED
        assert job.last_error == "Ollama unreachable"
    finally:
        store.close()
