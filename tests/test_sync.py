"""Hermetic unit tests for plexsub.sync."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plexsub.sync as sync_mod
from plexsub.models import SubtitleCue
from plexsub.sync import (
    NON_LATIN_SCRIPT_RE,
    _normalize_dialogue,
    _select_anchor_centers,
    _text_similarity,
    analyze_srt_quality,
    build_target_srt_path,
    build_vad_reference_cues,
    compute_sync_consensus,
    count_non_latin_chars,
    match_window_dialogue,
    parse_srt,
    parse_srt_bytes,
    parse_srt_text,
    sync_cues_with_alass,
    verify_cues_against_reference,
    verify_windowed_cross_lingual_iou,
)


def _cue(idx: int, start: float, end: float, text: str) -> SubtitleCue:
    return SubtitleCue(index=idx, start_sec=start, end_sec=end, text=text)


def test_parse_srt_tolerates_bom_cp1252_crlf_missing_indices_and_blank_gaps(
    tmp_path: Path,
) -> None:
    raw_text = (
        "\ufeff1\r\n"
        "00:00:01,000 --> 00:00:03,500\r\n"
        "First line \u2014 dash.\r\n"
        "\r\n\r\n"
        "00:00:04.000 --> 00:00:06.250\r\n"
        "Missing index cue\r\n"
        "3\r\n"
        "00:00:07,000 --> 00:00:09,000\r\n"
        "No blank gap before index\r\n"
        "00:00:10,000 --> 00:00:12,000\r\n"
        "Direct timing transition\r\n"
    )
    cp1252_bytes = raw_text.lstrip("\ufeff").encode("cp1252")
    srt_path = tmp_path / "sample.en.srt"
    srt_path.write_bytes(cp1252_bytes)

    from_bytes = parse_srt_bytes(raw_text.encode("utf-8-sig"))
    from_file = parse_srt(srt_path)

    assert len(from_bytes) == 4
    assert len(from_file) == 4
    assert [c.index for c in from_file] == [1, 2, 3, 4]
    assert from_file[0].text == "First line \u2014 dash."
    assert from_file[1].start_sec == pytest.approx(4.0)
    assert from_file[1].end_sec == pytest.approx(6.25)
    assert from_file[2].text == "No blank gap before index"
    assert from_file[3].text == "Direct timing transition"

    latin1_cues = parse_srt_bytes(
        "1\n00:00:01,000 --> 00:00:02,000\nCaf\xe9\x81\n".encode("latin-1")
    )
    assert len(latin1_cues) == 1
    assert "Caf" in latin1_cues[0].text

    bom_text_cues = parse_srt_text(raw_text)
    assert len(bom_text_cues) == 4


def test_dialogue_normalization_similarity_anchors_and_consensus() -> None:
    cleaned = _normalize_dialogue("DR. HOUSE: [sighs] (quietly) We can't wait here!")
    assert cleaned == "we can't wait here"
    assert _normalize_dialogue(r"{\an8}<i>Testing</i> dialogue lines") == "testing dialogue lines"

    assert _text_similarity("", "we can't wait here") == 0.0
    assert _text_similarity("hi", "hi") == 0.0
    assert _text_similarity("we cannot wait here", "we can't wait here") > 0.70

    short_cues = [
        _cue(1, 5.0, 8.0, "Alpha line one two"),
        _cue(2, 15.0, 18.0, "Beta line three four"),
    ]
    assert _select_anchor_centers(short_cues, 30.0) == [5.0, 15.0]

    long_cues = [
        _cue(i + 1, float(i * 30), float(i * 30 + 3), "Hello my friend today")
        for i in range(25)
    ]
    centers = _select_anchor_centers(long_cues, 750.0)
    assert len(centers) == 3
    assert all(60.0 <= t <= 690.0 for t in centers)

    assert (
        compute_sync_consensus([], [], max_offset_sec=1.5, max_shift_sec=15.0).status
        == "unsynced"
    )
    # 2-of-3 inlier consensus tolerates a single bad window
    inlier_res = compute_sync_consensus(
        [0.2, -0.3, 12.0], [0.85, 0.80, 0.55], max_offset_sec=1.5, max_shift_sec=15.0
    )
    assert inlier_res.status == "in_sync"
    assert inlier_res.median_offset_sec == pytest.approx(-0.05)

    shift_res = compute_sync_consensus(
        [5.0, 5.2, -4.0], [0.8, 0.82, 0.6], max_offset_sec=1.5, max_shift_sec=15.0
    )
    assert shift_res.status == "constant_offset"
    assert shift_res.median_offset_sec == pytest.approx(5.1)

    drift_res = compute_sync_consensus(
        [1.0, 5.0, 9.0], [0.75, 0.75, 0.75], max_offset_sec=1.5, max_shift_sec=15.0
    )
    assert drift_res.status == "unsynced"


def test_analyze_srt_quality_empty_and_clean(tmp_path: Path) -> None:
    missing = tmp_path / "missing.en.srt"
    missing_bak = tmp_path / "missing.en.srt.bak"
    missing_bak.write_text(
        "これは日本語の字幕ファイルで、三十文字以上のテキストを含んでいます。",
        encoding="utf-8",
    )
    empty_report = analyze_srt_quality(missing)
    assert empty_report.risk_score == 100.0
    assert empty_report.reasons == ("0 cues",)
    assert empty_report.cue_count == 0
    assert empty_report.was_translated is True

    clean_srt = tmp_path / "clean.en.srt"
    clean_srt.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\nFirst clean line of dialogue.\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nSecond clean line of dialogue.\n",
        encoding="utf-8",
    )
    clean_bak = tmp_path / "clean.en.srt.bak"
    clean_bak.write_text(
        "Café naïve résumé — English dialogue with accented Latin chars and dashes.\n",
        encoding="utf-8",
    )
    clean_report = analyze_srt_quality(clean_srt, duration_sec=60.0)
    assert clean_report.risk_score == 0.0
    assert clean_report.reasons == ()
    assert clean_report.cue_count == 2
    assert clean_report.max_cue_duration_sec == pytest.approx(3.0)
    assert clean_report.was_translated is False


def test_analyze_srt_quality_flags_loops_dups_long_micro_density_and_bak(
    tmp_path: Path,
) -> None:
    srt_path = tmp_path / "bad.en.srt"
    bak_path = tmp_path / "bad.en.srt.bak"
    bak_path.write_text(
        "これは元の日本語字幕で、翻訳されたかどうかを判定するための十分な文字数があります。",
        encoding="utf-8",
    )

    cues: list[SubtitleCue] = [
        _cue(1, 1.0, 30.0, "wait wait wait wait wait wait"),
        _cue(2, 31.0, 33.0, "sorry sorry sorry sorry sorry sorry"),
        _cue(3, 34.0, 36.0, "please please please please please please"),
        _cue(4, 40.0, 42.0, "Come with me now"),
        _cue(5, 43.0, 45.0, "Come with me now"),
        _cue(6, 46.0, 48.0, "Come with me now"),
        _cue(7, 49.0, 51.0, "Come with me now"),
        _cue(8, 52.0, 54.0, "Come with me now"),
        _cue(9, 55.0, 55.1, "Flash"),
    ]
    report = analyze_srt_quality(srt_path, cues=cues, duration_sec=1200.0)

    assert report.was_translated is True
    assert report.word_loops == 3
    assert report.adjacent_dups == 4
    assert report.micro_cues == 1
    assert report.max_cue_duration_sec == pytest.approx(29.0)
    assert "ASR+LLM-translated" in report.reasons
    assert "max_dur=29.0s" in report.reasons
    assert "3 word-loops" in report.reasons
    assert "4 dup-cues" in report.reasons
    assert "1 micro-cues" in report.reasons
    assert "low cue density" in report.reasons
    # 30 + (25 + 3*1) + 9 + 8 + 10 + 15 = 100.0 (capped)
    assert report.risk_score == 100.0

    # Test the 15s <= dur < 25s branch separately (without hitting >=25s or cap)
    cues_15s = [
        _cue(1, 0.0, 16.0, "First long cue text"),
        _cue(2, 20.0, 37.0, "Second long cue text"),
        _cue(3, 40.0, 58.0, "Third long cue text"),
    ]
    rep_15 = analyze_srt_quality(tmp_path / "mid.en.srt", cues=cues_15s, duration_sec=120.0)
    assert rep_15.risk_score == pytest.approx(13.0)
    assert rep_15.reasons == ("3 cues>=15s",)


def test_sync_cues_with_alass_exe_bat_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = [_cue(1, 10.0, 12.0, "Reference line")]
    cand = [_cue(1, 5.0, 7.0, "Candidate line")]
    calls: list[list[str]] = []

    def fake_run_ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        ref_file = Path(cmd[-3])
        in_file = Path(cmd[-2])
        out_file = Path(cmd[-1])
        assert "Reference line" in ref_file.read_text(encoding="utf-8")
        assert "Candidate line" in in_file.read_text(encoding="utf-8")
        out_file.write_text(
            "1\n00:00:10,000 --> 00:00:12,000\nCandidate line\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_ok)

    exe_bin = tmp_path / "alass.exe"
    synced_exe = sync_cues_with_alass(ref, cand, exe_bin)
    assert calls[0][0] == str(exe_bin)
    assert synced_exe[0].start_sec == pytest.approx(10.0)

    bat_bin = tmp_path / "alass-wrapper.bat"
    synced_bat = sync_cues_with_alass(ref, cand, bat_bin)
    assert calls[1][:3] == ["cmd", "/c", str(bat_bin)]
    assert synced_bat[0].end_sec == pytest.approx(12.0)

    def fake_run_fail(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="alass crash")

    monkeypatch.setattr(subprocess, "run", fake_run_fail)
    with pytest.raises(RuntimeError, match="exit code 2"):
        sync_cues_with_alass(ref, cand, exe_bin)

    def fake_run_no_output(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run_no_output)
    with pytest.raises(RuntimeError, match="did not produce expected output"):
        sync_cues_with_alass(ref, cand, exe_bin)

    def fake_run_oserror(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("not found")

    monkeypatch.setattr(subprocess, "run", fake_run_oserror)
    with pytest.raises(RuntimeError, match="alass execution failed"):
        sync_cues_with_alass(ref, cand, exe_bin)


def test_build_vad_reference_cues_converts_samples_to_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_decode(media_path: Path, audio_stream_index: int = 0) -> Any:
        seen["path"] = media_path
        seen["stream"] = audio_stream_index
        return np.zeros(16_000 * 10, dtype=np.float32)

    def fake_windows(_audio: Any) -> list[tuple[int, int]]:
        return [
            (16_000 * 2, 16_000 * 5),
            (16_000 * 6, 16_000 * 6),
            (16_000 * 8, 16_000 * 10),
        ]

    monkeypatch.setattr(sync_mod, "_decode_audio_pcm", fake_decode)
    monkeypatch.setattr(sync_mod, "_compute_speech_windows", fake_windows)

    media_file = tmp_path / "episode.mkv"
    cues = build_vad_reference_cues(media_file, audio_stream_index=1)

    assert seen == {"path": media_file, "stream": 1}
    assert cues == [
        SubtitleCue(index=1, start_sec=2.0, end_sec=5.0, text="speech"),
        SubtitleCue(index=2, start_sec=8.0, end_sec=10.0, text="speech"),
    ]


def _make_episode_cues(offset: float = 0.0) -> list[SubtitleCue]:
    anchors = [
        (120.0, "We need to investigate the signal before morning"),
        (125.0, "Check the northern perimeter right away"),
        (300.0, "Nobody leaves this station without clearance"),
        (305.0, "Keep your radio tuned to channel four"),
        (480.0, "The evacuation shuttle arrives at midnight"),
        (485.0, "Grab every medical kit from storage"),
    ]
    return [
        _cue(i + 1, t + offset, t + offset + 3.0, text)
        for i, (t, text) in enumerate(anchors)
    ]


def test_verify_cues_against_reference_in_sync_offset_and_mismatch() -> None:
    ref_cues = _make_episode_cues(offset=0.0)
    # Candidate splits one line across two cues to verify 2-cue snippet matching too
    cand_in_sync = [
        _cue(1, 120.1, 121.5, "We need to investigate"),
        _cue(2, 121.6, 123.1, "the signal before morning"),
        _cue(3, 125.1, 128.1, "Check the northern perimeter right away"),
        _cue(4, 300.0, 303.0, "Nobody leaves this station without clearance"),
        _cue(5, 305.0, 308.0, "Keep your radio tuned to channel four"),
        _cue(6, 480.2, 483.2, "The evacuation shuttle arrives at midnight"),
        _cue(7, 485.2, 488.2, "Grab every medical kit from storage"),
    ]
    res_ok = verify_cues_against_reference(ref_cues, cand_in_sync, duration_sec=600.0)
    assert res_ok.status == "in_sync"
    assert abs(res_ok.median_offset_sec) <= 0.3
    assert res_ok.matched_windows == 3

    cand_shifted = _make_episode_cues(offset=-6.0)
    res_shift = verify_cues_against_reference(ref_cues, cand_shifted, duration_sec=600.0)
    assert res_shift.status == "constant_offset"
    assert res_shift.median_offset_sec == pytest.approx(6.0, abs=0.1)

    wrong_episode = [
        _cue(1, 120.0, 123.0, "Fresh apples and oranges at the market"),
        _cue(2, 125.0, 128.0, "Baking bread every Sunday morning"),
        _cue(3, 300.0, 303.0, "Orchestra rehearsal begins after dinner"),
        _cue(4, 305.0, 308.0, "Painting landscapes along the quiet river"),
        _cue(5, 480.0, 483.0, "Collecting seashells on the sandy beach"),
        _cue(6, 485.0, 488.0, "Studying astronomy under clear skies"),
    ]
    res_wrong = verify_cues_against_reference(ref_cues, wrong_episode, duration_sec=600.0)
    assert res_wrong.status == "unsynced"
    assert res_wrong.matched_windows == 0

    assert verify_cues_against_reference(ref_cues, []).status == "unsynced"
    assert verify_cues_against_reference([], cand_in_sync).status == "unverifiable"


def test_verify_cues_against_reference_cross_lingual_iou() -> None:
    vad_ref = [
        _cue(1, 120.0, 124.0, "speech"),
        _cue(2, 126.0, 130.0, "speech"),
        _cue(3, 300.0, 304.0, "speech"),
        _cue(4, 306.0, 310.0, "speech"),
        _cue(5, 480.0, 484.0, "speech"),
        _cue(6, 486.0, 490.0, "speech"),
    ]
    cand_aligned = [
        _cue(1, 120.2, 123.8, "Tenemos que investigar la señal"),
        _cue(2, 126.1, 129.9, "Revisa el perímetro norte ahora"),
        _cue(3, 300.0, 303.9, "Nadie sale de esta estación"),
        _cue(4, 306.2, 309.8, "Mantén la radio encendida"),
        _cue(5, 480.1, 484.0, "La nave llega a medianoche"),
        _cue(6, 486.1, 489.9, "Trae el equipo médico rápido"),
    ]
    res_aligned = verify_cues_against_reference(
        vad_ref, cand_aligned, duration_sec=600.0, cross_lingual_ref=True
    )
    assert res_aligned.status == "in_sync"
    assert res_aligned.matched_windows == 3
    assert res_aligned.avg_similarity >= 0.85

    # Large timing shift fails IoU check
    cand_bad_timing = [
        _cue(c.index, c.start_sec + 12.0, c.end_sec + 12.0, c.text)
        for c in cand_aligned
    ]
    res_bad_timing = verify_cues_against_reference(
        vad_ref, cand_bad_timing, duration_sec=600.0, cross_lingual_ref=True
    )
    assert res_bad_timing.status == "unsynced"

    # Sparse/forced track rejected by cue ratio check (< 0.35)
    sparse_cand = cand_aligned[:2]
    res_sparse = verify_cues_against_reference(
        vad_ref, sparse_cand, duration_sec=600.0, cross_lingual_ref=True
    )
    assert res_sparse.status == "unsynced"
    assert "ratio" in res_sparse.reason

    # Short video single-window IoU requires >= 0.55
    short_ref = [_cue(1, 10.0, 20.0, "speech")]
    short_ok = [_cue(1, 11.0, 19.0, "Hola amigos cómo están todos")]
    res_short_ok = verify_cues_against_reference(
        short_ref, short_ok, duration_sec=30.0, cross_lingual_ref=True
    )
    assert res_short_ok.status == "in_sync"
    assert res_short_ok.matched_windows == 1

    short_low = [_cue(1, 16.0, 24.0, "Hola amigos cómo están todos")]
    res_short_low = verify_cues_against_reference(
        short_ref, short_low, duration_sec=30.0, cross_lingual_ref=True
    )
    assert res_short_low.status == "unsynced"


def test_build_target_srt_path_and_count_non_latin_chars(tmp_path: Path) -> None:
    video = tmp_path / "shows" / "Episode 01.mkv"
    assert build_target_srt_path(video, "en") == tmp_path / "shows" / "Episode 01.en.srt"
    assert (
        build_target_srt_path(video, "es", ".{lang}.forced.srt")
        == tmp_path / "shows" / "Episode 01.es.forced.srt"
    )

    latin_with_symbols = "Café naïve résumé — ♪ Music cue! [sighs]"
    assert count_non_latin_chars(latin_with_symbols) == 0
    assert NON_LATIN_SCRIPT_RE.findall(latin_with_symbols) == []
    assert count_non_latin_chars("日本語テスト") == 6
    assert count_non_latin_chars("Привет") == 6
    assert count_non_latin_chars("مرحبا") == 5
    assert count_non_latin_chars("Ελληνικά") == 8


def test_match_window_dialogue_directions_preserve_ref_minus_cand_sign() -> None:
    ref = [
        _cue(1, 100.0, 103.0, "We should head back to town right away"),
        _cue(2, 105.0, 108.0, "Before the heavy storm hits tonight"),
    ]
    # Candidate is 4.0s early relative to reference -> expected ref - cand == +4.0s
    cand = [
        _cue(1, 96.0, 99.0, "We should head back to town right away"),
        _cue(2, 101.0, 104.0, "Before the heavy storm hits tonight"),
    ]

    res_cand_outer = match_window_dialogue(ref, cand, 100.0)
    assert res_cand_outer is not None
    assert res_cand_outer[0] == pytest.approx(4.0, abs=0.05)

    res_ref_outer = match_window_dialogue(
        ref,
        cand,
        100.0,
        min_snippet_sim=0.50,
        pair_ref=False,
        pair_cand=True,
        iterate_ref=True,
    )
    assert res_ref_outer is not None
    assert res_ref_outer[0] == pytest.approx(4.0, abs=0.05)


def test_verify_windowed_cross_lingual_iou() -> None:
    cand = [
        _cue(1, 100.2, 104.8, "We need to investigate the signal"),
        _cue(2, 300.0, 304.9, "Nobody leaves this station today"),
        _cue(3, 500.1, 504.9, "Grab every medical kit from storage"),
    ]
    assert verify_windowed_cross_lingual_iou([], cand).status == "unsynced"
    assert verify_windowed_cross_lingual_iou([(75.0, 125.0, cand)], []).status == "unsynced"

    single_ok = verify_windowed_cross_lingual_iou(
        [(75.0, 125.0, [_cue(1, 100.0, 105.0, "音声テスト")])],
        cand,
    )
    assert single_ok.status == "in_sync"
    assert single_ok.matched_windows == 1

    single_low = verify_windowed_cross_lingual_iou(
        [(75.0, 125.0, [_cue(1, 115.0, 120.0, "音声テスト")])],
        cand,
    )
    assert single_low.status == "unsynced"

    multi_refs = [
        (75.0, 125.0, [_cue(1, 100.0, 105.0, "音声1")]),
        (275.0, 325.0, [_cue(2, 300.0, 305.0, "音声2")]),
        (475.0, 525.0, [_cue(3, 515.0, 520.0, "音声3")]),
    ]
    multi_ok = verify_windowed_cross_lingual_iou(multi_refs, cand)
    assert multi_ok.status == "in_sync"
    assert multi_ok.matched_windows == 2

    multi_fail = verify_windowed_cross_lingual_iou(
        [
            (75.0, 125.0, [_cue(1, 100.0, 105.0, "音声1")]),
            (275.0, 325.0, [_cue(2, 315.0, 320.0, "音声2")]),
            (475.0, 525.0, [_cue(3, 515.0, 520.0, "音声3")]),
        ],
        cand,
    )
    assert multi_fail.status == "unsynced"
    assert multi_fail.matched_windows == 1


def test_build_vad_reference_cues_reuses_supplied_pcm_and_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Should not re-decode or re-run VAD when cached values are passed")

    monkeypatch.setattr(sync_mod, "_decode_audio_pcm", _fail)
    monkeypatch.setattr(sync_mod, "_compute_speech_windows", _fail)

    cues = build_vad_reference_cues(
        tmp_path / "movie.mkv",
        speech_windows=[(16_000, 48_000)],
    )
    assert cues == [SubtitleCue(index=1, start_sec=1.0, end_sec=3.0, text="speech")]

    # Passing pre-decoded pcm still runs _compute_speech_windows once without decoding
    vad_called = False

    def _fake_windows(_pcm: Any) -> list[tuple[int, int]]:
        nonlocal vad_called
        vad_called = True
        return [(0, 32_000)]

    monkeypatch.setattr(sync_mod, "_compute_speech_windows", _fake_windows)
    cues_from_pcm = build_vad_reference_cues(
        tmp_path / "movie.mkv",
        pcm=np.zeros(32_000, dtype=np.float32),
    )
    assert vad_called is True
    assert cues_from_pcm == [SubtitleCue(index=1, start_sec=0.0, end_sec=2.0, text="speech")]
