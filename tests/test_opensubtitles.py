"""Hermetic unit tests for OpenSubtitles hash, parser, scorer, ads, and REST client."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest

from plexsub.config import Config, OpenSubtitlesConfig, SubtitlesConfig
from plexsub.models import SubtitleCue
from plexsub.opensubtitles import (
    MediaQuery,
    OpenSubtitlesClient,
    QuotaExhaustedError,
    compute_opensubtitles_hash,
    is_skip_extra_filename,
    parse_media_query,
    score_candidate,
    strip_subtitle_ads,
)


def _make_os_config(
    sample_config: Config,
    *,
    api_key: str = "test-api-key",
    username: str = "tester",
    password: str = "secret",
    quota_reserve: int = 2,
    hearing_impaired: Literal["exclude", "include", "only"] = "include",
) -> Config:
    return sample_config.model_copy(
        update={
            "subtitles": SubtitlesConfig(language="en"),
            "opensubtitles": OpenSubtitlesConfig(
                enabled=True,
                api_url="https://api.opensubtitles.com/api/v1",
                api_key=api_key,
                username=username,
                password=password,
                user_agent="plexsub-test v1.0",
                quota_reserve=quota_reserve,
                hearing_impaired=hearing_impaired,
            ),
        }
    )


def _make_candidate_payload(
    *,
    file_id: Any = 55501,
    release: str = "Alien.1979.BDRip.XviD",
    language: str = "en",
    fps: float = 23.976,
    download_count: int = 1000,
    from_trusted: bool = True,
    hearing_impaired: bool = False,
    ai_translated: bool = False,
    machine_translated: bool = False,
    moviehash_match: bool = False,
    title: str = "Alien",
    movie_name: str | None = None,
    year: int | None = 1979,
    season_number: int | None = None,
    episode_number: int | None = None,
    files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    feature_details: dict[str, Any] = {"title": title}
    if movie_name is not None:
        feature_details["movie_name"] = movie_name
    if year is not None:
        feature_details["year"] = year
    if season_number is not None:
        feature_details["season_number"] = season_number
    if episode_number is not None:
        feature_details["episode_number"] = episode_number

    file_list = [{"file_id": file_id}] if files is None else files
    return {
        "id": "sub-1",
        "attributes": {
            "release": release,
            "language": language,
            "fps": fps,
            "download_count": download_count,
            "from_trusted": from_trusted,
            "hearing_impaired": hearing_impaired,
            "ai_translated": ai_translated,
            "machine_translated": machine_translated,
            "moviehash_match": moviehash_match,
            "feature_details": feature_details,
            "files": file_list,
        },
    }


def test_compute_opensubtitles_hash_rejects_small_file(tmp_path: Path) -> None:
    small_file = tmp_path / "tiny.mkv"
    small_file.write_bytes(b"\x00" * 65535)
    with pytest.raises(ValueError, match="65536"):
        compute_opensubtitles_hash(small_file)


def test_compute_opensubtitles_hash_exact_64k_and_wraparound(tmp_path: Path) -> None:
    exact_file = tmp_path / "exact64k.mkv"
    chunk = struct.pack("<Q", 0x8000000000000001) + (b"\x00" * (65536 - 8))
    exact_file.write_bytes(chunk)

    # head == tail here; sum = 65536 + 2 * 0x8000000000000001 -> wraps 2^64 to 65538
    digest = compute_opensubtitles_hash(exact_file)
    assert digest == f"{65538:016x}"
    assert len(digest) == 16


def test_compute_opensubtitles_hash_ignores_middle_bytes(tmp_path: Path) -> None:
    head = struct.pack("<8192Q", *([1] * 8192))
    tail = struct.pack("<8192Q", *([2] * 8192))

    file_a = tmp_path / "a.mkv"
    file_b = tmp_path / "b.mkv"
    file_a.write_bytes(head + (b"\xaa" * 4096) + tail)
    file_b.write_bytes(head + (b"\x55" * 4096) + tail)

    file_size = len(head) + 4096 + len(tail)
    expected = (file_size + (8192 * 1) + (8192 * 2)) & 0xFFFFFFFFFFFFFFFF
    assert compute_opensubtitles_hash(file_a) == f"{expected:016x}"
    assert compute_opensubtitles_hash(file_b) == f"{expected:016x}"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Movie.2020.sample.mkv", True),
        ("Movie.Sample2.mp4", True),
        ("[Group]_Show_NCOP01.mkv", True),
        ("[Group] Show - NCED2 [1080p].mkv", True),
        ("Bonus - Outtakes.mkv", True),
        ("Show - Outtake Reel.mkv", True),
        ("Anime - Opening.mkv", True),
        ("Anime - Ending.mkv", True),
        ("Movie.Trailer.1080p.mkv", True),
        ("Behind.The.Scenes.Featurette.mkv", True),
        ("The Beginning (2010).mkv", False),
        ("Unsampled.2021.mkv", False),
        ("Show.Name.S01E01.1080p.WEB-DL.mkv", False),
    ],
)
def test_is_skip_extra_filename(filename: str, expected: bool) -> None:
    assert is_skip_extra_filename(Path(filename)) is expected


def test_parse_media_query_numbered_movie_with_cut_and_source() -> None:
    query = parse_media_query(Path("1.Alien.Director.Cut.1979.BDRip.XviD.AC3.mkv"))
    assert query.title == "Alien"
    assert query.year == 1979
    assert query.is_tv is False
    assert query.season is None
    assert query.episode is None
    assert "directors_cut" in query.cut_tags
    assert {"bluray", "xvid"} <= query.source_tags
    assert {"1", "alien", "director", "cut", "1979", "bdrip", "xvid", "ac3"} <= query.raw_tokens


def test_parse_media_query_tv_variants() -> None:
    q1 = parse_media_query(Path("Show.Name.S03e18.720p.HDTV.x264.mkv"))
    assert q1.title == "Show Name"
    assert q1.season == 3
    assert q1.episode == 18
    assert q1.is_tv is True
    assert "hdtv" in q1.source_tags

    q2 = parse_media_query(Path("Show Name - 1x11 - Episode.WEB-DL.mkv"))
    assert q2.title == "Show Name"
    assert q2.season == 1
    assert q2.episode == 11
    assert q2.is_tv is True
    assert "web" in q2.source_tags

    q3 = parse_media_query(Path("Show.Name.S01E05-E06.WEBRip.mkv"))
    assert q3.title == "Show Name"
    assert q3.season == 1
    assert q3.episode == 5
    assert q3.is_tv is True
    assert "web" in q3.source_tags


def test_parse_media_query_anime_brackets_and_underscores() -> None:
    q1 = parse_media_query(Path("[HorribleSubs] Arslan Senki - 01 [1080p].mkv"))
    assert q1.title == "Arslan Senki"
    assert q1.season == 1
    assert q1.episode == 1
    assert q1.is_tv is True

    q2 = parse_media_query(
        Path("Arslan Senki/Season 2/[HorribleSubs] Arslan Senki - 01 [1080p].mkv")
    )
    assert q2.title == "Arslan Senki"
    assert q2.season == 2
    assert q2.episode == 1

    q3 = parse_media_query(Path("[Exiled-Destiny]_Trigun_Ep01_(DVDRip_H264)_[ABCD1234].mkv"))
    assert q3.title == "Trigun"
    assert q3.season == 1
    assert q3.episode == 1
    assert q3.is_tv is True
    assert "dvdrip" in q3.source_tags


def test_parse_media_query_parent_dir_fallbacks_and_cut_tags() -> None:
    q_tv = parse_media_query(Path("The Bear (2022)/Season 2/S02E05 - Pop.mkv"))
    assert q_tv.title == "The Bear"
    assert q_tv.year == 2022
    assert q_tv.season == 2
    assert q_tv.episode == 5
    assert q_tv.is_tv is True

    q_movie = parse_media_query(Path("Inception (2010)/movie.mkv"))
    assert q_movie.title == "Inception"
    assert q_movie.year == 2010
    assert q_movie.is_tv is False

    q_cuts = parse_media_query(
        Path("Kingdom.of.Heaven.2005.Extended.Special.Edition.Unrated.Theatrical.WEB.mkv")
    )
    assert q_cuts.title == "Kingdom of Heaven"
    assert q_cuts.year == 2005
    assert q_cuts.cut_tags == frozenset(
        {"extended", "special_edition", "unrated", "theatrical"}
    )
    assert "web" in q_cuts.source_tags

    q_num = parse_media_query(Path("1917.2019.1080p.BluRay.mkv"))
    assert q_num.title == "1917"
    assert q_num.year == 2019
    assert q_num.is_tv is False

    q_web_title = parse_media_query(Path("Charlotte's.Web.2006.BluRay.mkv"))
    assert q_web_title.title == "Charlotte's Web"
    assert "web" not in q_web_title.source_tags
    assert "bluray" in q_web_title.source_tags


def test_score_candidate_rejections() -> None:
    movie_q = parse_media_query(Path("Alien.1979.BDRip.mkv"))
    assert (
        score_candidate(_make_candidate_payload(ai_translated=True), movie_q) is None
    )
    assert (
        score_candidate(_make_candidate_payload(machine_translated=True), movie_q) is None
    )
    assert score_candidate(_make_candidate_payload(files=[]), movie_q) is None
    assert (
        score_candidate(_make_candidate_payload(files=[{"file_id": ""}]), movie_q) is None
    )
    assert (
        score_candidate(_make_candidate_payload(files=[{"file_id": True}]), movie_q) is None
    )

    tv_q = parse_media_query(Path("Breaking.Bad.S02E03.mkv"))
    assert (
        score_candidate(
            _make_candidate_payload(
                release="Breaking.Bad.S01E03",
                title="Episode",
                movie_name="Breaking Bad",
                season_number=1,
                episode_number=3,
            ),
            tv_q,
        )
        is None
    )
    assert (
        score_candidate(
            _make_candidate_payload(
                release="Breaking.Bad.S02E04",
                title="Episode",
                movie_name="Breaking Bad",
                season_number=2,
                episode_number=4,
            ),
            tv_q,
        )
        is None
    )


def test_score_candidate_scoring_and_hash_cut_priority() -> None:
    query = parse_media_query(Path("1.Alien.Director.Cut.1979.BDRip.XviD.AC3.mkv"))

    matching_cut = score_candidate(
        _make_candidate_payload(
            file_id=10,
            release="Alien.Directors.Cut.1979.BDRip.XviD",
            download_count=999,
            from_trusted=True,
            hearing_impaired=False,
            moviehash_match=False,
            title="Alien",
            year=1979,
        ),
        query,
    )
    wrong_cut = score_candidate(
        _make_candidate_payload(
            file_id=11,
            release="Alien.Theatrical.1979.BDRip.XviD",
            download_count=999,
            from_trusted=True,
            hearing_impaired=False,
            moviehash_match=False,
            title="Alien",
            year=1979,
        ),
        query,
    )
    hash_match = score_candidate(
        _make_candidate_payload(
            file_id=12,
            release="Alien.Directors.Cut.1979.BDRip.XviD",
            download_count=999,
            from_trusted=True,
            hearing_impaired=False,
            moviehash_match=True,
            title="Alien",
            year=1979,
        ),
        query,
    )
    wrong_year = score_candidate(
        _make_candidate_payload(
            file_id=13,
            release="Alien.1986.BDRip",
            download_count=0,
            from_trusted=False,
            hearing_impaired=True,
            moviehash_match=False,
            title="Alien",
            year=1986,
        ),
        query,
        prefer_non_sdh=True,
    )

    assert matching_cut is not None
    assert wrong_cut is not None
    assert hash_match is not None
    assert wrong_year is not None

    expected_matching = (
        30.0  # exact title match
        + 15.0  # year match
        + 10.0  # source tag overlap
        + 12.0  # cut tag overlap
        + 8.0  # trusted
        + 12.0  # prefer_non_sdh & not hearing_impaired
        + min(15.0, math.log10(1000) * 4.0)  # 12.0
    )
    assert matching_cut.score == pytest.approx(expected_matching)
    assert matching_cut.score - wrong_cut.score == pytest.approx(22.0)  # +12 vs -10
    assert hash_match.score - matching_cut.score == pytest.approx(60.0)
    assert wrong_year.score < wrong_cut.score

    tv_query = parse_media_query(Path("Breaking.Bad.S02E03.1080p.WEB-DL.mkv"))
    tv_cand = score_candidate(
        _make_candidate_payload(
            file_id="777",
            release="Breaking.Bad.S02E03.1080p.WEB-DL",
            title="Bit by a Dead Bee",
            movie_name='"Breaking Bad" Bit by a Dead Bee',
            year=None,
            season_number=2,
            episode_number=3,
            download_count=100_000,
            from_trusted=False,
            hearing_impaired=True,
        ),
        tv_query,
        prefer_non_sdh=False,
    )
    assert tv_cand is not None
    assert tv_cand.file_id == "777"
    # title (30) + TV S/E match (20) + source overlap (10) + capped dl log (15)
    assert tv_cand.score == pytest.approx(75.0)


def test_strip_subtitle_ads_drops_promos_and_reindexes() -> None:
    cues = [
        SubtitleCue(1, 0.0, 2.0, "Advertise your product or brand here\nOpenSubtitles.org"),
        SubtitleCue(2, 3.0, 5.0, "Normal dialogue line."),
        SubtitleCue(3, 6.0, 8.0, "English subtitles by SomeGroup"),
        SubtitleCue(4, 9.0, 11.0, "Synced and corrected\nby Helper"),
        SubtitleCue(5, 12.0, 14.0, "Download more at Addic7ed.com"),
        SubtitleCue(6, 15.0, 17.0, "Visit Subscene / YIFY / Podnapisi / SubDL"),
        SubtitleCue(7, 18.0, 20.0, "OpenSubtitles.com VIP"),
        SubtitleCue(8, 21.0, 23.0, "Second real line."),
    ]
    cleaned = strip_subtitle_ads(cues)
    assert cleaned == [
        SubtitleCue(1, 3.0, 5.0, "Normal dialogue line."),
        SubtitleCue(2, 21.0, 23.0, "Second real line."),
    ]


def test_client_login_validates_credentials(sample_config: Config) -> None:
    bad_cfg = _make_os_config(sample_config, api_key="", username="u", password="p")
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    with OpenSubtitlesClient(bad_cfg, client=httpx.Client(transport=transport)) as os_client:
        with pytest.raises(ValueError, match="api_key"):
            os_client.login()


def test_client_login_base_url_normalization_infos_user_and_logout(
    sample_config: Config,
) -> None:
    cfg = _make_os_config(sample_config)
    seen: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), dict(request.headers)))
        if request.url.path == "/api/v1/login":
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"username": "tester", "password": "secret"}
            assert request.headers["api-key"] == "test-api-key"
            assert request.headers["user-agent"] == "plexsub-test v1.0"
            return httpx.Response(
                200,
                json={
                    "token": "jwt-tok-1",
                    "base_url": "vip-api.opensubtitles.com",
                    "user": {"user_id": 99},
                },
            )
        if request.url.path == "/api/v1/infos/user":
            assert request.headers["authorization"] == "Bearer jwt-tok-1"
            return httpx.Response(200, json={"data": {"remaining_downloads": 17}})
        if request.url.path == "/api/v1/logout":
            assert request.headers["authorization"] == "Bearer jwt-tok-1"
            return httpx.Response(500, json={"error": "server hiccup"})
        raise AssertionError(f"Unexpected URL: {request.url}")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    with OpenSubtitlesClient(cfg, client=http_client) as os_client:
        os_client.login()
        assert os_client.remaining_downloads == 17
        assert os_client.has_quota_for_upgrade() is True
        assert os_client.has_quota_for_upgrade(reserve=17) is False

    # close() ran logout against normalized vip-api.opensubtitles.com/api/v1 and didn't raise
    assert seen[1][1] == "https://vip-api.opensubtitles.com/api/v1/infos/user"
    assert seen[2][0] == "DELETE"
    assert seen[2][1] == "https://vip-api.opensubtitles.com/api/v1/logout"
    assert os_client.remaining_downloads == 17


def test_client_search_with_hash_and_small_file(
    sample_config: Config, tmp_path: Path
) -> None:
    cfg = _make_os_config(sample_config)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/login"):
            return httpx.Response(
                200,
                json={
                    "token": "tok-search",
                    "base_url": "https://api.opensubtitles.com/api/v1",
                    "user": {"remaining_downloads": 10},
                },
            )
        if request.url.path.endswith("/subtitles"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        _make_candidate_payload(
                            file_id=101,
                            release="Show.Name.S02E05.1080p.WEB-DL",
                            title="Ep",
                            movie_name="Show Name",
                            year=None,
                            season_number=2,
                            episode_number=5,
                            moviehash_match=False,
                            download_count=50,
                        ),
                        _make_candidate_payload(
                            file_id=102,
                            release="Show.Name.S02E05.1080p.WEB-DL",
                            title="Ep",
                            movie_name="Show Name",
                            year=None,
                            season_number=2,
                            episode_number=5,
                            moviehash_match=True,
                            download_count=5,
                        ),
                        _make_candidate_payload(
                            file_id=103,
                            ai_translated=True,
                            season_number=2,
                            episode_number=5,
                        ),
                    ]
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    media_big = tmp_path / "Show.Name.S02E05.WEB-DL.mkv"
    media_big.write_bytes(b"\x01" * 70000)
    expected_hash = compute_opensubtitles_hash(media_big)

    media_small = tmp_path / "Tiny.Movie.2021.mkv"
    media_small.write_bytes(b"\x01" * 100)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenSubtitlesClient(cfg, client=http_client)

    resolved_hash, ranked = client.search(media_big)
    assert resolved_hash == expected_hash
    assert [c.file_id for c in ranked] == ["102", "101"]
    assert ranked[0].score > ranked[1].score

    search_params = dict(calls[1].url.params)
    assert search_params == {
        "languages": "en",
        "ai_translated": "exclude",
        "machine_translated": "exclude",
        "hearing_impaired": "include",
        "query": "Show Name",
        "moviehash": expected_hash,
        "season_number": "2",
        "episode_number": "5",
    }

    small_hash, _ = client.search(media_small)
    assert small_hash is None
    small_params = dict(calls[2].url.params)
    assert "moviehash" not in small_params
    assert small_params["query"] == "Tiny Movie"
    assert small_params["year"] == "2021"


def test_client_download_srt_quota_guards_and_no_header_leak(
    sample_config: Config,
) -> None:
    cfg = _make_os_config(sample_config, quota_reserve=2)
    requests: list[httpx.Request] = []
    download_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal download_attempts
        requests.append(request)
        if request.url.path.endswith("/login"):
            return httpx.Response(
                200,
                json={
                    "token": "secret-bearer",
                    "base_url": "api.opensubtitles.com",
                    "user": {"remaining_downloads": 3},
                },
            )
        if request.url.path.endswith("/download"):
            download_attempts += 1
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"file_id": 4242}
            if download_attempts == 1:
                return httpx.Response(
                    200,
                    json={
                        "link": "https://cdn.example.net/files/4242.srt",
                        "remaining": 1,
                    },
                )
            return httpx.Response(406, json={"remaining": 0})
        if str(request.url) == "https://cdn.example.net/files/4242.srt":
            assert "authorization" not in request.headers
            assert "api-key" not in request.headers
            return httpx.Response(200, content=b"1\n00:00:01,000 --> 00:00:02,000\nHi\n")
        raise AssertionError(f"Unexpected URL: {request.url}")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenSubtitlesClient(cfg, client=http_client)

    raw_bytes, rem = client.download_srt("4242", reserve=2)
    assert raw_bytes.startswith(b"1\n")
    assert rem == 1
    assert client.remaining_downloads == 1

    # With remaining=1 and reserve=2, download_srt MUST block BEFORE calling /download
    pre_count = len(requests)
    with pytest.raises(QuotaExhaustedError) as exc_info:
        client.download_srt("4242", reserve=2)
    assert exc_info.value.remaining == 1
    assert len(requests) == pre_count

    # With reserve=0 and remaining=1, it attempts /download and hits HTTP 406 -> QuotaExhaustedError
    with pytest.raises(QuotaExhaustedError) as exc_406:
        client.download_srt("4242", reserve=0)
    assert exc_406.value.remaining == 0
    assert client.remaining_downloads == 0


def test_client_download_srt_handles_429_and_empty_link_exhaustion(
    sample_config: Config,
) -> None:
    cfg = _make_os_config(sample_config)
    mode = "429"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/login"):
            return httpx.Response(
                200,
                json={"token": "tok", "user": {"remaining_downloads": 5}},
            )
        if request.url.path.endswith("/download"):
            if mode == "429":
                return httpx.Response(429, json={"message": "Rate limit"})
            return httpx.Response(200, json={"remaining": 0})
        raise AssertionError(f"Unexpected URL: {request.url}")

    client = OpenSubtitlesClient(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))

    with pytest.raises(QuotaExhaustedError) as exc_429:
        client.download_srt("100")
    assert exc_429.value.remaining == 5

    mode = "no_link"
    with pytest.raises(QuotaExhaustedError) as exc_nolink:
        client.download_srt("100")
    assert exc_nolink.value.remaining == 0
    assert client.remaining_downloads == 0


def test_media_query_contract_and_explicit_moviehash_override(
    sample_config: Config,
) -> None:
    manual_query = MediaQuery(
        title="Alien",
        year=1979,
        season=None,
        episode=None,
        is_tv=False,
        source_tags=frozenset({"bluray"}),
        cut_tags=frozenset({"directors_cut"}),
        raw_tokens=frozenset({"alien", "1979"}),
    )
    cand = score_candidate(
        _make_candidate_payload(
            file_id=9,
            release="Alien.Directors.Cut.1979.BluRay",
            hearing_impaired=True,
        ),
        manual_query,
        prefer_non_sdh=False,
    )
    assert cand is not None
    assert cand.provider == "opensubtitles"

    cfg = _make_os_config(sample_config, hearing_impaired="only")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json={"token": "tok", "user": {"remaining_downloads": 5}})
        if request.url.path.endswith("/subtitles"):
            assert request.url.params["moviehash"] == "0123456789abcdef"
            assert request.url.params["hearing_impaired"] == "only"
            return httpx.Response(
                200,
                json={"data": [_make_candidate_payload(file_id=9, hearing_impaired=True)]},
            )
        raise AssertionError(f"Unexpected URL: {request.url}")

    client = OpenSubtitlesClient(cfg, client=httpx.Client(transport=httpx.MockTransport(handler)))
    resolved_hash, ranked = client.search(
        Path("Alien.1979.mkv"),
        language="es",
        moviehash="0123456789abcdef",
    )
    assert resolved_hash == "0123456789abcdef"
    assert len(ranked) == 1


def test_parse_media_query_episode_title_and_ranges() -> None:
    q_sb = parse_media_query(Path("SpongeBob SquarePants - 1x10 - Pizza Delivery.mp4"))
    assert q_sb.is_tv is True
    assert q_sb.season == 1
    assert q_sb.episode == 10
    assert q_sb.episode_end is None
    assert q_sb.episode_title == "Pizza Delivery"

    q_seg = parse_media_query(
        Path("Spongebob Squarepants S03e18 - Krusty Krab Training Video-10.mp4")
    )
    assert q_seg.season == 3
    assert q_seg.episode == 18
    assert q_seg.episode_title == "Krusty Krab Training Video"

    q_multi = parse_media_query(
        Path("Beavis and Butt-Head - S08E07-E08 - Supersize Me & Bathroom Break.avi")
    )
    assert q_multi.season == 8
    assert q_multi.episode == 7
    assert q_multi.episode_end == 8
    assert q_multi.episode_title == "Supersize Me & Bathroom Break"

    q_usher = parse_media_query(
        Path("The.Fall.of.the.House.of.Usher.S01E05.2023.1080p.WEBRo.HDR10.mkv")
    )
    assert q_usher.title == "The Fall of the House of Usher"
    assert q_usher.season == 1
    assert q_usher.episode == 5
    assert q_usher.episode_title == ""

    q_arslan = parse_media_query(Path("[HorribleSubs] Arslan Senki - 01 [1080p].mkv"))
    assert q_arslan.title == "Arslan Senki"
    assert q_arslan.episode == 1
    assert q_arslan.episode_title == ""


def test_score_candidate_fuzzy_episode_title_and_se_conflict() -> None:
    # 1. Clear episode-title contradictions drop below min_candidate_score (25.0)
    q_pizza = parse_media_query(Path("SpongeBob SquarePants - 1x10 - Pizza Delivery.mp4"))
    cand_wrong_ep_title = score_candidate(
        _make_candidate_payload(
            file_id=1,
            release="S01E10 - Culture Shock_F.U.N.1080p WEB-DL",
            title="Pizza Delivery",
            movie_name="SpongeBob SquarePants",
            season_number=1,
            episode_number=10,
            download_count=28_000,
        ),
        q_pizza,
    )
    assert cand_wrong_ep_title is not None
    assert cand_wrong_ep_title.score < 25.0

    # 2. Release S/E conflict (S02.E02 inside S02E15 listing) + different episode title
    q_beavis = parse_media_query(
        Path("Beavis and Butt-Head - S02E15 - The Butt-Head Experience.m4v")
    )
    cand_wrong_se = score_candidate(
        _make_candidate_payload(
            file_id=2,
            release="Beavis.And.Butt-Head.S02.E02.Good.Credit.KingTurd.V2.DVDRIP",
            title="The Butt-Head Experience",
            movie_name="Beavis and Butt-Head",
            season_number=2,
            episode_number=15,
            download_count=4_700,
        ),
        q_beavis,
    )
    assert cand_wrong_se is not None
    assert cand_wrong_se.score < 25.0

    # 3. Multi-episode query rejects mismatching segment title
    q_multi = parse_media_query(
        Path("Beavis and Butt-Head - S08E07-E08 - Supersize Me & Bathroom Break.avi")
    )
    cand_wrong_multi = score_candidate(
        _make_candidate_payload(
            file_id=3,
            release="Beavis.and.Butt-Head.S08E07.Doomsday.Dumb.Design.FS.HDTV.XviD-FQM",
            title="Supersize Me",
            movie_name="Beavis and Butt-Head",
            season_number=8,
            episode_number=7,
            download_count=2_100,
        ),
        q_multi,
    )
    assert cand_wrong_multi is not None
    assert cand_wrong_multi.score < 25.0

    # 4. Partial paired-title & typos pass comfortably; borderline stays neutral
    cand_partial = score_candidate(
        _make_candidate_payload(
            file_id=4,
            release="Beavis.and.Butt-Head.S08E07.Supersize.Me.HDTV",
            title="Supersize Me",
            movie_name="Beavis and Butt-Head",
            season_number=8,
            episode_number=7,
            download_count=100,
        ),
        q_multi,
    )
    assert cand_partial is not None
    assert cand_partial.score > 75.0

    cand_typo = score_candidate(
        _make_candidate_payload(
            file_id=5,
            release="SpongeBob.S01E10.Piza.Delivry.WEB-DL",
            title="Pizza Delivery",
            movie_name="SpongeBob SquarePants",
            season_number=1,
            episode_number=10,
            download_count=100,
        ),
        q_pizza,
    )
    assert cand_typo is not None
    assert cand_typo.score > 75.0

    q_border = parse_media_query(Path("Show.S01E01.Lost.Space.mkv"))
    cand_borderline = score_candidate(
        _make_candidate_payload(
            file_id=6,
            release="Show.S01E01.Lost.Orbiting.Satellite.WEB-DL",
            title="Lost Space",
            movie_name="Show",
            season_number=1,
            episode_number=1,
            download_count=0,
            from_trusted=False,
            hearing_impaired=True,
        ),
        q_border,
        prefer_non_sdh=False,
        episode_title_min_similarity=0.35,
    )
    # 0.50 similarity sits in neutral [0.35, 0.55): title(30) + S/E(20) = 50.0
    assert cand_borderline is not None
    assert cand_borderline.score == pytest.approx(50.0)

    # 5. Hash match bypasses release title/SE penalties
    cand_hashed = score_candidate(
        _make_candidate_payload(
            file_id=7,
            release="S01E10 - Culture Shock_F.U.N.1080p",
            title="Pizza Delivery",
            movie_name="SpongeBob SquarePants",
            season_number=1,
            episode_number=10,
            moviehash_match=True,
        ),
        q_pizza,
    )
    assert cand_hashed is not None
    assert cand_hashed.score > 100.0

