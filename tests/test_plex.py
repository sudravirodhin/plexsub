"""Hermetic unit tests for plexsub.plex."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from plexsub.config import Config, PlexConfig, SubtitlesConfig
from plexsub.plex import _ISO_639_GROUPS, PlexClient, normalize_language


def _make_stream(
    *,
    language_code: str | None = None,
    language_tag: str | None = None,
    language: str | None = None,
    forced: object = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        languageCode=language_code,
        languageTag=language_tag,
        language=language,
        forced=forced,
    )


def _make_part(
    file_path: str,
    *,
    size: int | None = 2048,
    audio_streams: list[object] | None = None,
    subtitle_streams: list[object] | None = None,
) -> SimpleNamespace:
    audio = audio_streams or []
    subs = subtitle_streams or []
    return SimpleNamespace(
        file=file_path,
        size=size,
        audioStreams=lambda: list(audio),
        subtitleStreams=lambda: list(subs),
    )


def _make_video_item(
    *,
    rating_key: int | str = 101,
    item_type: str = "movie",
    title: str = "Example Movie",
    library_title: str = "Movies",
    added_at: datetime | int | None = None,
    file_path: str = "/data/movies/Example.mkv",
    size: int | None = 2048,
    audio_streams: list[object] | None = None,
    subtitle_streams: list[object] | None = None,
    has_media: bool = True,
) -> SimpleNamespace:
    media = (
        [
            SimpleNamespace(
                parts=[
                    _make_part(
                        file_path,
                        size=size,
                        audio_streams=audio_streams,
                        subtitle_streams=subtitle_streams,
                    )
                ]
            )
        ]
        if has_media
        else []
    )
    return SimpleNamespace(
        ratingKey=rating_key,
        type=item_type,
        title=title,
        librarySectionTitle=library_title,
        addedAt=added_at
        if added_at is not None
        else datetime(2024, 1, 15, 12, 0, tzinfo=UTC),
        media=media,
        refresh=MagicMock(),
    )


class TestLazyServer:
    def test_init_and_offline_methods_do_not_connect(
        self, sample_config: Config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ctor = MagicMock()
        monkeypatch.setattr("plexsub.plex.PlexServer", ctor)

        client = PlexClient(sample_config)
        mapped = client.map_path("/data/movies/Film.mkv")
        sidecar = client.check_sidecar_exists(tmp_path / "Film.mkv")

        assert mapped == tmp_path / "movies" / "Film.mkv"
        assert sidecar is None
        ctor.assert_not_called()

    def test_server_constructed_lazily_once(
        self, sample_config: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_server = MagicMock()
        ctor = MagicMock(return_value=fake_server)
        monkeypatch.setattr("plexsub.plex.PlexServer", ctor)

        client = PlexClient(sample_config)
        client.refresh_item("101")
        client.refresh_item("102")

        ctor.assert_called_once_with(sample_config.plex.url, sample_config.plex.token)
        assert fake_server.fetchItem.call_count == 2

    def test_injected_server_skips_constructor(
        self, sample_config: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ctor = MagicMock()
        monkeypatch.setattr("plexsub.plex.PlexServer", ctor)
        fake_server = MagicMock()

        client = PlexClient(sample_config, server=fake_server)
        assert client.server is fake_server
        ctor.assert_not_called()


class TestMapPath:
    def test_longest_prefix_wins_and_respects_segment_boundary(
        self, tmp_path: Path
    ) -> None:
        config = Config(
            plex=PlexConfig(
                path_map={
                    "/data/tv": str(tmp_path / "tv"),
                    "/data/tv/anime/": str(tmp_path / "anime"),
                }
            )
        )
        client = PlexClient(config, server=MagicMock())

        assert (
            client.map_path("/data/tv/anime/Show/S01E01.mkv")
            == tmp_path / "anime" / "Show" / "S01E01.mkv"
        )
        assert (
            client.map_path("/data/tv/Drama/S01E01.mkv")
            == tmp_path / "tv" / "Drama" / "S01E01.mkv"
        )
        # Segment boundary: /data/tv must NOT match /data/tv2/...
        assert client.map_path("/data/tv2/Show/S01E01.mkv") == Path(
            "/data/tv2/Show/S01E01.mkv"
        )

    def test_windows_to_posix_and_case_insensitive_drive(self) -> None:
        config = Config(
            plex=PlexConfig(
                path_map={
                    r"Z:\Media\Movies": "/mnt/movies",
                }
            )
        )
        client = PlexClient(config, server=MagicMock())

        mapped = client.map_path(r"z:\media\movies\SubDir\Film.mkv")
        assert mapped == Path("/mnt/movies/SubDir/Film.mkv")

    def test_posix_to_windows_separators_and_duplicate_slashes(self) -> None:
        config = Config(
            plex=PlexConfig(
                path_map={
                    "/data/movies": r"D:\Media\Movies",
                }
            )
        )
        client = PlexClient(config, server=MagicMock())

        mapped = client.map_path("/data/movies//Action//Film.mkv")
        assert mapped == Path(r"D:\Media\Movies").joinpath("Action", "Film.mkv")

    def test_root_prefix_and_exact_dir_match_and_unmapped(
        self, tmp_path: Path
    ) -> None:
        config = Config(
            plex=PlexConfig(
                path_map={
                    "/": str(tmp_path / "root"),
                    "/data/movies": str(tmp_path / "movies"),
                }
            )
        )
        client = PlexClient(config, server=MagicMock())

        assert client.map_path("/data/movies") == tmp_path / "movies"
        assert (
            client.map_path("/other/Film.mkv")
            == tmp_path / "root" / "other" / "Film.mkv"
        )

        empty_client = PlexClient(Config(), server=MagicMock())
        assert empty_client.map_path("/unmapped/Film.mkv") == Path(
            "/unmapped/Film.mkv"
        )

    def test_windows_drive_root_prefix(self) -> None:
        config = Config(plex=PlexConfig(path_map={r"C:\ ": "/mnt/c"}))
        # Also test exact C:\ without trailing space
        config_root = Config(plex=PlexConfig(path_map={"C:\\": "/mnt/c"}))
        client = PlexClient(config_root, server=MagicMock())
        assert client.map_path(r"C:\Movies\Film.mkv") == Path("/mnt/c/Movies/Film.mkv")
        assert PlexClient(config, server=MagicMock()).map_path("/x") == Path("/x")


class TestLanguageAndStreams:
    def test_iso_639_groups_have_no_duplicate_codes(self) -> None:
        seen: dict[str, str] = {}
        for group in _ISO_639_GROUPS:
            for code in group:
                assert code not in seen, f"Duplicate ISO code {code!r}"
                seen[code] = group[0]

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("en", "eng"),
            ("es", "spa"),
            ("fr", "fre"),
            ("fr", "fra"),
            ("fre", "fra"),
            ("ja", "jpn"),
            ("de", "ger"),
            ("de", "deu"),
            ("ger", "deu"),
            ("zh", "chi"),
            ("zh", "zho"),
            ("en-US", "eng"),
            ("pt_BR", "por"),
            ("English", "eng"),
        ],
    )
    def test_normalize_language_equivalences(self, a: str, b: str) -> None:
        assert normalize_language(a) == normalize_language(b)

    def test_has_embedded_target_sub_matches_and_respects_forced(self) -> None:
        config = Config(
            subtitles=SubtitlesConfig(language="fr", ignore_forced_embedded=True)
        )
        client = PlexClient(config, server=MagicMock())

        part_forced_only = _make_part(
            "/data/movies/Film.mkv",
            subtitle_streams=[
                _make_stream(language_code="fra", forced=True),
                _make_stream(language_code="fre", forced="1"),
                _make_stream(language_code="eng", forced=False),
            ],
        )
        assert client.has_embedded_target_sub(part_forced_only) is False

        part_forced_str_false = _make_part(
            "/data/movies/Film.mkv",
            subtitle_streams=[
                _make_stream(language_code="fre", forced="0"),
            ],
        )
        assert client.has_embedded_target_sub(part_forced_str_false) is True

        part_forced_and_full = _make_part(
            "/data/movies/Film.mkv",
            subtitle_streams=[
                _make_stream(language_code="fre", forced=True),
                _make_stream(language_tag="fr-CA", forced=False),
            ],
        )
        assert client.has_embedded_target_sub(part_forced_and_full) is True

        # With ignore_forced_embedded=False, forced stream counts
        config_include_forced = Config(
            subtitles=SubtitlesConfig(language="fr", ignore_forced_embedded=False)
        )
        assert (
            PlexClient(config_include_forced, server=MagicMock()).has_embedded_target_sub(
                part_forced_only
            )
            is True
        )

    def test_has_embedded_target_sub_handles_magicmock_without_forced(self) -> None:
        client = PlexClient(
            Config(subtitles=SubtitlesConfig(language="en", ignore_forced_embedded=True)),
            server=MagicMock(),
        )
        mock_stream = MagicMock(languageCode="eng", languageTag=None, language=None)
        del mock_stream.forced
        part = _make_part("/data/movies/Film.mkv", subtitle_streams=[mock_stream])
        assert client.has_embedded_target_sub(part) is True

    def test_audio_stream_index_matching_and_fallback(self) -> None:
        config = Config(subtitles=SubtitlesConfig(language="de"))
        client = PlexClient(config, server=MagicMock())

        part_match = _make_part(
            "/data/movies/Film.mkv",
            audio_streams=[
                _make_stream(language_code="jpn"),
                _make_stream(language_code="ger"),
                _make_stream(language_code="deu"),
            ],
        )
        assert client.audio_stream_index(part_match) == 1

        part_no_match = _make_part(
            "/data/movies/Film.mkv",
            audio_streams=[
                _make_stream(language_code="jpn"),
                _make_stream(language_code="eng"),
            ],
        )
        assert client.audio_stream_index(part_no_match) == 0

        part_empty = _make_part("/data/movies/Film.mkv", audio_streams=[])
        assert client.audio_stream_index(part_empty) == 0


class TestCheckSidecarExists:
    def test_detects_sidecars_with_dotted_filename_and_priority_order(
        self, tmp_path: Path
    ) -> None:
        media_path = tmp_path / "Movie.2024.1080p.BluRay.mkv"
        media_path.write_bytes(b"video")

        client = PlexClient(
            Config(
                subtitles=SubtitlesConfig(
                    language="en", naming_suffix="{lang}.sdh.srt"
                )
            ),
            server=MagicMock(),
        )

        # None initially
        assert client.check_sidecar_exists(media_path) is None

        # Unrelated language ignored
        (tmp_path / "Movie.2024.1080p.BluRay.fr.srt").write_text("1\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) is None

        # Directory named like sidecar is ignored
        (tmp_path / "Movie.2024.1080p.BluRay.srt").mkdir()
        assert client.check_sidecar_exists(media_path) is None

        # Bare .srt matches
        default_srt = tmp_path / "Movie.2024.1080p.BluRay.en.default.srt"
        default_srt.write_text("default\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) == default_srt

        # Standard <lang>.srt beats <lang>.default.srt
        lang_srt = tmp_path / "Movie.2024.1080p.BluRay.en.srt"
        lang_srt.write_text("lang\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) == lang_srt

        # Custom naming_suffix beats <lang>.srt
        custom_srt = tmp_path / "Movie.2024.1080p.BluRay.en.sdh.srt"
        custom_srt.write_text("sdh\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) == custom_srt

    def test_explicit_language_and_leading_dot_suffix(self, tmp_path: Path) -> None:
        media_path = tmp_path / "Episode.S01E01.mkv"
        expected = tmp_path / "Episode.S01E01.ja.forced.srt"
        expected.write_text("ja\n", encoding="utf-8")

        client = PlexClient(Config(), server=MagicMock())
        assert (
            client.check_sidecar_exists(
                media_path, language="ja", naming_suffix=".{lang}.forced.srt"
            )
            == expected
        )
        assert (tmp_path / "Episode.S01E01.srt").exists() is False

    def test_detects_bcp47_and_iso3_variants_while_skipping_other_langs_and_forced(
        self, tmp_path: Path
    ) -> None:
        media_path = tmp_path / "Show.S01E01.mkv"
        media_path.write_bytes(b"video")

        # Non-English tracks should not match
        for suffix in ("da.srt", "da-DK.srt", "fi.srt", "sv-SE.srt"):
            (tmp_path / f"Show.S01E01.{suffix}").write_text("1\n", encoding="utf-8")

        client = PlexClient(Config(subtitles=SubtitlesConfig(language="en")), server=MagicMock())
        assert client.check_sidecar_exists(media_path) is None

        # Forced English is skipped when ignore_forced_embedded=True
        forced = tmp_path / "Show.S01E01.en.forced.srt"
        forced.write_text("forced\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) is None

        # BCP-47 variant like .en-US.srt matches
        us_srt = tmp_path / "Show.S01E01.en-US.srt"
        us_srt.write_text("us\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) == us_srt

        # ISO 639-2 .eng.srt also matches if .en-US.srt is absent
        us_srt.unlink()
        eng_srt = tmp_path / "Show.S01E01.eng.srt"
        eng_srt.write_text("eng\n", encoding="utf-8")
        assert client.check_sidecar_exists(media_path) == eng_srt


class TestLibraryAndRatingKey:
    def test_iter_library_items_movies_and_added_after_and_stat(
        self, sample_config: Config, tmp_path: Path
    ) -> None:
        local_movie = tmp_path / "movies" / "Inception.mkv"
        local_movie.parent.mkdir(parents=True, exist_ok=True)
        local_movie.write_bytes(b"123456")

        older = _make_video_item(
            rating_key=10,
            title="Old Movie",
            added_at=datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            file_path="/data/movies/Old.mkv",
            size=999,
        )
        newer = _make_video_item(
            rating_key=11,
            title="Inception",
            added_at=datetime(2024, 1, 2, 0, 0, tzinfo=UTC),
            file_path="/data/movies/Inception.mkv",
            size=None,
            audio_streams=[
                _make_stream(language_code="jpn"),
                _make_stream(language_code="eng"),
            ],
            subtitle_streams=[_make_stream(language_code="eng", forced=False)],
        )
        no_media = _make_video_item(rating_key=12, title="Broken", has_media=False)

        movie_section = SimpleNamespace(
            type="movie",
            all=lambda: [older, newer, no_media],
        )
        server = MagicMock()
        server.library.section.return_value = movie_section

        client = PlexClient(sample_config, server=server)
        cutoff = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp())
        items = client.iter_library_items("Movies", added_after=cutoff)

        assert len(items) == 1
        item = items[0]
        assert item.rating_key == "11"
        assert item.library_name == "Movies"
        assert item.media_type == "movie"
        assert item.title == "Inception"
        assert item.plex_file_path == "/data/movies/Inception.mkv"
        assert item.local_file_path == local_movie
        assert item.file_size == 6  # fallback to local stat when part.size is None
        assert item.file_mtime == int(local_movie.stat().st_mtime)
        assert item.added_at == int(datetime(2024, 1, 2, 0, 0, tzinfo=UTC).timestamp())
        assert item.audio_stream_index == 1
        assert item.has_embedded_target_sub is True

    def test_iter_library_items_shows_and_unsupported_section(
        self, sample_config: Config, tmp_path: Path
    ) -> None:
        ep1 = _make_video_item(
            rating_key=201,
            item_type="episode",
            title="Pilot",
            library_title="TV Shows",
            file_path="/data/tv/Show/S01E01.mkv",
            size=4096,
        )
        show_section = SimpleNamespace(
            type="show",
            searchEpisodes=lambda: [ep1],
        )
        music_section = SimpleNamespace(type="artist", all=list)

        server = MagicMock()
        server.library.section.side_effect = lambda name: (
            show_section if name == "TV Shows" else music_section
        )
        client = PlexClient(sample_config, server=server)

        tv_items = client.iter_library_items("TV Shows")
        assert len(tv_items) == 1
        assert tv_items[0].media_type == "episode"
        assert tv_items[0].local_file_path == tmp_path / "tv" / "Show" / "S01E01.mkv"
        assert tv_items[0].file_size == 4096
        assert tv_items[0].file_mtime == 0

        assert client.iter_library_items("Music") == []

    def test_iter_library_items_show_fallback_to_show_episodes(
        self, sample_config: Config
    ) -> None:
        ep = _make_video_item(
            rating_key=301,
            item_type="episode",
            title="Ep1",
            file_path="/data/tv/Show/Ep1.mkv",
        )
        show = SimpleNamespace(episodes=lambda: [ep])
        show_section = SimpleNamespace(type="show", all=lambda: [show])

        server = MagicMock()
        server.library.section.return_value = show_section
        client = PlexClient(sample_config, server=server)

        items = client.iter_library_items("TV Shows")
        assert [i.rating_key for i in items] == ["301"]

    def test_resolve_rating_key_movie_episode_show_season_unsupported(
        self, sample_config: Config
    ) -> None:
        movie = _make_video_item(
            rating_key=101,
            item_type="movie",
            library_title="Movies",
            file_path="/data/movies/Film.mkv",
        )
        ep1 = _make_video_item(
            rating_key=201,
            item_type="episode",
            title="E01",
            library_title="TV Shows",
            file_path="/data/tv/Show/E01.mkv",
        )
        ep2 = _make_video_item(
            rating_key=202,
            item_type="episode",
            title="E02",
            library_title="TV Shows",
            file_path="/data/tv/Show/E02.mkv",
        )
        ep2.librarySectionTitle = None  # falls back to parent container librarySectionTitle
        season = SimpleNamespace(
            type="season",
            librarySectionTitle="TV Shows",
            episodes=lambda: [ep2],
        )
        show = SimpleNamespace(
            type="show",
            librarySectionTitle="TV Shows",
            episodes=lambda: [ep1, ep2],
        )
        artist = SimpleNamespace(type="artist")

        objects: dict[int, object] = {
            101: movie,
            201: ep1,
            300: show,
            301: season,
            400: artist,
            404: None,
        }
        server = MagicMock()
        server.fetchItem.side_effect = lambda key: objects[key]

        client = PlexClient(sample_config, server=server)

        assert [i.rating_key for i in client.resolve_rating_key("101")] == ["101"]
        server.fetchItem.assert_called_with(101)

        assert [i.rating_key for i in client.resolve_rating_key("201")] == ["201"]
        assert [i.rating_key for i in client.resolve_rating_key("300")] == ["201", "202"]
        season_items = client.resolve_rating_key("301")
        assert [i.rating_key for i in season_items] == ["202"]
        assert season_items[0].library_name == "TV Shows"
        assert client.resolve_rating_key("400") == []
        assert client.resolve_rating_key("404") == []

        with pytest.raises(ValueError):
            client.resolve_rating_key("not-an-int")

    def test_refresh_item_calls_fetch_and_refresh(
        self, sample_config: Config
    ) -> None:
        item = MagicMock()
        server = MagicMock()
        server.fetchItem.return_value = item

        client = PlexClient(sample_config, server=server)
        client.refresh_item("555")

        server.fetchItem.assert_called_once_with(555)
        item.refresh.assert_called_once_with()
