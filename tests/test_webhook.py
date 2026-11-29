"""Hermetic unit tests for the FastAPI Plex webhook server."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from plexsub.config import Config
from plexsub.webhook import create_app


def _make_payload(
    *,
    event: str = "library.new",
    library_title: Any = "Movies",
    rating_key: Any = "12345",
) -> str:
    return json.dumps(
        {
            "event": event,
            "Metadata": {
                "librarySectionTitle": library_title,
                "ratingKey": rating_key,
            },
        }
    )


def test_health_endpoint(sample_config: Config) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert calls == []


def test_health_endpoint_does_not_require_webhook_token(sample_config: Config) -> None:
    cfg = sample_config.model_copy(
        update={"webhook": sample_config.webhook.model_copy(update={"secret_query_key": "secret"})}
    )
    app = create_app(cfg, lambda _rk, _lib: None)
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_webhook_accepts_library_new_and_schedules_callback(
    sample_config: Config,
) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post(
        "/webhook/plex",
        data={"payload": _make_payload(library_title="Movies", rating_key="4567")},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "accepted", "rating_key": "4567"}
    assert calls == [("4567", "Movies")]


def test_webhook_coerces_int_rating_key_and_ignores_thumb_upload(
    sample_config: Config,
) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post(
        "/webhook/plex",
        data={"payload": _make_payload(library_title="TV Shows", rating_key=98765)},
        files={"thumb": ("thumb.jpg", b"\xff\xd8\xff\xe0", "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "accepted", "rating_key": "98765"}
    assert calls == [("98765", "TV Shows")]


def test_webhook_token_validation(sample_config: Config) -> None:
    cfg = sample_config.model_copy(
        update={
            "webhook": sample_config.webhook.model_copy(
                update={"secret_query_key": "super-secret"}
            )
        }
    )
    calls: list[tuple[str, str]] = []
    app = create_app(cfg, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)
    valid_payload = _make_payload()

    missing_token = client.post("/webhook/plex", data={"payload": valid_payload})
    assert missing_token.status_code == 403

    wrong_token = client.post(
        "/webhook/plex?token=wrong", data={"payload": valid_payload}
    )
    assert wrong_token.status_code == 403

    empty_token = client.post("/webhook/plex?token=", data={"payload": valid_payload})
    assert empty_token.status_code == 403

    non_ascii_token = client.post(
        "/webhook/plex?token=secr%C3%ABt", data={"payload": valid_payload}
    )
    assert non_ascii_token.status_code == 403

    wrong_token_no_payload = client.post("/webhook/plex?token=wrong")
    assert wrong_token_no_payload.status_code == 403

    assert calls == []

    ok = client.post(
        "/webhook/plex?token=super-secret", data={"payload": valid_payload}
    )
    assert ok.status_code == 200
    assert ok.json() == {"status": "accepted", "rating_key": "12345"}
    assert calls == [("12345", "Movies")]


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {},
        {"data": {"other": "value"}},
        {"data": {"payload": ""}},
        {"data": {"payload": "{not-valid-json"}},
        {"data": {"payload": "[1, 2, 3]"}},
        {"data": {"payload": '"just-a-string"'}},
        {"data": {"payload": "42"}},
        {"data": {"payload": "null"}},
        {"json": {"event": "library.new"}},
    ],
)
def test_webhook_returns_400_for_missing_or_invalid_payload(
    sample_config: Config,
    request_kwargs: dict[str, Any],
) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post("/webhook/plex", **request_kwargs)

    assert response.status_code == 400
    assert calls == []


def test_webhook_ignores_token_when_secret_unset(sample_config: Config) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post(
        "/webhook/plex?token=unused",
        data={"payload": _make_payload(library_title="Movies", rating_key="77")},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "accepted", "rating_key": "77"}
    assert calls == [("77", "Movies")]


def test_webhook_ignores_all_when_libraries_empty(sample_config: Config) -> None:
    cfg = sample_config.model_copy(
        update={"plex": sample_config.plex.model_copy(update={"libraries": []})}
    )
    calls: list[tuple[str, str]] = []
    app = create_app(cfg, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post(
        "/webhook/plex",
        data={"payload": _make_payload(library_title="Movies", rating_key="4567")},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}
    assert calls == []


@pytest.mark.parametrize(
    "raw_data",
    [
        {
            "event": "media.play",
            "Metadata": {"librarySectionTitle": "Movies", "ratingKey": "1"},
        },
        {
            "event": "library.on.deck",
            "Metadata": {"librarySectionTitle": "Movies", "ratingKey": "1"},
        },
        {"Metadata": {"librarySectionTitle": "Movies", "ratingKey": "1"}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Music", "ratingKey": "1"}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": None, "ratingKey": "1"}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": 123, "ratingKey": "1"}},
        {"event": "library.new", "Metadata": {"ratingKey": "1"}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies"}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies", "ratingKey": None}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies", "ratingKey": ""}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies", "ratingKey": "   "}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies", "ratingKey": True}},
        {"event": "library.new", "Metadata": {"librarySectionTitle": "Movies", "ratingKey": ["1"]}},
        {"event": "library.new", "Metadata": None},
        {"event": "library.new", "Metadata": ["invalid"]},
        {"event": "library.new"},
    ],
)
def test_webhook_ignores_non_matching_or_incomplete_events(
    sample_config: Config,
    raw_data: dict[str, Any],
) -> None:
    calls: list[tuple[str, str]] = []
    app = create_app(sample_config, lambda rk, lib: calls.append((rk, lib)))
    client = TestClient(app)

    response = client.post(
        "/webhook/plex",
        data={"payload": json.dumps(raw_data)},
    )

    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}
    assert calls == []
