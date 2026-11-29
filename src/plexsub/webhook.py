"""FastAPI webhook receiver for Plex Media Server library events."""

from __future__ import annotations

import hmac
import json
from collections.abc import Callable
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Query, status

from plexsub.config import Config


def _verify_token(provided: str | None, expected: str) -> None:
    """Validate optional webhook query token using constant-time comparison."""
    if not expected:
        return
    if provided is None or not hmac.compare_digest(
        provided.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing webhook token",
        )


def _parse_payload(raw_payload: str | None) -> dict[str, Any]:
    """Decode and validate the Plex multipart JSON payload."""
    if raw_payload is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing webhook payload",
        )
    try:
        parsed: Any = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON in webhook payload",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload must be a JSON object",
        )
    return parsed


def create_app(
    config: Config,
    on_new_rating_key: Callable[[str, str], None],
) -> FastAPI:
    """Create the FastAPI application handling Plex webhooks and health checks."""
    app = FastAPI(title="plexsub")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhook/plex")
    async def plex_webhook(
        background_tasks: BackgroundTasks,
        payload: str | None = Form(default=None),
        token: str | None = Query(default=None),
    ) -> dict[str, str]:
        _verify_token(token, config.webhook.secret_query_key)
        data = _parse_payload(payload)

        if data.get("event") != "library.new":
            return {"status": "ignored"}

        metadata = data.get("Metadata")
        if not isinstance(metadata, dict):
            return {"status": "ignored"}

        library_title = metadata.get("librarySectionTitle")
        rating_key = metadata.get("ratingKey")

        if (
            not isinstance(library_title, str)
            or library_title not in config.plex.libraries
        ):
            return {"status": "ignored"}

        if not isinstance(rating_key, str | int) or isinstance(rating_key, bool):
            return {"status": "ignored"}

        rating_key_str = str(rating_key)
        if not rating_key_str.strip():
            return {"status": "ignored"}

        background_tasks.add_task(on_new_rating_key, rating_key_str, library_title)
        return {"status": "accepted", "rating_key": rating_key_str}

    return app


__all__ = ["create_app"]
