"""Optional batched Ollama subtitle post-processing with strict fallback."""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any

import httpx

from plexsub.config import Config
from plexsub.models import SubtitleCue
from plexsub.transcribe import split_long_cues

logger = logging.getLogger(__name__)

_KNOWN_LIST_KEYS = (
    "cues",
    "subtitles",
    "items",
    "results",
    "segments",
    "data",
    "translations",
)


def _build_system_prompt(config: Config) -> str:
    """Construct the system prompt for cleanup or translation mode."""
    if config.ollama.mode == "translate":
        max_chars = config.subtitles.max_line_chars
        max_lines = config.subtitles.max_lines
        budget = max_chars * max_lines
        task_desc = (
            f"Translate every subtitle cue's text into {config.ollama.target_language}. "
            "Keep the translation concise and natural for on-screen subtitles, "
            f"targeting at most {max_lines} lines of {max_chars} characters "
            f"(~{budget} characters max per cue) by condensing verbose phrasing from "
            "dense source languages without losing meaning."
        )
    else:
        task_desc = (
            f"Clean up punctuation, capitalization, and obvious speech-to-text typos in "
            f"{config.subtitles.language} without changing meaning or omitting words."
        )

    return (
        f"{task_desc} "
        "You will receive a JSON array of objects with integer 'id' and string 'text'. "
        "Return ONLY a JSON object of the form "
        '{"cues": [{"id": <int>, "text": "<string>"}, ...]} '
        "containing the exact same integer ids, one entry per input cue, with non-empty "
        "string text."
    )


def _unwrap_cue_list(parsed: Any) -> list[Any]:
    """Extract the cue list from either a raw JSON list or a wrapper JSON object."""
    if isinstance(parsed, list):
        return parsed

    if isinstance(parsed, dict):
        if len(parsed) == 1:
            only_value = next(iter(parsed.values()))
            if isinstance(only_value, list):
                return only_value
            raise ValueError("Ollama JSON object wrapper value is not a list")

        for key in _KNOWN_LIST_KEYS:
            value = parsed.get(key)
            if isinstance(value, list):
                return value

    raise ValueError("Ollama JSON response is neither a list nor a valid wrapper dict")


def _validate_batch_response(parsed: Any, batch: list[SubtitleCue]) -> list[SubtitleCue]:
    """Validate Ollama JSON output and map texts back onto original cue timings."""
    items = _unwrap_cue_list(parsed)
    if len(items) != len(batch):
        raise ValueError(
            f"Cue count mismatch from Ollama: expected {len(batch)}, got {len(items)}"
        )

    expected_ids = {cue.index for cue in batch}
    text_by_id: dict[int, str] = {}

    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Ollama cue entry must be a JSON object")

        raw_id = item.get("id")
        if not isinstance(raw_id, int) or isinstance(raw_id, bool):
            raise ValueError(f"Invalid cue id from Ollama: {raw_id!r}")
        if raw_id not in expected_ids:
            raise ValueError(f"Unexpected cue id from Ollama: {raw_id}")
        if raw_id in text_by_id:
            raise ValueError(f"Duplicate cue id from Ollama: {raw_id}")

        raw_text = item.get("text")
        if not isinstance(raw_text, str):
            raise ValueError(f"Non-string cue text from Ollama for id {raw_id}")
        cleaned_text = raw_text.strip()
        if not cleaned_text:
            raise ValueError(f"Empty cue text from Ollama for id {raw_id}")

        text_by_id[raw_id] = cleaned_text

    if set(text_by_id.keys()) != expected_ids:
        raise ValueError("Returned cue IDs do not match batch IDs")

    return [
        SubtitleCue(
            index=cue.index,
            start_sec=cue.start_sec,
            end_sec=cue.end_sec,
            text=text_by_id[cue.index],
        )
        for cue in batch
    ]


def _extract_assistant_json(response_data: Any) -> Any:
    """Parse the assistant message content JSON from an Ollama /api/chat payload."""
    if not isinstance(response_data, dict):
        raise ValueError("Ollama response body must be a JSON object")

    message = response_data.get("message")
    if not isinstance(message, dict):
        raise ValueError("Ollama response missing 'message' object")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama response missing non-empty message 'content'")

    return json.loads(content)


class OllamaPostProcessor:
    """Batched Ollama post-processor with per-batch fallback to raw Whisper cues."""

    def __init__(self, config: Config, client: httpx.Client | None = None) -> None:
        self._config = config
        self._client = client

    def _process_batch(
        self,
        client: httpx.Client,
        endpoint: str,
        system_prompt: str,
        batch: list[SubtitleCue],
    ) -> list[SubtitleCue]:
        user_payload = [{"id": cue.index, "text": cue.text} for cue in batch]
        request_body = {
            "model": self._config.ollama.model,
            "stream": False,
            "format": "json",
            "think": self._config.ollama.think,
            "options": {"temperature": self._config.ollama.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        response = client.post(
            endpoint,
            json=request_body,
            timeout=self._config.ollama.timeout_sec,
        )
        response.raise_for_status()
        parsed_content = _extract_assistant_json(response.json())
        return _validate_batch_response(parsed_content, batch)

    def process(self, cues: list[SubtitleCue]) -> list[SubtitleCue]:
        """Post-process subtitle cues via Ollama, falling back per batch on error."""
        if not self._config.ollama.enabled or not cues:
            return cues

        endpoint = f"{self._config.ollama.url.rstrip('/')}/api/chat"
        system_prompt = _build_system_prompt(self._config)
        batch_size = self._config.ollama.batch_cues
        results: list[SubtitleCue] = []

        client_ctx: contextlib.AbstractContextManager[httpx.Client] = (
            contextlib.nullcontext(self._client)
            if self._client is not None
            else httpx.Client(timeout=self._config.ollama.timeout_sec)
        )
        with client_ctx as client:
            for offset in range(0, len(cues), batch_size):
                batch = cues[offset : offset + batch_size]
                results.extend(
                    self._process_batch_with_fallback(
                        client, endpoint, system_prompt, batch
                    )
                )
        if self._config.ollama.mode == "translate":
            return split_long_cues(
                results,
                max_chars=self._config.subtitles.max_line_chars,
                max_lines=self._config.subtitles.max_lines,
            )
        return results

    def _process_batch_with_fallback(
        self,
        client: httpx.Client,
        endpoint: str,
        system_prompt: str,
        batch: list[SubtitleCue],
    ) -> list[SubtitleCue]:
        try:
            return self._process_batch(client, endpoint, system_prompt, batch)
        except httpx.HTTPError as exc:
            logger.warning(
                "Ollama post-processing failed for batch starting at cue %d; "
                "falling back to raw cues: %s",
                batch[0].index,
                exc,
            )
            return batch
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            if len(batch) > 1:
                mid = len(batch) // 2
                logger.warning(
                    "Ollama response invalid for %d-cue batch starting at cue %d (%s); "
                    "retrying bisected halves (%d + %d)",
                    len(batch),
                    batch[0].index,
                    exc,
                    mid,
                    len(batch) - mid,
                )
                left = self._process_batch_with_fallback(
                    client, endpoint, system_prompt, batch[:mid]
                )
                right = self._process_batch_with_fallback(
                    client, endpoint, system_prompt, batch[mid:]
                )
                return [*left, *right]
            logger.warning(
                "Ollama post-processing failed for batch starting at cue %d; "
                "falling back to raw cues: %s",
                batch[0].index,
                exc,
            )
            return batch


__all__ = ["OllamaPostProcessor"]
