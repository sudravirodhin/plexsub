"""Hermetic unit tests for plexsub.postprocess using httpx.MockTransport."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

import httpx
import pytest

from plexsub.config import Config, OllamaConfig
from plexsub.models import SubtitleCue
from plexsub.postprocess import OllamaPostProcessor, OllamaTranslationError


def _enabled_config(
    sample_config: Config,
    *,
    mode: Literal["cleanup", "translate", "auto"] = "cleanup",
    target_language: str = "en",
    batch_cues: int = 40,
    url: str = "http://127.0.0.1:11434/",
) -> Config:
    return sample_config.model_copy(
        update={
            "ollama": OllamaConfig(
                enabled=True,
                url=url,
                model="qwen2.5:14b",
                mode=mode,
                target_language=target_language,
                batch_cues=batch_cues,
                timeout_sec=15.0,
            )
        }
    )


def _chat_response(content: Any, status_code: int = 200) -> httpx.Response:
    if not isinstance(content, str):
        content = json.dumps(content)
    return httpx.Response(
        status_code,
        json={
            "model": "qwen2.5:14b",
            "message": {"role": "assistant", "content": content},
            "done": True,
        },
    )


def test_disabled_or_empty_cues_bypass_http(
    sample_config: Config,
    sample_cues: list[SubtitleCue],
) -> None:
    calls = 0

    def fail_transport(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("HTTP should not be called")

    with httpx.Client(transport=httpx.MockTransport(fail_transport)) as client:
        disabled_processor = OllamaPostProcessor(sample_config, client=client)
        assert disabled_processor.process(sample_cues) == sample_cues

        enabled_processor = OllamaPostProcessor(
            _enabled_config(sample_config),
            client=client,
        )
        assert enabled_processor.process([]) == []

    assert calls == 0


def test_process_cleanup_request_payload_and_response_variants(
    sample_config: Config,
    sample_cues: list[SubtitleCue],
) -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:11434/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        # Return out-of-order JSON list to verify ordering + timing preservation
        return _chat_response(
            [
                {"id": 2, "text": "  Testing subtitles!  "},
                {"id": 1, "text": "Hello, world."},
            ]
        )

    cfg = _enabled_config(sample_config)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(sample_cues)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["model"] == "qwen2.5:14b"
    assert req["stream"] is False
    assert req["format"] == "json"
    assert req["think"] is False
    assert req["options"] == {"temperature": 0.2}
    user_payload = json.loads(req["messages"][1]["content"])
    assert user_payload == [
        {"id": 1, "text": "Hello world."},
        {"id": 2, "text": "Testing subtitles."},
    ]

    assert result == [
        SubtitleCue(index=1, start_sec=0.5, end_sec=2.25, text="Hello, world."),
        SubtitleCue(index=2, start_sec=3.0, end_sec=5.5, text="Testing subtitles!"),
    ]


@pytest.mark.parametrize(
    "wrapped_payload",
    [
        {"custom_wrapper": [{"id": 1, "text": "One."}, {"id": 2, "text": "Two."}]},
        {
            "cues": [{"id": 1, "text": "One."}, {"id": 2, "text": "Two."}],
            "language": "es",
        },
    ],
)
def test_process_translate_and_dict_wrappers(
    sample_config: Config,
    sample_cues: list[SubtitleCue],
    wrapped_payload: dict[str, Any],
) -> None:
    seen_system_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_system_prompts.append(body["messages"][0]["content"])
        return _chat_response(wrapped_payload)

    cfg = _enabled_config(sample_config, mode="translate", target_language="Spanish")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(sample_cues)

    assert "Spanish" in seen_system_prompts[0]
    assert result == [
        SubtitleCue(index=1, start_sec=0.5, end_sec=2.25, text="One."),
        SubtitleCue(index=2, start_sec=3.0, end_sec=5.5, text="Two."),
    ]


def test_batch_chunking_and_partial_batch_fallback(
    sample_config: Config,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cues = [
        SubtitleCue(index=i, start_sec=float(i), end_sec=float(i) + 0.8, text=f"raw {i}")
        for i in range(1, 6)
    ]
    batch_inputs: list[list[int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in items]
        batch_inputs.append(ids)
        if ids == [3, 4]:
            return httpx.Response(503, text="service unavailable")
        return _chat_response(
            {"cues": [{"id": idx, "text": f"clean {idx}"} for idx in ids]}
        )

    cfg = _enabled_config(sample_config, batch_cues=2)
    caplog.set_level(logging.WARNING)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(cues)

    assert batch_inputs == [[1, 2], [3, 4], [5]]
    assert result == [
        SubtitleCue(index=1, start_sec=1.0, end_sec=1.8, text="clean 1"),
        SubtitleCue(index=2, start_sec=2.0, end_sec=2.8, text="clean 2"),
        SubtitleCue(index=3, start_sec=3.0, end_sec=3.8, text="raw 3"),
        SubtitleCue(index=4, start_sec=4.0, end_sec=4.8, text="raw 4"),
        SubtitleCue(index=5, start_sec=5.0, end_sec=5.8, text="clean 5"),
    ]
    assert "falling back to raw cues" in caplog.text


@pytest.mark.parametrize(
    "response_factory",
    [
        # HTTP 500
        lambda _req: httpx.Response(500, json={"error": "boom"}),
        # Timeout
        lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out", request=req)),
        # Invalid outer JSON
        lambda _req: httpx.Response(200, text="<html>bad gateway</html>"),
        # Missing message content
        lambda _req: httpx.Response(200, json={"message": {"role": "assistant"}}),
        # Invalid JSON inside message.content
        lambda _req: _chat_response("not-json-content"),
        # Dict not wrapping a list
        lambda _req: _chat_response({"id": 1, "text": "Not wrapped"}),
        # Bool id (Python bool subclasses int!)
        lambda _req: _chat_response(
            [{"id": True, "text": "Bool id"}, {"id": 2, "text": "Ok"}]
        ),
        # String id
        lambda _req: _chat_response(
            [{"id": "1", "text": "Str id"}, {"id": 2, "text": "Ok"}]
        ),
        # Float id
        lambda _req: _chat_response(
            [{"id": 1.0, "text": "Float id"}, {"id": 2, "text": "Ok"}]
        ),
        # Duplicate / missing id
        lambda _req: _chat_response(
            [{"id": 1, "text": "Dup"}, {"id": 1, "text": "Dup again"}]
        ),
        # Wrong id set
        lambda _req: _chat_response(
            [{"id": 1, "text": "Ok"}, {"id": 99, "text": "Wrong"}]
        ),
        # Empty / whitespace text
        lambda _req: _chat_response(
            [{"id": 1, "text": "   \n "}, {"id": 2, "text": "Ok"}]
        ),
        # Non-string text
        lambda _req: _chat_response(
            [{"id": 1, "text": 42}, {"id": 2, "text": "Ok"}]
        ),
    ],
)
def test_validation_and_transport_errors_fallback_to_raw(
    sample_config: Config,
    sample_cues: list[SubtitleCue],
    caplog: pytest.LogCaptureFixture,
    response_factory: Any,
) -> None:
    cfg = _enabled_config(sample_config)
    caplog.set_level(logging.WARNING)
    with httpx.Client(transport=httpx.MockTransport(response_factory)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(sample_cues)

    assert result == sample_cues
    assert "falling back to raw cues" in caplog.text


def test_process_creates_internal_client_when_none_provided(
    sample_config: Config,
    sample_cues: list[SubtitleCue],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _chat_response(
            [{"id": 1, "text": "Alpha."}, {"id": 2, "text": "Beta."}]
        )

    transport = httpx.MockTransport(handler)
    real_client_cls = httpx.Client
    created_timeouts: list[Any] = []

    def fake_client_factory(*, timeout: Any = None, **_kwargs: Any) -> httpx.Client:
        created_timeouts.append(timeout)
        return real_client_cls(transport=transport, timeout=timeout)

    monkeypatch.setattr(httpx, "Client", fake_client_factory)

    cfg = _enabled_config(sample_config)
    result = OllamaPostProcessor(cfg).process(sample_cues)
    assert created_timeouts == [15.0]
    assert [cue.text for cue in result] == ["Alpha.", "Beta."]


def test_translate_prompt_budget_and_overflow_splitting(sample_config: Config) -> None:
    captured_prompts: list[str] = []
    long_translation = (
        "This translated Korean monologue runs well beyond eighty-four characters "
        "and should be split across multiple timed subtitle cues cleanly."
    )
    source_cue = [
        SubtitleCue(index=1, start_sec=0.0, end_sec=8.0, text="긴 한국어 대사 예시입니다.")
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_prompts.append(body["messages"][0]["content"])
        return _chat_response({"cues": [{"id": 1, "text": long_translation}]})

    cfg = _enabled_config(sample_config, mode="translate", target_language="English")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(source_cue)

    assert "2 lines of 42 characters" in captured_prompts[0]
    assert "~84 characters max" in captured_prompts[0]
    assert len(result) >= 2
    assert result[0].start_sec == pytest.approx(0.0)
    assert result[-1].end_sec == pytest.approx(8.0)
    for cue in result:
        assert len(cue.text.splitlines()) <= 2
        assert all(len(line) <= 42 for line in cue.text.splitlines())


def test_batch_bisection_recovers_from_count_mismatch(sample_config: Config) -> None:
    cues = [
        SubtitleCue(index=i, start_sec=float(i), end_sec=float(i) + 0.8, text=f"raw {i}")
        for i in range(1, 5)
    ]
    batch_inputs: list[list[int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in items]
        batch_inputs.append(ids)
        if len(ids) == 4:
            # Drop the 4th cue so outer batch validation fails on count/id mismatch.
            return _chat_response(
                {"cues": [{"id": idx, "text": f"clean {idx}"} for idx in ids[:3]]}
            )
        return _chat_response({"cues": [{"id": idx, "text": f"clean {idx}"} for idx in ids]})

    cfg = _enabled_config(sample_config, batch_cues=4)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(cues)

    assert batch_inputs == [[1, 2, 3, 4], [1, 2], [3, 4]]
    assert [cue.text for cue in result] == ["clean 1", "clean 2", "clean 3", "clean 4"]


def test_batch_bisection_isolates_single_bad_cue(
    sample_config: Config,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cues = [
        SubtitleCue(index=i, start_sec=float(i), end_sec=float(i) + 0.8, text=f"raw {i}")
        for i in range(1, 5)
    ]
    batch_inputs: list[list[int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in items]
        batch_inputs.append(ids)
        # Cue #3 always returns blank text, failing validation until isolated at leaf level.
        return _chat_response(
            {
                "cues": [
                    {"id": idx, "text": "   " if idx == 3 else f"clean {idx}"}
                    for idx in ids
                ]
            }
        )

    cfg = _enabled_config(sample_config, batch_cues=4)
    caplog.set_level(logging.WARNING)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = OllamaPostProcessor(cfg, client=client).process(cues)

    assert batch_inputs == [[1, 2, 3, 4], [1, 2], [3, 4], [3], [4]]
    assert [cue.text for cue in result] == ["clean 1", "clean 2", "raw 3", "clean 4"]
    assert "falling back to raw cues" in caplog.text


def test_auto_mode_cleanup_for_english_and_fail_open_on_http_error(
    sample_config: Config,
    caplog: pytest.LogCaptureFixture,
) -> None:
    long_english = (
        "This English sentence runs slightly over eighty-four characters so cleanup mode "
        "should keep it in one cue without splitting."
    )
    cues = [SubtitleCue(index=1, start_sec=0.0, end_sec=8.0, text=long_english)]
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts.append(body["messages"][0]["content"])
        return _chat_response({"cues": [{"id": 1, "text": long_english}]})

    cfg = _enabled_config(sample_config, mode="auto", target_language="en")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for src_lang in ("en", None):
            out = OllamaPostProcessor(cfg, client=client).process(
                cues,
                source_language=src_lang,
                fail_on_translate_error=True,
            )
            assert len(out) == 1
            assert out[0].text == long_english

    assert all("Clean up punctuation" in prompt for prompt in prompts)

    # HTTP failures in auto-cleanup remain fail-open even when fail_on_translate_error=True.
    caplog.set_level(logging.WARNING)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, text="down"))
    ) as client:
        fallback_out = OllamaPostProcessor(cfg, client=client).process(
            cues,
            source_language="en",
            fail_on_translate_error=True,
        )
    assert fallback_out == cues
    assert "falling back to raw cues" in caplog.text


@pytest.mark.parametrize(
    ("source_language", "cue_text"),
    [
        ("es", "Hola mundo, cómo estás hoy por la mañana."),
        ("ja", "こんにちは世界"),
        (None, "おはようございます。時間通りに間に合ってよかったです。"),
        ("en", "おはようございます。時間通りに間に合ってよかったです。"),
    ],
)
def test_auto_mode_translates_foreign_or_non_latin_cues(
    sample_config: Config,
    source_language: str | None,
    cue_text: str,
) -> None:
    cues = [SubtitleCue(index=1, start_sec=0.0, end_sec=8.0, text=cue_text)]
    prompts: list[str] = []
    long_translation = (
        "Good morning everyone, I am glad that we arrived right on time "
        "before the express train left the station."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts.append(body["messages"][0]["content"])
        return _chat_response({"cues": [{"id": 1, "text": long_translation}]})

    cfg = _enabled_config(sample_config, mode="auto", target_language="en")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out = OllamaPostProcessor(cfg, client=client).process(
            cues,
            source_language=source_language,
            fail_on_translate_error=True,
        )

    assert "Translate every subtitle cue's text into en." in prompts[0]
    assert len(out) >= 2
    for cue in out:
        assert len(cue.text.splitlines()) <= 2
        assert all(len(line) <= 42 for line in cue.text.splitlines())


def test_auto_mode_does_not_trigger_translate_on_brief_foreign_phrase_or_und(
    sample_config: Config,
) -> None:
    cues = [
        SubtitleCue(
            index=1,
            start_sec=0.0,
            end_sec=2.0,
            text="We walked into the Tokyo café and ordered coffee.",
        ),
        SubtitleCue(
            index=2,
            start_sec=2.5,
            end_sec=4.5,
            text="The waiter smiled and said ありがとう before walking away.",
        ),
        SubtitleCue(
            index=3,
            start_sec=5.0,
            end_sec=7.0,
            text="Then we sat down near the window to wait.",
        ),
    ]
    prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts.append(body["messages"][0]["content"])
        items = json.loads(body["messages"][1]["content"])
        return _chat_response(
            {"cues": [{"id": item["id"], "text": item["text"]} for item in items]}
        )

    cfg = _enabled_config(sample_config, mode="auto", target_language="en")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        OllamaPostProcessor(cfg, client=client).process(cues, source_language="und")

    assert "Clean up punctuation" in prompts[0]


def test_strict_translate_raises_on_http_and_total_validation_failure_but_recovers_bisection(
    sample_config: Config,
) -> None:
    foreign_cues = [
        SubtitleCue(index=i, start_sec=float(i), end_sec=float(i) + 0.8, text=f"Hola {i}")
        for i in range(1, 5)
    ]

    # 1. Explicit translate mode + HTTP error -> OllamaTranslationError
    explicit_cfg = _enabled_config(sample_config, mode="translate", target_language="en")
    with httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, text="down"))
    ) as client:
        with pytest.raises(OllamaTranslationError, match="request failed"):
            OllamaPostProcessor(explicit_cfg, client=client).process(
                foreign_cues,
                fail_on_translate_error=True,
            )

    # 2. Auto mode resolved to translate + timeout -> OllamaTranslationError
    auto_cfg = _enabled_config(
        sample_config, mode="auto", target_language="en", batch_cues=4
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("timeout", request=req))
        )
    ) as client:
        with pytest.raises(OllamaTranslationError, match="request failed"):
            OllamaPostProcessor(auto_cfg, client=client).process(
                foreign_cues,
                source_language="es",
                fail_on_translate_error=True,
            )

    # 3. All cues invalid JSON/empty -> OllamaTranslationError
    with httpx.Client(
        transport=httpx.MockTransport(lambda _req: _chat_response("not-json"))
    ) as client:
        with pytest.raises(OllamaTranslationError, match="all cues"):
            OllamaPostProcessor(auto_cfg, client=client).process(
                foreign_cues,
                source_language="es",
                fail_on_translate_error=True,
            )

    # 4. Partial count mismatch triggers bisection and still succeeds when cues recover
    seen_batches: list[list[int]] = []

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = json.loads(body["messages"][1]["content"])
        ids = [item["id"] for item in items]
        seen_batches.append(ids)
        if len(ids) == 4:
            return _chat_response(
                {"cues": [{"id": idx, "text": f"Hello {idx}"} for idx in ids[:3]]}
            )
        return _chat_response({"cues": [{"id": idx, "text": f"Hello {idx}"} for idx in ids]})

    with httpx.Client(transport=httpx.MockTransport(mismatch_handler)) as client:
        recovered = OllamaPostProcessor(auto_cfg, client=client).process(
            foreign_cues,
            source_language="es",
            fail_on_translate_error=True,
        )

    assert seen_batches == [[1, 2, 3, 4], [1, 2], [3, 4]]
    assert [cue.text for cue in recovered] == ["Hello 1", "Hello 2", "Hello 3", "Hello 4"]
