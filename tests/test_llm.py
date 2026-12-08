"""Offline unit tests for nano_kernel_agent.llm."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from nano_kernel_agent import llm
from nano_kernel_agent.llm import (
    LlmClient,
    LlmConfig,
    LlmResponse,
    LlmUsage,
)


def test_config_from_env_loads_dotenv_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=test-key\n"
        "OPENAI_BASE_URL=https://gw.local/v1\n"
        "OPENAI_MODEL=test/model\n",
        encoding="utf-8",
    )

    cfg = LlmConfig.from_env(env_path=env_file)
    assert cfg.api_key == "test-key"
    assert cfg.base_url == "https://gw.local/v1"
    assert cfg.model == "test/model"
    assert cfg.temperature is None
    assert cfg.reasoning_effort == "high"
    assert LlmConfig.from_env("custom/model", env_path=env_file).model == "custom/model"
    assert (
        LlmConfig.from_env(reasoning_effort="low", env_path=env_file).reasoning_effort
        == "low"
    )
    assert (
        LlmConfig.from_env(reasoning_effort=None, env_path=env_file).reasoning_effort
        is None
    )


def test_config_from_env_requires_api_key_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LlmConfig.from_env(env_path=empty_env)

    no_model_env = tmp_path / ".env.nomodel"
    no_model_env.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        LlmConfig.from_env(env_path=no_model_env)


def test_client_complete_messages_temperature_and_thread_safe_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: list[dict[str, object]] = []
    init_kwargs: dict[str, object] = {}

    class FakeStream:
        def __init__(self, chunks: list[object]) -> None:
            self._chunks = chunks
            self.closed = False

        def __iter__(self) -> object:
            return iter(self._chunks)

        def close(self) -> None:
            self.closed = True

    created_streams: list[FakeStream] = []

    class FakeCompletions:
        def create(self, **kwargs: object) -> object:
            captured_kwargs.append(kwargs)
            stream = FakeStream(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=None))],
                        usage=None,
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="O"))],
                        usage=None,
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="K"))],
                        usage=None,
                    ),
                    SimpleNamespace(
                        choices=[],
                        usage=SimpleNamespace(
                            prompt_tokens=10, completion_tokens=5, total_tokens=15
                        ),
                    ),
                ]
            )
            created_streams.append(stream)
            return stream

    class FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            init_kwargs.update(kwargs)
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)

    cfg = LlmConfig(model="test/model", api_key="dummy", max_retries=4)
    client = LlmClient(cfg)
    assert init_kwargs["max_retries"] == 4

    res = client.complete("hello")
    assert res == LlmResponse(text="OK", usage=LlmUsage(10, 5, 15))
    assert captured_kwargs[-1]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured_kwargs[-1]["stream"] is True
    assert captured_kwargs[-1]["stream_options"] == {"include_usage": True}
    assert "temperature" not in captured_kwargs[-1]
    assert captured_kwargs[-1]["reasoning_effort"] == "high"
    assert created_streams[-1].closed

    client_temp = LlmClient(
        LlmConfig(
            model="test/model",
            api_key="dummy",
            temperature=0.3,
            reasoning_effort="low",
        )
    )
    client_temp.complete("hi", system_prompt="sys")
    assert captured_kwargs[-1]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    assert captured_kwargs[-1]["temperature"] == 0.3
    assert captured_kwargs[-1]["reasoning_effort"] == "low"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: client.complete(f"msg-{i}"), range(4)))
    assert all(r.text == "OK" for r in results)
    assert client.total_usage == LlmUsage(50, 25, 75)

    client.complete("no-sys", system_prompt="")
    assert captured_kwargs[-1]["messages"] == [{"role": "user", "content": "no-sys"}]

    client_no_effort = LlmClient(
        LlmConfig(model="test/model", api_key="dummy", reasoning_effort=None)
    )
    client_no_effort.complete("plain")
    assert "reasoning_effort" not in captured_kwargs[-1]


def test_client_raises_on_empty_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyOpenAI:
        def __init__(self, **_: object) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **__: [SimpleNamespace(choices=[], usage=None)]
                )
            )

    monkeypatch.setattr(llm, "OpenAI", EmptyOpenAI)
    client = LlmClient(LlmConfig(model="test/model", api_key="dummy"))
    with pytest.raises(RuntimeError, match="empty choices"):
        client.complete("hello")


def test_client_retries_on_mid_stream_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    closed_count = 0
    sleeps: list[float] = []

    class FlakyStream:
        def __init__(self, fail: bool) -> None:
            self._fail = fail

        def __iter__(self) -> object:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="O"))],
                usage=None,
            )
            if self._fail:
                raise OSError("mid-stream disconnect")
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="K"))],
                usage=SimpleNamespace(
                    prompt_tokens=8, completion_tokens=4, total_tokens=12
                ),
            )

        def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    class FlakyCompletions:
        def create(self, **_kwargs: object) -> object:
            nonlocal calls
            calls += 1
            return FlakyStream(fail=(calls == 1))

    class FlakyOpenAI:
        def __init__(self, **_kwargs: object) -> None:
            self.chat = SimpleNamespace(completions=FlakyCompletions())

    monkeypatch.setattr(llm, "OpenAI", FlakyOpenAI)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)

    client = LlmClient(LlmConfig(model="test/model", api_key="dummy", max_retries=2))
    res = client.complete("hello")
    assert res == LlmResponse(text="OK", usage=LlmUsage(8, 4, 12))
    assert calls == 2 and closed_count == 2 and sleeps == [1.0]
    assert client.total_usage == LlmUsage(8, 4, 12)


def test_client_retries_httpx_and_sse_api_errors_but_not_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx2
    from openai import APIError, BadRequestError

    def run_with_first_error(exc: Exception) -> tuple[LlmResponse, int, list[float]]:
        calls = 0
        sleeps: list[float] = []

        class FlakyStream:
            def __init__(self, should_fail: bool) -> None:
                self._should_fail = should_fail

            def __iter__(self) -> object:
                if self._should_fail:
                    raise exc
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="OK"))],
                    usage=SimpleNamespace(
                        prompt_tokens=3, completion_tokens=2, total_tokens=5
                    ),
                )

            def close(self) -> None:
                pass

        class FakeOpenAI:
            def __init__(self, **_kw: object) -> None:
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **_kw: object) -> object:
                nonlocal calls
                calls += 1
                return FlakyStream(should_fail=(calls == 1))

        monkeypatch.setattr(llm, "OpenAI", FakeOpenAI)
        monkeypatch.setattr(llm.time, "sleep", sleeps.append)
        client = LlmClient(
            LlmConfig(model="test/model", api_key="dummy", max_retries=2)
        )
        return (client.complete("hi"), calls, sleeps)

    # Mid-stream httpx2 transport disconnect -> retried
    res_http, calls_http, sleeps_http = run_with_first_error(
        httpx2.RemoteProtocolError("peer closed connection")
    )
    assert res_http.text == "OK" and calls_http == 2 and sleeps_http == [1.0]

    # Mid-stream bare SSE APIError -> retried
    req = httpx2.Request("POST", "https://gw.local/v1/chat/completions")
    res_sse, calls_sse, sleeps_sse = run_with_first_error(
        APIError("gateway overload", request=req, body={"error": "overload"})
    )
    assert res_sse.text == "OK" and calls_sse == 2 and sleeps_sse == [1.0]

    # Non-retryable 400 BadRequestError -> raised immediately without retry
    resp_400 = httpx2.Response(400, request=req)
    bad_req = BadRequestError("bad param", response=resp_400, body=None)
    with pytest.raises(BadRequestError):
        run_with_first_error(bad_req)
