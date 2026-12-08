"""Minimal OpenAI-compatible chat completion client."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)


def _load_http_error_types() -> tuple[type[Exception], ...]:
    types: list[type[Exception]] = []
    try:
        import httpx2
    except ImportError:
        pass
    else:
        types.append(httpx2.HTTPError)
    try:
        import httpx
    except ImportError:
        pass
    else:
        types.append(httpx.HTTPError)
    return tuple(types)


_RETRYABLE_STREAM_ERRORS: tuple[type[Exception], ...] = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    OSError,
    *_load_http_error_types(),
)
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


def _is_retryable_stream_error(exc: Exception) -> bool:
    """Return True for transient mid-stream transport, gateway, or SSE errors."""
    if isinstance(exc, _RETRYABLE_STREAM_ERRORS):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES or exc.status_code >= 500
    return isinstance(exc, APIError)


@dataclass(frozen=True, slots=True)
class LlmUsage:
    """Token accounting for one or more LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: LlmUsage) -> LlmUsage:
        return LlmUsage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True, slots=True)
class LlmResponse:
    """Text content and token usage returned by a completion call."""

    text: str
    usage: LlmUsage


@dataclass(frozen=True, slots=True)
class LlmConfig:
    """Connection settings for an OpenAI-compatible gateway."""

    model: str
    api_key: str
    base_url: str | None = None
    temperature: float | None = None
    reasoning_effort: str | None = "high"
    timeout_s: float = 600.0
    max_retries: int = 5

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("OPENAI_API_KEY is required (set in .env or environment)")
        if not self.model.strip():
            raise ValueError("OPENAI_MODEL is required (pass model or set in .env)")

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        *,
        temperature: float | None = None,
        reasoning_effort: str | None = "high",
        env_path: Path | None = None,
    ) -> LlmConfig:
        """Load gateway settings from `.env` and environment variables."""
        load_dotenv(dotenv_path=env_path, override=False)
        key = os.getenv("OPENAI_API_KEY", "").strip()
        resolved_model = (model or os.getenv("OPENAI_MODEL", "")).strip()
        return cls(
            model=resolved_model,
            api_key=key,
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )


class LlmClient:
    """Thread-safe OpenAI-compatible completion wrapper with token accounting."""

    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        self._usage_lock = threading.Lock()
        self._total_usage = LlmUsage()

    @property
    def total_usage(self) -> LlmUsage:
        with self._usage_lock:
            return self._total_usage

    def chat(self, messages: Sequence[dict[str, str]]) -> LlmResponse:
        """Stream chat completion chunks and assemble text with token usage."""
        extra: dict[str, object] = {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.config.temperature is not None:
            extra["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            extra["reasoning_effort"] = self.config.reasoning_effort

        parts: list[str] = []
        saw_choice = False
        usage = LlmUsage()
        for attempt in range(self.config.max_retries + 1):
            stream = self._client.chat.completions.create(
                model=self.config.model, messages=list(messages), **extra
            )
            parts = []
            saw_choice = False
            usage = LlmUsage()
            try:
                for chunk in stream:
                    if (u := getattr(chunk, "usage", None)) is not None:
                        usage = LlmUsage(
                            u.prompt_tokens or 0,
                            u.completion_tokens or 0,
                            u.total_tokens or 0,
                        )
                    if chunk.choices:
                        saw_choice = True
                        delta = chunk.choices[0].delta
                        if delta is not None and delta.content:
                            parts.append(delta.content)
                break
            except Exception as exc:
                if (
                    not _is_retryable_stream_error(exc)
                    or attempt >= self.config.max_retries
                ):
                    raise
                time.sleep(min(2.0**attempt, 8.0))
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()

        with self._usage_lock:
            self._total_usage = self._total_usage + usage
        if not saw_choice:
            raise RuntimeError("LLM returned empty choices")
        return LlmResponse(text="".join(parts), usage=usage)

    def complete(
        self, user_prompt: str, *, system_prompt: str | None = None
    ) -> LlmResponse:
        """Send a single-turn completion request with an optional system prompt."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat(messages)


if __name__ == "__main__":
    cfg = LlmConfig.from_env()
    res = LlmClient(cfg).complete(
        "Reply with exactly: OK",
        system_prompt="You are a concise health-check responder.",
    )
    print(f"model={cfg.model} reply={res.text.strip()!r} usage={res.usage}")
