"""Minimal OpenAI-compatible chat completion client."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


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
    timeout_s: float = 300.0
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
        """Send chat messages and return text with recorded token usage."""
        extra = (
            {"temperature": self.config.temperature}
            if self.config.temperature is not None
            else {}
        )
        resp = self._client.chat.completions.create(
            model=self.config.model, messages=list(messages), **extra
        )
        u = resp.usage
        usage = (
            LlmUsage(
                u.prompt_tokens or 0, u.completion_tokens or 0, u.total_tokens or 0
            )
            if u is not None
            else LlmUsage()
        )
        with self._usage_lock:
            self._total_usage = self._total_usage + usage
        if not resp.choices:
            raise RuntimeError("LLM returned empty choices")
        return LlmResponse(text=resp.choices[0].message.content or "", usage=usage)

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
