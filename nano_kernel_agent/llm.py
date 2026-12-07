"""Minimal OpenAI-compatible LLM client, Jinja2 prompts, and output parsers."""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from openai import OpenAI

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
BOTTLENECK_CATEGORIES = frozenset({"memory", "compute", "underutilized"})

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HYPOTHESIS_RE = re.compile(
    r"^\s*(?:\*\*)?HYPOTHESIS(?:\*\*)?\s*:\s*(.+)$", re.MULTILINE | re.IGNORECASE
)


class CodeExtractionError(ValueError):
    """Raised when no valid Python/Triton code can be extracted from an LLM reply."""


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
class LlmConfig:
    """Connection and retry settings for an OpenAI-compatible gateway."""

    model: str
    api_key: str
    base_url: str | None = None
    temperature: float | None = None
    timeout_s: float = 120.0
    max_retries: int = 3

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
        if not key:
            raise ValueError("OPENAI_API_KEY is required (set in .env or environment)")
        return cls(
            model=model or os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_MODEL,
            api_key=key,
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            temperature=temperature,
        )


@dataclass(frozen=True, slots=True)
class CodeGeneration:
    """Parsed Triton kernel synthesis or optimization output."""

    code: str
    hypothesis: str
    raw_text: str
    usage: LlmUsage


@dataclass(frozen=True, slots=True)
class BottleneckDiagnosis:
    """Structured NCU bottleneck diagnosis and prescription (Phase 2)."""

    category: str
    summary: str
    root_cause: str
    recommended_fixes: tuple[str, ...]
    usage: LlmUsage = LlmUsage()

    def to_prompt(self) -> str:
        """Render diagnosis and concrete fixes for the optimization prompt."""
        lines = [
            f"- Category: {self.category.upper()}",
            f"- Summary: {self.summary or 'N/A'}",
            f"- Root Cause: {self.root_cause or 'N/A'}",
        ]
        if self.recommended_fixes:
            fixes = "\n".join(f"  * {fix}" for fix in self.recommended_fixes)
            lines.append(f"- Recommended Fixes:\n{fixes}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Reflexion:
    """Structured self-reflection produced after an optimization attempt."""

    was_effective: bool
    diagnosis_summary: str
    lessons: tuple[str, ...]
    avoid_patterns: tuple[str, ...]
    try_patterns: tuple[str, ...]
    usage: LlmUsage = LlmUsage()


CompleteFn = Callable[[list[dict[str, str]]], tuple[str, LlmUsage]]


@lru_cache(maxsize=8)
def _jinja_env(prompts_dir: Path) -> Environment:
    return Environment(
        loader=FileSystemLoader(prompts_dir),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render_prompt(
    name: str,
    context: Mapping[str, object] | None = None,
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Render `prompts_dir/<name>.j2` with strict undefined checking."""
    template = _jinja_env(prompts_dir.resolve()).get_template(f"{name}.j2")
    return template.render(**(context or {})).strip()


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks emitted by reasoning models."""
    return _THINK_RE.sub("", text).strip()


def extract_python_code(text: str) -> str:
    """Extract the target Triton Python implementation from an LLM response."""
    cleaned = strip_thinking(text)
    if not cleaned:
        raise CodeExtractionError("Empty LLM response; expected Python code")

    blocks = [b for m in _CODE_FENCE_RE.finditer(cleaned) if (b := m.group(1).strip())]
    if blocks:
        for pred in (
            lambda b: "def kernel_fn" in b and "@triton.jit" in b,
            lambda b: "def kernel_fn" in b,
        ):
            if matched := [b for b in blocks if pred(b)]:
                return matched[-1]
        return max(blocks, key=len)

    if "def kernel_fn" in cleaned:
        return cleaned
    raise CodeExtractionError("No Python code block or `def kernel_fn` found in reply")


def extract_hypothesis(text: str, max_chars: int = 240) -> str:
    """Extract a concise one-line optimization hypothesis from an LLM response."""
    cleaned = strip_thinking(text)
    if match := _HYPOTHESIS_RE.search(cleaned):
        return " ".join(match.group(1).split())[:max_chars]

    prefix = cleaned.split("```", 1)[0].strip()
    first = next((ln.strip() for ln in prefix.splitlines() if ln.strip()), "")
    return " ".join(first.split())[:max_chars]


def extract_json_object(text: str) -> dict[str, object]:
    """Extract and parse a JSON object from fenced or raw LLM output."""
    cleaned = strip_thinking(text)
    for match in _JSON_FENCE_RE.finditer(cleaned):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj

    decoder = json.JSONDecoder()
    pos = cleaned.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = cleaned.find("{", pos + 1)
    raise ValueError("No valid JSON object found in LLM response")


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (s,) if (s := value.strip()) else ()
    if isinstance(value, list):
        return tuple(s for item in value if (s := str(item).strip()))
    return ()


def _parse_json_or_summary(text: str) -> tuple[dict[str, object] | None, str]:
    try:
        return extract_json_object(text), ""
    except ValueError:
        return None, " ".join(strip_thinking(text).split())[:240] or "Unparseable reply"


def parse_diagnosis(text: str, usage: LlmUsage | None = None) -> BottleneckDiagnosis:
    """Parse a BottleneckDiagnosis JSON reply, falling back safely on errors."""
    resolved_usage = usage or LlmUsage()
    data, fallback = _parse_json_or_summary(text)
    if data is None:
        return BottleneckDiagnosis("underutilized", fallback, "", (), resolved_usage)

    raw_cat = str(data.get("category", "")).strip().lower()
    return BottleneckDiagnosis(
        category=raw_cat if raw_cat in BOTTLENECK_CATEGORIES else "underutilized",
        summary=str(data.get("summary", "")).strip(),
        root_cause=str(data.get("root_cause", "")).strip(),
        recommended_fixes=_as_str_tuple(data.get("recommended_fixes")),
        usage=resolved_usage,
    )


def parse_reflexion(text: str, usage: LlmUsage | None = None) -> Reflexion:
    """Parse a Reflexion JSON reply, falling back safely on malformed output."""
    resolved_usage = usage or LlmUsage()
    data, fallback = _parse_json_or_summary(text)
    if data is None:
        return Reflexion(False, fallback, (), (), (), resolved_usage)

    return Reflexion(
        was_effective=bool(data.get("was_effective", False)),
        diagnosis_summary=str(data.get("diagnosis_summary", "")).strip(),
        lessons=_as_str_tuple(data.get("lessons")),
        avoid_patterns=_as_str_tuple(data.get("avoid_patterns")),
        try_patterns=_as_str_tuple(data.get("try_patterns")),
        usage=resolved_usage,
    )


def format_reflexions(reflexions: Sequence[Reflexion], max_items: int = 8) -> str:
    """Deduplicate and render accumulated reflexions into a compact prompt section."""
    groups = (
        ("Avoid Patterns", [x for r in reflexions for x in r.avoid_patterns]),
        ("Try Next", [x for r in reflexions for x in r.try_patterns]),
        ("Key Lessons", [x for r in reflexions for x in r.lessons]),
    )
    sections = []
    for title, items in groups:
        unique = list({x.lower(): x for x in items}.values())[-max_items:]
        if unique:
            sections.append(f"{title}:\n" + "\n".join(f"- {x}" for x in unique))
    return "\n\n".join(sections)


class LlmClient:
    """Thread-safe OpenAI-compatible LLM wrapper for synthesis and optimization."""

    def __init__(
        self,
        config: LlmConfig,
        *,
        prompts_dir: Path = PROMPTS_DIR,
        complete_fn: CompleteFn | None = None,
    ) -> None:
        self.config = config
        self.prompts_dir = prompts_dir
        self._system_prompt = render_prompt("system", prompts_dir=prompts_dir)
        self._complete_fn = complete_fn
        self._client = (
            None
            if complete_fn is not None
            else OpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout_s,
                max_retries=config.max_retries,
            )
        )
        self._usage_lock = threading.Lock()
        self._total_usage = LlmUsage()

    @property
    def total_usage(self) -> LlmUsage:
        with self._usage_lock:
            return self._total_usage

    def _render(self, name: str, **context: object) -> str:
        return render_prompt(name, context, prompts_dir=self.prompts_dir)

    def _call_openai(self, messages: list[dict[str, str]]) -> tuple[str, LlmUsage]:
        assert self._client is not None
        extra = (
            {"temperature": self.config.temperature}
            if self.config.temperature is not None
            else {}
        )
        resp = self._client.chat.completions.create(
            model=self.config.model, messages=messages, **extra
        )
        u = resp.usage
        usage = (
            LlmUsage(
                u.prompt_tokens or 0, u.completion_tokens or 0, u.total_tokens or 0
            )
            if u is not None
            else LlmUsage()
        )
        return resp.choices[0].message.content or "", usage

    def complete(
        self, user_prompt: str, *, system_prompt: str | None = None
    ) -> tuple[str, LlmUsage]:
        """Send a chat completion request and record token usage."""
        messages = [
            {"role": "system", "content": system_prompt or self._system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text, usage = (self._complete_fn or self._call_openai)(messages)
        with self._usage_lock:
            self._total_usage = self._total_usage + usage
        return text, usage

    def synthesize_kernel(
        self, *, ref_source: str, task_description: str, gpu_prompt: str
    ) -> CodeGeneration:
        """Generate an initial Triton kernel candidate (Phase 1)."""
        raw, usage = self.complete(
            self._render(
                "synthesis",
                ref_source=ref_source.strip(),
                task_description=task_description.strip(),
                gpu_prompt=gpu_prompt.strip(),
            )
        )
        return CodeGeneration(extract_python_code(raw), "", raw, usage)

    def repair_kernel(
        self,
        *,
        ref_source: str,
        failed_code: str,
        error_feedback: str,
        gpu_prompt: str,
        prior_errors: Sequence[str] = (),
    ) -> CodeGeneration:
        """Repair a failed Triton kernel using verification feedback (Phase 1)."""
        raw, usage = self.complete(
            self._render(
                "repair",
                ref_source=ref_source.strip(),
                failed_code=failed_code.strip(),
                error_feedback=error_feedback.strip(),
                gpu_prompt=gpu_prompt.strip(),
                prior_errors=[e.strip() for e in prior_errors if e.strip()],
            )
        )
        return CodeGeneration(extract_python_code(raw), "", raw, usage)

    def diagnose_bottleneck(
        self, *, gpu_prompt: str, profile_report: str, kernel_code: str
    ) -> BottleneckDiagnosis:
        """Diagnose NCU profiling metrics into a structured prescription (Phase 2)."""
        raw, usage = self.complete(
            self._render(
                "diagnose",
                gpu_prompt=gpu_prompt.strip(),
                profile_report=profile_report.strip() or "Unavailable.",
                kernel_code=kernel_code.strip(),
            )
        )
        return parse_diagnosis(raw, usage=usage)

    def optimize_kernel(
        self,
        *,
        ref_source: str,
        best_code: str,
        best_ms: float,
        baseline_ms: float,
        profile_report: str,
        gpu_prompt: str,
        diagnosis: str = "",
        attempt_history: str = "",
        reflexion_summary: str = "",
    ) -> CodeGeneration:
        """Generate a hardware-guided Triton optimization candidate (Phase 2)."""
        raw, usage = self.complete(
            self._render(
                "optimize",
                ref_source=ref_source.strip(),
                best_code=best_code.strip(),
                best_ms=best_ms,
                baseline_ms=baseline_ms,
                profile_report=profile_report.strip() or "Unavailable.",
                gpu_prompt=gpu_prompt.strip(),
                diagnosis=diagnosis.strip(),
                attempt_history=attempt_history.strip(),
                reflexion_summary=reflexion_summary.strip(),
            )
        )
        return CodeGeneration(
            extract_python_code(raw), extract_hypothesis(raw), raw, usage
        )

    def reflect(
        self,
        *,
        hypothesis: str,
        before_ms: float,
        after_ms: float | None,
        profile_report: str,
        error: str = "",
    ) -> Reflexion:
        """Generate a structured self-reflection after a Phase 2 attempt."""
        raw, usage = self.complete(
            self._render(
                "reflexion",
                hypothesis=hypothesis.strip() or "N/A",
                before_ms=before_ms,
                after_ms=after_ms,
                profile_report=profile_report.strip() or "Unavailable.",
                error=error.strip(),
            )
        )
        return parse_reflexion(raw, usage=usage)


if __name__ == "__main__":
    cfg = LlmConfig.from_env()
    reply, usage = LlmClient(cfg).complete(
        "Reply with exactly: OK",
        system_prompt="You are a concise health-check responder.",
    )
    print(f"model={cfg.model} reply={reply.strip()!r} usage={usage}")
