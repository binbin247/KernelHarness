"""Jinja2 prompt rendering and structured LLM output parsers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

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
class BottleneckDiagnosis:
    """Structured NCU bottleneck diagnosis and prescription (Phase 2)."""

    category: str
    summary: str
    root_cause: str
    recommended_fixes: tuple[str, ...]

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


def parse_diagnosis(text: str) -> BottleneckDiagnosis:
    """Parse a BottleneckDiagnosis JSON reply, falling back safely on errors."""
    data, fallback = _parse_json_or_summary(text)
    if data is None:
        return BottleneckDiagnosis("underutilized", fallback, "", ())

    raw_cat = str(data.get("category", "")).strip().lower()
    return BottleneckDiagnosis(
        category=raw_cat if raw_cat in BOTTLENECK_CATEGORIES else "underutilized",
        summary=str(data.get("summary", "")).strip(),
        root_cause=str(data.get("root_cause", "")).strip(),
        recommended_fixes=_as_str_tuple(data.get("recommended_fixes")),
    )


def parse_reflexion(text: str) -> Reflexion:
    """Parse a Reflexion JSON reply, falling back safely on malformed output."""
    data, fallback = _parse_json_or_summary(text)
    if data is None:
        return Reflexion(False, fallback, (), (), ())

    return Reflexion(
        was_effective=bool(data.get("was_effective", False)),
        diagnosis_summary=str(data.get("diagnosis_summary", "")).strip(),
        lessons=_as_str_tuple(data.get("lessons")),
        avoid_patterns=_as_str_tuple(data.get("avoid_patterns")),
        try_patterns=_as_str_tuple(data.get("try_patterns")),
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
