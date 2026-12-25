"""List prices in USD per million tokens.

Claude and OpenAI prices checked 2026-12-25, Gemini prices read from a copy of its page:
  https://platform.claude.com/docs/en/about-claude/pricing
  https://developers.openai.com/api/docs/pricing
  https://ai.google.dev/gemini-api/docs/pricing

An unknown model has no price. It is never guessed: its cost is stored as unknown and the
dashboard says so. Add your own in a JSON file named by AGENTVITALS_PRICES:
  {"my-model": {"input": 0.5, "output": 1.5, "cache_read": 0.05}}
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_1h: float
    # Prompts above `long_over` tokens cost these multiples of the input and output price.
    long_over: int = 0
    long_input: float = 1
    long_output: float = 1


@dataclass(frozen=True)
class Usage:
    """input_tokens is the whole prompt. The cache counts are parts of it, not extra."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cache_write_1h: int = 0  # the part of cache_write kept for an hour


def _claude(inp, out, read=0.1, **long):
    return Price(inp, out, inp * read, inp * 1.25, inp * 2, **long)


def _gpt(inp, out, read):
    return Price(inp, out, read, inp * 1.25, inp * 2.5, 272_000, 2, 1.5)


def _gemini(inp, out, read, **long):
    # Gemini bills cache storage by the hour, which a trace can't see, so it isn't included.
    return Price(inp, out, read, inp, inp, **long)


PRICES: dict[str, Price] = {
    "claude-fable-5-2": _claude(8, 40, 0.025),
    "claude-fable-5-1": _claude(10, 50, 0.025),
    "claude-fable-5": _claude(10, 50),
    "claude-opus-5-6": _claude(4, 20, 0.05),
    "claude-opus-5-5": _claude(4, 20, 0.05),
    "claude-opus-5": _claude(5, 25),
    "claude-opus-4-8": _claude(5, 25),
    "claude-opus-4-7": _claude(5, 25),
    "claude-opus-4-6": _claude(5, 25),
    "claude-sonnet-5-6": _claude(2, 10, 0.05),
    "claude-sonnet-5-5": _claude(2, 10, 0.05),
    "claude-sonnet-5": _claude(2, 10),
    "claude-sonnet-4-6": _claude(3, 15),
    "claude-haiku-5-5": _claude(0.10, 0.50, long_over=100_000, long_input=5, long_output=5),
    "claude-haiku-4-5": _claude(1, 5),
    "gpt-6.3-astra": _gpt(8, 40, 0.40),
    "gpt-6.2-sol": _gpt(2, 10, 0.10),
    "gpt-6.1-terra": _gpt(1, 5, 0.05),
    "gpt-6-luna": _gpt(0.10, 0.50, 0.01),
    "gemini-4-argon": _gemini(4, 20, 0.20),
    "gemini-3.8-flash": _gemini(0.75, 3.75, 0.075),
    "gemini-3.6-flash": _gemini(0.75, 3.75, 0.075),
    "gemini-3.5-flash-lite": _gemini(0.30, 2.50, 0.03),
    "gemini-3.1-flash-lite": _gemini(0.25, 1.50, 0.025),
    "gemini-3.1-pro-preview": _gemini(
        2, 12, 0.20, long_over=200_000, long_input=2, long_output=1.5
    ),
}

# Announced changes: the price that applies from a date on.
CHANGES: dict[str, tuple[str, Price]] = {
    "gemini-3.8-flash": ("2027-01-01", _gemini(1.50, 7.50, 0.15)),
    "gemini-3.6-flash": ("2027-01-01", _gemini(1.50, 7.50, 0.15)),
}


@lru_cache
def _custom(path: str) -> dict[str, Price]:
    out = {}
    for model, p in json.loads(Path(path).read_text(encoding="utf-8")).items():
        write = p.get("cache_write", p["input"])
        out[model] = Price(
            p["input"], p["output"], p.get("cache_read", p["input"]), write,
            p.get("cache_write_1h", write),
        )
    return out


def lookup(model: str | None, at: float | None = None) -> Price | None:
    if not model:
        return None
    path = os.environ.get("AGENTVITALS_PRICES")
    if path and model in _custom(path):
        return _custom(path)[model]
    name = model.lower().split("/")[-1]
    name = re.sub(r"^(?:[a-z]+\.)?anthropic\.", "", name)
    # Drop a snapshot date or Bedrock version, but nothing else that could mean another model.
    name = re.sub(r"(?:[-@]20\d{2}-?\d{2}-?\d{2})?(?:-v\d+(?::\d+)?)?$", "", name)
    if name in CHANGES and at is not None:
        start, price = CHANGES[name]
        if at >= datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp():
            return price
    return PRICES.get(name)


def cost(model: str | None, u: Usage, at: float | None = None) -> float | None:
    """Cost in USD, or None when the model has no known price."""
    p = lookup(model, at)
    if p is None:
        return None
    long = p.long_over and u.input_tokens > p.long_over
    fresh = max(0, u.input_tokens - u.cache_read - u.cache_write)
    inputs = (
        fresh * p.input
        + u.cache_read * p.cache_read
        + (u.cache_write - u.cache_write_1h) * p.cache_write
        + u.cache_write_1h * p.cache_write_1h
    )
    return (
        inputs * (p.long_input if long else 1)
        + u.output_tokens * p.output * (p.long_output if long else 1)
    ) / 1e6
