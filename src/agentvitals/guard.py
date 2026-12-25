"""Limits that stop a run while it is still going, instead of reporting the bill afterwards."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass


class RunStopped(RuntimeError):
    """Raised inside the agent when a Guard limit is reached."""


@dataclass(frozen=True)
class Guard:
    """Limits for one run. Each is checked before the next model or tool call starts, so a
    run can go over by the call in progress, and by any calls running in parallel with it."""

    max_cost_usd: float | None = None
    max_tokens: int | None = None
    max_llm_calls: int | None = None
    max_seconds: float | None = None
    max_repeats: int | None = None  # the same tool called with the same input


class GuardState:
    def __init__(self, guard: Guard, started: float):
        self.guard = guard
        self.started = started
        self.cost = 0.0
        self.tokens = 0
        self.llm_calls = 0
        self.unknown_cost: str | None = None
        self.seen: Counter = Counter()
        self.reason: str | None = None
        self._lock = threading.Lock()

    def before(self, kind: str, name: str, input_text: str | None, now: float) -> None:
        g = self.guard
        with self._lock:
            # Once tripped, stay tripped: a framework may swallow the first exception.
            if self.reason is None and kind in ("llm", "tool"):
                self.reason = self._check(g, kind, name, input_text, now)
            if self.reason:
                raise RunStopped(self.reason)

    def _check(self, g: Guard, kind, name, input_text, now) -> str | None:
        if g.max_cost_usd is not None:
            if self.unknown_cost:
                return f"can't enforce the ${g.max_cost_usd:g} cost limit: {self.unknown_cost}"
            if self.cost >= g.max_cost_usd:
                return f"cost ${self.cost:.4f} reached the ${g.max_cost_usd:g} limit"
        if g.max_tokens is not None and self.tokens >= g.max_tokens:
            return f"{self.tokens:,} tokens reached the {g.max_tokens:,} limit"
        if g.max_seconds is not None and now - self.started >= g.max_seconds:
            return f"{now - self.started:.1f}s reached the {g.max_seconds:g}s limit"
        if kind == "llm":
            if g.max_llm_calls is not None and self.llm_calls >= g.max_llm_calls:
                return f"{self.llm_calls} model calls reached the limit"
            self.llm_calls += 1
        elif g.max_repeats is not None:
            key = (name, input_text)
            if self.seen[key] >= g.max_repeats:
                return f"tool {name!r} was called {self.seen[key]} times with the same input"
            self.seen[key] += 1
        return None

    def after(self, tokens: int, cost: float | None, problem: str | None) -> None:
        with self._lock:
            self.tokens += tokens
            self.cost += cost or 0
            if problem and not self.unknown_cost:
                self.unknown_cost = problem
