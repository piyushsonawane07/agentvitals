"""Record runs and the steps inside them."""

from __future__ import annotations

import functools
import inspect
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .capture import to_text
from .guard import Guard, GuardState, RunStopped
from .pricing import Usage, cost
from .store import Store

KINDS = ("step", "llm", "tool", "retriever")

_current: ContextVar[Span | None] = ContextVar("agentvitals_span", default=None)
# Integrations add functions that find the active span when a framework, not `with span()`,
# started it.
_finders: list[Callable[[], Span | None]] = []


class Span:
    """A step in a run. The run itself is the root span, with `parent` None."""

    def __init__(self, tracer: Tracer, run: Run, parent: Span | None, kind: str, name: str):
        self.id = uuid.uuid4().hex[:12]
        self.tracer = tracer
        self.run = run
        self.parent = parent
        self.kind = kind
        self.name = name
        self.model: str | None = None
        self.attrs: dict[str, Any] = {}
        self._usage: Usage | None = None
        self._output: Any = None
        self.done = False

    def set_output(self, value: Any) -> None:
        self._output = value

    def set_usage(
        self, input_tokens: int = 0, output_tokens: int = 0, *, cache_read: int = 0,
        cache_write: int = 0, cache_write_1h: int = 0, model: str | None = None,
    ) -> None:
        """input_tokens is the whole prompt, including any cached part."""
        self.model = model or self.model
        self._usage = Usage(input_tokens, output_tokens, cache_read, cache_write, cache_write_1h)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def inside(self, other: Span) -> bool:
        node: Span | None = self
        while node:
            if node is other:
                return True
            node = node.parent
        return False


class Run(Span):
    def __init__(self, tracer: Tracer, name: str, guard: Guard | None):
        super().__init__(tracer, self, None, "run", name)
        self.guard = GuardState(guard, tracer.clock()) if guard else None


class Tracer:
    def __init__(
        self, db: str | os.PathLike | Store | None = None, *, capture: bool | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.store = db if isinstance(db, Store) else Store(db)
        if capture is None:
            capture = os.environ.get("AGENTVITALS_CAPTURE", "on").lower() not in ("off", "0", "false")
        self.capture = capture
        self.clock = clock

    def _text(self, value: Any) -> str | None:
        return to_text(value) if self.capture else None

    # Explicit start and end, for frameworks that report them separately

    def start_run(self, name: str, input: Any = None, tags=(), guard: Guard | None = None) -> Run:
        r = Run(self, name, guard)
        self.store.insert("runs", {
            "id": r.id, "name": name, "status": "running", "started": self.clock(),
            "input": self._text(input), "tags": json.dumps([str(t) for t in tags]),
        })
        return r

    def end_run(self, r: Run, error: BaseException | None = None) -> None:
        if r.done:
            return
        r.done = True
        status = "ok"
        if isinstance(error, RunStopped) or (r.guard and r.guard.reason):
            status, error = "stopped", error or RunStopped(r.guard.reason)
        elif error:
            status = "error"
        self.store.update("runs", r.id, {
            "status": status, "ended": self.clock(), "output": self._text(r._output),
            "error": _describe(error),
        })

    def start_span(
        self, parent: Span, kind: str, name: str, input: Any = None, model: str | None = None
    ) -> Span:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
        run = parent.run
        if run.guard:
            # Compare inputs even when text isn't being stored.
            key = to_text(input) if kind == "tool" else None
            run.guard.before(kind, name, key, self.clock())
        s = Span(self, run, parent, kind, name)
        s.model = model
        self.store.insert("spans", {
            "id": s.id, "run_id": run.id, "parent_id": None if parent is run else parent.id,
            "kind": kind, "name": name, "status": "running", "started": self.clock(),
            "input": self._text(input), "model": model,
        })
        return s

    def end_span(self, s: Span, error: BaseException | None = None) -> None:
        if s.done:
            return
        s.done = True
        now = self.clock()
        u = s._usage
        price = cost(s.model, u, now) if u else None
        row = {
            "status": "error" if error else "ok", "ended": now, "output": self._text(s._output),
            "error": _describe(error), "model": s.model, "cost": price,
            "attrs": to_text(s.attrs) if s.attrs else "{}",
        }
        if u:
            row |= {
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "cache_read": u.cache_read, "cache_write": u.cache_write,
            }
        self.store.update("spans", s.id, row)
        if s.run.guard and s.kind == "llm" and not error:
            problem = None
            if u is None:
                problem = f"{s.name} didn't report its token usage"
            elif price is None:
                problem = f"no price is known for model {s.model!r}"
            tokens = u.input_tokens + u.output_tokens if u else 0
            s.run.guard.after(tokens, price, problem)

    # Context managers and decorator, for your own code

    def current(self) -> Span | None:
        mine = _current.get()
        if mine and mine.run.done:
            mine = None
        for find in _finders:
            found = find()
            if found and not found.run.done and not (mine and mine.inside(found)):
                return found
        return mine

    @contextmanager
    def run(self, name: str, input: Any = None, *, tags=(), guard: Guard | None = None):
        r = self.start_run(name, input, tags, guard)
        token = _current.set(r)
        try:
            yield r
        except BaseException as e:
            self.end_run(r, e)
            raise
        else:
            self.end_run(r)
        finally:
            _current.reset(token)

    @contextmanager
    def span(self, name: str, kind: str = "step", input: Any = None, *, model: str | None = None):
        parent = self.current()
        if parent is None:  # used outside a run: give it one of its own
            with self.run(name, input) as r, self.span(name, kind, input, model=model) as s:
                yield s
                r.set_output(s._output)
            return
        s = self.start_span(parent, kind, name, input, model)
        token = _current.set(s)
        try:
            yield s
        except BaseException as e:
            self.end_span(s, e)
            raise
        else:
            self.end_span(s)
        finally:
            _current.reset(token)

    def trace(self, fn=None, *, kind: str = "step", name: str | None = None):
        """Decorator that records each call of a function, sync or async."""
        if fn is None:
            return functools.partial(self.trace, kind=kind, name=name)
        label = name or fn.__name__
        sig = inspect.signature(fn)

        def args_of(a, k):
            try:
                bound = dict(sig.bind(*a, **k).arguments)
            except TypeError:
                return {"args": a, **k}
            bound.pop("self", None)
            return bound

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*a, **k):
                with self.span(label, kind, args_of(a, k)) as s:
                    out = await fn(*a, **k)
                    s.set_output(out)
                    return out
        else:
            @functools.wraps(fn)
            def wrapper(*a, **k):
                with self.span(label, kind, args_of(a, k)) as s:
                    out = fn(*a, **k)
                    s.set_output(out)
                    return out
        return wrapper


def _describe(e: BaseException | None) -> str | None:
    return to_text(f"{type(e).__name__}: {e}") if e else None


_default: Tracer | None = None
_default_lock = threading.Lock()


def get_tracer() -> Tracer:
    global _default
    with _default_lock:
        if _default is None:
            _default = Tracer()
        return _default


def run(name: str, input: Any = None, *, tags=(), guard: Guard | None = None):
    return get_tracer().run(name, input, tags=tags, guard=guard)


def span(name: str, kind: str = "step", input: Any = None, *, model: str | None = None):
    return get_tracer().span(name, kind, input, model=model)


def trace(fn=None, *, kind: str = "step", name: str | None = None):
    if fn is None:
        return functools.partial(trace, kind=kind, name=name)
    # Resolve the default tracer on first call, so importing a module creates no database.
    made: list = []

    def get():
        if not made:
            made.append(get_tracer().trace(fn, kind=kind, name=name))
        return made[0]

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapper(*a, **k):
            return await get()(*a, **k)
    else:
        @functools.wraps(fn)
        def wrapper(*a, **k):
            return get()(*a, **k)
    return wrapper
