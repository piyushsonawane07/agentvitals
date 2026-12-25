"""Trace calls made straight through the OpenAI and Anthropic SDKs."""

from __future__ import annotations

import functools
import inspect
from typing import Any

from .tracer import Span, Tracer, get_tracer


def _get(obj: Any, *path: str, default=None):
    for p in path:
        obj = obj.get(p) if isinstance(obj, dict) else getattr(obj, p, None)
        if obj is None:
            return default
    return obj


def _anthropic_usage(s: Span, u: Any) -> None:
    """Anthropic reports the cached parts next to input_tokens. Add them up to a whole prompt."""
    read = _get(u, "cache_read_input_tokens", default=0)
    write = _get(u, "cache_creation_input_tokens", default=0)
    s.set_usage(
        _get(u, "input_tokens", default=0) + read + write, _get(u, "output_tokens", default=0),
        cache_read=read, cache_write=write,
        cache_write_1h=_get(u, "cache_creation", "ephemeral_1h_input_tokens", default=0),
    )


def _openai_usage(s: Span, u: Any) -> None:
    """Chat Completions and Responses name the same counts differently."""
    prompt = _get(u, "prompt_tokens")
    if prompt is None:
        prompt = _get(u, "input_tokens", default=0)
    out = _get(u, "completion_tokens")
    if out is None:
        out = _get(u, "output_tokens", default=0)
    details = _get(u, "prompt_tokens_details") or _get(u, "input_tokens_details")
    s.set_usage(
        prompt, out, cache_read=_get(details, "cached_tokens", default=0),
        cache_write=_get(details, "cache_write_tokens", default=0),
    )


class _Anthropic:
    def __init__(self):
        self.text, self.usage = [], {}

    def response(self, s: Span, r: Any):
        s.model = _get(r, "model") or s.model
        s.set_output(_get(r, "content"))
        if u := _get(r, "usage"):
            _anthropic_usage(s, u)
        if stop := _get(r, "stop_reason"):
            s.set(stop_reason=stop)

    def event(self, s: Span, e: Any):
        kind = _get(e, "type")
        if kind == "message_start":
            s.model = _get(e, "message", "model") or s.model
            self._merge(_get(e, "message", "usage"))
        elif kind == "content_block_delta":
            self.text.append(_get(e, "delta", "text", default="") or
                             _get(e, "delta", "partial_json", default=""))
        elif kind == "message_delta":
            self._merge(_get(e, "usage"))
            if stop := _get(e, "delta", "stop_reason"):
                s.set(stop_reason=stop)

    def _merge(self, u):
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                  "cache_creation_input_tokens", "cache_creation"):
            if (v := _get(u, k)) is not None:
                self.usage[k] = v

    def finish(self, s: Span):
        s.set_output("".join(self.text))
        if self.usage:
            _anthropic_usage(s, self.usage)


class _Chat:
    def __init__(self):
        self.text, self.usage = [], None

    def response(self, s: Span, r: Any):
        s.model = _get(r, "model") or s.model
        choice = (_get(r, "choices") or [None])[0]
        s.set_output(_get(choice, "message"))
        if u := _get(r, "usage"):
            _openai_usage(s, u)
        if stop := _get(choice, "finish_reason"):
            s.set(stop_reason=stop)

    def event(self, s: Span, e: Any):
        s.model = _get(e, "model") or s.model
        self.usage = _get(e, "usage") or self.usage
        for choice in _get(e, "choices") or []:
            self.text.append(_get(choice, "delta", "content", default=""))
            if stop := _get(choice, "finish_reason"):
                s.set(stop_reason=stop)

    def finish(self, s: Span):
        s.set_output("".join(self.text))
        if self.usage:
            _openai_usage(s, self.usage)


class _Responses:
    def __init__(self):
        self.final = None

    def response(self, s: Span, r: Any):
        s.model = _get(r, "model") or s.model
        s.set_output(_get(r, "output"))
        if u := _get(r, "usage"):
            _openai_usage(s, u)
        s.set(stop_reason=_get(r, "incomplete_details", "reason") or _get(r, "status"))

    def event(self, s: Span, e: Any):
        if _get(e, "type") in ("response.completed", "response.incomplete", "response.failed"):
            self.final = _get(e, "response")

    def finish(self, s: Span):
        if self.final is not None:
            self.response(s, self.final)


class _Stream:
    """Stands in for the SDK's stream object and ends the span when the stream does."""

    def __init__(self, stream, span: Span, reader):
        self._stream, self._span, self._reader = stream, span, reader

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def _end(self, error=None):
        if not self._span.done:
            self._reader.finish(self._span)
            self._span.tracer.end_span(self._span, error)
            if self._span.attrs.get("own_run"):
                self._span.tracer.end_run(self._span.run, error)

    def __iter__(self):
        error = None
        try:
            for e in self._stream:
                self._reader.event(self._span, e)
                yield e
        except Exception as e:
            error = e
            raise
        finally:
            self._end(error)

    async def __aiter__(self):
        error = None
        try:
            async for e in self._stream:
                self._reader.event(self._span, e)
                yield e
        except Exception as e:
            error = e
            raise
        finally:
            self._end(error)

    def __enter__(self):
        self._stream.__enter__()
        return self

    def __exit__(self, *exc):
        self._end(exc[1])
        return self._stream.__exit__(*exc)

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc):
        self._end(exc[1])
        return await self._stream.__aexit__(*exc)


def _wrap(owner: Any, tracer: Tracer, label: str, reader_cls) -> None:
    original = owner.create
    if getattr(original, "_agentvitals", False):
        return

    def begin(k):
        parent = tracer.current()
        prompt = {x: k[x] for x in ("system", "instructions", "messages", "input") if x in k}
        own = parent is None
        if own:
            parent = tracer.start_run(label, prompt)
        s = tracer.start_span(parent, "llm", label, prompt, k.get("model"))
        if own:
            s.attrs["own_run"] = True
        return s

    def finish(s, r, stream):
        reader = reader_cls()
        if stream:
            return _Stream(r, s, reader)
        reader.response(s, r)
        done(s)
        return r

    def done(s, error=None):
        tracer.end_span(s, error)
        if s.attrs.get("own_run"):
            s.run.set_output(s._output)
            tracer.end_run(s.run, error)

    if inspect.iscoroutinefunction(inspect.unwrap(original)) or type(owner).__name__.startswith("Async"):
        @functools.wraps(original)
        async def create(*a, **k):
            s = begin(k)
            try:
                r = await original(*a, **k)
            except BaseException as e:
                done(s, e)
                raise
            return finish(s, r, k.get("stream"))
    else:
        @functools.wraps(original)
        def create(*a, **k):
            s = begin(k)
            try:
                r = original(*a, **k)
            except BaseException as e:
                done(s, e)
                raise
            return finish(s, r, k.get("stream"))

    create._agentvitals = True
    owner.create = create


def watch(client: Any, tracer: Tracer | None = None) -> Any:
    tracer = tracer or get_tracer()
    found = False
    if hasattr(client, "messages") and hasattr(client.messages, "create"):
        _wrap(client.messages, tracer, "anthropic", _Anthropic)
        found = True
    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        _wrap(client.chat.completions, tracer, "openai", _Chat)
        found = True
    if hasattr(client, "responses") and hasattr(client.responses, "create"):
        _wrap(client.responses, tracer, "openai", _Responses)
        found = True
    if not found:
        raise TypeError(f"watch() takes an OpenAI or Anthropic client, not {type(client).__name__}")
    return client
