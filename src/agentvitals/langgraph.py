"""LangGraph and LangChain support through callbacks, so nodes need no changes:

    from agentvitals.langgraph import AgentVitals
    graph.invoke(state, config={"callbacks": [AgentVitals()]})
"""

from __future__ import annotations

import functools
import sys
import threading
import traceback
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import var_child_runnable_config

from .guard import Guard, RunStopped
from .tracer import Run, Span, Tracer, _finders, get_tracer


def _safe(method):
    """raise_error lets a Guard stop the graph. Anything else that fails in here is our bug,
    and must not take the agent down with it."""

    @functools.wraps(method)
    def wrapper(self, *a, **k):
        try:
            return method(self, *a, **k)
        except RunStopped:
            raise
        except Exception:
            if not self._warned:
                self._warned = True
                print("agentvitals: could not record a step:", file=sys.stderr)
                traceback.print_exc()

    return wrapper


class AgentVitals(BaseCallbackHandler):
    raise_error = True
    run_inline = True  # keep start and end in order in async graphs

    def __init__(
        self, name: str | None = None, *, tags=(), guard: Guard | None = None,
        tracer: Tracer | None = None,
    ):
        self.tracer = tracer or get_tracer()
        self.name = name
        self.tags = tags
        self.guard = guard
        self._warned = False
        self._spans: dict[Any, Span] = {}  # LangChain run id -> our span
        self._borrowed: set = set()  # steps we skip, which point at their parent's span
        self._lock = threading.Lock()

    def _put(self, run_id, s: Span, borrowed=False):
        with self._lock:
            self._spans[run_id] = s
            if borrowed:
                self._borrowed.add(run_id)

    def _start(self, run_id, parent_id, kind, name, input, model=None):
        parent = self._spans.get(parent_id)
        if parent is None:
            parent = self.tracer.current()
        if parent is None:  # a model or tool called on its own, outside any chain
            parent = self.tracer.start_run(self.name or name, input, self.tags, self.guard)
            s = self.tracer.start_span(parent, kind, name, input, model)
            s.attrs["_own_run"] = True
        else:
            s = self.tracer.start_span(parent, kind, name, input, model)
        self._put(run_id, s)

    def _end(self, run_id, output=None, error=None):
        with self._lock:
            s = self._spans.pop(run_id, None)
            borrowed = run_id in self._borrowed
            self._borrowed.discard(run_id)
        if s is None or borrowed:
            return
        s.set_output(output)
        if isinstance(s, Run):
            self.tracer.end_run(s, error)
            return
        own_run = s.attrs.pop("_own_run", False)
        self.tracer.end_span(s, error)
        if own_run:
            s.run.set_output(output)
            self.tracer.end_run(s.run, error)

    @_safe
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None,
                       metadata=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        parent = self._spans.get(parent_run_id)
        if parent is None:
            outer = self.tracer.current()
            if outer is None:
                self._put(run_id, self.tracer.start_run(
                    self.name or name, inputs, self.tags, self.guard))
            else:
                self._put(run_id, self.tracer.start_span(outer, "step", self.name or name, inputs))
            return
        # LangGraph also reports its own plumbing. Show nodes, and pass over the rest.
        node = (metadata or {}).get("langgraph_node")
        if (node and name != node) or "langsmith:hidden" in (tags or []):
            self._put(run_id, parent, borrowed=True)
            return
        self._put(run_id, self.tracer.start_span(parent, "step", name, inputs))

    @_safe
    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id, outputs)

    @_safe
    def on_chain_error(self, error, *, run_id, **kwargs):
        # A pause for human input arrives as an exception, but nothing went wrong.
        if any(c.__name__ == "GraphBubbleUp" for c in type(error).__mro__):
            self._end(run_id, "[paused for input]")
        else:
            self._end(run_id, error=error)

    def _model(self, serialized, metadata, kwargs):
        params = kwargs.get("invocation_params") or {}
        return (
            params.get("model") or params.get("model_name")
            or (metadata or {}).get("ls_model_name")
        )

    @_safe
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None,
                            metadata=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "chat model"
        self._start(run_id, parent_run_id, "llm", name, messages[0] if messages else None,
                    self._model(serialized, metadata, kwargs))

    @_safe
    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, metadata=None,
                     **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "llm"
        self._start(run_id, parent_run_id, "llm", name, prompts[0] if len(prompts) == 1 else prompts,
                    self._model(serialized, metadata, kwargs))

    @_safe
    def on_llm_end(self, response, *, run_id, **kwargs):
        s = self._spans.get(run_id)
        gens = [g for group in response.generations for g in group]
        message = getattr(gens[0], "message", None) if gens else None
        if s and message is not None:
            info = message.response_metadata or {}
            # Keep the requested name if the provider reports none.
            model = info.get("model_name") or info.get("model") or s.model
            s.model = model
            if u := getattr(message, "usage_metadata", None):
                d = u.get("input_token_details") or {}
                one_hour = d.get("ephemeral_1h_input_tokens") or 0
                write = d.get("cache_creation") or (
                    one_hour + (d.get("ephemeral_5m_input_tokens") or 0))
                s.set_usage(
                    u.get("input_tokens", 0), u.get("output_tokens", 0),
                    cache_read=d.get("cache_read") or 0, cache_write=write,
                    cache_write_1h=min(one_hour, write),
                )
            if stop := info.get("finish_reason") or info.get("stop_reason"):
                s.set(stop_reason=str(stop))
        self._end(run_id, message if message is not None else (gens[0].text if gens else None))

    @_safe
    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    @_safe
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None,
                      **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._start(run_id, parent_run_id, "tool", name, inputs if inputs is not None else input_str)

    @_safe
    def on_tool_end(self, output, *, run_id, **kwargs):
        # LangGraph's ToolNode turns a tool's exception into a message with status "error".
        s = self._spans.get(run_id)
        if s and getattr(output, "status", None) == "error":
            s.set(tool_error=True)
        self._end(run_id, getattr(output, "content", output))

    @_safe
    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)

    @_safe
    def on_retriever_start(self, serialized, query, *, run_id, parent_run_id=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "retriever"
        self._start(run_id, parent_run_id, "retriever", name, query)

    @_safe
    def on_retriever_end(self, documents, *, run_id, **kwargs):
        self._end(run_id, list(documents))

    @_safe
    def on_retriever_error(self, error, *, run_id, **kwargs):
        self._end(run_id, error=error)


def _from_langchain() -> Span | None:
    """The span of the LangGraph node this code is running in, so that `span()` and `watch()`
    used inside a node land under it."""
    config = var_child_runnable_config.get()
    manager = (config or {}).get("callbacks")
    parent = getattr(manager, "parent_run_id", None)
    for h in getattr(manager, "handlers", None) or []:
        if isinstance(h, AgentVitals) and parent in h._spans:
            return h._spans[parent]
    return None


_finders.append(_from_langchain)
