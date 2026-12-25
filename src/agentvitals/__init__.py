"""AgentVitals: trace AI agents, diagnose what went wrong, stop runaway runs."""

from .guard import Guard, RunStopped
from .tracer import Tracer, get_tracer, run, span, trace

__version__ = "0.1.0"
__all__ = ["Guard", "RunStopped", "Tracer", "get_tracer", "run", "span", "trace", "watch"]


def watch(client, tracer=None):
    """Trace every call made through an OpenAI or Anthropic client. Returns the same client."""
    from .clients import watch as _watch

    return _watch(client, tracer)
