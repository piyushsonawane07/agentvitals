"""Export a run as OpenTelemetry (OTLP/HTTP JSON, GenAI attribute names), so traces can move to
Jaeger, Grafana, Langfuse, Phoenix or any other OTLP backend."""

from __future__ import annotations

import json
import urllib.request

_OPERATION = {"llm": "chat", "tool": "execute_tool", "retriever": "retrieval", "step": None, "run": "invoke_agent"}


def _value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    return {"stringValue": v if isinstance(v, str) else json.dumps(v)}


def _span(trace_id, s, parent, kind, content) -> dict:
    attrs = {
        "gen_ai.operation.name": _OPERATION[kind],
        "gen_ai.agent.name": s["name"] if kind == "run" else None,
        "gen_ai.tool.name": s["name"] if kind == "tool" else None,
        "gen_ai.request.model": s.get("model"),
        "gen_ai.usage.input_tokens": s.get("input_tokens") if kind == "llm" else None,
        "gen_ai.usage.output_tokens": s.get("output_tokens") if kind == "llm" else None,
        "gen_ai.usage.cache_read.input_tokens": s.get("cache_read"),
        "gen_ai.usage.cache_creation.input_tokens": s.get("cache_write"),
        "agentvitals.cost_usd": s.get("cost") if kind == "llm" else None,
        "agentvitals.input": s["input"] if content else None,
        "agentvitals.output": s["output"] if content else None,
    }
    failed = s["status"] not in ("ok", "running")
    return {
        "traceId": trace_id, "spanId": s["id"].rjust(16, "0"),
        **({"parentSpanId": parent.rjust(16, "0")} if parent else {}),
        "name": s["name"], "kind": 3 if kind == "llm" else 1,
        "startTimeUnixNano": str(int(s["started"] * 1e9)),
        "endTimeUnixNano": str(int((s["ended"] or s["started"]) * 1e9)),
        "attributes": [{"key": k, "value": _value(v)} for k, v in attrs.items() if v is not None],
        "status": {"code": 2, "message": s["error"] or ""} if failed else {},
    }


def to_otlp(run: dict, content: bool = False) -> dict:
    """Prompts and outputs are left out unless content is True, as they may be private."""
    trace_id = run["id"].rjust(32, "0")
    spans = [_span(trace_id, run, None, "run", content)]
    spans += [_span(trace_id, s, s["parent_id"] or run["id"], s["kind"], content) for s in run["spans"]]
    return {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": _value(run["name"])}]},
        "scopeSpans": [{"scope": {"name": "agentvitals"}, "spans": spans}],
    }]}


def send(payload: dict, endpoint: str, headers: dict[str, str]) -> int:
    url = endpoint.rstrip("/")
    if not url.endswith("/v1/traces"):
        url += "/v1/traces"
    req = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status
