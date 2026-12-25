"""Read a finished or running trace and say what looks wrong, with the steps that show it.

Every rule is plain code over the recorded steps. No model is called, so it is free and gives
the same answer each time.
"""

from __future__ import annotations

from collections import defaultdict

from .pricing import lookup

ORDER = {"critical": 0, "warning": 1, "info": 2}


def _finding(rule, severity, title, detail, fix, spans, cost=None):
    return {
        "rule": rule, "severity": severity, "title": title, "detail": detail, "fix": fix,
        "spans": [s["id"] for s in spans], "cost": cost,
    }


def _times(n: int) -> str:
    return "once" if n == 1 else f"{n} times"


def failed(s: dict) -> bool:
    return s["status"] == "error" or bool(s["attrs"].get("tool_error"))


def loops(run, spans):
    groups = defaultdict(list)
    for s in spans:
        if s["kind"] in ("tool", "retriever") and s["input"] is not None and not failed(s):
            groups[(s["name"], s["input"])].append(s)
    for (name, _), g in groups.items():
        if len(g) < 3:
            continue
        same = len({s["output"] for s in g}) == 1
        # Model calls between the first repeat and the last one paid for no new information.
        cost = None
        if same:
            # Position, not time: a coarse clock can give neighbouring steps the same start.
            between = spans[spans.index(g[1]):spans.index(g[-1])]
            cost = sum(s["cost"] or 0 for s in between if s["kind"] == "llm") or None
        yield _finding(
            "loop", "critical" if same else "warning",
            f"{name} was called {len(g)} times with the same input",
            "Every call returned the same result, so the repeats told the agent nothing new."
            if same else "The results differed, so this may be polling rather than a loop.",
            "Tell the agent what it already tried, or stop it with Guard(max_repeats=2).",
            g, cost,
        )


def failures(run, spans):
    groups = defaultdict(list)
    for s in spans:
        # Errors travel up. Only the deepest failing step is the cause.
        if failed(s) and not any(failed(c) and c["parent_id"] == s["id"] for c in spans):
            if "RunStopped" not in (s["error"] or ""):
                groups[s["name"]].append(s)
    for name, g in groups.items():
        message = (g[-1]["error"] or g[-1]["output"] or "no message")[:300]
        if len(g) >= 3:
            yield _finding(
                "retry_storm", "critical", f"{name} failed {len(g)} times", message,
                "Limit retries and back off, or tell the model the tool is unavailable.", g,
            )
        elif run["status"] == "ok":
            yield _finding(
                "hidden_error", "warning", f"{name} failed {_times(len(g))}, but the run finished as ok",
                message, "Check that the final answer doesn't depend on the missing result.", g,
            )
        else:
            yield _finding(
                "error", "critical", f"{name} failed", message, "Start with this step's input.", g,
            )


def empty_retrieval(run, spans):
    hits = []
    for s in spans:
        if s["kind"] == "retriever" and s["status"] == "ok" and s["output"] is not None:
            if s["output"].strip() in ("[]", "", "{}", "null"):
                hits.append(s)
    if hits:
        yield _finding(
            "empty_retrieval", "critical", f"Search found nothing {_times(len(hits))}",
            "The model had no source text to work from here, so anything specific it said came from memory.",
            "Loosen the search filter, or have the agent say that it doesn't know.", hits,
        )


def truncated(run, spans):
    stops = ("max_tokens", "length", "max_output_tokens", "MAX_TOKENS")
    hits = [s for s in spans if s["attrs"].get("stop_reason") in stops]
    if hits:
        yield _finding(
            "truncated", "critical", f"The model was cut off {_times(len(hits))}",
            "It reached its output limit, so its answer or tool call is incomplete.",
            "Raise the output token limit, or ask for a shorter answer.", hits,
        )


def _agent_calls(spans):
    """Model calls grouped by the step name that made them, so parallel agents aren't mixed."""
    names = {s["id"]: s["name"] for s in spans}
    groups = defaultdict(list)
    for s in spans:
        if s["kind"] == "llm" and s["input_tokens"]:
            groups[(names.get(s["parent_id"]), s["name"], s["model"])].append(s)
    return groups.values()


def context_growth(run, spans):
    for g in _agent_calls(spans):
        first, last = g[0]["input_tokens"], g[-1]["input_tokens"]
        if len(g) >= 4 and last >= 3 * first and last >= 4000:
            total = sum(s["input_tokens"] for s in g)
            yield _finding(
                "context_growth", "warning",
                f"The prompt grew {last / first:.0f}x in one run",
                f"It went from {first:,} to {last:,} tokens over {len(g)} calls, {total:,} input tokens in all.",
                "Trim or summarize old tool results before each call.", g,
            )


def no_cache(run, spans):
    for g in _agent_calls(spans):
        if len(g) < 3 or any(s["cache_read"] for s in g):
            continue
        repeated = saving = 0
        for a, b in zip(g, g[1:], strict=False):
            if not a["input"] or not b["input"]:
                continue
            shared = 0
            for x, y in zip(a["input"].removesuffix("]}").removesuffix("]"), b["input"], strict=False):
                if x != y:
                    break
                shared += 1
            tokens = min(a["input_tokens"], int(b["input_tokens"] * shared / len(b["input"])))
            repeated += tokens
            if p := lookup(b["model"], b["started"]):
                saving += tokens * (p.input - p.cache_read) / 1e6
        total = sum(s["input_tokens"] for s in g)
        if repeated >= 5000 and repeated >= 0.4 * total:
            yield _finding(
                "no_cache", "info", f"About {repeated / total:.0%} of the prompt tokens were repeats",
                f"Roughly {repeated:,} of {total:,} tokens were the start of the previous prompt again, and none were read from cache.",
                "Turn on prompt caching, and keep the start of the prompt unchanged between calls.",
                g, saving or None,
            )


def hotspot(run, spans):
    priced = [s for s in spans if s["cost"]]
    total = sum(s["cost"] for s in priced)
    if len(priced) >= 4 and total:
        top = max(priced, key=lambda s: s["cost"])
        if top["cost"] >= 0.6 * total:
            yield _finding(
                "hotspot", "info", f"One call was {top['cost'] / total:.0%} of the cost",
                f"{top['name']} cost ${top['cost']:.4f} of ${total:.4f}.",
                "Optimize this call first.", [top], top["cost"],
            )


def unmeasured(run, spans):
    hits = [s for s in spans if s["kind"] == "llm" and s["status"] == "ok" and s["cost"] is None]
    if hits:
        no_usage = [s for s in hits if s["input_tokens"] is None]
        models = sorted({s["model"] or "unnamed" for s in hits if s["input_tokens"] is not None})
        why = []
        if no_usage:
            why.append(f"{_times(len(no_usage))} the response had no token counts".capitalize() + ".")
        if models:
            why.append(f"No price is known for {', '.join(models)}.")
        yield _finding(
            "unmeasured", "info", f"{len(hits)} model call{'s' * (len(hits) > 1)} not in the cost total",
            " ".join(why), "Add prices with AGENTVITALS_PRICES, or ask the API for usage when streaming.", hits,
        )


def ending(run, spans):
    if run["status"] == "stopped":
        yield _finding(
            "stopped", "warning", "A guard stopped this run",
            (run["error"] or "").removeprefix("RunStopped: "),
            "Look at the last steps before the stop to see what drove it there.", spans[-1:],
        )
    elif run["status"] == "stalled":
        yield _finding(
            "stalled", "critical", "The run never finished",
            "Nothing has been recorded for over 10 minutes. The program probably crashed or was closed.",
            "Look at the last step that started.", [s for s in spans if s["status"] == "running"][-1:],
        )
    elif run["status"] == "error" and not any(failed(s) for s in spans):
        yield _finding("error", "critical", "The run failed outside any recorded step",
                       run["error"] or "", "Wrap more of the agent in span() to narrow it down.", [])


RULES = [loops, failures, empty_retrieval, truncated, context_growth, no_cache, hotspot,
         unmeasured, ending]


def diagnose(run: dict) -> list[dict]:
    found = [f for rule in RULES for f in rule(run, run["spans"])]
    return sorted(found, key=lambda f: ORDER[f["severity"]])


def by_step(run: dict) -> list[dict]:
    """Totals per step name."""
    out: dict[str, dict] = {}
    for s in run["spans"]:
        d = out.setdefault(s["name"], {
            "name": s["name"], "kind": s["kind"], "calls": 0, "errors": 0, "seconds": 0.0,
            "tokens": 0, "cost": 0.0,
        })
        d["calls"] += 1
        d["errors"] += failed(s)
        d["seconds"] += (s["ended"] or s["started"]) - s["started"]
        d["tokens"] += (s["input_tokens"] or 0) + (s["output_tokens"] or 0)
        d["cost"] += s["cost"] or 0
    return list(out.values())


def diff(a: dict, b: dict) -> dict:
    """Two runs side by side, by step name."""
    left = {d["name"]: d for d in by_step(a)}
    right = {d["name"]: d for d in by_step(b)}
    names = list(left) + [n for n in right if n not in left]
    rules = [{f["rule"] for f in diagnose(r)} for r in (a, b)]
    return {
        "steps": [{"name": n, "a": left.get(n), "b": right.get(n)} for n in names],
        "fixed": sorted(rules[0] - rules[1]), "new": sorted(rules[1] - rules[0]),
    }


