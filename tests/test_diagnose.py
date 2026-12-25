from agentvitals.diagnose import diagnose, diff


def rules(run):
    return {f["rule"]: f for f in diagnose(run)}


def llm(t, n, out=10, text=None, **k):
    with t.span("m", "llm", text) as s:
        s.set_usage(n, out, model="claude-sonnet-5-6", **k)
        s.set_output("x")


def tool(t, name, arg, out, kind="tool"):
    with t.span(name, kind, arg) as s:
        s.set_output(out)


def test_healthy_run_has_no_findings(tracer, only_run):
    with tracer.run("a"):
        llm(tracer, 100), tool(tracer, "x", 1, "a"), tool(tracer, "x", 2, "b"), llm(tracer, 150)
    assert diagnose(only_run()) == []


def test_loop_cost_counts_only_the_calls_after_the_first(tracer, only_run):
    tracer.clock = lambda: 1_790_000_000.0  # like Windows, where many steps share one clock tick
    with tracer.run("a"):
        for _ in range(4):
            llm(tracer, 1000, 0)
            tool(tracer, "x", 1, "same")
        llm(tracer, 1000, 0)
    f = rules(only_run())["loop"]
    # The calls that led to repeats 3 and 4. The one before repeat 2 started earlier.
    assert f["severity"] == "critical" and len(f["spans"]) == 4
    assert round(f["cost"], 6) == 0.004


def test_polling_is_only_a_warning(tracer, only_run):
    with tracer.run("a"):
        for i in range(3):
            tool(tracer, "status", 1, f"{i}%")
    assert rules(only_run())["loop"]["severity"] == "warning"


def test_only_the_deepest_failure_is_reported(tracer, only_run):
    try:
        with tracer.run("a"), tracer.span("outer"), tracer.span("inner", "tool"):
            raise ValueError("boom")
    except ValueError:
        pass
    found = diagnose(only_run())
    assert [f["title"] for f in found] == ["inner failed"] and "boom" in found[0]["detail"]


def test_empty_search_truncation_and_unknown_price(tracer, only_run):
    with tracer.run("a"):
        tool(tracer, "find", "q", [], "retriever")
        with tracer.span("m", "llm") as s:
            s.set_usage(5, 5, model="mystery")
            s.set(stop_reason="length")
    found = rules(only_run())
    assert set(found) == {"empty_retrieval", "truncated", "unmeasured"}
    assert "mystery" in found["unmeasured"]["detail"]


def test_context_growth_and_missing_cache(tracer, only_run):
    with tracer.run("a"):
        for i in range(1, 6):
            llm(tracer, 2000 * i, text="word " * 400 * i)
    found = rules(only_run())
    assert "5x" in found["context_growth"]["title"]
    # 2k+4k+6k+8k of 30k tokens repeat the prompt before
    assert "67%" in found["no_cache"]["title"]
    assert round(found["no_cache"]["cost"], 4) == round(20000 * 1.9 / 1e6, 4)


def test_caching_silences_the_cache_tip(tracer, only_run):
    with tracer.run("a"):
        for i in range(1, 6):
            llm(tracer, 2000 * i, text="word " * 400 * i, cache_read=2000 * (i - 1))
    assert "no_cache" not in rules(only_run())


def test_diff(tracer):
    with tracer.run("a"):
        for _ in range(3):
            tool(tracer, "x", 1, "same")
    with tracer.run("b"):
        tool(tracer, "x", 1, "same"), tool(tracer, "y", 1, "z")
    d = diff(tracer.store.run("a"), tracer.store.run("b"))
    assert d["fixed"] == ["loop"] and d["new"] == []
    assert [(s["name"], bool(s["a"]), bool(s["b"])) for s in d["steps"]] == [("x", True, True), ("y", False, True)]
