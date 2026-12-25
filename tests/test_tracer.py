import asyncio
import subprocess
import sys
import threading

import pytest

from agentvitals import Guard, RunStopped
from agentvitals.capture import LIMIT, redact, to_text
from agentvitals.pricing import Usage, cost
from agentvitals.store import NotFound, Store
from agentvitals.tracer import Tracer


def test_nesting_and_totals(tracer, only_run):
    with tracer.run("agent", "hi", tags=["x"]) as r:
        with tracer.span("outer"):
            with tracer.span("call", "llm", "p") as s:
                s.set_usage(1000, 100, cache_read=400, model="claude-sonnet-5-6")
                s.set_output("yo")
        r.set_output("done")
    run = only_run()
    outer, call = run["spans"]
    assert (run["status"], run["output"], run["tags"]) == ("ok", "done", ["x"])
    assert outer["parent_id"] is None and call["parent_id"] == outer["id"]
    assert run["cost"] == pytest.approx((600 * 2 + 400 * 0.1 + 100 * 10) / 1e6)


def test_error_is_recorded_and_raised(tracer, only_run):
    with pytest.raises(KeyError):
        with tracer.run("agent"), tracer.span("t", "tool"):
            raise KeyError("x")
    run = only_run()
    assert run["status"] == run["spans"][0]["status"] == "error"
    assert "KeyError" in run["error"]


def test_decorator_sync_async_and_methods(tracer, only_run):
    class Tools:
        @tracer.trace(kind="tool")
        def add(self, a, b=2):
            return a + b

    @tracer.trace(kind="retriever", name="find")
    async def find(q):
        await asyncio.sleep(0)
        return [q]

    async def main():
        with tracer.run("agent"):
            assert Tools().add(1) == 3
            return await asyncio.gather(find("a"), find("b"))

    assert asyncio.run(main()) == [["a"], ["b"]]
    spans = only_run()["spans"]
    assert spans[0]["input"] == '{"a": 1}' and spans[0]["output"] == "3"
    assert [s["name"] for s in spans[1:]] == ["find", "find"]
    assert all(s["parent_id"] is None for s in spans)  # concurrent calls are siblings


def test_span_outside_a_run_gets_its_own(tracer, only_run):
    with tracer.span("alone", "tool") as s:
        s.set_output("x")
    assert only_run()["output"] == "x"


def test_another_process_sees_a_run_while_it_is_going(tracer):
    code = "import sys; from agentvitals.store import Store; r = Store(sys.argv[1]).run('latest'); print(r['status'], len(r['spans']))"
    with tracer.run("agent"), tracer.span("s"):
        out = subprocess.run([sys.executable, "-c", code, str(tracer.store.path)], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["running", "1"]


def test_two_processes_write_at_once(tracer):
    code = """if 1:
        import sys
        from agentvitals import Tracer
        t = Tracer(sys.argv[1])
        for i in range(50):
            with t.run("p"), t.span("s"): pass
        """
    ps = [subprocess.Popen([sys.executable, "-c", code, str(tracer.store.path)]) for _ in range(3)]
    assert [p.wait() for p in ps] == [0, 0, 0]
    runs = tracer.store.runs()
    assert len(runs) == 150 and all(r["status"] == "ok" and r["spans"] == 1 for r in runs)


def test_threads(tracer):
    def work():
        for _ in range(20):
            with tracer.run("t"), tracer.span("s"):
                pass
    ts = [threading.Thread(target=work) for _ in range(5)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(tracer.store.runs()) == 100


def test_a_broken_database_does_not_break_the_agent(tracer, capsys):
    with tracer.run("agent"):
        tracer.store._db.execute("DROP TABLE spans")
        with tracer.span("s"):
            answer = 42
    assert answer == 42 and "could not save" in capsys.readouterr().err


def test_refs(tracer):
    for n in ("a", "b"):
        with tracer.run(n):
            pass
    s = tracer.store
    assert s.run("latest")["name"] == s.run("b")["name"] == "b"
    assert s.run(s.run("a")["id"][:8])["name"] == "a"
    for bad in ("%", s.run("a")["id"][:3]):
        with pytest.raises(NotFound):
            s.run(bad)
    s.delete_run("a")
    assert len(s.runs()) == 1


def test_run_left_open_shows_as_stalled(tmp_path):
    t = Tracer(tmp_path / "t.db", clock=lambda: 1000.0)
    t.start_run("crashed")
    assert Store(tmp_path / "t.db").run("latest")["status"] == "stalled"


# Guard

def test_guard_stops_repeats_and_stays_stopped(tracer, only_run):
    def call(arg):
        with tracer.span("look", "tool", {"q": arg}):
            pass

    with pytest.raises(RunStopped):
        with tracer.run("a", guard=Guard(max_repeats=2)):
            call(1), call(2), call(1)
            try:
                call(1)
            except RunStopped:
                pass  # what a framework that swallows errors would do
            call(3)
    run = only_run()
    assert run["status"] == "stopped" and len(run["spans"]) == 3
    assert "2 times with the same input" in run["error"]


def test_guard_swallowed_stop_still_marks_the_run(tracer, only_run):
    with tracer.run("a", guard=Guard(max_llm_calls=0)):
        try:
            with tracer.span("m", "llm"):
                pass
        except RunStopped:
            pass
    assert only_run()["status"] == "stopped"


@pytest.mark.parametrize("guard,usage,text", [
    (Guard(max_cost_usd=0.001), dict(input_tokens=1000, model="claude-opus-5-6"), "cost $0.0040"),
    (Guard(max_tokens=100), dict(input_tokens=100, model="claude-opus-5-6"), "100 tokens"),
    (Guard(max_cost_usd=1), dict(input_tokens=1, model="mystery"), "no price is known"),
    (Guard(max_cost_usd=1), None, "didn't report"),
])
def test_guard_limits(tracer, guard, usage, text):
    with pytest.raises(RunStopped, match=text.replace("$", r"\$")):
        with tracer.run("a", guard=guard):
            for _ in range(2):
                with tracer.span("m", "llm") as s:
                    if usage:
                        s.set_usage(**usage)


def test_guard_time(tmp_path):
    now = [0.0]
    t = Tracer(tmp_path / "t.db", clock=lambda: now[0])
    with pytest.raises(RunStopped, match="limit"):
        with t.run("a", guard=Guard(max_seconds=5)):
            now[0] = 6
            with t.span("x", "tool"):
                pass


# Prices and stored text

def test_prices(monkeypatch, tmp_path):
    u = Usage(1_000_000, 0)
    assert cost("claude-opus-5-6", u) == cost("us.anthropic.claude-opus-5-6-v1:0", u) == 4
    assert cost("claude-haiku-4-5-20251001", u) == 1
    assert cost("claude-opus-9", u) is None and cost(None, u) is None
    assert cost("claude-haiku-5-5", Usage(100_000)) == pytest.approx(0.01)
    assert cost("claude-haiku-5-5", Usage(200_000)) == pytest.approx(0.10)  # long prompts cost more
    assert cost("claude-opus-5-6", Usage(100, cache_write=100, cache_write_1h=40)) == pytest.approx((60 * 5 + 40 * 8) / 1e6)
    dec, jan = 1798156800, 1798848000  # 2026-12-25, 2027-01-02
    assert cost("gemini-3.8-flash", u, jan) == 2 * cost("gemini-3.8-flash", u, dec) == 1.5
    f = tmp_path / "p.json"
    f.write_text('{"mine": {"input": 1, "output": 2}}')
    monkeypatch.setenv("AGENTVITALS_PRICES", str(f))
    assert cost("mine", u) == 1


def test_redaction():
    text = redact("key sk-ant-abc123def456ghi789 mail a.b@example.com Authorization: Bearer abcdefghijklmnop1234")
    assert "sk-ant" not in text and "example.com" not in text and "abcdefghijklmnop" not in text
    assert to_text({"api_key": "hunter2", "max_tokens": 5}) == '{"api_key": "[secret]", "max_tokens": 5}'
    long = to_text("x" * (LIMIT - 4) + " sk-ant-abc123def456ghi789")
    assert "sk-" not in long  # removed before cutting, so no half key is left


def test_capture_off(tmp_path):
    t = Tracer(tmp_path / "t.db", capture=False)
    with t.run("a", "private") as r, t.span("s", "tool", "private") as s:
        s.set_output("private")
        r.set_output("private")
    run = t.store.run("latest")
    assert "private" not in str(run)
