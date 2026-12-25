import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from agentvitals.cli import main
from agentvitals.demo import build
from agentvitals.otlp import to_otlp
from agentvitals.server import make_server, page, view
from agentvitals.store import Store


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    s = Store(tmp_path_factory.mktemp("d") / "demo.db")
    build(s)
    return s


@pytest.fixture
def get(demo):
    server = make_server(demo, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch(path, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers)
        try:
            with opener.open(req) as r:
                return r.status, r.read().decode(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers
    yield fetch
    server.shutdown()
    server.server_close()


def test_every_view(get, demo):
    runs = json.loads(get("/api/runs")[1])["runs"]
    evals = json.loads(get("/api/evals")[1])["evals"]
    assert len(runs) == 30 and len(json.loads(get("/api/runs/all")[1])["runs"]) == 70
    assert {r["findings"][0]["title"] for r in runs if r["findings"]} >= {"get_order was called 8 times with the same input", "book_flight failed 4 times"}
    a, b = runs[0]["id"], runs[1]["id"]
    for path in (f"run/{a}", f"diff/{a}/{b}", f"eval/{evals[0]['id']}", f"compare/{evals[1]['id']}/{evals[0]['id']}"):
        assert get("/api/" + path)[0] == 200
        code, body, headers = get("/report/" + path)
        assert code == 200 and re.fullmatch(r'attachment; filename="agentvitals-[\w-]+\.html"', headers["Content-Disposition"])
        assert json.loads(re.search(r'type="application/json">(.*?)</script>', body, re.S)[1])["view"] == path.split("/")[0]


def test_use_cases_each_show_their_problem_and_a_fix(get, tracer):
    cases = {c["agent"]: c for c in json.loads(get("/api/usecases")[1])["cases"]}
    rules = {k: [[f["rule"] for f in c[side]["findings"]] for side in ("before", "after")] for k, c in cases.items() if c["kind"] == "run"}
    assert rules == {
        "support-agent": [["loop", "context_growth"], ["stopped"]],
        "travel-agent": [["retry_storm"], []],
        "sales-analyst": [["hidden_error"], []],
        "invoice-reader": [["truncated"], []],
        "coding-agent": [["context_growth"], ["context_growth", "stopped"]],
        "research-team": [[], []],
        "hr-assistant": [["empty_retrieval"], []],
    }
    team = cases["research-team"]
    assert team["after"]["duration"] < team["before"]["duration"] and team["after"]["cost"] < team["before"]["cost"]
    assert cases["handbook"]["before"]["summary"]["pass_rate"] < cases["handbook"]["after"]["summary"]["pass_rate"]
    assert view(tracer.store, ["usecases"])["cases"] == []  # your own database has none


def test_bad_requests(get):
    assert get("/api/run/nope")[0] == get("/x")[0] == get("/report/runs")[0] == 404
    assert get("/api/runs", Host="evil.example:7788")[0] == 403


def test_recorded_html_cannot_run_in_a_report(tracer):
    evil = "</script><script>alert(1)</script>"
    with tracer.run(evil, evil):
        pass
    html = page(view(tracer.store, ["run", "latest"]))
    assert html.count("<script") == page().count("<script")


def test_otlp_is_valid(demo):
    trace_pb2 = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    from google.protobuf.json_format import ParseDict

    run = next(r for r in demo.runs(evals=False) if r["llm_calls"] == 9)
    payload = to_otlp(demo.run(run["id"]))
    assert "KL-20417" not in json.dumps(payload)  # content is opt-in
    for s in payload["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        assert len(s["traceId"]) == 32 and len(s["spanId"]) == 16
    msg = ParseDict(payload, trace_pb2.ExportTraceServiceRequest())
    assert len(msg.resource_spans[0].scope_spans[0].spans) == 18


def test_cli(tmp_path, capsys, monkeypatch):
    db = ["--db", str(tmp_path / "x.db")]
    assert main([*db, "demo", "--no-serve"]) == 0
    assert main([*db, "demo", "--no-serve"]) == 2  # won't write over an existing file
    capsys.readouterr()
    for args in (["ls"], ["show"], ["show", "--json"], ["diff", "support-agent", "latest"], ["export"]):
        assert main([*db, *args]) == 0
    assert main([*db, "show", "missing"]) == 2
    out = tmp_path / "r.html"
    assert main([*db, "report", "--eval", "handbook-v1", "-o", str(out)]) == 0 and "handbook-v1" in out.read_text(encoding="utf-8")

    (tmp_path / "my_app.py").write_text(
        "def answer(q):\n    return {'answer': 'Open until 9.', 'contexts': ['Open until 9.']}\n"
        "def bad(q):\n    return {'answer': 'No idea about it.', 'contexts': ['Open until 9.']}\n")
    data = tmp_path / "q.jsonl"
    data.write_text("".join(json.dumps({"id": i, "question": f"q{i}", "facts": ["Open until 9"]}) + "\n" for i in range(8)), encoding="utf-8")
    for fn in ("answer", "bad"):
        assert main([*db, "eval", str(data), "--target", f"{tmp_path / 'my_app.py'}:{fn}", "--name", fn, "-o", str(tmp_path / f"{fn}.json")]) == 0
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert main([*db, "gate", "answer", "answer"]) == 0
    assert main([*db, "gate", str(tmp_path / "answer.json"), "bad"]) == 1
    assert "FAIL" in summary.read_text(encoding="utf-8")
