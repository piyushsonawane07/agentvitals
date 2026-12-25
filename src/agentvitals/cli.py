from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

from . import __version__
from .diagnose import by_step, diagnose, diff
from .evals import DataError, calibrate, compare, load_jsonl, load_target, run_eval, summarize
from .judge import JudgeError, make_judge
from .store import NotFound, Store
from .tracer import Tracer


def money(x):
    if x is None:
        return "unknown"
    return f"${x:,.2f}" if x >= 1 or not x else f"${x:.4f}" if x >= 0.001 else f"${x:.6f}"


def secs(x):
    return "-" if x is None else f"{x * 1000:.0f} ms" if x < 1 else f"{x:.1f} s"


def pct(x):
    return "-" if x is None else f"{x:.0%}"


def table(rows, head):
    rows = [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    for r in [head, ["-" * w for w in width], *rows]:
        print("  ".join(c.ljust(w) for c, w in zip(r, width, strict=True)).rstrip())


def serve(store, port, open_browser):
    from .server import make_server

    try:
        server = make_server(store, port)
    except OSError as e:
        raise DataError(f"port {port} is not available ({e.strerror}). Try --port {port + 1}") from None
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"AgentVitals is running at {url}\nReading {store.path}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def cmd_ui(a, store):
    serve(store, a.port, not a.no_open)


def cmd_demo(a, _):
    from .demo import build

    path = Path(a.db) if a.db else Path.home() / ".agentvitals" / "demo.db"
    if a.db and path.exists():
        raise DataError(f"{path} already exists, and the demo won't write into it")
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    store = Store(path)
    build(store)
    print("Made sample runs with a scripted model. All names and numbers in them are made up.")
    if not a.no_serve:
        serve(store, a.port, not a.no_open)


def cmd_ls(a, store):
    runs = store.runs(a.limit, evals=a.all)
    if not runs:
        print(f"No runs in {store.path} yet. Try: agentvitals demo")
        return
    table([[r["id"], datetime.fromtimestamp(r["started"]).strftime("%Y-%m-%d %H:%M"), r["name"][:32], r["status"],
            secs(r["duration"]), f"{r['input_tokens'] + r['output_tokens']:,}",
            money(r["cost"]) + ("+" if r["unpriced"] and r["cost"] is not None else "")] for r in runs],
          ["run", "started", "name", "status", "time", "tokens", "cost"])


def cmd_show(a, store):
    run = store.run(a.run)
    found = diagnose(run)
    if a.json:
        print(json.dumps({"run": run, "findings": found}, indent=2))
        return
    print(f"{run['name']}  {run['id']}  {run['status']}  {secs(run['duration'])}  {money(run['cost'])}")
    if run["error"]:
        print(run["error"])
    print()
    for f in found:
        cost = f"  [{money(f['cost'])}]" if f["cost"] else ""
        print(f"{f['severity'].upper():8}  {f['title']}{cost}\n          {f['detail']}\n          Fix: {f['fix']}")
    if not found:
        print("Nothing looks wrong in this run.")
    print()
    table([[s["name"], s["kind"], s["calls"], s["errors"], secs(s["seconds"]), f"{s['tokens']:,}", money(s["cost"])]
           for s in by_step(run)], ["step", "kind", "calls", "errors", "time", "tokens", "cost"])


def cmd_diff(a, store):
    left, right = store.run(a.a), store.run(a.b)
    d = diff(left, right)
    cell = lambda s: f"{s['calls']}x {secs(s['seconds'])} {money(s['cost'])}" if s else "-"  # noqa: E731
    table([["(whole run)", *[f"{r['status']} {secs(r['duration'])} {money(r['cost'])}" for r in (left, right)]]]
          + [[s["name"], cell(s["a"]), cell(s["b"])] for s in d["steps"]], ["step", left["id"], right["id"]])
    print(f"\nProblems gone: {', '.join(d['fixed']) or 'none'}\nNew problems:  {', '.join(d['new']) or 'none'}")


def cmd_report(a, store):
    from .server import file_name, page, view

    kind = "eval" if a.eval else "run"
    data = view(store, [kind, a.id])
    out = Path(a.out or file_name(data))
    out.write_text(page(data), encoding="utf-8")
    print(f"Saved {out.resolve()}")
    if a.open:
        webbrowser.open(out.resolve().as_uri())


def print_eval(e):
    s = summarize(e)
    print(f"{e['name']}  {e['id']}  judge: {e['judge']}")
    print(f"passed {pct(s['pass_rate'])} of {s['scored']}"
          + (f"  ({s['errors']} could not be scored)" if s["errors"] else ""))
    print("  ".join(f"{k}: {v}" for k, v in s["causes"].items()))
    print(f"faithfulness {pct(s['faithfulness'])}  context recall {pct(s['context_recall'])}  completeness {pct(s['completeness'])}")
    if s["bad_quotes"]:
        print(f"{s['bad_quotes']} quotes from the judge were not in the context, so those claims don't count as supported")


def cmd_eval(a, store):
    rows = load_jsonl(a.dataset)
    judge = make_judge(a.judge)
    target = load_target(a.target) if a.target else None
    progress = (lambda i, n: print(f"\r{i}/{n}", end="\n" if i == n else "", file=sys.stderr)) if sys.stderr.isatty() else None
    e = run_eval(rows, judge, a.name or Path(a.dataset).stem, target=target, tracer=Tracer(store),
                 dataset=str(a.dataset), workers=a.workers, progress=progress)
    store.save_eval(e)
    if a.out:
        Path(a.out).write_text(json.dumps(e, indent=1), encoding="utf-8")
    print_eval(e)
    errors = [i for i in e["items"] if "error" in i]
    for i in errors[:3]:
        print(f"  {i['id']}: {i['error']}", file=sys.stderr)
    return 2 if len(errors) == len(e["items"]) else 0


def _load_eval(ref, store):
    if ref.endswith(".json"):
        try:
            e = json.loads(Path(ref).read_text(encoding="utf-8"))
            e["judge"], e["items"]
            return e
        except (ValueError, KeyError, TypeError) as err:
            raise DataError(f"{ref} isn't a file saved by `agentvitals eval --out`: {err}") from None
    return store.eval(ref)


def cmd_gate(a, store):
    c = compare(_load_eval(a.base, store), _load_eval(a.new, store), a.max_drop / 100)
    word = {
        "ok": "PASS", "worse": "FAIL: worse than the baseline", "invalid": "INVALID: too many items could not be scored",
        "unsure": "UNSURE: it dropped, but so few answers changed that it could be chance",
    }[c["verdict"]]
    lines = [word, f"pass rate {pct(c['base_rate'])} -> {pct(c['new_rate'])} on {c['shared']} shared questions",
             f"{len(c['broke'])} got worse, {len(c['fixed'])} got better (p = {c['p']:.3f})"]
    lines += [f"  worse: {i['id']} ({i['cause']}) {i['question'][:80]}" for i in c["broke"]]
    print("\n".join(lines))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### AgentVitals\n```\n" + "\n".join(lines) + "\n```\n")
    return {"ok": 0, "worse": 1, "unsure": 1 if a.strict else 0, "invalid": 2}[c["verdict"]]


def cmd_calibrate(a, _):
    r = calibrate(load_jsonl(a.labels), make_judge(a.judge), a.workers)
    print(f"{r['judge']} against people on {r['n']} answers" + (f" ({r['errors']} failed)" if r["errors"] else ""))
    print(f"precision {r['precision']:.2f}  recall {r['recall']:.2f}  F1 {r['f1']:.2f}  accuracy {r['accuracy']:.2f}  kappa {r['kappa']:.2f}")
    print(f"people flagged {pct(r['human_rate'])}, the judge flagged {pct(r['judge_rate'])}. Flagging every answer would score F1 {r['f1_flag_all']:.2f}.")


def cmd_export(a, store):
    from .otlp import send, to_otlp

    payload = to_otlp(store.run(a.run), a.content)
    if a.endpoint:
        try:
            headers = dict(h.split("=", 1) for h in a.header)
        except ValueError:
            raise DataError("--header should look like NAME=VALUE") from None
        print(f"Sent, the server answered {send(payload, a.endpoint, headers)}")
    else:
        print(json.dumps(payload))


def cmd_rm(a, store):
    for ref in a.runs:
        print(f"Deleted {store.delete_run(ref)}")


def parser():
    p = argparse.ArgumentParser(prog="agentvitals", description="Trace AI agents, find out why a run went wrong, and stop runaway ones.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--db", help="trace file (default: AGENTVITALS_DB, or .agentvitals/traces.db in your home folder)")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def add(name, fn, help):
        s = sub.add_parser(name, help=help, description=help)
        s.set_defaults(fn=fn)
        return s

    for name, fn, help in (("ui", cmd_ui, "open the local web app"),
                           ("demo", cmd_demo, "open the web app with sample data, no API key needed")):
        s = add(name, fn, help)
        s.add_argument("--port", type=int, default=7788)
        s.add_argument("--no-open", action="store_true", help="don't open a browser")
        if name == "demo":
            s.add_argument("--no-serve", action="store_true", help="only write the sample data")
    s = add("ls", cmd_ls, "list recent runs")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--all", action="store_true", help="include the runs made by `eval`")
    s = add("show", cmd_show, "show what looks wrong in a run")
    s.add_argument("run", nargs="?", default="latest", help="run id, name or 'latest'")
    s.add_argument("--json", action="store_true")
    s = add("diff", cmd_diff, "compare two runs step by step")
    s.add_argument("a")
    s.add_argument("b")
    s = add("report", cmd_report, "save a run or eval as one HTML file")
    s.add_argument("id", nargs="?", default="latest")
    s.add_argument("--eval", action="store_true", help="the id is an eval, not a run")
    s.add_argument("-o", "--out")
    s.add_argument("--open", action="store_true")
    s = add("eval", cmd_eval, "score RAG answers and say which part to fix")
    s.add_argument("dataset", help="JSONL with question, facts, and answer and contexts unless --target is used")
    s.add_argument("--target", help="your pipeline, as module:function")
    s.add_argument("--judge", default="lexical", help="lexical (offline), anthropic:MODEL or openai:MODEL")
    s.add_argument("--name")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("-o", "--out", help="also save the result as JSON, for `gate`")
    s = add("gate", cmd_gate, "exit with 1 if a new eval is worse than a baseline, for CI")
    s.add_argument("base", help="eval id, name or .json file")
    s.add_argument("new")
    s.add_argument("--max-drop", type=float, default=5, help="allowed drop in pass rate, in points (default 5)")
    s.add_argument("--strict", action="store_true", help="also fail when the drop could be chance")
    s = add("calibrate", cmd_calibrate, "measure a judge against human labels")
    s.add_argument("labels", help="JSONL with contexts, answer and hallucinated (true or false)")
    s.add_argument("--judge", default="lexical")
    s.add_argument("--workers", type=int, default=4)
    s = add("export", cmd_export, "export a run as OpenTelemetry")
    s.add_argument("run", nargs="?", default="latest")
    s.add_argument("--endpoint", help="send to this OTLP/HTTP address instead of printing")
    s.add_argument("--header", action="append", default=[], metavar="NAME=VALUE")
    s.add_argument("--content", action="store_true", help="include prompts and outputs")
    s = add("rm", cmd_rm, "delete runs")
    s.add_argument("runs", nargs="+")
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # older Windows consoles can't print every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    a = parser().parse_args(argv)
    try:
        store = None if a.command in ("demo", "calibrate") else Store(a.db)
        return a.fn(a, store) or 0
    except (NotFound, DataError, JudgeError, OSError) as e:
        print(f"agentvitals: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
