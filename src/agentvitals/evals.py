"""Run a test set, compare two versions, and check a judge against human labels."""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .judge import SUPPORTED, grade
from .tracer import Tracer

CAUSES = ("ok", "retrieval", "generation", "hallucination")


class DataError(ValueError):
    pass


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise DataError(f"{path} line {n}: {e}") from None
        if not isinstance(row, dict):
            raise DataError(f"{path} line {n}: expected an object")
        rows.append(row)
    if not rows:
        raise DataError(f"{path} is empty")
    return rows


def load_target(spec: str) -> Callable:
    """'module:function' or 'path/to/file.py:function'."""
    module, sep, name = spec.rpartition(":")
    if not sep or not module or not name:
        raise DataError(f"--target should look like my_app:answer, not {spec!r}")
    if module.endswith(".py"):
        path = Path(module).resolve()
        sys.path.insert(0, str(path.parent))
        module = path.stem
    else:
        sys.path.insert(0, os.getcwd())
    try:
        return getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise DataError(f"could not load {spec}: {e}") from None


def _texts(contexts) -> list[str]:
    if isinstance(contexts, str):
        contexts = [contexts]
    return [c if isinstance(c, str) else getattr(c, "page_content", None) or str(c) for c in contexts or []]


def run_eval(
    rows: list[dict], judge, name: str, *, target: Callable | None = None,
    tracer: Tracer | None = None, dataset: str | None = None, workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Score every row. A row that fails is kept with its error and left out of the scores."""
    ids = [str(r.get("id", i)) for i, r in enumerate(rows, 1)]
    if len(set(ids)) != len(ids):
        raise DataError("two rows have the same id")
    for id, r in zip(ids, rows, strict=True):
        need = ["question"] if target else ["question", "answer", "contexts"]
        if missing := [k for k in need if k not in r]:
            raise DataError(f"row {id} has no {', '.join(missing)}")

    def one(pair):
        id, row = pair
        item = {"id": id, "question": row["question"], "expected": list(row.get("facts") or [])}
        try:
            if target:
                with tracer.run(f"{name}: {id}", row["question"], tags=["eval", name]) as r:
                    item["run_id"] = r.id
                    t0 = tracer.clock()
                    out = target(row["question"])
                    item["seconds"] = tracer.clock() - t0
                    if not isinstance(out, dict) or "answer" not in out or "contexts" not in out:
                        raise DataError('the target must return {"answer": ..., "contexts": [...]}')
                    r.set_output(out["answer"])
                item["cost"] = _cost(tracer, item["run_id"])
            else:
                out = row
            item["answer"] = str(out["answer"])
            item["contexts"] = _texts(out["contexts"])
            labels = judge.label(row["question"], item["contexts"], item["answer"], item["expected"])
            item |= grade(labels, item["contexts"])
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {e}"
        return item

    items = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for item in pool.map(one, zip(ids, rows, strict=True)):
            items.append(item)
            if progress:
                progress(len(items), len(rows))
    return {
        "id": uuid.uuid4().hex[:12], "name": name, "created": time.time(), "judge": judge.name,
        "dataset": dataset, "items": items,
    }


def _cost(tracer: Tracer, run_id: str) -> float | None:
    run = tracer.store.run(run_id)
    return None if run["unpriced"] else run["cost"] or 0.0


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(e: dict) -> dict:
    scored = [i for i in e["items"] if "error" not in i]
    n = len(scored)
    return {
        "items": len(e["items"]), "scored": n, "errors": len(e["items"]) - n,
        "pass_rate": sum(i["cause"] == "ok" for i in scored) / n if n else None,
        "causes": {c: sum(i["cause"] == c for i in scored) for c in CAUSES},
        "faithfulness": _mean(i["faithfulness"] for i in scored),
        "context_recall": _mean(i["context_recall"] for i in scored),
        "completeness": _mean(i["completeness"] for i in scored),
        "bad_quotes": sum(not c["quote_ok"] for i in scored for c in i["claims"]),
        "cost": _mean(i.get("cost") for i in scored),
        "seconds": _mean(i.get("seconds") for i in scored),
    }


def compare(base: dict, new: dict, max_drop: float = 0.05) -> dict:
    """Is `new` worse than `base` by more than chance would explain?

    Both versions answered the same questions, so only the questions whose result changed carry
    information. If the versions were equally good, a changed question would be as likely to
    get better as worse. `p` is the chance of seeing at least this many get worse (an exact
    one-sided McNemar test).
    """
    if base["judge"] != new["judge"]:
        raise DataError(
            f"these were scored by different judges ({base['judge']} and {new['judge']}), so they can't be compared"
        )
    a = {i["id"]: i for i in base["items"] if "error" not in i}
    b = {i["id"]: i for i in new["items"] if "error" not in i}
    for id in a.keys() & b.keys():
        if a[id]["question"] != b[id]["question"]:
            raise DataError(f"item {id} asks a different question in each, so these are different test sets")
    shared = [id for id in a if id in b]
    if not shared:
        raise DataError("the two evals have no scored items in common")
    ok = lambda i: i["cause"] == "ok"  # noqa: E731
    broke = [id for id in shared if ok(a[id]) and not ok(b[id])]
    fixed = [id for id in shared if not ok(a[id]) and ok(b[id])]
    k, n = len(broke), len(broke) + len(fixed)
    p = sum(math.comb(n, x) for x in range(k, n + 1)) / 2**n if n else 1.0
    n_items = len(shared)
    drop = (k - len(fixed)) / n_items
    total = len(base["items"]) + len(new["items"])
    errors = total - len(a) - len(b)
    if errors > 0.1 * total:
        verdict = "invalid"
    elif drop > max_drop:
        verdict = "worse" if p < 0.05 else "unsure"
    else:
        verdict = "ok"
    return {
        "verdict": verdict, "shared": n_items, "errors": errors, "drop": drop, "p": p,
        "base_rate": sum(ok(a[i]) for i in shared) / n_items,
        "new_rate": sum(ok(b[i]) for i in shared) / n_items,
        "broke": [{"id": i, "question": b[i]["question"], "cause": b[i]["cause"]} for i in broke],
        "fixed": [{"id": i, "question": b[i]["question"], "was": a[i]["cause"]} for i in fixed],
    }


def agreement(pairs: list[tuple[bool, bool]]) -> dict:
    """How well a judge's flags match human labels. Pairs are (human, judge)."""
    tp = sum(h and j for h, j in pairs)
    fp = sum(j and not h for h, j in pairs)
    fn = sum(h and not j for h, j in pairs)
    n = len(pairs)
    tn = n - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return {
        "n": n, "human_rate": (tp + fn) / n, "judge_rate": (tp + fp) / n,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "accuracy": (tp + tn) / n,
        "kappa": ((tp + tn) / n - chance) / (1 - chance) if chance < 1 else 0.0,
        # What you'd score by flagging everything. A judge has to beat this to be worth using.
        "f1_flag_all": 2 * (tp + fn) / (n + tp + fn) if tp + fn else 0.0,
    }


def calibrate(rows: list[dict], judge, workers: int = 4) -> dict:
    """Rows need contexts, answer and hallucinated (true or false, decided by a person)."""
    for n, r in enumerate(rows, 1):
        if not isinstance(r.get("hallucinated"), bool) or "answer" not in r or "contexts" not in r:
            raise DataError(f"row {n} needs contexts, answer and hallucinated (true or false)")

    def one(r):
        contexts = _texts(r["contexts"])
        try:
            labels = judge.label(r.get("question", ""), contexts, r["answer"], [])
        except Exception as e:
            return e
        g = grade(labels, contexts)
        return r["hallucinated"], any(c["verdict"] != SUPPORTED or not c["quote_ok"] for c in g["claims"])

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, rows))
    pairs = [x for x in results if isinstance(x, tuple)]
    if not pairs:
        raise DataError(f"every row failed, the last with: {results[-1]}")
    return {**agreement(pairs), "errors": len(rows) - len(pairs), "judge": judge.name}
