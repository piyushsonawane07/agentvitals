"""Measure the offline judge against people, on RAGTruth's question answering responses.

    python benchmarks/ragtruth.py            # downloads about 35 MB on the first run

RAGTruth (Niu et al., 2024, https://arxiv.org/abs/2401.00396) has answers written by six models,
with every hallucinated span marked by human annotators. The threshold is chosen on the train
split only. The test split is scored once, with that threshold.

--labels FILE also writes the test split in the format `agentvitals calibrate` reads, so you can
measure a model judge on the same data. --sample N keeps N random rows of it.
"""

import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

from agentvitals.evals import agreement
from agentvitals.judge import LexicalJudge, sentences

URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"


def load(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ("source_info", "response"):
        path = folder / f"{name}.jsonl"
        if not path.exists():
            print("downloading", path.name, file=sys.stderr)
            urllib.request.urlretrieve(URL + path.name, path)
        tables[name] = [json.loads(line) for line in path.open(encoding="utf-8")]
    sources = {s["source_id"]: s for s in tables["source_info"] if s["task_type"] == "QA"}
    out = {"train": [], "test": []}
    for r in tables["response"]:
        s = sources.get(r["source_id"])
        if s is None:
            continue
        passages = re.split(r"\n*passage \d+:", s["source_info"]["passages"])
        out[r["split"]].append({
            "id": r["id"], "question": s["source_info"]["question"], "answer": r["response"],
            "contexts": [p.strip() for p in passages if p.strip()],
            "hallucinated": bool(r["labels"]),
        })
    return out


def risks(rows, judge):
    """The riskiest sentence decides whether an answer is flagged."""
    return [
        (r["hallucinated"], max((judge.risk(s, r["contexts"]) for s in sentences(r["answer"])), default=0.0))
        for r in rows
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--sample", type=int)
    args = ap.parse_args()
    rows, judge = load(args.data), LexicalJudge()

    if args.labels:
        test = rows["test"]
        if args.sample:
            test = random.Random(0).sample(test, args.sample)
        args.labels.write_text("".join(json.dumps(r) + "\n" for r in test), encoding="utf-8")
        print(f"wrote {len(test)} rows to {args.labels}")
        return

    train = risks(rows["train"], judge)
    f1 = {t / 100: agreement([(h, x >= t / 100) for h, x in train])["f1"] for t in range(5, 101, 5)}
    best = max(f1, key=f1.get)
    print("train F1 by threshold:", "  ".join(f"{t:.2f}:{v:.3f}" for t, v in f1.items()))
    print(f"best on train: {best:.2f}   in use: {judge.threshold:.2f}")
    test = agreement([(h, x >= judge.threshold) for h, x in risks(rows["test"], judge)])
    print("test:", json.dumps({k: round(v, 3) for k, v in test.items()}))


if __name__ == "__main__":
    main()
