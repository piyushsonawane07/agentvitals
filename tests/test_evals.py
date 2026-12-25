
import pytest

from agentvitals.evals import DataError, agreement, calibrate, compare, run_eval, summarize
from agentvitals.judge import JudgeError, LexicalJudge, check_labels, grade, quote_found

CTX = ["The lamp runs for 12 hours on one charge.", "Returns are accepted within 30 days."]


def labels(claims=(), facts=()):
    return {"claims": [dict(zip(("text", "verdict", "quote"), c, strict=True)) for c in claims],
            "facts": [dict(zip(("text", "context_quote", "in_answer"), f, strict=True)) for f in facts]}


def test_invented_quote_does_not_count():
    g = grade(labels([("a", "supported", "runs for 12 hours"), ("b", "supported", "runs for 13 hours")]), CTX)
    assert g["faithfulness"] == 0.5 and g["cause"] == "hallucination"
    assert [c["quote_ok"] for c in g["claims"]] == [True, False]


def test_quotes_match_whole_words_and_ignore_punctuation():
    assert quote_found("\u201cRuns for 12 hours,\u201d", CTX)
    assert not quote_found("runs for 1", CTX) and not quote_found("", CTX)
    assert not quote_found("one charge Returns are", CTX)  # can't span two sources


@pytest.mark.parametrize("facts,claims,cause", [
    ([("f", "", False)], [], "retrieval"),
    ([("f", "within 30 days", False)], [], "generation"),
    ([("f", "within 30 days", True)], [("c", "not_found", "")], "hallucination"),
    ([("f", "within 30 days", True)], [("c", "supported", "30 days")], "ok"),
    # Made something up because search failed: search is the thing to fix.
    ([("f", "", False)], [("c", "not_found", "")], "retrieval"),
])
def test_cause(facts, claims, cause):
    assert grade(labels(claims, facts), CTX)["cause"] == cause


@pytest.mark.parametrize("text", [
    "no", "[]", '{"claims": []}', '{"claims": [{"text": "a", "verdict": "maybe"}], "facts": []}',
    '{"claims": [], "facts": []}', '{"claims": [], "facts": [{"context_quote": "", "in_answer": "yes"}]}',
])
def test_bad_judge_replies_are_errors(text):
    with pytest.raises(JudgeError):
        check_labels(text, ["one fact"])


def test_lexical_judge():
    def cause(answer, facts=()):
        return grade(LexicalJudge().label("q", CTX, answer, list(facts)), CTX)
    assert cause("The lamp runs for 12 hours.")["cause"] == "ok"
    assert cause("The lamp runs for 15 hours.")["cause"] == "hallucination"
    assert cause("I don't know.")["faithfulness"] is None
    assert cause("Returns are accepted.", ["within 30 days"])["cause"] == "generation"


ROWS = [{"id": i, "question": f"q{i}", "facts": ["within 30 days"]} for i in range(4)]


def test_target_is_traced_and_failures_are_kept(tracer):
    def target(q):
        if q == "q0":
            raise RuntimeError("down")
        with tracer.span("find", "retriever", q):
            return {"answer": "Returns are accepted within 30 days.", "contexts": CTX if q != "q1" else CTX[:1]}

    e = run_eval(ROWS, LexicalJudge(), "v1", target=target, tracer=tracer)
    s = summarize(e)
    assert (s["items"], s["scored"], s["errors"]) == (4, 3, 1)
    assert s["causes"]["retrieval"] == 1 and s["causes"]["ok"] == 2
    run = tracer.store.run(e["items"][1]["run_id"])
    assert run["spans"][0]["name"] == "find"
    tracer.store.save_eval(e)
    assert tracer.store.eval("v1") == e


def test_dataset_problems_are_named():
    with pytest.raises(DataError, match="row 1 has no answer, contexts"):
        run_eval([{"question": "q"}], LexicalJudge(), "x")
    with pytest.raises(DataError, match="same id"):
        run_eval([{"id": 1, "question": "q", "answer": "", "contexts": []}] * 2, LexicalJudge(), "x")


def fake(causes, judge="lexical"):
    return {"id": "e", "name": "e", "judge": judge, "items": [
        {"id": str(i), "question": f"q{i}", **({"error": "x"} if c is None else {"cause": c})} for i, c in enumerate(causes)]}


def test_gate_needs_evidence():
    ok = ["ok"] * 20
    assert compare(fake(ok), fake(ok))["verdict"] == "ok"
    r = compare(fake(ok), fake(["generation"] * 3 + ["ok"] * 17))
    assert r["verdict"] == "unsure" and r["p"] == 1 / 8
    r = compare(fake(ok), fake(["generation"] * 5 + ["ok"] * 15))
    assert r["verdict"] == "worse" and r["p"] == 1 / 32
    assert compare(fake(ok), fake(["generation"] + ["ok"] * 19))["verdict"] == "ok"  # within 5 points


def test_gate_refuses_unfair_comparisons():
    with pytest.raises(DataError, match="different judges"):
        compare(fake(["ok"]), fake(["ok"], "openai:x"))
    assert compare(fake(["ok"] * 10), fake(["ok"] * 5 + [None] * 5))["verdict"] == "invalid"
    other = fake(["ok"])
    other["items"][0]["question"] = "something else"
    with pytest.raises(DataError, match="different test sets"):
        compare(fake(["ok"]), other)


def test_agreement():
    r = agreement([(True, True)] * 3 + [(True, False)] + [(False, True)] * 2 + [(False, False)] * 4)
    assert (r["precision"], r["recall"], r["accuracy"]) == (0.6, 0.75, 0.7)
    assert r["f1"] == pytest.approx(2 / 3) and r["kappa"] == pytest.approx(0.4)
    assert r["f1_flag_all"] == pytest.approx(8 / 14)


def test_calibrate():
    rows = [{"contexts": CTX, "answer": a, "hallucinated": h} for a, h in
            [("The lamp runs for 12 hours.", False), ("The lamp runs for 99 hours.", True)]]
    assert calibrate(rows, LexicalJudge())["f1"] == 1
    with pytest.raises(DataError):
        calibrate([{"answer": "x", "contexts": [], "hallucinated": "no"}], LexicalJudge())
