"""Eight small use cases for the demo. Each one goes wrong the way real agents do, and most then
run again with the problem fixed, so the two can be compared.

Only the model and the tools are scripted, and time is simulated. The runs go through the real
tracer, guard and diagnosis. Every company, person and number here is made up.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from .guard import Guard, RunStopped
from .tracer import Tracer

DAY = 86400
TAG = "usecase"  # marks the runs that belong to a use case


class Clock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class Agent:
    """A scripted agent that keeps a growing message history, as real ones do."""

    def __init__(self, t: Tracer, clock: Clock, rng: random.Random, system: str, question: str,
                 model="claude-sonnet-5-6", cached=True):
        self.t, self.clock, self.rng, self.model, self.cached = t, clock, rng, model, cached
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        self.size = 1440
        self.before = 0

    def think(self, reply, out=120, stop="end_turn", name="plan", seconds=None):
        with self.t.span(name, "llm", {"messages": self.messages}, model=self.model) as s:
            self.clock.sleep(seconds or self.rng.uniform(1.1, 2.6))
            s.set_output(reply)
            read = self.before if self.cached else 0
            s.set_usage(self.size, out, cache_read=read,
                        cache_write=self.size - read if self.cached else 0, model=self.model)
            s.set(stop_reason=stop)
        self.before = self.size
        self.add("assistant", reply, out)

    def tool(self, name, args, result, seconds=0.4, tokens=250, kind="tool"):
        try:
            with self.t.span(name, kind, args) as s:
                self.clock.sleep(seconds)
                if isinstance(result, Exception):
                    raise result
                s.set_output(result)
        except TimeoutError:
            result = f"error: {result}"
        self.add("tool", result, tokens)

    def add(self, role, content, tokens):
        self.messages = [*self.messages, {"role": role, "content": content}]
        self.size += tokens


ORDER = {"order": "KL-20417", "status": "packed", "carrier": None, "note": "tracking not assigned yet"}
SUPPORT = "You are the support agent for Kestrel Lamps. Look things up before you answer. " * 12


def support(t, clock, rng, fixed):
    q = "What's the tracking number for order KL-20417?"
    with t.run("support-agent", q, tags=_tags(fixed), guard=Guard(max_repeats=2) if fixed else None) as r:
        a = Agent(t, clock, rng, SUPPORT, q, cached=False)
        for _ in range(8):
            a.think("I'll check the order for a tracking number.", 80)
            a.tool("get_order", {"order": "KL-20417"}, ORDER, 0.5, 1100)
        a.think("There's no tracking number yet. The order is packed and will ship soon.", 140)
        r.set_output("There's no tracking number yet. The order is packed and will ship soon.")


def travel(t, clock, rng, fixed):
    q = "Book me the cheapest morning flight from Bengaluru to Delhi on 12 March"
    flights = [{"flight": "SK 204", "departs": "07:10", "price": "₹5,480"}, {"flight": "SK 210", "departs": "09:35", "price": "₹6,120"}]
    with t.run("travel-agent", q, tags=_tags(fixed)) as r:
        a = Agent(t, clock, rng, "You book flights for employees. Follow the travel policy. " * 14, q)
        a.think("I'll look for morning flights.", 60)
        a.tool("search_flights", {"from": "BLR", "to": "DEL", "date": "2027-03-12", "before": "12:00"}, flights, 1.3, 320)
        a.think("SK 204 at 07:10 is the cheapest. I'll book it.", 70)
        booking = {"flight": "SK 204", "date": "2027-03-12"}
        if fixed:
            a.tool("book_flight", booking, {"status": "confirmed", "reference": "Q7KD2M"}, 5.8, 80)
            answer = "You're booked on SK 204 at 07:10 on 12 March. Your reference is Q7KD2M."
        else:
            for _ in range(4):
                a.tool("book_flight", booking, TimeoutError("the airline API did not answer in 3 s"), 3, 60)
            answer = "You're all set! You're booked on SK 204 at 07:10 on 12 March."
        a.think(answer, 60)
        r.set_output(answer)


def analyst(t, clock, rng, fixed):
    q = "How did revenue in the south region change last quarter?"
    with t.run("sales-analyst", q, tags=_tags(fixed)) as r:
        a = Agent(t, clock, rng, "You answer questions about sales with SQL on the warehouse. " * 14, q)
        a.think("I'll check which tables hold revenue.", 60)
        a.tool("list_tables", {}, ["orders", "order_lines", "stores", "monthly_sales"], 0.2, 60)
        if fixed:
            a.think("monthly_sales is already summed by month, so I'll use that.", 110)
            sql = "SELECT quarter, SUM(revenue) FROM monthly_sales WHERE region = 'south' AND quarter IN ('Q3', 'Q4') GROUP BY quarter"
            a.tool("run_sql", sql, [{"quarter": "Q3", "revenue": 412000}, {"quarter": "Q4", "revenue": 395500}], 0.6, 90)
            answer = "South region revenue fell 4% last quarter, from $412,000 to $395,500."
        else:
            sql = "SELECT SUM(l.price * l.quantity) FROM orders o JOIN order_lines l USING (order_id) JOIN stores s USING (store_id) WHERE s.region = 'south' AND o.quarter = '{}'"
            a.think("I'll add up the order lines for each quarter.", 130)
            a.tool("run_sql", sql.format("Q3"), [{"sum": 412000}], 7.4, 70)
            a.tool("run_sql", sql.format("Q4"), TimeoutError("query cancelled after 10 s"), 10, 50)
            answer = "South region revenue grew about 5% last quarter, from $412,000 to roughly $433,000."
        a.think(answer, 80)
        r.set_output(answer)


def invoice(t, clock, rng, fixed):
    q = "Read invoice INV-3381.pdf (42 lines) and save it"
    lines = [{"line": i, "item": f"Part {1000 + i * 7}", "quantity": i % 5 + 1, "price": round(12.5 + i * 1.75, 2)} for i in range(1, 43)]
    full = json.dumps({"invoice": "INV-3381", "supplier": "Marlow Fixings", "lines": lines})
    text = full if fixed else full[:len(full) * 2 // 5]
    with t.run("invoice-reader", q, tags=_tags(fixed)) as r:
        a = Agent(t, clock, rng, "Turn the invoice into JSON with every line item. " * 14, q, model="claude-haiku-5-5")
        a.tool("read_pdf", {"file": "INV-3381.pdf"}, "INV-3381, Marlow Fixings, 42 lines\n" + "\n".join(" | ".join(map(str, x.values())) for x in lines), 0.9, 1300)
        a.think(text, 2430 if fixed else 1024, "end_turn" if fixed else "max_tokens", "extract", 6.1 if fixed else 2.7)
        saved = 42 if fixed else text.count("}")
        a.tool("save_invoice", text, {"saved_lines": saved}, 0.3, 30)
        r.set_output(f"Saved INV-3381 with {saved} lines.")


def coding(t, clock, rng, fixed):
    q = "tests/test_cart.py is failing. Please fix it."
    guard = Guard(max_cost_usd=0.25) if fixed else None
    with t.run("coding-agent", q, tags=_tags(fixed), guard=guard) as r:
        a = Agent(t, clock, rng, "You are a coding agent. Run the tests after every change. " * 14, q, cached=False)
        a.think("I'll read the cart code first.", 90)
        a.tool("read_file", {"path": "shop/cart.py"}, "def total(items, discount):\n    return round(sum(i.price for i in items) * (1 - discount))\n", 0.1, 4200)
        for i, wrong in enumerate((19, 20, 18, 21, 19.9, 20.1, 19, 18.5, 20, 19.5), 1):
            a.think(f"The total is still off. I'll try rounding it another way (attempt {i}).", 420)
            a.tool("edit_file", {"path": "shop/cart.py", "attempt": i}, "edited", 0.1, 500)
            a.tool("run_tests", {"path": "tests/test_cart.py", "attempt": i}, f"FAILED test_discount: expected 19.99, got {wrong}", 3.2, 2600)
        answer = "I tried 10 ways of rounding the total and the test still fails."
        a.think(answer, 90)
        r.set_output(answer)


def research(t, clock, rng, fixed):
    q = "Compare solid state, sodium and lithium iron batteries for home storage"
    topics = {
        "solid state": "Solid state cells hold the most energy, but few are sold for homes yet.",
        "sodium": "Sodium cells are cheap and work in the cold, but take up more room.",
        "lithium iron": "Lithium iron cells last for thousands of cycles and are easy to buy.",
    }
    big, small = "claude-opus-5-6", "claude-haiku-5-5" if fixed else "claude-opus-5-6"

    def call(name, prompt, reply, tokens, out, seconds, model):
        with t.span(name, "llm", prompt, model=model) as s:
            clock.sleep(seconds)
            s.set_output(reply)
            s.set_usage(tokens, out, model=model)

    with t.run("research-team", q, tags=_tags(fixed)) as r:
        call("plan", q, "One researcher for each battery type.", 620, 90, 1.8, big)
        start = end = clock.now
        for i, (topic, note) in enumerate(topics.items()):
            if fixed:
                clock.now = start + i * 0.05  # all three work at once
            with t.span(f"research {topic}", "step", topic):
                with t.span("web_search", "retriever", f"{topic} battery home storage") as s:
                    clock.sleep(0.8 + i * 0.2)
                    s.set_output([f"Page {n} about {topic} batteries" for n in range(1, 6)])
                call("summarize", f"Summarize what the pages say about {topic} batteries", note, 9400 + i * 800, 380, (2.1 if fixed else 5.2) + i * 0.4, small)
            end = max(end, clock.now)
        clock.now = end
        answer = "For most homes, choose lithium iron today. " + " ".join(topics.values())
        call("write report", {"notes": list(topics.values())}, answer, 1900, 850, 9.5, big)
        r.set_output(answer)


def hr(t, clock, rng, fixed):
    q = "How much leave do I get if I adopt a child?"
    policy = ["Parental leave: 12 weeks of paid leave for birth and adoption. Tell HR 30 days before it starts."]
    with t.run("hr-assistant", q, tags=_tags(fixed)) as r:
        a = Agent(t, clock, rng, "You answer staff questions from the HR policies. " * 14, q, model="claude-haiku-5-5")
        a.think("I'll search the policies.", 40)
        args = {"query": "adoption leave", "year": 2026 if fixed else 2025}
        a.tool("search_policies", args, policy if fixed else [], 0.2, 70 if fixed else 10, "retriever")
        answer = "You get 12 weeks of paid leave. Tell HR 30 days before it starts." if fixed else "You get 16 weeks of paid leave, and up to 10 more unpaid."
        a.think(answer, 60)
        r.set_output(answer)


def _tags(fixed):
    return [TAG, "after" if fixed else "before"]


@dataclass(frozen=True)
class UseCase:
    agent: str
    title: str
    story: str
    lesson: str
    fix: str
    play: object = None  # None when the use case is a pair of evals
    ago: float = 0  # days before now


CASES = [
    UseCase("support-agent", "Customer support", "Asked for a tracking number that doesn't exist yet, the agent looks up the same order 8 times.",
            "Repeated calls, and what they cost.", "Guard(max_repeats=2) stops it on the third lookup.", support, 0.30),
    UseCase("travel-agent", "Travel booking", "The airline never answers, and the agent still tells the traveller the flight is booked.",
            "Repeated failures behind a happy answer.", "A longer timeout, so the booking goes through.", travel, 1.2),
    UseCase("sales-analyst", "Questions about sales data", "One of two database queries times out. The agent reports growth, but revenue fell.",
            "The hidden failure in a run that looks fine.", "Query the monthly summary table instead.", analyst, 2.1),
    UseCase("invoice-reader", "Reading invoices", "The model hits its output limit partway through a 42 line invoice, and the rest is lost.",
            "Output that was cut off.", "A higher output limit.", invoice, 2.9),
    UseCase("coding-agent", "Fixing code", "The agent keeps guessing at a failing test. Every attempt makes the prompt longer and dearer.",
            "The prompt growing, call by call.", "Guard(max_cost_usd=0.25) ends the run at the budget.", coding, 3.8),
    UseCase("research-team", "A team of agents", "A planner, three researchers and a writer. The researchers wait for each other and all use the largest model.",
            "Nested and parallel agents on one timeline.", "Run them side by side on a smaller model.", research, 4.7),
    UseCase("hr-assistant", "HR questions", "The search looks at last year's policies and finds nothing, so the model makes up a number of weeks.",
            "Answers with no source text behind them.", "Search this year's policies.", hr, 5.5),
    UseCase("handbook", "Answers from a handbook", "Twenty questions with known answers, scored for two versions of a search bot.",
            "Whether search or the model caused each wrong answer.", "Fetch three passages instead of one, and tighten the prompt."),
]


def build(t: Tracer, clock: Clock, now: float) -> None:
    for i, case in enumerate(c for c in CASES if c.play):
        for fixed in (False, True):
            clock.now = now - (case.ago - 0.08 * fixed) * DAY
            try:
                case.play(t, clock, random.Random(i), fixed)
            except RunStopped:
                pass


def listing(store) -> list[dict]:
    """The use cases whose sample runs are in this store, each with its before and after."""
    found: dict[str, dict] = {}
    for r in store.runs(evals=False):
        if r["tags"][:1] == [TAG]:
            found.setdefault(r["name"], {}).setdefault(r["tags"][1], r)
    out = []
    for c in CASES:
        pair = found.get(c.agent, {})
        if c.play and len(pair) == 2:
            out.append({"kind": "run", "before": pair["before"], "after": pair["after"], **_text(c)})
    evals = {e["name"]: e for e in store.evals()} if out else {}
    if {"handbook-v1", "handbook-v2"} <= evals.keys():
        out.append({"kind": "eval", "before": evals["handbook-v1"], "after": evals["handbook-v2"], **_text(CASES[-1])})
    return out


def _text(c: UseCase) -> dict:
    return {k: getattr(c, k) for k in ("agent", "title", "story", "lesson", "fix")}
