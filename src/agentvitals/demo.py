"""Sample data for trying AgentVitals without an API key.

Everything goes through the real tracer, diagnosis, search and scoring code. Only the language
model is scripted, and time is simulated. The company, its handbook and all numbers are made up.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter

from . import usecases
from .evals import run_eval
from .judge import LexicalJudge, sentences, words
from .store import Store
from .tracer import Tracer
from .usecases import DAY, ORDER, SUPPORT, Agent, Clock

HANDBOOK = {
    "returns": "Customers can return any unused item within 30 days of delivery. Returned items must be in their original packaging. Sale items can only be exchanged, not refunded.",
    "refund timing": "Refunds are sent to the original payment method within 5 business days of the item reaching our warehouse. Bank transfers can take 3 more days to show.",
    "shipping": "Standard shipping takes 4 to 6 business days and is free on orders over $50. Express shipping takes 2 business days and costs $15.",
    "international": "We ship to 34 countries. International orders take 10 to 15 business days. The customer pays any import duties.",
    "warranty": "All Kestrel lamps have a 2 year warranty covering electrical faults. The warranty does not cover broken glass.",
    "batteries": "The Kestrel Mini lamp runs for 12 hours on one charge. A full charge takes 3 hours over USB-C.",
    "accounts": "Customers can reset a password from the sign-in page. The reset link expires after 60 minutes.",
    "loyalty": "Members earn 1 point for every dollar spent. 200 points can be redeemed for a $10 voucher. Points expire after 18 months.",
    "gift cards": "Gift cards are sold in amounts from $25 to $500. Gift cards never expire and can't be exchanged for cash.",
    "business orders": "Businesses ordering 20 or more lamps get a 15% discount. Business invoices are due within 45 days.",
    "cancelling": "An order can be cancelled free of charge until it is packed. Orders are usually packed within 8 hours.",
    "damaged items": "Report a damaged item within 7 days of delivery and include a photo. We send a replacement by express shipping at no cost.",
}

QUESTIONS = [
    ("How long do customers have to return an unused item?", ["return any unused item within 30 days of delivery"]),
    ("When will my refund reach my payment method?", ["Refunds are sent within 5 business days"]),
    ("How much does express shipping cost?", ["Express shipping costs $15"]),
    ("Do you ship to other countries, and how long does it take?", ["We ship to 34 countries", "International orders take 10 to 15 business days"]),
    ("What does the lamp warranty cover?", ["2 year warranty covering electrical faults"]),
    ("Is broken glass covered by the warranty?", ["The warranty does not cover broken glass"]),
    ("How long does the Kestrel Mini last on one charge?", ["runs for 12 hours on one charge"]),
    ("When does the password reset link expire?", ["The reset link expires after 60 minutes"]),
    ("How many points do I need for a voucher?", ["200 points can be redeemed for a $10 voucher"]),
    ("Do points expire?", ["Points expire after 18 months"]),
    ("Can I exchange a gift card for cash?", ["can't be exchanged for cash"]),
    ("What discount do businesses get for ordering 20 lamps?", ["Businesses ordering 20 or more lamps get a 15% discount"]),
    ("Until when can I cancel an order free of charge?", ["cancelled free of charge until it is packed"]),
    ("My lamp arrived damaged. What should I do?", ["Report a damaged item within 7 days of delivery", "include a photo"]),
    ("Can I get my money back on a sale item?", ["Sale items can only be exchanged"]),
    ("Who pays the customs charges when I order from abroad?", ["The customer pays any import duties"]),
    ("Is delivery free if I spend $60?", ["free on orders over $50"]),
    ("How long until a broken lamp is replaced, and what does it cost me?", ["We send a replacement by express shipping at no cost"]),
    ("What is the largest gift card you sell?", ["Gift cards are sold in amounts from $25 to $500"]),
    ("How long do businesses have to pay an invoice?", ["Business invoices are due within 45 days"]),
]

# Slips the scripted model makes with the older prompt.
SLIPS = {
    "How much does express shipping cost?": "Express shipping costs $15. Orders placed before 2 pm leave the same day.",
    "Do points expire?": "Members earn 1 point for every dollar spent.",
    "How long does the Kestrel Mini last on one charge?": "The Kestrel Mini lamp runs for 12 hours on one charge. Its battery keeps 80% capacity for 5 years.",
    "Until when can I cancel an order free of charge?": "Orders are usually packed within 8 hours.",
}


def search(query: str, k: int) -> list[str]:
    """A small BM25 search over the handbook."""
    docs = [words(text) for text in HANDBOOK.values()]
    average = sum(map(len, docs)) / len(docs)
    seen = Counter(w for d in docs for w in set(d))
    scores = []
    for text, d in zip(HANDBOOK.values(), docs, strict=True):
        count = Counter(d)
        score = sum(
            math.log(1 + (len(docs) - seen[w] + 0.5) / (seen[w] + 0.5))
            * count[w] * 2.5 / (count[w] + 1.5 * (0.25 + 0.75 * len(d) / average))
            for w in set(words(query)) if w in count
        )
        scores.append((score, text))
    return [t for s, t in sorted(scores, key=lambda x: -x[0])[:k] if s > 0]


def make_bot(t: Tracer, clock: Clock, k: int, slips: bool):
    """A question answering pipeline with real search and a scripted model."""

    def answer(question: str) -> dict:
        with t.span("search_handbook", "retriever", question) as s:
            clock.sleep(0.12)
            found = search(question, k)
            s.set_output(found)
        with t.span("answer", "llm", {"question": question, "context": found},
                    model="claude-haiku-5-5") as s:
            clock.sleep(0.9)
            want = set(words(question))
            ranked = sorted((x for c in found for x in sentences(c)),
                            key=lambda x: -len(want & set(words(x))))
            text = " ".join(ranked[:2]) or "I don't know."
            if slips:
                text = SLIPS.get(question, text)
            s.set_output(text)
            s.set_usage(180 + len(" ".join(found)) // 4, len(text) // 4, model="claude-haiku-5-5")
        return {"answer": text, "contexts": found}

    return answer


def build(store: Store, now: float | None = None) -> None:
    now = now or time.time()
    rng = random.Random(7)
    clock = Clock(now)
    t = Tracer(store, clock=clock)

    topics = ["Where is my order?", "Change my delivery address", "Is the Kestrel Mini in stock?",
              "I was charged twice", "Can I swap the lamp colour?"]
    for i in range(16):
        clock.now = now - 6.4 * DAY + i * 0.37 * DAY
        q = topics[i % len(topics)]
        with t.run("support-agent", q, tags=["live"]) as r:
            a = Agent(t, clock, rng, SUPPORT, q)
            a.think("Let me look up the order.", 60)
            a.tool("get_order", {"customer": f"C{100 + i}"}, {**ORDER, "status": "shipped"})
            a.tool("search_handbook", q, search(q, 2) or search("order shipping", 2), 0.15, 300, "retriever")
            a.think("Your order has shipped and should arrive in 4 to 6 business days.", rng.randint(90, 260))
            r.set_output("Your order has shipped and should arrive in 4 to 6 business days.")

    usecases.build(t, clock, now)

    rows = [{"id": f"q{i:02}", "question": q, "facts": f} for i, (q, f) in enumerate(QUESTIONS, 1)]
    for name, k, slips, ago in (("handbook-v1", 1, True, 0.12), ("handbook-v2", 3, False, 0.02)):
        clock.now = now - ago * DAY
        e = run_eval(rows, LexicalJudge(), name, target=make_bot(t, clock, k, slips), tracer=t,
                     dataset="handbook questions (sample data)", workers=1)
        e["created"] = clock.now
        store.save_eval(e)
