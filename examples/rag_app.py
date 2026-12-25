"""A tiny RAG pipeline to try `agentvitals eval` on. Runs without an API key.

    agentvitals eval examples/questions.jsonl --target examples/rag_app.py:answer

Search is real. In place of a model, it answers with the best matching sentences.
"""

import re

import agentvitals

DOCS = [
    "The library opens at 9 am on weekdays and 10 am on Saturdays. It is closed on Sundays.",
    "Members can borrow up to 12 books at a time. Each loan lasts 3 weeks.",
    "A loan can be renewed twice, unless another member has reserved the book.",
    "Late books cost 20 cents per day, up to a maximum of $5 per book.",
    "Meeting rooms are free for members and can be booked 14 days ahead.",
    "Printing costs 10 cents per page in black and white, and 40 cents in colour.",
]


def _words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower())}


@agentvitals.trace(kind="retriever")
def search(question, k=2):
    return sorted(DOCS, key=lambda d: -len(_words(d) & _words(question)))[:k]


@agentvitals.trace
def write_answer(question, context):
    sentences = [s for c in context for s in re.split(r"(?<=\.)\s+", c)]
    return " ".join(sorted(sentences, key=lambda s: -len(_words(s) & _words(question)))[:2])


def answer(question):
    context = search(question)
    return {"answer": write_answer(question, context), "contexts": context}
