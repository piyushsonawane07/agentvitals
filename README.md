# AgentVitals

[![CI](https://github.com/piyushsonawane07/agentvitals/actions/workflows/ci.yml/badge.svg)](https://github.com/piyushsonawane07/agentvitals/actions/workflows/ci.yml)

**See what your AI agent did, find out why it went wrong, and stop it before it burns your budget.**

Most tracing tools show you a timeline and leave the diagnosis to you. AgentVitals reads the trace and tells you: this tool was called 8 times with the same input, it cost $0.09, here are the steps. For RAG answers it says whether search or the model is to blame.

It runs on your own machine, on Windows, macOS and Linux. There is no account, no server to set up, and the core has no dependencies.

![A run with its diagnosis and timeline](docs/run.png)

## Try it

Needs Python 3.10 or later, and no API key.

```bash
pip install git+https://github.com/piyushsonawane07/agentvitals
agentvitals demo
```

This opens the web app with eight sample use cases. The model and tools in them are scripted, but the tracing, diagnosis, guard and scoring are the real code. Most cases also have a second run with the problem fixed, so you can compare the two.

| Use case | What goes wrong | What you see |
| --- | --- | --- |
| Customer support | Looks up the same order 8 times | Repeated calls and their cost, then a guard stopping them |
| Travel booking | Says a flight is booked after 4 failed tries | Repeated failures behind a happy answer |
| Sales data questions | A query times out and the answer is wrong | A hidden failure in a run that finished |
| Reading invoices | Output is cut off partway through | Truncated output |
| Fixing code | Keeps guessing while the prompt grows | Prompt growth, then a cost limit ending the run |
| A team of agents | Researchers wait for each other | Nested and parallel agents on a timeline |
| HR questions | Search finds nothing, so the model makes it up | An answer with no source behind it |
| Answers from a handbook | 5 of 20 answers are wrong | Whether search or the model is to blame |

![The use cases page](docs/usecases.png)

## Trace your agent

**LangGraph or LangChain.** Add one callback. Nodes, model calls, tools, retrievers, tokens and cost are picked up on their own.

```python
from agentvitals.langgraph import AgentVitals

graph.invoke(state, config={"callbacks": [AgentVitals("my-agent")]})
```

**The OpenAI or Anthropic SDK.** Wrap the client. Async clients and `stream=True` work too.

```python
import agentvitals
client = agentvitals.watch(Anthropic())
```

**Anything else.** Use a decorator or a `with` block.

```python
@agentvitals.trace(kind="tool")
def search_orders(customer): ...

with agentvitals.run("my-agent", question):
    with agentvitals.span("call model", "llm", prompt) as s:
        ...
        s.set_usage(input_tokens=1200, output_tokens=80, model="claude-sonnet-5-6")
```

Then run `agentvitals ui`. Runs show up while they are still going, and **Save report** turns any run, eval or comparison into one HTML file you can send to someone.

![The runs page: cost per day, problems grouped by kind, and every run](docs/runs.png)

## Stop runaway agents

```python
from agentvitals import Guard

AgentVitals("my-agent", guard=Guard(max_cost_usd=0.50, max_repeats=3, max_seconds=120))
```

A guard checks its limits before each model or tool call and raises `RunStopped` when one is reached. If it can't know the cost, because a model has no listed price or reported no tokens, a cost limit stops the run instead of silently letting it through.

## What it diagnoses

| Finding | How it is detected |
|---|---|
| Loop | The same tool with the same input 3 or more times. It's critical if the results were identical, a warning if they changed (polling) |
| Repeated or hidden failures | A step failed 3 or more times, or failed while the run still reported success |
| Empty search | A retriever returned nothing, and the model answered anyway |
| Cut-off output | The model hit its output limit |
| Growing prompt | Input tokens at least tripled over 4 or more calls |
| Missing prompt cache | 40% or more of the input repeated the previous prompt, with no cache reads. Shows the estimated saving |
| Costly call, unknown cost, unfinished run | One call took 60% of the cost, a call has no price, or the program died mid-run |

These are plain rules in [`diagnose.py`](src/agentvitals/diagnose.py), so they are free and give the same answer every time.

## Score RAG answers

```bash
agentvitals eval questions.jsonl --target my_app:answer --judge anthropic:claude-opus-5-6
```

Each line of `questions.jsonl` has a `question` and the `facts` a good answer needs. Your function returns `{"answer": ..., "contexts": [...]}`.

![An eval that shows why answers failed](docs/eval.png)

| Result | Meaning | Fix |
|---|---|---|
| Retrieval | A needed fact was never in the search results | Chunking, ranking, number of results |
| Generation | The fact was there, but the answer left it out | Prompt or model |
| Made-up claim | The answer says something the sources don't | Grounding |

**The judge doesn't give scores.** A model asked for a 0 to 10 score gives numbers that are hard to check. Here it labels each claim and must quote the source for it. Code then looks the quote up, and a claim whose quote isn't really there doesn't count as supported. Scores are computed from the labels.

Judges: `lexical` (offline and free), `anthropic:MODEL`, or `openai:MODEL`. For Gemini, Groq, Ollama or another OpenAI-compatible API, set `OPENAI_BASE_URL`.

### How good is the offline judge?

I measured it on the question answering part of [RAGTruth](https://arxiv.org/abs/2401.00396), where people marked every hallucination in real model answers. The threshold was chosen on the train split, and these are the 900 test answers:

| | Precision | Recall | F1 |
|---|---|---|---|
| `lexical` judge | 0.31 | 0.86 | **0.46** |
| Flagging every answer | 0.18 | 1.00 | 0.30 |

So it catches most hallucinations, but about 7 in 10 of its flags are false alarms. Use it as a free first filter and for regression checks, not as a final verdict. It can't notice familiar words combined into a false statement. For scale, the paper reports an F1 of 0.46 for a GPT-4-turbo prompt on this task, though the dataset's labels have been revised since then.

Reproduce it with `python benchmarks/ragtruth.py`. To measure any judge against your own labels, use `agentvitals calibrate labels.jsonl --judge ...`.

## Block regressions in CI

```bash
agentvitals eval questions.jsonl --target my_app:answer --name new
agentvitals gate baseline.json new --max-drop 5
```

`gate` exits with 1 when the new version is worse. Both versions answer the same questions, so it runs an exact McNemar test on the ones whose result changed. A drop that could be chance is reported as unsure, and fails only with `--strict`. It refuses to compare results from two different judges. Save a baseline with `agentvitals eval ... -o baseline.json`. This repo [gates its own example app](.github/workflows/ci.yml) this way.

## Commands

| | |
|---|---|
| `agentvitals ui` | Open the web app |
| `agentvitals demo` | Open it with sample data |
| `agentvitals ls`, `show`, `diff` | List runs, diagnose one, compare two |
| `agentvitals report` | Save a run or eval as one HTML file |
| `agentvitals eval`, `gate`, `calibrate` | Score answers, compare with a baseline, check a judge |
| `agentvitals export --endpoint URL` | Send a run to any OpenTelemetry (OTLP) backend |
| `agentvitals rm` | Delete runs |

## How it works

```
your agent ── callback / watch() / span() ──> SQLite file ──> web app, CLI, saved reports
     ^                                             │
     └── Guard checks limits before each call      └── diagnosis runs when you look
```

- **Traces survive a crash.** Each step is written to SQLite when it starts and again when it ends, so the agent and the web app can be separate programs and a killed run still shows how far it got. Recording a step takes about 0.3 ms.
- **Tracing never breaks the agent.** If saving fails, it prints one warning and your agent carries on.
- **Costs are never guessed.** An unknown model shows as unknown. Add prices with `AGENTVITALS_PRICES=prices.json`.

## Privacy

Prompts and outputs stay in `~/.agentvitals/traces.db` on your machine. API keys, tokens, private keys and email addresses are removed before anything is stored, using patterns that can miss unusual formats. Set `AGENTVITALS_CAPTURE=off` to store only timings, tokens, costs and error messages. The web app only listens on your own computer. A model judge does send your answers and sources to that model's API.

## Limits

- `client.messages.stream()` in the Anthropic SDK isn't traced yet. Use `create(..., stream=True)`.
- OpenAI only reports tokens for a streamed chat if you ask with `stream_options={"include_usage": True}`.
- On Python 3.10, async LangGraph nodes must pass their `config` on, as in `model.ainvoke(messages, config)`, or model calls are missed. LangGraph does this by itself from Python 3.11.
- A guard can overshoot by the call in progress, and by calls running in parallel with it.
- Loops are only found when the input repeats exactly.

## Development

```bash
git clone https://github.com/piyushsonawane07/agentvitals
cd agentvitals
pip install -e ".[dev]"
pytest
```

The idea of a tracer plus RAG evaluation in one small tool comes from [AgentWatch](https://github.com/RhythmBindal/AgentWatch). AgentVitals is written from scratch and shares no code with it.

MIT licensed.
