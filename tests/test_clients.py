"""The real OpenAI and Anthropic SDKs, talking to a local server that answers like theirs."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentvitals import watch
from agentvitals.judge import JudgeError, ModelJudge, grade

LABELS = {"claims": [{"text": "It is red.", "verdict": "supported", "quote": "it is Red"}], "facts": []}
A_USAGE = {"input_tokens": 10, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 60, "output_tokens": 5}
O_USAGE = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105, "prompt_tokens_details": {"cached_tokens": 30}}


def sse(events, named):
    return "".join((f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events) + ("" if named else "data: [DONE]\n\n")


class Handler(BaseHTTPRequestHandler):
    stop = "end_turn"
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(body)
        stream = body.get("stream")
        if body["model"] == "broken":
            return self.reply({"error": {"message": "nope", "type": "invalid_request_error"}}, 400)
        if self.path.endswith("/messages"):
            msg = {"id": "m", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": self.stop, "stop_sequence": None}
            if stream:
                return self.reply(sse([
                    {"type": "message_start", "message": {**msg, "stop_reason": None, "content": [], "usage": {**A_USAGE, "output_tokens": 1}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hel"}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}},
                    {"type": "message_stop"}], True))
            return self.reply({**msg, "content": [{"type": "text", "text": json.dumps(LABELS)}], "usage": A_USAGE})
        if self.path.endswith("/responses"):
            return self.reply({"id": "r", "object": "response", "created_at": 1, "model": body["model"], "status": "completed", "output": [], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                               "usage": {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105, "input_tokens_details": {"cached_tokens": 30}, "output_tokens_details": {"reasoning_tokens": 0}}})
        base = {"id": "c", "created": 1, "model": body["model"]}
        if stream:
            chunk = lambda d, f=None: {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": f}]}  # noqa: E731
            return self.reply(sse([chunk({"content": "hel"}), chunk({"content": "lo"}, "stop"), {**chunk({}), "choices": [], "usage": O_USAGE}], False))
        self.reply({**base, "object": "chat.completion", "usage": O_USAGE,
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(LABELS)}}]})

    def reply(self, body, code=200):
        text = body if isinstance(body, str) else json.dumps(body)
        self.send_response(code)
        self.send_header("Content-Type", "text/event-stream" if isinstance(body, str) else "application/json")
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text.encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(Handler, "seen", [])
    s = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()
    s.server_close()


def anthropic(url, cls="Anthropic"):
    return getattr(pytest.importorskip("anthropic"), cls)(api_key="x", base_url=url, max_retries=0)


def openai(url, cls="OpenAI"):
    return getattr(pytest.importorskip("openai"), cls)(api_key="x", base_url=url + "/v1", max_retries=0)


MSG = [{"role": "user", "content": "hi"}]


def check(run, output):
    s, = run["spans"]
    assert run["status"] == "ok" and s["kind"] == "llm"
    assert (s["input_tokens"], s["output_tokens"], s["cache_read"]) == (100, 5, 30)
    assert output in s["output"] and s["cost"] > 0


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic(url, tracer, only_run, stream):
    c = watch(watch(anthropic(url), tracer), tracer)  # watching twice records once
    r = c.messages.create(model="claude-opus-5-6", max_tokens=9, messages=MSG, stream=stream)
    if stream:
        assert [e.type for e in r][-1] == "message_stop"
    run = only_run()
    check(run, "hello" if stream else "It is red")
    assert run["spans"][0]["cache_write"] == 60


@pytest.mark.parametrize("stream", [False, True])
def test_openai(url, tracer, only_run, stream):
    c = watch(openai(url), tracer)
    r = c.chat.completions.create(model="gpt-6.2-sol", messages=MSG, stream=stream)
    if stream:
        with r as chunks:
            assert "".join(x.choices[0].delta.content or "" for x in chunks if x.choices) == "hello"
    check(only_run(), "hello" if stream else "It is red")


def test_openai_responses(url, tracer, only_run):
    watch(openai(url), tracer).responses.create(model="gpt-6.2-sol", input="hi")
    check(only_run(), "[]")


def test_async_clients(url, tracer):
    async def main():
        with tracer.run("both"):
            async with anthropic(url, "AsyncAnthropic") as a, openai(url, "AsyncOpenAI") as o:
                await watch(a, tracer).messages.create(model="claude-opus-5-6", max_tokens=9, messages=MSG)
                stream = await watch(o, tracer).chat.completions.create(model="gpt-6.2-sol", messages=MSG, stream=True)
                async for _ in stream:
                    pass
    asyncio.run(main())
    run = tracer.store.run("latest")
    assert [s["input_tokens"] for s in run["spans"]] == [100, 100]


def test_stream_left_early_is_closed(url, tracer, only_run):
    for _ in watch(anthropic(url), tracer).messages.create(model="claude-opus-5-6", max_tokens=9, messages=MSG, stream=True):
        break
    import gc
    gc.collect()
    assert only_run()["status"] == "ok"


def test_api_error(url, tracer, only_run):
    c = watch(anthropic(url), tracer)
    with pytest.raises(Exception, match="nope"):
        c.messages.create(model="broken", max_tokens=9, messages=MSG)
    assert only_run()["status"] == "error"


def test_watch_rejects_other_things(tracer):
    with pytest.raises(TypeError):
        watch(object(), tracer)


@pytest.mark.parametrize("provider,make", [("anthropic", anthropic), ("openai", openai)])
def test_model_judge(url, provider, make):
    judge = ModelJudge(provider, "claude-opus-5-6" if provider == "anthropic" else "gpt-6.2-sol", make(url))
    g = grade(judge.label("colour?", ["We know it is red."], "It is red.", []), ["We know it is red."])
    assert g["cause"] == "ok" and g["faithfulness"] == 1
    assert "We know it is red." in str(Handler.seen[0]["messages"])


def test_model_judge_cut_off_is_an_error(url, monkeypatch):
    monkeypatch.setattr(Handler, "stop", "max_tokens")
    with pytest.raises(JudgeError, match="max_tokens"):
        ModelJudge("anthropic", "claude-opus-5-6", anthropic(url)).label("q", ["c"], "a", [])
