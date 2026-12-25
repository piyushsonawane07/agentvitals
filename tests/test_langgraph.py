"""Real LangGraph graphs. Only the chat model is a stand-in."""

import asyncio
import operator
import sys
from typing import Annotated, TypedDict

import pytest

pytest.importorskip("langgraph")
from langchain_core.documents import Document  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.retrievers import BaseRetriever  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentvitals import Guard, RunStopped  # noqa: E402
from agentvitals.diagnose import diagnose  # noqa: E402
from agentvitals.langgraph import AgentVitals  # noqa: E402


def ai(text="", call=None, **usage):
    return AIMessage(
        text, tool_calls=[{"name": call, "args": {"q": "a"}, "id": "1"}] if call else [],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110, **usage},
        response_metadata={"model_name": "claude-sonnet-5-6", "stop_reason": "end_turn"},
    )


def agent(replies, fail=False, pass_config=False):
    @tool
    def lookup(q: str) -> str:
        """Look up."""
        if fail:
            raise ValueError("down")
        return "same"

    model = GenericFakeChatModel(messages=iter(replies))
    g = StateGraph(MessagesState)

    def think(state, config: RunnableConfig):
        return {"messages": [model.invoke(state["messages"], config if pass_config else None)]}

    g.add_node("agent", think)
    g.add_node("tools", ToolNode([lookup], handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


ASK = {"messages": [("user", "hi")]}


def test_agent_graph(tracer, only_run):
    graph = agent([ai(call="lookup", input_token_details={"cache_read": 40}), ai("done")])
    graph.invoke(ASK, config={"callbacks": [AgentVitals("bot", tracer=tracer)]})
    run = only_run()
    names = {s["id"]: s["name"] for s in run["spans"]}
    tree = [(s["name"], s["kind"], names.get(s["parent_id"])) for s in run["spans"]]
    assert [t for t in tree if t[1] == "step"] == [("agent", "step", None), ("tools", "step", None), ("agent", "step", None)]
    assert ("lookup", "tool", "tools") in tree and len(tree) == 6
    assert run["name"] == "bot" and run["status"] == "ok"
    assert run["input_tokens"] == 200 and run["spans"][1]["cache_read"] == 40
    assert run["cost"] == pytest.approx((160 * 2 + 40 * 0.1 + 20 * 10) / 1e6)


# Before Python 3.11, async LangGraph can't hand callbacks to a model on its own. See the README.
@pytest.mark.parametrize("pass_config", [True, False] if sys.version_info >= (3, 11) else [True])
def test_async_graph(tracer, only_run, pass_config):
    graph = agent([ai(call="lookup"), ai("done")], pass_config=pass_config)
    asyncio.run(graph.ainvoke(ASK, config={"callbacks": [AgentVitals(tracer=tracer)]}))
    assert len(only_run()["spans"]) == 6


def test_streaming_graph(tracer, only_run):
    graph = agent([ai("done now")])
    list(graph.stream(ASK, config={"callbacks": [AgentVitals(tracer=tracer)]}, stream_mode="messages"))
    run = only_run()
    assert run["status"] == "ok" and run["llm_calls"] == 1


def test_guard_stops_the_graph(tracer, only_run):
    graph = agent([ai(call="lookup") for _ in range(20)])
    with pytest.raises(RunStopped):
        graph.invoke(ASK, config={"callbacks": [AgentVitals(tracer=tracer, guard=Guard(max_repeats=3))], "recursion_limit": 50})
    run = only_run()
    assert run["status"] == "stopped" and run["tool_calls"] == 3
    assert {"loop", "stopped"} <= {f["rule"] for f in diagnose(run)}


def test_tool_error_swallowed_by_toolnode_is_found(tracer, only_run):
    graph = agent([ai(call="lookup"), ai("all good")], fail=True)
    graph.invoke(ASK, config={"callbacks": [AgentVitals(tracer=tracer)]})
    run = only_run()
    assert run["status"] == "ok"
    assert [f["rule"] for f in diagnose(run)] == ["hidden_error"]


def test_parallel_nodes_retriever_and_own_spans_inside_a_node(tracer, only_run):
    class R(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document("text", metadata={"source": "a"})]

    class S(TypedDict):
        out: Annotated[list, operator.add]

    def left(s):
        R().invoke("q")
        return {"out": [1]}

    def right(s):
        with tracer.span("mine", "tool", "x"), tracer.span("deeper"):
            return {"out": [2]}

    g = StateGraph(S)
    g.add_node("left", left)
    g.add_node("right", right)
    for n in ("left", "right"):
        g.add_edge(START, n)
        g.add_edge(n, END)
    g.compile().invoke({"out": []}, config={"callbacks": [AgentVitals(tracer=tracer)]})
    run = only_run()
    by = {s["name"]: s for s in run["spans"]}
    assert by["R"]["parent_id"] == by["left"]["id"] and '"text": "text"' in by["R"]["output"]
    assert by["mine"]["parent_id"] == by["right"]["id"] and by["deeper"]["parent_id"] == by["mine"]["id"]


def test_graph_inside_a_run_joins_it(tracer, only_run):
    with tracer.run("outer"):
        agent([ai("x")]).invoke(ASK, config={"callbacks": [AgentVitals(tracer=tracer)]})
    run = only_run()
    assert run["name"] == "outer" and run["llm_calls"] == 1


def test_model_on_its_own(tracer, only_run):
    GenericFakeChatModel(messages=iter([ai("x")])).invoke("hi", config={"callbacks": [AgentVitals(tracer=tracer)]})
    assert only_run()["status"] == "ok"


def test_our_own_bug_does_not_break_the_graph(tracer, monkeypatch, capsys):
    monkeypatch.setattr(tracer, "start_span", lambda *a, **k: 1 / 0)
    out = agent([ai("fine")]).invoke(ASK, config={"callbacks": [AgentVitals(tracer=tracer)]})
    assert out["messages"][-1].content == "fine"
    assert "could not record" in capsys.readouterr().err
