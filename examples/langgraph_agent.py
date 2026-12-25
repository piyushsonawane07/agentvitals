"""A LangGraph agent traced with AgentVitals. Runs without an API key.

    pip install "agentvitals[langgraph]"
    python examples/langgraph_agent.py
    agentvitals ui

The model is scripted to get stuck calling the same tool. The first run lets it, and the second
has a Guard that stops it. To use a real model, replace `scripted_model()` with one such as
ChatAnthropic(model="claude-sonnet-5-6").bind_tools([track_order]).
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentvitals import Guard, RunStopped
from agentvitals.langgraph import AgentVitals


@tool
def track_order(order: str) -> str:
    """Look up where an order is."""
    return "packed, no tracking number yet"


def scripted_model(repeats=6):
    def reply(i):
        stuck = i < repeats
        return AIMessage(
            "" if stuck else "Your order is packed and will ship soon.",
            tool_calls=[{"name": "track_order", "args": {"order": "A-17"}, "id": f"call{i}"}] if stuck else [],
            usage_metadata={"input_tokens": 900 + 350 * i, "output_tokens": 40, "total_tokens": 940 + 350 * i},
            response_metadata={"model_name": "claude-sonnet-5-6"},
        )
    return GenericFakeChatModel(messages=(reply(i) for i in range(repeats + 1)))


def build_graph():
    model = scripted_model()
    graph = StateGraph(MessagesState)
    graph.add_node("agent", lambda state: {"messages": [model.invoke(state["messages"])]})
    graph.add_node("tools", ToolNode([track_order]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


question = {"messages": [("user", "Where is order A-17?")]}

build_graph().invoke(question, config={"callbacks": [AgentVitals("order-agent")]})
print("first run finished")

try:
    guard = Guard(max_repeats=2, max_cost_usd=0.05)
    build_graph().invoke(question, config={"callbacks": [AgentVitals("order-agent", guard=guard)]})
except RunStopped as e:
    print("second run stopped:", e)
