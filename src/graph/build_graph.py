"""
Assembles the LangGraph graph from the nodes in nodes.py.

Flow: retrieve -> answer -> attribute -> (respond | escalate)

Routing after `attribute` is decided by the `escalate` flag attribute_node
sets on the state (True when the weakest claim's attribution score falls
below ESCALATE_CONFIDENCE in nodes.py).

Usage: python -m src.graph.build_graph "your question here"
"""

from typing import TypedDict

from langgraph.graph import StateGraph, END

from src.graph.nodes import retrieve_node, answer_node, attribute_node


class AgentState(TypedDict, total=False):
    query: str
    k: int
    language: str
    chunks: list
    claims: list
    answer_text: str
    attributions: list
    confidence: float
    escalate: bool
    needs_human_review: bool


def respond_node(state: dict) -> dict:
    """Terminal node for the confident path -- state already has everything
    the front end needs (answer_text, attributions, confidence)."""
    return state


def escalate_node(state: dict) -> dict:
    """Terminal node for the low-confidence path -- flags for human review."""
    return {**state, "needs_human_review": True}


def route_after_attribute(state: dict) -> str:
    return "escalate" if state.get("escalate") else "respond"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("attribute", attribute_node)
    graph.add_node("respond", respond_node)
    graph.add_node("escalate", escalate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "attribute")
    graph.add_conditional_edges(
        "attribute",
        route_after_attribute,
        {"respond": "respond", "escalate": "escalate"},
    )
    graph.add_edge("respond", END)
    graph.add_edge("escalate", END)

    return graph.compile()


def run(query: str, k: int = 5) -> dict:
    app = build_graph()
    return app.invoke({"query": query, "k": k})


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What happens if I break my savings certificate early?"
    result = run(q)

    print(f"Language: {result.get('language')}")
    print(f"Answer: {result.get('answer_text')}")
    print(f"Confidence: {result.get('confidence', 0):.3f}")
    print(f"Escalate: {result.get('escalate')}")
    print()
    for a in result.get("attributions", []):
        flag = "OK" if a.get("supported") else "!!"
        print(f"  [{flag}] ({a['score']:.2f}) {a['text']}")
