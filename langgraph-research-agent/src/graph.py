"""
Graph assembly — wires all nodes and edges into a compiled LangGraph StateGraph.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from src.state import ResearchState, initial_state
from src.nodes.planner import planner_node
from src.nodes.router import router_node
from src.nodes.tools import web_tool_node, rag_tool_node, calc_tool_node
from src.nodes.synthesizer import synthesizer_node
from src.edges import route_to_tool, should_continue

MAX_ITERATIONS = 3


def build_graph() -> StateGraph:
    """
    Assemble the research agent graph.
    
    Node execution order:
    planner → router → [web|rag|calc] → synthesizer → conditional: end or router
    """
    graph = StateGraph(ResearchState)

    # Register nodes
    graph.add_node("planner", planner_node)
    graph.add_node("router", router_node)
    graph.add_node("web_tool", web_tool_node)
    graph.add_node("rag_tool", rag_tool_node)
    graph.add_node("calc_tool", calc_tool_node)
    graph.add_node("synthesizer", synthesizer_node)

    # Linear edges
    graph.set_entry_point("planner")
    graph.add_edge("planner", "router")

    # Conditional: router → which tool?
    graph.add_conditional_edges(
        "router",
        route_to_tool,   # Returns "web_tool" | "rag_tool" | "calc_tool"
        {
            "web_tool": "web_tool",
            "rag_tool": "rag_tool",
            "calc_tool": "calc_tool",
        }
    )

    # All tools → synthesizer
    graph.add_edge("web_tool", "synthesizer")
    graph.add_edge("rag_tool", "synthesizer")
    graph.add_edge("calc_tool", "synthesizer")

    # Conditional: enough_info? → end or loop back to router
    graph.add_conditional_edges(
        "synthesizer",
        should_continue,   # Returns "continue" | "end"
        {
            "continue": "router",
            "end": END,
        }
    )

    return graph


def run(query: str) -> str:
    """Run the research agent with SQLite checkpointing."""
    # SQLite checkpointer enables mid-run resume + audit trail
    with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        graph = build_graph()
        app = graph.compile(checkpointer=checkpointer)

        state = initial_state(query)
        config = {"configurable": {"thread_id": "research_run_1"}}

        # Stream node outputs as they execute
        for step in app.stream(state, config=config):
            node_name, node_output = list(step.items())[0]
            print(f"[{node_name}] completed")

        final_state = app.get_state(config)
        return final_state.values.get("final_answer", "No answer produced.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True)
    args = parser.parse_args()

    answer = run(args.query)
    print("\n=== FINAL ANSWER ===")
    print(answer)
