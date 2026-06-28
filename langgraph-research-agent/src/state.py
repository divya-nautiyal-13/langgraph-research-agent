"""
State schema for the Research Agent.
LangGraph requires explicit state typing — this is the contract between all nodes.
"""

from typing import TypedDict, List, Optional, Annotated
from dataclasses import dataclass
import operator


@dataclass
class ToolResult:
    tool_name: str
    sub_question: str
    result: str
    source: Optional[str] = None


class ResearchState(TypedDict):
    """
    Shared state passed between all nodes in the graph.
    
    Design note: All fields are immutable per node call.
    Nodes return partial state updates — LangGraph merges them.
    The `tool_results` field uses operator.add to accumulate across iterations.
    """
    query: str                                        # Original user question (never mutated)
    sub_questions: List[str]                          # Planner output
    current_sub_question: Optional[str]               # Active question being researched
    tool_results: Annotated[List[ToolResult], operator.add]  # Accumulate across nodes
    synthesis: Optional[str]                          # Current answer draft
    enough_info: bool                                 # Conditional edge signal
    iteration: int                                    # Loop counter (max: config.MAX_ITER)
    final_answer: Optional[str]                       # Terminal output


# Default initial state
def initial_state(query: str) -> ResearchState:
    return ResearchState(
        query=query,
        sub_questions=[],
        current_sub_question=None,
        tool_results=[],
        synthesis=None,
        enough_info=False,
        iteration=0,
        final_answer=None,
    )
