"""
Conditional edge functions — the decision logic between nodes.
These are pure functions: (state) → str (next node name).
"""

from src.state import ResearchState
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=256)
MAX_ITERATIONS = 3


def route_to_tool(state: ResearchState) -> str:
    """
    Router: decides which tool to call based on current sub-question.
    
    LLM-driven routing: the model classifies the question type.
    Fallback: "web_tool" if classification fails.
    """
    question = state.get("current_sub_question", "")

    prompt = f"""Classify this research question into exactly one tool:
- "web_tool": needs real-time or current information
- "rag_tool": can be answered from internal knowledge base
- "calc_tool": requires numeric calculation or data analysis

Question: {question}

Respond with only the tool name."""

    response = llm.invoke(prompt)
    tool = response.content.strip().lower()

    if tool not in ["web_tool", "rag_tool", "calc_tool"]:
        tool = "web_tool"  # Safe default

    return tool


def should_continue(state: ResearchState) -> str:
    """
    Termination condition: end if we have enough info OR hit max iterations.
    
    `enough_info` is set by the synthesizer node via LLM self-evaluation.
    Max iterations prevents infinite loops on hard questions.
    """
    if state.get("enough_info", False):
        return "end"

    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return "end"  # Graceful exit, not an error

    return "continue"
