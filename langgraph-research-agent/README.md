# LangGraph Research Agent

An agentic research assistant built with LangGraph that autonomously plans, searches, and synthesizes information using a stateful graph architecture with tool use.

## Architecture — State Machine

```
                    ┌──────────────┐
                    │   __start__  │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │    planner   │  ← Breaks query into sub-questions
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
              ┌────►│    router    │◄────┐
              │     └──────┬───────┘     │
              │            │             │
         ┌────┘    ┌───────┴──────┐      │
         │         │              │      │
         ▼         ▼              ▼      │
   ┌──────────┐ ┌──────────┐ ┌──────────┤
   │ web_tool │ │ rag_tool │ │calc_tool │
   └────┬─────┘ └────┬─────┘ └────┬─────┘
        │             │            │
        └─────────────┼────────────┘
                      │
                      ▼
               ┌──────────────┐
               │  synthesizer │  ← Combines all tool outputs
               └──────┬───────┘
                      │
              ┌───────▼───────┐
              │  enough_info? │  ← Conditional edge
              └───┬───────┬───┘
                  │       │
              YES │       │ NO
                  ▼       ▼
           ┌────────┐  ┌──────────┐
           │ __end__│  │  router  │ (loop back, max 3 iterations)
           └────────┘  └──────────┘
```

## State Schema

```python
class ResearchState(TypedDict):
    query: str                    # Original user question
    sub_questions: List[str]      # Planner output
    tool_results: List[ToolResult]# Accumulated evidence
    synthesis: str                # Current answer draft
    iteration: int                # Loop counter (max 3)
    final_answer: str             # Output
```

## Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Framework | LangGraph over LangChain AgentExecutor | Explicit state graph → debuggable, resumable, human-in-the-loop ready |
| Loop control | Max 3 iterations + `enough_info` conditional | Prevents infinite loops; `enough_info` is LLM-graded self-evaluation |
| Tool routing | LLM-driven router node | Dynamic tool selection based on sub-question type |
| State persistence | LangGraph checkpointer (SQLite) | Enables mid-run resume and audit trail |

## Tools

| Tool | Purpose |
|---|---|
| `web_search` | Tavily API for real-time search |
| `rag_retriever` | Internal ChromaDB knowledge base |
| `calculator` | Wolfram Alpha / Python `eval` for numeric reasoning |

## Tech Stack

- **Graph orchestration:** LangGraph 0.2
- **LLM:** Claude claude-sonnet-4-6
- **Search:** Tavily API
- **State persistence:** LangGraph SQLite checkpointer
- **Observability:** LangSmith tracing

## Project Structure

```
langgraph-research-agent/
├── src/
│   ├── state.py          # ResearchState TypedDict
│   ├── nodes/
│   │   ├── planner.py    # Decomposes query → sub-questions
│   │   ├── router.py     # Selects next tool
│   │   ├── tools.py      # Web, RAG, calculator tool wrappers
│   │   └── synthesizer.py# Merges evidence → answer draft
│   ├── edges.py          # Conditional edge logic (enough_info?)
│   └── graph.py          # Graph assembly + compilation
├── tests/
│   └── test_graph.py
├── docs/
│   └── architecture.md
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
export TAVILY_API_KEY=your_key

python src/graph.py --query "What are the latest RAG techniques and how do they compare?"
```

## Why LangGraph over vanilla LangChain?

LangChain's `AgentExecutor` is a black box — hard to debug, no native loop control, no state persistence. LangGraph gives you:
- **Explicit graph** — every transition is inspectable
- **Checkpointing** — resume after failure, human-in-the-loop pause points
- **Conditional edges** — proper `enough_info?` logic, not just "did the agent call Final Answer?"
- **Streaming** — stream node outputs as they happen

This matters in production: if a research run fails at iteration 2, you can resume from the checkpoint instead of restarting.
