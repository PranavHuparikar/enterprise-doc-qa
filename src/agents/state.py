"""
state.py — LangGraph Agent State definition.

INTERVIEW TALKING POINT:
In LangGraph, State is the single source of truth that flows
through the entire graph. Every node reads from and writes to
this state object. This is the key difference from LangChain's
AgentExecutor — explicit, inspectable, debuggable state.

Think of it like Redux in frontend dev: one state object,
pure functions (nodes) that transform it, predictable flow.

Why TypedDict over a regular dict?
Python TypedDict gives static type checking (mypy, pyright)
and IDE autocomplete without the overhead of a full dataclass.
LangGraph requires TypedDict for its state management.
"""

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    The complete state of the Q&A agent at any point in execution.

    INTERVIEW: Walk me through what each field does.

    messages: The full conversation history. Annotated with operator.add
    means new messages are APPENDED to the list — LangGraph merges
    states by adding to this list, not replacing it.

    query: The current user question (extracted from messages).

    retrieved_chunks: Raw retrieval results from the vector store.
    Stored in state so the answer node can cite sources.

    sources: Deduplicated list of source documents used.

    answer: The final generated answer.

    iterations: Safety counter. Prevents infinite agent loops.
    INTERVIEW: Always implement a max_iterations guard in production.

    error: If something goes wrong, store the error message here.
    The graph routes to an error handling node based on this field.

    conversation_history: Rolling window of (question, answer) pairs from
    prior turns in this session. Injected into the system prompt so the
    LLM can resolve follow-up questions ("what about the next section?").

    session_id: Opaque string that links turns within one user session.
    Used as the key into the in-memory conversation store.

    query_type: Classification of the query detected by structured-output
    node. Values: "comparison" | "list" | "explanation" | "factual" |
    "procedural". Drives answer formatting.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    retrieved_chunks: list[dict]
    sources: list[str]
    answer: str
    iterations: int
    error: str
    conversation_history: list[tuple[str, str]]
    session_id: str
    query_type: str
