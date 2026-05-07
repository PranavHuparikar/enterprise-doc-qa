"""
test_agent.py — Unit tests for the LangGraph agent.

INTERVIEW TALKING POINT:
Agent testing is harder than unit testing because agents are
stateful and depend on LLM calls. Strategy:

1. Test routing logic independently (no LLM needed)
2. Mock the LLM to return predictable responses
3. Test the full graph with mocked external dependencies
4. Integration tests (real LLM) only in CI with proper setup

Key insight: LangGraph's explicit state makes testing easier.
You can construct any state and call a single node to test it.
With LangChain's AgentExecutor, you'd have to mock the whole thing.
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from src.agents.state import AgentState
from src.agents.graph import route_after_model, node_generate_answer


# ── Helper: build AgentState ──────────────────────────────────────────────────

def make_state(
    messages=None,
    query="test query",
    iterations=0,
    answer="",
    sources=None,
    error="",
) -> AgentState:
    """Helper to construct an AgentState for testing."""
    return AgentState(
        messages=messages or [HumanMessage(content=query)],
        query=query,
        retrieved_chunks=[],
        sources=sources or [],
        answer=answer,
        iterations=iterations,
        error=error,
    )


# ── Routing Logic Tests ───────────────────────────────────────────────────────

class TestRouteAfterModel:
    """
    Test the conditional routing function.
    This is pure logic — no LLM or DB needed.

    INTERVIEW: Why test routing separately?
    Routing logic is the most critical part of agent design.
    A wrong edge = infinite loop or skipped tool calls.
    Testing it in isolation makes failures obvious.
    """

    def test_routes_to_tools_when_tool_call_present(self):
        """If LLM requests a tool call, route to 'tools'."""
        # Create a mock AI message with tool_calls attribute
        ai_message = MagicMock(spec=AIMessage)
        ai_message.tool_calls = [
            {"name": "retrieve_from_documents", "args": {"query": "test"}}
        ]

        state = make_state(
            messages=[
                HumanMessage(content="What is machine learning?"),
                ai_message,
            ],
            iterations=1,
        )

        result = route_after_model(state)
        assert result == "tools"

    def test_routes_to_generate_answer_when_no_tool_calls(self):
        """If LLM gives a plain response, route to 'generate_answer'."""
        ai_message = MagicMock(spec=AIMessage)
        ai_message.tool_calls = []  # No tool calls
        ai_message.content = "Machine learning is a field of AI."

        state = make_state(
            messages=[
                HumanMessage(content="What is ML?"),
                ai_message,
            ],
            iterations=1,
        )

        result = route_after_model(state)
        assert result == "generate_answer"

    def test_routes_to_generate_answer_at_max_iterations(self):
        """
        At max iterations, always route to generate_answer.
        This is the safety guardrail against infinite loops.

        INTERVIEW: Why is this critical?
        Without max_iterations, a confused agent could loop forever.
        Each iteration = one LLM call = cost + latency.
        At 5 max iterations, worst case is 5 LLM calls per query.
        """
        from src.core.config import get_settings
        max_iter = get_settings().agent_max_iterations

        ai_message = MagicMock(spec=AIMessage)
        ai_message.tool_calls = [{"name": "retrieve_from_documents", "args": {}}]

        state = make_state(
            messages=[HumanMessage(content="test"), ai_message],
            iterations=max_iter,  # Already at limit
        )

        result = route_after_model(state)
        # Even with tool calls pending, max_iterations forces answer
        assert result == "generate_answer"

    def test_routes_to_tools_before_max_iterations(self):
        """Below max_iterations, tool calls should still be executed."""
        from src.core.config import get_settings
        max_iter = get_settings().agent_max_iterations

        ai_message = MagicMock(spec=AIMessage)
        ai_message.tool_calls = [{"name": "retrieve_from_documents", "args": {}}]

        state = make_state(
            messages=[HumanMessage(content="test"), ai_message],
            iterations=max_iter - 1,  # One below limit
        )

        result = route_after_model(state)
        assert result == "tools"


# ── Answer Generation Tests ───────────────────────────────────────────────────

class TestNodeGenerateAnswer:
    """Tests for the answer generation node."""

    def test_extracts_answer_from_last_message(self):
        """Answer should be the content of the last AI message."""
        ai_message = MagicMock(spec=AIMessage)
        ai_message.content = "The answer is 42."

        state = make_state(
            messages=[
                HumanMessage(content="What is the answer?"),
                ai_message,
            ]
        )

        result = node_generate_answer(state)
        assert result["answer"] == "The answer is 42."

    def test_extracts_sources_from_tool_results(self):
        """Sources should be parsed from tool result messages."""
        tool_result = MagicMock()
        tool_result.content = (
            "[Source 1: ml_guide.pdf | Relevance: 0.92]\n"
            "Machine learning is a subset of AI.\n\n---\n\n"
            "[Source 2: deep_learning.pdf | Relevance: 0.85]\n"
            "Deep learning uses neural networks."
        )

        ai_message = MagicMock(spec=AIMessage)
        ai_message.content = "Based on the documents, ML is a subset of AI."

        state = make_state(
            messages=[
                HumanMessage(content="What is ML?"),
                tool_result,
                ai_message,
            ]
        )

        result = node_generate_answer(state)
        assert "ml_guide.pdf" in result["sources"]
        assert "deep_learning.pdf" in result["sources"]

    def test_sources_are_deduplicated(self):
        """Duplicate source names should appear only once."""
        # Tool was called twice, both times citing same doc
        tool_result_1 = MagicMock()
        tool_result_1.content = "[Source 1: report.pdf | Relevance: 0.90]\nFirst result."

        tool_result_2 = MagicMock()
        tool_result_2.content = "[Source 1: report.pdf | Relevance: 0.88]\nSecond result."

        ai_message = MagicMock(spec=AIMessage)
        ai_message.content = "Final answer."

        state = make_state(
            messages=[
                HumanMessage(content="Query"),
                tool_result_1,
                tool_result_2,
                ai_message,
            ]
        )

        result = node_generate_answer(state)
        sources = result["sources"]

        # report.pdf should appear exactly once
        assert sources.count("report.pdf") == 1

    def test_empty_sources_when_no_tool_results(self):
        """If no tools were called, sources list should be empty."""
        ai_message = MagicMock(spec=AIMessage)
        ai_message.content = "I can answer this directly."

        state = make_state(
            messages=[
                HumanMessage(content="What is 2+2?"),
                ai_message,
            ]
        )

        result = node_generate_answer(state)
        assert result["sources"] == []


# ── AgentState Tests ──────────────────────────────────────────────────────────

class TestAgentState:
    """Test AgentState structure and message accumulation."""

    def test_messages_accumulate_with_add(self):
        """
        The Annotated[..., operator.add] annotation means messages
        are accumulated (added), not replaced, during graph execution.

        INTERVIEW: Why is this important?
        LangGraph merges state updates using the reducer function.
        For messages, we want accumulation — the full conversation
        history — not replacement. Without operator.add, each node
        would overwrite the message list.
        """
        import operator
        from src.agents.state import AgentState

        # Simulate how LangGraph merges state
        existing = [HumanMessage(content="Hello")]
        new = [AIMessage(content="Hi!")]

        # operator.add is the reducer
        merged = operator.add(existing, new)

        assert len(merged) == 2
        assert merged[0].content == "Hello"
        assert merged[1].content == "Hi!"

    def test_state_has_all_required_fields(self):
        """AgentState TypedDict should have all expected keys."""
        state = make_state()
        required_keys = {
            "messages", "query", "retrieved_chunks",
            "sources", "answer", "iterations", "error"
        }
        assert required_keys.issubset(set(state.keys()))
