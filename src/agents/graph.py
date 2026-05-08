"""
graph.py — LangGraph Agent Graph definition.

INTERVIEW TALKING POINT — THE MOST IMPORTANT FILE:
This is where the agentic behaviour lives. LangGraph models the agent
as a directed graph of nodes (functions) connected by edges (routing logic).

Our graph:
┌─────────┐
│  START  │
└────┬────┘
     │
┌────▼─────────┐
│  route_query │ ← Decides: can docs answer this? needs web?
└────┬─────────┘
     │
┌────▼──────────┐     ┌──────────────┐
│  call_tools   │────▶│  tool_node   │ ← Executes RAG or web search
└────┬──────────┘     └──────┬───────┘
     │◀────────────────────────┘
     │
┌────▼──────────┐
│ generate_ans  │ ← LLM synthesizes answer from retrieved context
└────┬──────────┘
     │
┌────▼────┐
│   END   │
└─────────┘

INTERVIEW: Why LangGraph vs LangChain AgentExecutor?
AgentExecutor = black box. You call it, it loops internally.
LangGraph = transparent. You see every node, every edge, every state.
This means:
- Debugging: inspect state at any node
- Human-in-the-loop: add interrupt_before=[node] to pause for approval
- Custom routing: conditional edges based on any state field
- Persistence: save/restore graph state mid-execution
"""

from functools import lru_cache
from typing import Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from src.agents.state import AgentState
from src.agents.tools import AGENT_TOOLS, retrieve_from_documents
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def _get_llm():
    """
    Build the LLM client based on config.

    INTERVIEW: This is the LLM-agnostic design in action.
    Changing llm_provider in .env switches the entire LLM
    without touching any other code.
    """
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            base_url=settings.ollama_base_url,
        )
    elif settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")


# ── System Prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert Enterprise Document Q&A Assistant.

Your job is to answer questions accurately using the provided document context.

RULES:
1. ALWAYS use the retrieve_from_documents tool first for any factual question.
2. If document retrieval returns no useful results, use search_web as fallback.
3. Base your answer ONLY on retrieved context — never fabricate information.
4. If context does not contain the answer, clearly say "I don't have information
   about this in the available documents."
5. Always cite your sources (document name and relevance score).
6. Be concise but complete. Prefer bullet points for multi-part answers.

You have access to these tools:
- retrieve_from_documents: Search the uploaded document knowledge base
- search_web: Search the web for external/current information
"""


# ── Graph Nodes ──────────────────────────────────────────────────────────────

def node_call_model(state: AgentState) -> dict:
    """
    Node: Call the LLM with current messages.
    The LLM decides whether to use tools or generate a final answer.

    INTERVIEW: How does the LLM decide to call a tool vs answer directly?
    We bind tools to the LLM. The LLM outputs either:
    - A tool_call message: {"tool": "retrieve_from_documents", "args": {...}}
    - A regular AI message: the final answer
    LangGraph inspects the output type to decide next routing.
    """
    logger.info(f"[node_call_model] iteration={state['iterations']}")

    llm = _get_llm()
    llm_with_tools = llm.bind_tools(AGENT_TOOLS)

    # Build message list: system + history
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])

    response = llm_with_tools.invoke(messages)
    logger.info(f"[node_call_model] LLM response type: {type(response).__name__}")

    return {
        "messages": [response],
        "iterations": state["iterations"] + 1,
    }


def node_generate_answer(state: AgentState) -> dict:
    """
    Node: Extract and format the final answer from LLM output.
    Collects sources from all tool call results in message history.

    INTERVIEW: Why a separate answer generation node?
    The call_model node handles tool routing. Separating answer
    generation lets us add post-processing: citation formatting,
    confidence scoring, PII removal, guardrail checks.
    """
    logger.info("[node_generate_answer] Extracting final answer")

    # Get the last AI message as the answer
    last_message = state["messages"][-1]
    answer = last_message.content if hasattr(last_message, "content") else str(last_message)

    # Extract sources from tool results in conversation history
    sources = []
    for msg in state["messages"]:
        if hasattr(msg, "content") and isinstance(msg.content, str):
            # Parse source citations from tool output format
            import re
            found = [s.strip() for s in re.findall(r"\[Source \d+: ([^\|]+)\|", msg.content)]
            sources.extend(found)

    unique_sources = list(dict.fromkeys(sources))  # Deduplicate, preserve order

    return {
        "answer": answer,
        "sources": unique_sources,
    }


# ── Routing Logic ────────────────────────────────────────────────────────────

def route_after_model(state: AgentState) -> Literal["tools", "generate_answer", "end"]:
    """
    Conditional edge: decide what to do after the LLM responds.

    INTERVIEW: This is the heart of the agent loop.
    Three outcomes:
    1. LLM requested a tool call → go to tools node
    2. LLM gave final answer → go to generate_answer
    3. Max iterations reached → force end (safety guardrail)

    The max_iterations check is CRITICAL in production.
    Without it, a confused agent can loop forever, burning
    API credits and hanging the request.
    """
    # Safety check: max iterations
    if state["iterations"] >= settings.agent_max_iterations:
        logger.warning(
            f"Max iterations ({settings.agent_max_iterations}) reached. "
            "Forcing answer generation."
        )
        return "generate_answer"

    # Check if last message has tool calls
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"[routing] → tools ({len(last_message.tool_calls)} calls)")
        return "tools"

    logger.info("[routing] → generate_answer")
    return "generate_answer"


# ── Graph Construction ────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def build_agent_graph():
    """
    Build and compile the LangGraph agent graph.
    Cached — built once, reused for all requests.

    INTERVIEW: Walk me through the graph structure.
    1. call_model: LLM decides what to do
    2. tools: ToolNode executes any requested tool calls
    3. After tools → back to call_model (the agent loop)
    4. generate_answer: Format and return final answer
    5. END: Graph terminates

    The loop is: call_model → tools → call_model → ... → generate_answer → END
    Max_iterations prevents infinite looping.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("call_model", node_call_model)
    graph.add_node("tools", ToolNode(AGENT_TOOLS))
    graph.add_node("generate_answer", node_generate_answer)

    # Entry point
    graph.set_entry_point("call_model")

    # Conditional routing after LLM call
    graph.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "tools": "tools",
            "generate_answer": "generate_answer",
        }
    )

    # After tools execute, always return to LLM for processing
    graph.add_edge("tools", "call_model")

    # Answer generation leads to END
    graph.add_edge("generate_answer", END)

    compiled = graph.compile()
    logger.info("LangGraph agent compiled successfully")
    return compiled


def run_agent(query: str) -> dict:
    """
    Run the agent graph with a user query.

    Args:
        query: Natural language question

    Returns:
        dict with 'answer', 'sources', 'iterations' keys

    INTERVIEW: What does the initial state look like?
    We seed the state with the user's query as a HumanMessage.
    All other fields start empty — the graph fills them in.
    """
    logger.info(f"Running agent for query: '{query[:80]}'")

    graph = build_agent_graph()

    # Initial state
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "retrieved_chunks": [],
        "sources": [],
        "answer": "",
        "iterations": 0,
        "error": "",
    }

    try:
        final_state = graph.invoke(initial_state)
        return {
            "answer": final_state.get("answer", "No answer generated"),
            "sources": final_state.get("sources", []),
            "iterations": final_state.get("iterations", 0),
            "error": final_state.get("error", ""),
        }
    except Exception as e:
        logger.exception(f"Agent execution failed: {e}")
        return {
            "answer": "An error occurred while processing your query.",
            "sources": [],
            "iterations": 0,
            "error": str(e),
        }
