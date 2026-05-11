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
┌────▼──────────┐
│  call_model   │ ← LLM decides: call tool OR generate answer
└────┬──────────┘
     │
┌────▼──────────┐     ┌──────────────┐
│  route_after  │────▶│  tool_node   │ ← Executes RAG or web search
└────┬──────────┘     └──────┬───────┘
     │◀────────────────────────┘
     │
┌────▼──────────┐
│ generate_ans  │ ← LLM synthesizes + formats structured answer
└────┬──────────┘
     │
┌────▼────┐
│   END   │
└─────────┘

Phase E additions:
- Structured output: classify query type → format answer as table/bullets/prose
- Conversational memory: inject prior Q&A into system prompt
- session_id + conversation_history threaded through state

INTERVIEW: Why LangGraph vs LangChain AgentExecutor?
AgentExecutor = black box. You call it, it loops internally.
LangGraph = transparent. You see every node, every edge, every state.
This means:
- Debugging: inspect state at any node
- Human-in-the-loop: add interrupt_before=[node] to pause for approval
- Custom routing: conditional edges based on any state field
- Persistence: save/restore graph state mid-execution
"""

import re
import uuid
from functools import lru_cache
from typing import Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from src.agents.state import AgentState
from src.agents.tools import AGENT_TOOLS
from src.core.config import get_settings
from src.core.logger import get_logger
from src.core.tracing import get_callbacks

logger = get_logger(__name__)
settings = get_settings()


def _get_llm(temperature: float | None = None):
    """
    Build the LLM client based on config.

    INTERVIEW: This is the LLM-agnostic design in action.
    Changing llm_provider in .env switches the entire LLM
    without touching any other code.
    """
    t = temperature if temperature is not None else settings.llm_temperature
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.llm_model,
            temperature=t,
            base_url=settings.ollama_base_url,
        )
    elif settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=t,
            api_key=settings.openai_api_key,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")


# ── Structured Output Format Map ──────────────────────────────────────────────
# Maps detected query type → formatting instruction appended to system prompt.
_FORMAT_INSTRUCTIONS: dict[str, str] = {
    "comparison": (
        "Format your answer as a Markdown comparison table with clearly labelled "
        "columns. Use a summary sentence after the table."
    ),
    "list": (
        "Format your answer as a numbered or bulleted Markdown list. "
        "Each item should be one concise line."
    ),
    "procedural": (
        "Format your answer as a numbered step-by-step procedure. "
        "Each step should start with an action verb."
    ),
    "explanation": (
        "Format your answer as 2-4 clear prose paragraphs. "
        "Start with a one-sentence definition, then expand."
    ),
    "factual": (
        "Answer in one or two concise sentences. State the fact directly; "
        "include the source document name."
    ),
}

_CLASSIFY_PROMPT = """Classify this query into exactly one category.
Output ONLY the category name (no punctuation, no explanation).

Categories:
- comparison  (asks to compare/contrast two or more things)
- list        (asks for a list of items, examples, or reasons)
- procedural  (asks how to do something, step-by-step)
- explanation (asks what something is or how it works)
- factual     (asks for a specific fact, number, date, or name)

Query: {query}

Category:"""


def _classify_query_type(query: str) -> str:
    """Classify query → format type. Falls back to 'explanation' on error."""
    if not settings.enable_structured_output:
        return "explanation"
    try:
        llm = _get_llm(temperature=0.0)
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        chain = (
            ChatPromptTemplate.from_template(_CLASSIFY_PROMPT)
            | llm
            | StrOutputParser()
        )
        raw = chain.invoke({"query": query}).strip().lower()
        known = set(_FORMAT_INSTRUCTIONS)
        for key in known:
            if key in raw:
                return key
        return "explanation"
    except Exception as e:
        logger.warning("Query type classification failed: %s", e)
        return "explanation"


def _build_system_prompt(
    query_type: str,
    conversation_history: list[tuple[str, str]],
) -> str:
    """Compose the system prompt with format instructions + conversation history."""
    format_instruction = _FORMAT_INSTRUCTIONS.get(query_type, "")
    history_block = ""
    if settings.enable_conversational_memory and conversation_history:
        lines = ["Previous conversation:"]
        for q, a in conversation_history:
            lines.append(f"Q: {q}")
            lines.append(f"A: {a}")
            lines.append("")
        history_block = "\n".join(lines).rstrip() + "\n\n"

    return f"""You are an expert Enterprise Document Q&A Assistant.
{history_block}
Your job is to answer questions accurately using the provided document context.

RULES:
1. ALWAYS use the retrieve_from_documents tool first for any factual question.
2. If document retrieval returns no useful results, use search_web as fallback.
3. Base your answer ONLY on retrieved context — never fabricate information.
4. If context does not contain the answer, clearly say "I don't have information
   about this in the available documents."
5. Always cite your sources — include document name, page number if available.
6. PRESERVE exact technical terms from the retrieved context verbatim: model names
   (e.g. BAAI/bge-m3, gpt-4o-mini), numeric values (e.g. 1024, 512, 0.3),
   acronyms (e.g. RRF, CRAG, BM25), and version strings. Never paraphrase these.
7. {format_instruction if format_instruction else "Be concise but complete."}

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
    logger.info("[node_call_model] iteration=%d", state["iterations"])

    llm = _get_llm()
    llm_with_tools = llm.bind_tools(AGENT_TOOLS)

    # Build system prompt with format instructions + conversation history
    system_prompt = _build_system_prompt(
        query_type=state.get("query_type", "explanation"),
        conversation_history=state.get("conversation_history", []),
    )

    # Inject any pre-retrieved chunks from enhanced_graph into the first turn
    # so the LLM has context without being forced to call the tool again.
    pre_chunks = state.get("retrieved_chunks", [])
    messages_to_send = list(state["messages"])
    if pre_chunks and state["iterations"] == 0:
        context_lines = []
        for i, c in enumerate(pre_chunks, 1):
            src = c.get("source", "unknown")
            text = c.get("content", "")[:800]
            context_lines.append(f"[Doc {i} — {src}]\n{text}")
        context_block = "\n\n---\n\n".join(context_lines)
        pre_context_msg = HumanMessage(
            content=f"[Pre-retrieved context — use this to answer the question if relevant]\n\n{context_block}"
        )
        messages_to_send = [pre_context_msg] + messages_to_send

    messages = [SystemMessage(content=system_prompt)] + messages_to_send
    callbacks = get_callbacks(session_id=state.get("session_id"))
    response = llm_with_tools.invoke(messages, config={"callbacks": callbacks})
    logger.info("[node_call_model] LLM response type: %s", type(response).__name__)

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

    last_message = state["messages"][-1]
    answer = last_message.content if hasattr(last_message, "content") else str(last_message)

    # Primary: extract sources from pre-retrieved chunks (enhanced graph path)
    sources = []
    for c in state.get("retrieved_chunks", []):
        src = c.get("source") or c.get("source_name") or ""
        if src:
            sources.append(src.strip())

    # Fallback: scan tool message results (direct tool-call path)
    if not sources:
        for msg in state["messages"]:
            if hasattr(msg, "content") and isinstance(msg.content, str):
                found = [s.strip() for s in re.findall(r"\[Source \d+: ([^\|]+)\|", msg.content)]
                sources.extend(found)

    unique_sources = list(dict.fromkeys(sources))

    # Update conversational memory for next turn
    _update_memory(state, answer)

    return {
        "answer": answer,
        "sources": unique_sources,
    }


def _update_memory(state: AgentState, answer: str) -> None:
    """Persist this Q&A pair to the session memory store."""
    if not settings.enable_conversational_memory:
        return
    session_id = state.get("session_id", "")
    query = state.get("query", "")
    if session_id and query and answer:
        try:
            from src.improvements.memory.conversation_memory import get_memory
            get_memory().add_turn(session_id, query, answer)
        except Exception as e:
            logger.warning("Failed to update conversation memory: %s", e)


# ── Routing Logic ────────────────────────────────────────────────────────────

def route_after_model(state: AgentState) -> Literal["tools", "generate_answer"]:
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
    if state["iterations"] >= settings.agent_max_iterations:
        logger.warning(
            "Max iterations (%d) reached. Forcing answer generation.",
            settings.agent_max_iterations,
        )
        return "generate_answer"

    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info("[routing] → tools (%d calls)", len(last_message.tool_calls))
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

    graph.add_node("call_model", node_call_model)
    graph.add_node("tools", ToolNode(AGENT_TOOLS))
    graph.add_node("generate_answer", node_generate_answer)

    graph.set_entry_point("call_model")

    graph.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "tools": "tools",
            "generate_answer": "generate_answer",
        }
    )

    graph.add_edge("tools", "call_model")
    graph.add_edge("generate_answer", END)

    compiled = graph.compile()
    logger.info("LangGraph agent compiled successfully")
    return compiled


def run_agent(
    query: str,
    session_id: str | None = None,
) -> dict:
    """
    Run the agent graph with a user query.

    Args:
        query: Natural language question.
        session_id: Optional session identifier for conversational memory.
                    A new UUID is generated if not provided.

    Returns:
        dict with 'answer', 'sources', 'iterations', 'error', 'session_id' keys.

    INTERVIEW: What does the initial state look like?
    We seed the state with the user's query as a HumanMessage.
    query_type is classified once here to avoid redundant LLM calls.
    conversation_history is loaded from the memory store for this session.
    """
    logger.info("Running agent for query: '%s'", query[:80])

    session_id = session_id or str(uuid.uuid4())
    graph = build_agent_graph()

    # Classify query type once (avoids extra LLM call inside every node)
    query_type = _classify_query_type(query)
    logger.info("Query type: %s", query_type)

    # Load conversation history for this session
    conversation_history: list[tuple[str, str]] = []
    if settings.enable_conversational_memory:
        try:
            from src.improvements.memory.conversation_memory import get_memory
            conversation_history = get_memory().get_history(session_id)
        except Exception as e:
            logger.warning("Failed to load conversation history: %s", e)

    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "retrieved_chunks": [],
        "sources": [],
        "answer": "",
        "iterations": 0,
        "error": "",
        "conversation_history": conversation_history,
        "session_id": session_id,
        "query_type": query_type,
    }

    try:
        final_state = graph.invoke(initial_state)
        return {
            "answer": final_state.get("answer", "No answer generated"),
            "sources": final_state.get("sources", []),
            "iterations": final_state.get("iterations", 0),
            "error": final_state.get("error", ""),
            "session_id": session_id,
            "query_type": query_type,
        }
    except Exception as e:
        logger.exception("Agent execution failed: %s", e)
        return {
            "answer": "An error occurred while processing your query.",
            "sources": [],
            "iterations": 0,
            "error": str(e),
            "session_id": session_id,
            "query_type": query_type,
        }
