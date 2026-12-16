"""Conversational memory & streaming pipelines for Chat, RAG, and Agent modes."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from langchain_chroma import Chroma
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from src.providers import extract_text
from src.rag_engine import SourceCitation, retrieve_with_citations
from src.tools import AGENT_TOOLS

CHAT_SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant with conversation memory. "
    "Use the prior conversation messages to maintain context across turns."
)

RAG_SYSTEM_PROMPT = """You are a strict Document Q&A Assistant with conversation memory.
Answer the user's question using ONLY the retrieved Context excerpts below and prior verified chat turns.

Rules:
1. Cite sources inline as [<file_name>, Page <page_number>] using the exact headers in Context.
2. Never fabricate facts outside the Context.
3. If the Context does not contain the answer, reply:
"I cannot find this information in the loaded documents."

Context:
{context}"""

AGENT_SYSTEM_PROMPT = """You are an Autonomous Multi-Tool AI Chatbot.
You have tools:
- `web_search`: Real-time DuckDuckGo/Tavily web search.
- `python_calculator`: Safe Python math evaluator.
- `local_file_reader`: Reads workspace files (CSV, MD, TXT) or lists directories.

Use tools whenever live web data, calculations, or local files are needed. State concise reasoning and cite exact observed results."""


@dataclass
class TraceStep:
    """Recorded thinking/retrieval/tool step for display and history replay."""

    label: str
    detail: str


@dataclass
class ChatTurnOutcome:
    """Mutable metadata populated while streaming a response."""

    steps: list[TraceStep] = field(default_factory=list)
    citations: list[SourceCitation] = field(default_factory=list)
    elapsed_seconds: float = 0.0


def build_lc_history(messages: list[dict[str, Any]], max_turns: int = 12) -> list[BaseMessage]:
    """Convert Streamlit session message dicts into LangChain BaseMessage history."""
    trimmed = messages[-(max_turns * 2) :]
    history: list[BaseMessage] = []
    for msg in trimmed:
        role = msg.get("role")
        content = str(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            history.append(HumanMessage(content=content))
        elif role == "assistant":
            history.append(AIMessage(content=content))
    return history


def stream_direct_chat(
    llm: BaseChatModel,
    prompt: str,
    history: list[dict[str, Any]],
    outcome: ChatTurnOutcome,
) -> Iterator[str]:
    """Stream tokens for Direct Conversational Chat mode."""
    start = time.perf_counter()
    lc_messages: list[BaseMessage] = [SystemMessage(content=CHAT_SYSTEM_PROMPT)]
    lc_messages.extend(build_lc_history(history))
    lc_messages.append(HumanMessage(content=prompt))

    for chunk in llm.stream(lc_messages):
        text = extract_text(getattr(chunk, "content", chunk))
        if text:
            yield text

    outcome.elapsed_seconds = round(time.perf_counter() - start, 2)


def stream_rag_chat(
    llm: BaseChatModel,
    vector_store: Chroma,
    prompt: str,
    history: list[dict[str, Any]],
    outcome: ChatTurnOutcome,
    top_k: int = 4,
) -> Iterator[str]:
    """Retrieve grounded document chunks and stream a cited RAG response."""
    start = time.perf_counter()
    context, citations = retrieve_with_citations(vector_store, prompt, top_k=top_k)
    outcome.citations = citations

    cite_summary = "\n".join(f"- **{c.citation_label}**: {c.snippet}" for c in citations) or "No chunks retrieved."
    outcome.steps.append(
        TraceStep(
            label=f"Retrieved {len(citations)} source page(s) from ChromaDB",
            detail=cite_summary,
        )
    )

    lc_messages: list[BaseMessage] = [
        SystemMessage(content=RAG_SYSTEM_PROMPT.format(context=context)),
    ]
    lc_messages.extend(build_lc_history(history))
    lc_messages.append(HumanMessage(content=prompt))

    for chunk in llm.stream(lc_messages):
        text = extract_text(getattr(chunk, "content", chunk))
        if text:
            yield text

    outcome.elapsed_seconds = round(time.perf_counter() - start, 2)


def stream_agent_chat(
    llm: BaseChatModel,
    prompt: str,
    history: list[dict[str, Any]],
    outcome: ChatTurnOutcome,
    max_iterations: int = 6,
) -> Iterator[str]:
    """Run tool-calling reasoning steps, then stream the final response."""
    start = time.perf_counter()
    tool_map = {t.name: t for t in AGENT_TOOLS}
    bound_llm = llm.bind_tools(AGENT_TOOLS)

    lc_messages: list[BaseMessage] = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]
    lc_messages.extend(build_lc_history(history))
    lc_messages.append(HumanMessage(content=prompt))

    final_direct_text = ""

    for step_idx in range(1, max_iterations + 1):
        ai_msg = bound_llm.invoke(lc_messages)
        if not isinstance(ai_msg, AIMessage):
            ai_msg = AIMessage(content=extract_text(getattr(ai_msg, "content", ai_msg)))
        lc_messages.append(ai_msg)

        tool_calls = list(getattr(ai_msg, "tool_calls", []) or [])
        if not tool_calls:
            final_direct_text = extract_text(ai_msg.content)
            break

        for call_idx, tc in enumerate(tool_calls, start=1):
            tool_name = str(tc.get("name", ""))
            raw_args = tc.get("args", {})
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
            call_id = str(tc.get("id") or f"call_{step_idx}_{call_idx}")

            tool_obj = tool_map.get(tool_name)
            if tool_obj is None:
                obs = f"Tool Error: Unknown tool '{tool_name}'."
            else:
                try:
                    obs = str(tool_obj.invoke(args))
                except Exception as exc:
                    obs = f"Tool Error ({tool_name}): {exc}"

            obs_preview = obs[:500] + ("..." if len(obs) > 500 else "")
            outcome.steps.append(
                TraceStep(
                    label=f"Tool: {tool_name}",
                    detail=f"**Args:** `{json.dumps(args)}`\n\n**Observation:**\n```\n{obs_preview}\n```",
                )
            )
            lc_messages.append(ToolMessage(content=obs, tool_call_id=call_id, name=tool_name))
    else:
        # Max iterations reached; stream a final synthesis without tools
        for chunk in llm.stream(lc_messages + [HumanMessage(content="Summarize your final answer now.")]):
            text = extract_text(getattr(chunk, "content", chunk))
            if text:
                yield text
        outcome.elapsed_seconds = round(time.perf_counter() - start, 2)
        return

    if final_direct_text:
        # Stream chunks cleanly for consistent real-time token display
        words = final_direct_text.splitlines(keepends=True)
        for line in words:
            parts = line.split(" ")
            for i, word in enumerate(parts):
                token = word if i == len(parts) - 1 else word + " "
                if token:
                    yield token
                    time.sleep(0.01)

    outcome.elapsed_seconds = round(time.perf_counter() - start, 2)
