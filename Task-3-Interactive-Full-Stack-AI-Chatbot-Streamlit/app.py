"""Interactive Full-Stack AI Chatbot with Streamlit, LangChain, Streaming & Memory."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.chat_service import (
    ChatTurnOutcome,
    TraceStep,
    stream_agent_chat,
    stream_direct_chat,
    stream_rag_chat,
)
from src.providers import create_providers, get_available_providers
from src.rag_engine import (
    RAGIndexSummary,
    build_chroma_index,
    load_documents_from_directory,
    load_documents_from_uploads,
)

load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"
os.environ.setdefault("WORKSPACE_ROOT", str(APP_ROOT))

MODES = ["RAG Docs", "Multi-Tool Agent", "Direct Chat"]

SUGGESTIONS_BY_MODE: dict[str, dict[str, str]] = {
    "RAG Docs": {
        ":material/speed: VectorGate latency SLA": "What is the P95 vector retrieval latency SLA and what does error code VG-422 mean?",
        ":material/payments: Home office stipend": "What is the annual Home Office Stipend and reimbursement deadline?",
        ":material/science: R&D micro-grant": "How much is the internal R&D Innovation Micro-Grant?",
    },
    "Multi-Tool Agent": {
        ":material/table_chart: Analyze quarterly_sales.csv": "Read data/quarterly_sales.csv and calculate total 2025 net profit and 15% R&D budget.",
        ":material/calculate: Compound math": "Calculate sqrt(144) * 25 + 1500.",
        ":material/travel_explore: Latest Python 3.14": "Search the web for the official release date of Python 3.14.",
    },
    "Direct Chat": {
        ":material/psychology: Compare RAG vs Agent": "Briefly explain when to use RAG vs a Multi-Tool Agent.",
        ":material/code: LangChain streaming": "Explain how token streaming improves chatbot UX in 3 bullet points.",
    },
}


def _init_session_state() -> None:
    st.session_state.setdefault("chats", {})
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = uuid.uuid4().hex
    st.session_state.chats.setdefault(st.session_state.chat_id, [])
    st.session_state.setdefault("assistant_mode", "RAG Docs")
    st.session_state.setdefault("provider_choice", "auto")
    st.session_state.setdefault("top_k", 4)
    st.session_state.setdefault("rag_store", None)
    st.session_state.setdefault("rag_summary", None)
    st.session_state.setdefault("rag_signature", None)


def _open_chat(chat_id: str) -> None:
    st.session_state.chat_id = chat_id


def _new_chat() -> None:
    chats = st.session_state.chats
    if chats.get(st.session_state.chat_id):
        new_id = uuid.uuid4().hex
        chats[new_id] = []
        st.session_state.chat_id = new_id


def _clear_current_chat() -> None:
    st.session_state.chats[st.session_state.chat_id] = []


def _retry_last() -> None:
    st.session_state.retry_requested = True


@st.cache_resource(max_entries=4)
def _cached_sample_index(provider_name: str, embedding_model: str, data_dir_str: str) -> tuple[Any, RAGIndexSummary]:
    _, embeddings, _ = create_providers(provider=provider_name, embedding_model=embedding_model)
    raw_docs = load_documents_from_directory(data_dir_str)
    return build_chroma_index(
        raw_docs,
        embeddings=embeddings,
        persist_dir=None,
        collection_name=f"sample_{provider_name}",
    )


def _ensure_rag_index(
    provider_name: str,
    embedding_model: str,
    uploaded_files: list[Any],
) -> tuple[Any, RAGIndexSummary]:
    if uploaded_files:
        payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        sig = ("uploads", provider_name, embedding_model, tuple((name, len(data)) for name, data in payloads))
        if st.session_state.rag_signature != sig or st.session_state.rag_store is None:
            _, embeddings, _ = create_providers(provider=provider_name, embedding_model=embedding_model)
            raw_docs = load_documents_from_uploads(payloads)
            store, summary = build_chroma_index(
                raw_docs,
                embeddings=embeddings,
                persist_dir=None,
                collection_name=f"upload_{uuid.uuid4().hex[:8]}",
            )
            st.session_state.rag_store = store
            st.session_state.rag_summary = summary
            st.session_state.rag_signature = sig
        return st.session_state.rag_store, st.session_state.rag_summary

    return _cached_sample_index(provider_name, embedding_model, str(DATA_DIR))


def _render_citations_table(citations: list[dict[str, Any]], msg_id: str) -> None:
    if not citations:
        return
    df = pd.DataFrame(citations)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        alt=f"Source page citations for assistant reply {msg_id}",
        key=f"citations_{msg_id}",
    )


def _render_message_history(messages: list[dict[str, Any]]) -> None:
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("steps"):
                elapsed = msg.get("seconds", 0.0)
                label = f"Thought for {elapsed:.1f}s"
                with st.status(label, type="compact", state="complete"):
                    for step in msg["steps"]:
                        with st.status(step["label"], type="step", state="complete"):
                            st.markdown(step["detail"])

            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                citations = msg.get("citations") or []
                if citations and "cannot find this information" not in msg["content"].lower():
                    _render_citations_table(citations, msg["id"])
                st.feedback("thumbs", key=f"feedback_{msg['id']}", persist_state="session")


def _render_sidebar(available_providers: list[str], chats: dict[str, list[dict[str, Any]]], open_id: str) -> list[Any]:
    with st.sidebar:
        st.title("AI Assistant")
        st.caption("LangChain + ChromaDB + Streamlit")

        col1, col2 = st.columns(2)
        with col1:
            st.button(
                "New chat",
                icon=":material/edit_square:",
                width="stretch",
                key="new_chat_btn",
                on_click=_new_chat,
            )
        with col2:
            st.button(
                "Clear chat",
                icon=":material/delete:",
                width="stretch",
                key="clear_chat_btn",
                on_click=_clear_current_chat,
            )

        st.divider()

        st.segmented_control(
            "Assistant mode",
            options=MODES,
            key="assistant_mode",
        )

        if st.session_state.provider_choice not in available_providers:
            st.session_state.provider_choice = "auto"

        st.selectbox(
            "Model provider",
            options=available_providers,
            key="provider_choice",
            help="Auto picks Gemini/OpenAI/Ollama from .env, or falls back to offline Demo.",
        )

        uploaded_files: list[Any] = []
        if st.session_state.assistant_mode == "RAG Docs":
            st.slider(
                "Retrieved chunks (top-k)",
                min_value=1,
                max_value=8,
                key="top_k",
            )
            uploaded_files = st.file_uploader(
                "Upload custom PDF, TXT, or MD files",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="uploaded_docs",
                help="Leave empty to query the built-in sample PDFs in data/.",
            )

        st.divider()
        st.caption("Recent conversations")
        with st.container(gap=None):
            has_recent = False
            for cid, hist in reversed(list(chats.items())):
                if not hist:
                    continue
                has_recent = True
                raw_title = hist[0]["content"].strip().replace("\n", " ")
                label = raw_title[:36] + ("..." if len(raw_title) > 36 else "")
                st.button(
                    f"**{label}**" if cid == open_id else label,
                    type="tertiary",
                    wrap=False,
                    width="stretch",
                    key=f"recent_{cid}",
                    on_click=_open_chat,
                    args=(cid,),
                )
            if not has_recent:
                st.caption("No conversations yet.")

    return uploaded_files


# --- Page setup & state ---
st.set_page_config(
    page_title="Full-Stack AI Chatbot",
    page_icon=":material/smart_toy:",
    layout="wide",
)
_init_session_state()

available_providers = get_available_providers()
chats: dict[str, list[dict[str, Any]]] = st.session_state.chats
open_id: str = st.session_state.chat_id
messages: list[dict[str, Any]] = chats.setdefault(open_id, [])

uploaded_files = _render_sidebar(available_providers, chats, open_id)

# Initialize LLM + Embeddings for active configuration
try:
    llm, embeddings, provider_cfg = create_providers(provider=st.session_state.provider_choice)
except Exception as exc:
    st.error(f"Provider configuration error: {exc}", title="Configuration error")
    st.stop()

# Ensure RAG index is ready when in RAG Docs mode
rag_store = None
rag_summary: RAGIndexSummary | None = None
if st.session_state.assistant_mode == "RAG Docs":
    try:
        rag_store, rag_summary = _ensure_rag_index(
            provider_cfg.provider,
            provider_cfg.embedding_model,
            uploaded_files,
        )
    except Exception as exc:
        st.error(f"Document indexing failed: {exc}", title="RAG indexing error")
        st.stop()

# Header status bar
st.header("Conversational AI Workspace", divider="blue")
status_parts = [
    f"**Mode:** {st.session_state.assistant_mode}",
    f"**Provider:** {provider_cfg.provider} ({provider_cfg.llm_model})",
    f"**Memory:** {len(messages) // 2} turn(s)",
]
if rag_summary is not None:
    status_parts.append(
        f"**Indexed Docs:** {', '.join(rag_summary.files)} ({rag_summary.total_chunks} chunks in ChromaDB)"
    )
st.caption(" | ".join(status_parts))

# Detect interrupted run & retry flag
stopped_mid_run = bool(messages) and messages[-1]["role"] == "user"
retrying = stopped_mid_run and st.session_state.pop("retry_requested", False)

# Render conversation history
_render_message_history(messages)

# Chat input & empty-state suggestion pills
prompt = st.chat_input(
    "Ask a question (supports streaming responses & multi-turn memory)...",
    submit_mode="stop",
    key="chat_input",
)

if retrying and not prompt:
    prompt = messages[-1]["content"]

if not messages and not prompt:
    suggestions_map = SUGGESTIONS_BY_MODE.get(st.session_state.assistant_mode, {})
    if suggestions_map:
        slot = st.empty()
        picked = slot.pills(
            "Suggested prompts",
            list(suggestions_map.keys()),
            label_visibility="collapsed",
            key=f"suggestions_{open_id}_{st.session_state.assistant_mode}",
        )
        if picked:
            prompt = suggestions_map[picked]
            slot.empty()

if not prompt and stopped_mid_run:
    with st.chat_message("assistant"):
        st.caption("Response was interrupted before completion.")
        st.button(
            "Try again",
            icon=":material/refresh:",
            type="tertiary",
            key="retry_btn",
            on_click=_retry_last,
        )

if prompt:
    if not retrying:
        user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
        messages.append(user_msg)
        with st.chat_message("user"):
            st.markdown(prompt)

    prior_history = messages[:-1]
    outcome = ChatTurnOutcome()
    mode = st.session_state.assistant_mode

    with st.chat_message("assistant"):
        if mode == "RAG Docs":
            assert rag_store is not None
            with st.status(":shimmer[Retrieving grounded document context]", type="compact") as status:
                t0 = time.perf_counter()
                gen = stream_rag_chat(
                    llm=llm,
                    vector_store=rag_store,
                    prompt=prompt,
                    history=prior_history,
                    outcome=outcome,
                    top_k=st.session_state.top_k,
                )
                first_chunk = next(gen, "")
                for step in outcome.steps:
                    with st.status(step.label, type="step", state="complete"):
                        st.markdown(step.detail)
                prep_s = round(time.perf_counter() - t0, 1)
                status.update(label=f"Retrieved sources in {prep_s:.1f}s", state="complete")

            def _rag_stream() -> Iterator[str]:
                if first_chunk:
                    yield first_chunk
                yield from gen

            reply_text = str(st.write_stream(_rag_stream(), cursor=":primary[▍]"))

        elif mode == "Multi-Tool Agent":
            with st.status(":shimmer[Reasoning and running tools]", type="compact") as status:
                t0 = time.perf_counter()
                gen = stream_agent_chat(
                    llm=llm,
                    prompt=prompt,
                    history=prior_history,
                    outcome=outcome,
                )
                first_chunk = next(gen, "")
                if outcome.steps:
                    for step in outcome.steps:
                        with st.status(step.label, type="step", state="complete"):
                            st.markdown(step.detail)
                else:
                    with st.status("Direct reasoning", type="step", state="complete"):
                        st.markdown("No external tool invocation required for this turn.")
                prep_s = round(time.perf_counter() - t0, 1)
                status.update(label=f"Completed reasoning in {prep_s:.1f}s", state="complete")

            def _agent_stream() -> Iterator[str]:
                if first_chunk:
                    yield first_chunk
                yield from gen

            reply_text = str(st.write_stream(_agent_stream(), cursor=":primary[▍]"))

        else:
            reply_text = str(
                st.write_stream(
                    stream_direct_chat(
                        llm=llm,
                        prompt=prompt,
                        history=prior_history,
                        outcome=outcome,
                    ),
                    cursor=":primary[▍]",
                )
            )

        citations_dicts = [
            {
                "Source File": c.file_name,
                "Page": c.page_number,
                "Retrieved Excerpt": c.snippet,
            }
            for c in outcome.citations
        ]
        if citations_dicts and "cannot find this information" not in reply_text.lower():
            _render_citations_table(citations_dicts, "live")

    assistant_msg = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": reply_text,
        "steps": [{"label": s.label, "detail": s.detail} for s in outcome.steps],
        "seconds": outcome.elapsed_seconds,
        "citations": citations_dicts,
    }
    messages.append(assistant_msg)
    chats[open_id] = chats.pop(open_id)
    st.rerun()
