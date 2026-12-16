"""LLM and Embeddings provider factory with streaming & demo support."""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool


def _clean_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val or val.startswith("your_"):
        return ""
    return val


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    llm_model: str
    embedding_model: str


def extract_text(content: Any) -> str:
    """Extract plain text from string or structured LangChain message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


class LocalHashEmbeddings(Embeddings):
    """Deterministic local n-gram hashing embeddings for offline demo & tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        words = re.findall(r"[a-z0-9]+", text.lower())
        tokens = list(words)
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i + 1]}")
        for word in words:
            if len(word) >= 4:
                for i in range(len(word) - 2):
                    tokens.append(word[i : i + 3])

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class DemoStreamingChatModel(BaseChatModel):
    """Streaming-capable offline ChatModel for --provider demo and AppTest suites."""

    bound_tools: list[dict[str, Any]] = []
    stream_delay: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "demo-streaming-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> "DemoStreamingChatModel":
        formatted = [convert_to_openai_tool(t) for t in tools]
        return DemoStreamingChatModel(bound_tools=formatted, stream_delay=self.stream_delay)

    def _build_reply_message(self, messages: list[BaseMessage]) -> AIMessage:
        system_text = "\n".join(str(m.content) for m in messages if m.type == "system")
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        human_msgs = [str(m.content) for m in messages if m.type == "human"]
        latest_user = human_msgs[-1] if human_msgs else ""
        lower_q = latest_user.lower()

        # Agent mode with bound tools
        if self.bound_tools:
            if not tool_msgs:
                if any(k in lower_q for k in ("sales", "csv", "file", "profit", "revenue")):
                    return AIMessage(
                        content="Reading `data/quarterly_sales.csv` to retrieve exact figures.",
                        tool_calls=[
                            {
                                "name": "local_file_reader",
                                "args": {"file_path": "data/quarterly_sales.csv"},
                                "id": "demo_t1",
                                "type": "tool_call",
                            }
                        ],
                    )
                if any(k in lower_q for k in ("search", "latest", "web", "release", "news")):
                    return AIMessage(
                        content="Searching the web for up-to-date information.",
                        tool_calls=[
                            {
                                "name": "web_search",
                                "args": {"query": latest_user, "max_results": 3},
                                "id": "demo_t1",
                                "type": "tool_call",
                            }
                        ],
                    )
                if re.search(r"\d+\s*[\+\-\*/]\s*\d+", lower_q) or "calculate" in lower_q:
                    return AIMessage(
                        content="Evaluating the math expression with python_calculator.",
                        tool_calls=[
                            {
                                "name": "python_calculator",
                                "args": {"expression": "1562000 * 0.15"},
                                "id": "demo_t1",
                                "type": "tool_call",
                            }
                        ],
                    )
            elif len(tool_msgs) == 1 and tool_msgs[0].name == "local_file_reader":
                obs = str(tool_msgs[0].content)
                revs = [int(m.group(1)) for m in re.finditer(r",(\d+),(\d+),\d+", obs)]
                exps = [int(m.group(2)) for m in re.finditer(r",(\d+),(\d+),\d+", obs)]
                if revs and exps:
                    expr = f"rev = {sum(revs)}; exp = {sum(exps)}; net = rev - exp; round(net * 0.15, 2)"
                    return AIMessage(
                        content="Computing total net profit and 15% R&D budget via python_calculator.",
                        tool_calls=[
                            {
                                "name": "python_calculator",
                                "args": {"expression": expr},
                                "id": "demo_t2",
                                "type": "tool_call",
                            }
                        ],
                    )

            if tool_msgs:
                lines = ["Here is the answer synthesized from the executed tools:"]
                for idx, tm in enumerate(tool_msgs, start=1):
                    first_line = str(tm.content).strip().splitlines()[0] if str(tm.content).strip() else ""
                    lines.append(f"- Step {idx} (`{tm.name}`): {first_line}")
                return AIMessage(content="\n".join(lines))

        # RAG grounded context mode
        if "Context:" in system_text or "Context:" in latest_user:
            full_prompt = f"{system_text}\n{latest_user}"
            ctx_match = re.search(r"Context:\s*(.+?)(?:\n+Question:|\Z)", full_prompt, re.DOTALL)
            context = ctx_match.group(1).strip() if ctx_match else ""
            q_words = {
                w
                for w in re.findall(r"[a-z0-9]{3,}", lower_q)
                if w not in {"what", "when", "where", "which", "who", "does", "with", "from", "that", "this", "have", "are", "the", "and", "for", "how", "many"}
            }
            blocks = [b.strip() for b in re.split(r"\n{2,}", context) if b.strip()]
            scored: list[tuple[int, str]] = []
            for block in blocks:
                body = re.sub(r"^\[Source:[^\]]+\]\s*", "", block)
                overlap = len(q_words & set(re.findall(r"[a-z0-9]{3,}", body.lower())))
                if overlap > 0:
                    scored.append((overlap, block))
            scored.sort(key=lambda item: item[0], reverse=True)
            min_req = 1 if len(q_words) <= 1 else 2
            if not scored or scored[0][0] < min_req:
                return AIMessage(content="I cannot find this information in the loaded documents.")
            return AIMessage(content="Based on the loaded documents:\n\n" + "\n\n".join(b for _, b in scored[:2]))

        # Direct conversational memory mode
        prior_turns = max(0, len(human_msgs) - 1)
        return AIMessage(
            content=(
                f"Demo Assistant (turn {prior_turns + 1} in session memory): "
                f"I received your message: \"{latest_user}\". "
                "Switch to Gemini/OpenAI/Ollama in the sidebar (or configure .env) for live LLM responses."
            )
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._build_reply_message(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        msg = self._build_reply_message(messages)
        text = extract_text(msg.content)
        words = re.findall(r"\S+\s*", text) or [text]
        for token in words:
            if self.stream_delay > 0:
                time.sleep(self.stream_delay)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token)
            yield chunk


def get_available_providers() -> list[str]:
    """Return providers ready to select in the UI."""
    options = ["auto", "demo"]
    if _clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY"):
        options.append("gemini")
    if _clean_env("OPENAI_API_KEY"):
        options.append("openai")
    if _clean_env("OLLAMA_MODEL"):
        options.append("ollama")
    return options


def create_providers(
    provider: str = "auto",
    model: str | None = None,
    embedding_model: str | None = None,
    demo_stream_delay: float = 0.015,
) -> tuple[BaseChatModel, Embeddings, ProviderConfig]:
    """Instantiate paired (LLM, Embeddings, ProviderConfig)."""
    chosen = provider.strip().lower()
    if chosen == "demo":
        return (
            DemoStreamingChatModel(stream_delay=demo_stream_delay),
            LocalHashEmbeddings(),
            ProviderConfig("demo", "demo-streaming-chat", "local-hash-384d"),
        )

    gemini_key = _clean_env("GEMINI_API_KEY") or _clean_env("GOOGLE_API_KEY")
    openai_key = _clean_env("OPENAI_API_KEY")
    ollama_model = _clean_env("OLLAMA_MODEL")

    if chosen == "auto":
        if gemini_key:
            chosen = "gemini"
        elif openai_key:
            chosen = "openai"
        elif ollama_model:
            chosen = "ollama"
        else:
            return (
                DemoStreamingChatModel(stream_delay=demo_stream_delay),
                LocalHashEmbeddings(),
                ProviderConfig("demo", "demo-streaming-chat", "local-hash-384d"),
            )

    if chosen == "gemini":
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

        resolved_llm = model or _clean_env("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        resolved_emb = embedding_model or _clean_env("GEMINI_EMBEDDING_MODEL") or "models/gemini-embedding-001"
        llm_kwargs: dict[str, Any] = {"model": resolved_llm, "google_api_key": gemini_key}
        if "gemini-3.5" not in resolved_llm and "gemini-2.5" not in resolved_llm:
            llm_kwargs["temperature"] = 0.0
        return (
            ChatGoogleGenerativeAI(**llm_kwargs),
            GoogleGenerativeAIEmbeddings(model=resolved_emb, google_api_key=gemini_key),
            ProviderConfig("gemini", resolved_llm, resolved_emb),
        )

    if chosen == "openai":
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is not configured in .env.")
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        resolved_llm = model or _clean_env("OPENAI_MODEL") or "gpt-4o-mini"
        resolved_emb = embedding_model or _clean_env("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        return (
            ChatOpenAI(model=resolved_llm, api_key=openai_key, temperature=0.0),
            OpenAIEmbeddings(model=resolved_emb, api_key=openai_key),
            ProviderConfig("openai", resolved_llm, resolved_emb),
        )

    if chosen == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        resolved_llm = model or ollama_model or "llama3.1"
        resolved_emb = embedding_model or _clean_env("OLLAMA_EMBEDDING_MODEL") or "nomic-embed-text"
        base_url = _clean_env("OLLAMA_BASE_URL") or "http://localhost:11434"
        return (
            ChatOllama(model=resolved_llm, base_url=base_url, temperature=0.0),
            OllamaEmbeddings(model=resolved_emb, base_url=base_url),
            ProviderConfig("ollama", resolved_llm, resolved_emb),
        )

    raise ValueError(f"Unsupported provider '{provider}'.")
