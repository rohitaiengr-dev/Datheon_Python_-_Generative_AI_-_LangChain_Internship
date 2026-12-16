"""LLM and Embedding provider factory (Gemini, OpenAI, Ollama, and offline demo)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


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


class LocalHashEmbeddings(Embeddings):
    """Deterministic local n-gram hashing embeddings for offline demo & unit tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        normalized = text.lower()
        words = re.findall(r"[a-z0-9]+", normalized)
        tokens = list(words)
        # Add word bigrams and character trigrams for robust lexical matching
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
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class DemoGroundedChatModel(BaseChatModel):
    """Extractive context-grounded ChatModel used ONLY when --provider demo is specified."""

    @property
    def _llm_type(self) -> str:
        return "demo-grounded-rag"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        q_match = re.search(r"Question:\s*(.+?)(?:\nAnswer:|\Z)", prompt_text, re.DOTALL)
        question = q_match.group(1).strip() if q_match else ""
        ctx_match = re.search(r"Context:\s*(.+?)\n+Question:", prompt_text, re.DOTALL)
        context = ctx_match.group(1).strip() if ctx_match else ""

        q_words = {
            w
            for w in re.findall(r"[a-z0-9]{3,}", question.lower())
            if w not in {"what", "when", "where", "which", "who", "does", "with", "from", "that", "this", "have", "are", "the", "and", "for", "how", "many"}
        }
        blocks = [b.strip() for b in re.split(r"\n{2,}", context) if b.strip()]

        scored: list[tuple[int, str]] = []
        for block in blocks:
            body_only = re.sub(r"^\[Source:[^\]]+\]\s*", "", block)
            b_words = set(re.findall(r"[a-z0-9]{3,}", body_only.lower()))
            overlap = len(q_words & b_words)
            if overlap > 0:
                scored.append((overlap, block))

        scored.sort(key=lambda item: item[0], reverse=True)
        min_required = 1 if len(q_words) <= 1 else 2
        if not scored or scored[0][0] < min_required:
            answer = "I cannot find this information in the loaded documents."
        else:
            top_blocks = [b for _, b in scored[:2]]
            answer = "Based on the loaded documents:\n\n" + "\n\n".join(top_blocks)

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


def create_rag_providers(
    provider: str = "auto",
    model: str | None = None,
    embedding_model: str | None = None,
) -> tuple[BaseChatModel, Embeddings, ProviderConfig]:
    """Instantiate paired (LLM, Embeddings) for Gemini, OpenAI, Ollama, or Demo."""
    chosen = provider.strip().lower()

    if chosen == "demo":
        return (
            DemoGroundedChatModel(),
            LocalHashEmbeddings(),
            ProviderConfig(
                provider="demo",
                llm_model="demo-grounded-rag",
                embedding_model="local-hash-384d",
            ),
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
            raise RuntimeError(
                "No LLM/Embedding credentials configured. Set GEMINI_API_KEY, OPENAI_API_KEY, "
                "or OLLAMA_MODEL in .env (or pass `--provider demo` for offline testing)."
            )

    if chosen == "gemini":
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for provider 'gemini'.")
        from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

        resolved_llm = model or _clean_env("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        resolved_emb = embedding_model or _clean_env("GEMINI_EMBEDDING_MODEL") or "models/gemini-embedding-001"

        llm_kwargs: dict[str, Any] = {
            "model": resolved_llm,
            "google_api_key": gemini_key,
        }
        if "gemini-3.5" not in resolved_llm and "gemini-2.5" not in resolved_llm:
            llm_kwargs["temperature"] = 0.0

        llm = ChatGoogleGenerativeAI(**llm_kwargs)
        embeddings = GoogleGenerativeAIEmbeddings(
            model=resolved_emb,
            google_api_key=gemini_key,
        )
        return llm, embeddings, ProviderConfig("gemini", resolved_llm, resolved_emb)

    if chosen == "openai":
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is required for provider 'openai'.")
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        resolved_llm = model or _clean_env("OPENAI_MODEL") or "gpt-4o-mini"
        resolved_emb = embedding_model or _clean_env("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        llm = ChatOpenAI(model=resolved_llm, api_key=openai_key, temperature=0.0)
        embeddings = OpenAIEmbeddings(model=resolved_emb, api_key=openai_key)
        return llm, embeddings, ProviderConfig("openai", resolved_llm, resolved_emb)

    if chosen == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        resolved_llm = model or ollama_model or "llama3.1"
        resolved_emb = embedding_model or _clean_env("OLLAMA_EMBEDDING_MODEL") or "nomic-embed-text"
        base_url = _clean_env("OLLAMA_BASE_URL") or "http://localhost:11434"
        llm = ChatOllama(model=resolved_llm, base_url=base_url, temperature=0.0)
        embeddings = OllamaEmbeddings(model=resolved_emb, base_url=base_url)
        return llm, embeddings, ProviderConfig("ollama", resolved_llm, resolved_emb)

    raise ValueError(f"Unsupported provider '{provider}'. Choose from: auto, gemini, openai, ollama, demo.")
