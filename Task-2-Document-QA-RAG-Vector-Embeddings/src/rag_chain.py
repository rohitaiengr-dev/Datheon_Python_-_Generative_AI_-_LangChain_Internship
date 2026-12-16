"""RetrievalQA pipeline with strict grounding and source page citations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from langchain_classic.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import VectorStore

STRICT_QA_TEMPLATE = """You are a strict Document Q&A Assistant.
Answer the user's question using ONLY the retrieved context excerpts below.

Grounding Rules:
1. Never use outside knowledge or assume facts not explicitly stated in the Context.
2. Cite the source file and page number inline for every factual statement using the exact bracket format shown in the excerpt header, e.g. [company_ai_handbook.pdf, Page 2].
3. If the Context does not contain enough information to answer the question, reply exactly:
"I cannot find this information in the loaded documents."

Context:
{context}

Question: {question}
Answer:"""

DOCUMENT_TEMPLATE = "[Source: {citation_label}]\n{page_content}"


@dataclass(frozen=True)
class SourceCitation:
    """Auditable citation referencing a retrieved document chunk and page."""

    file_name: str
    source: str
    page_number: int
    citation_label: str
    snippet: str


@dataclass(frozen=True)
class RAGResponse:
    """Complete RAG answer with grounded response text, citations, and timing."""

    question: str
    answer: str
    citations: list[SourceCitation]
    retrieved_chunks: int
    elapsed_seconds: float


def _extract_citations(source_docs: list[Document]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    seen_keys: set[tuple[str, int]] = set()

    for doc in source_docs:
        meta = doc.metadata or {}
        file_name = str(meta.get("file_name") or meta.get("source") or "unknown")
        source = str(meta.get("source") or file_name)
        page_number = int(meta.get("page_number") or 1)
        citation_label = str(meta.get("citation_label") or f"{file_name}, Page {page_number}")

        key = (source, page_number)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        snippet = " ".join((doc.page_content or "").split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."

        citations.append(
            SourceCitation(
                file_name=file_name,
                source=source,
                page_number=page_number,
                citation_label=citation_label,
                snippet=snippet,
            )
        )

    return citations


class DocumentRAGAssistant:
    """LangChain RetrievalQA wrapper enforcing strict grounding and page citations."""

    def __init__(
        self,
        llm: BaseChatModel,
        vector_store: VectorStore,
        top_k: int = 4,
    ) -> None:
        self.llm = llm
        self.vector_store = vector_store
        self.top_k = max(1, top_k)

        qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=STRICT_QA_TEMPLATE,
        )
        doc_prompt = PromptTemplate(
            input_variables=["page_content", "citation_label"],
            template=DOCUMENT_TEMPLATE,
        )

        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": qa_prompt,
                "document_prompt": doc_prompt,
            },
        )

    def ask(self, question: str) -> RAGResponse:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        start = time.perf_counter()
        raw_result: dict[str, Any] = self.qa_chain.invoke({"query": cleaned})
        elapsed = round(time.perf_counter() - start, 3)

        answer = str(raw_result.get("result", "")).strip()
        source_docs: list[Document] = list(raw_result.get("source_documents") or [])
        citations = _extract_citations(source_docs)

        return RAGResponse(
            question=cleaned,
            answer=answer,
            citations=citations,
            retrieved_chunks=len(source_docs),
            elapsed_seconds=elapsed,
        )
