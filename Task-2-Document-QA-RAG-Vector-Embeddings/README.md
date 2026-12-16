# Document Q&A Assistant with RAG & Vector Embeddings

A Retrieval-Augmented Generation (RAG) document Q&A pipeline built with **LangChain**, **ChromaDB / FAISS**, and **PyPDF** that loads custom PDF and text documents, segments them with `RecursiveCharacterTextSplitter`, embeds and persists chunks into a vector database, and answers user questions **strictly from retrieved context with source page citations**.

## Features

- **PDF & Text Ingestion (`src/loader.py`)**: Uses LangChain `PyPDFLoader` and `TextLoader` with `RecursiveCharacterTextSplitter` while normalizing 1-based `page_number` and `citation_label` metadata on every chunk.
- **ChromaDB & FAISS Vector Stores (`src/vector_store.py`)**: Persists embeddings to **ChromaDB** by default (or **FAISS** via `--backend faiss`), supporting index reuse and `--rebuild-index`.
- **Grounded `RetrievalQA` Chain (`src/rag_chain.py`)**: Uses LangChain's `RetrievalQA` with custom `document_prompt` citation headers and strict grounding instructions that reject out-of-scope questions instead of hallucinating.
- **Multi-Provider Support (`src/providers.py`)**: Supports **Google Gemini** (`gemini-3.5-flash-lite` + `models/gemini-embedding-001`), **OpenAI**, **local Ollama**, and offline `--provider demo` (`LocalHashEmbeddings` + extractive `DemoGroundedChatModel`).
- **Sample Custom PDFs (`data/`)**: Includes `company_ai_handbook.pdf` (3 pages) and `product_architecture.pdf` (3 pages) generated via `data/generate_sample_pdfs.py`.

## Project Structure

```text
Task-2-Document-QA-RAG-Vector-Embeddings/
├── main.py                        # CLI for indexing PDFs/TXT/MD & interactive/single Q&A
├── requirements.txt               # Python dependencies
├── .env.example                   # Sample environment configuration
├── data/
│   ├── generate_sample_pdfs.py    # Script to regenerate multi-page sample PDFs
│   ├── company_ai_handbook.pdf    # 3-page sample handbook PDF
│   └── product_architecture.pdf   # 3-page sample architecture spec PDF
├── src/
│   ├── loader.py                  # LangChain loaders + RecursiveCharacterTextSplitter
│   ├── providers.py               # Gemini / OpenAI / Ollama / Demo LLM & Embedding factory
│   ├── vector_store.py            # Persistent ChromaDB & FAISS vector store management
│   └── rag_chain.py               # Strict-grounding RetrievalQA chain + page citations
└── tests/
    ├── test_loader.py             # Unit tests for PDF/TXT loading, metadata & splitting
    └── test_rag_pipeline.py       # End-to-end ChromaDB, FAISS, citation & CLI tests
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure `GEMINI_API_KEY` (or `OPENAI_API_KEY` / `OLLAMA_MODEL`).

## Usage

### Single Question with Source Page Citations
```powershell
python main.py --rebuild-index -q "What is the P95 vector retrieval latency SLA and what does error code VG-422 mean?"
```

### Interactive Document Q&A Console
```powershell
python main.py --docs data
```

### Switch Vector Store Backend (ChromaDB vs FAISS)
```powershell
python main.py --backend faiss --rebuild-index -q "How long are uploaded PDFs retained in ChromaDB?"
```

### Offline Demo Mode (No API Key Required)
```powershell
python main.py --provider demo --rebuild-index -q "What is the annual Home Office Stipend?"
```

## Running Tests

```powershell
pytest -v
```
