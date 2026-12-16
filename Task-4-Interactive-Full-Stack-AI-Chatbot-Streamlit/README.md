# Interactive Full-Stack AI Chatbot with Streamlit

A responsive conversational AI web application built with **Streamlit** and **LangChain** that wraps **RAG Document Q&A** (ChromaDB + PyPDF), **Multi-Tool Autonomous Agent** (DuckDuckGo Search + safe AST Python Calculator + Local File Reader), and **Direct Conversational Chat** with real-time token streaming and `st.session_state` conversation memory.

## Features

- **Streaming Token Output**: Streams LLM responses token-by-token via `st.write_stream` with `submit_mode="stop"` and interrupted-run retry recovery.
- **Persistent Conversation Memory & Multi-Chat Sidebar**: Tracks multiple independent chat threads in `st.session_state`, supports **New chat** / **Clear chat**, recent conversation switching, and per-message `st.feedback("thumbs")`.
- **Three Modes in One Unified UI**:
  - **RAG Docs**: Upload custom PDF/TXT/MD files (or query built-in sample PDFs), chunk with `RecursiveCharacterTextSplitter`, store embeddings in ChromaDB, and stream grounded answers with source page citation tables.
  - **Multi-Tool Agent**: Invokes `web_search` (DuckDuckGo/Tavily), `python_calculator`, and `local_file_reader`, displaying collapsible `st.status(..., type="step")` reasoning traces.
  - **Direct Chat**: Fast multi-turn conversational streaming with LangChain message history.
- **Multi-Provider Support**: Works with **Google Gemini**, **OpenAI**, **local Ollama**, and automatic offline **Demo** streaming mode when no API key is configured.

## Project Structure

```text
Task-4-Interactive-Full-Stack-AI-Chatbot-Streamlit/
├── app.py                   # Streamlit chat web UI (st.chat_message, st.chat_input, st.session_state)
├── .streamlit/config.toml   # Custom light theme configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Sample environment configuration
├── data/
│   ├── company_ai_handbook.pdf
│   ├── product_architecture.pdf
│   └── quarterly_sales.csv
├── src/
│   ├── providers.py         # Gemini / OpenAI / Ollama / Streaming Demo LLM & Embeddings factory
│   ├── rag_engine.py        # Document loaders, RecursiveCharacterTextSplitter & ChromaDB retrieval
│   ├── tools.py             # DuckDuckGo web search, AST Python calculator & local file reader
│   └── chat_service.py      # Streaming generators & LangChain conversation history adapters
└── tests/
    ├── test_chat_service.py # Unit tests for streaming, memory, RAG citations & agent tool calls
    └── test_streamlit_app.py# Streamlit AppTest UI & session_state integration tests
```

## Setup & Running Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (or `OPENAI_API_KEY` / `OLLAMA_MODEL`). Without an API key, the app automatically falls back to offline `demo` streaming mode.

## Running Tests

```powershell
pytest -v
```
