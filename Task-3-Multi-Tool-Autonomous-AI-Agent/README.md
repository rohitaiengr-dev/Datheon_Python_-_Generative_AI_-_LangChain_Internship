# Multi-Tool Autonomous AI Agent

A console-based autonomous AI agent built with **LangChain** that binds multiple specialized tools to an LLM and executes an explicit **`Thought -> Action -> Observation -> Final Answer`** reasoning loop to solve compound, multi-step research queries.

## Features

- **Real-Time Web Search (`web_search`)**: Powered by **DuckDuckGo** (`ddgs`) by default with zero API key setup, plus optional **Tavily** support when `TAVILY_API_KEY` is configured.
- **Safe Python Math Calculator (`python_calculator`)**: AST-validated expression evaluator supporting arithmetic, multi-step variable assignments, and `math` module functions (`sqrt`, `log`, `round`, `factorial`, `trig`, etc.) without unsafe `eval()`.
- **Sandboxed Local File Reader (`local_file_reader`)**: Reads local workspace files (`.csv`, `.md`, `.txt`, `.json`, `.py`, `.docx`) with optional line ranges and directory listing while blocking path traversal outside `WORKSPACE_ROOT`.
- **Transparent Reasoning Chain**: Streams every `Thought`, `Action`, `Observation`, and `Final Answer` step in the console via `rich`.
- **Multi-Provider LLM Support**: Works with **Google Gemini**, **OpenAI / OpenAI-compatible**, **local Ollama**, and an explicit `--provider demo` mode for offline verification of the full tool-calling pipeline.

## Project Structure

```text
Task-3-Multi-Tool-Autonomous-AI-Agent/
├── main.py                  # Interactive & single-query console CLI
├── requirements.txt         # Python dependencies
├── .env.example             # Sample environment configuration
├── data/
│   ├── quarterly_sales.csv  # Sample regional revenue & expense dataset
│   └── project_notes.md     # Sample project benchmarks & research questions
├── src/
│   ├── agent.py             # LangChain bind_tools + reasoning loop executor
│   ├── llm_factory.py       # Gemini / OpenAI / Ollama / Demo LLM resolver
│   └── tools/
│       ├── web_search.py    # DuckDuckGo / Tavily real-time web search tool
│       ├── calculator.py    # Safe AST-backed Python math calculator tool
│       └── file_reader.py   # Sandboxed local file reader tool
└── tests/
    ├── test_tools.py        # Unit & security tests for all 3 tools
    └── test_agent.py        # Multi-step reasoning loop & CLI integration tests
```

## Setup

1. **Create & activate virtual environment** (Python 3.10+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure an LLM provider**:
   Copy `.env.example` to `.env` and set one of:
   - `GEMINI_API_KEY=...` (recommended)
   - `OPENAI_API_KEY=...`
   - `OLLAMA_MODEL=llama3.1` (for local Ollama)

## Usage

### Single Compound Query
```powershell
python main.py -q "Read data/quarterly_sales.csv, compute total 2025 net profit and 15% R&D budget, and check the current USD to EUR exchange rate."
```

### Interactive Console Mode
```powershell
python main.py
```

### Offline Demo Mode (No API Key Required)
Runs the real LangChain `bind_tools` + `AutonomousToolAgent` loop and invokes the real local tools (`local_file_reader`, `python_calculator`, `web_search`):
```powershell
python main.py --provider demo -q "Read data/quarterly_sales.csv, calculate net profit and 15% R&D budget, and search USD to EUR exchange rate."
```

## Running Tests

```powershell
pytest -v
```
