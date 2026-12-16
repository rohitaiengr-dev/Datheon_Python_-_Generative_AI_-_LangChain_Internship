"""LLM provider factory for Gemini, OpenAI, Ollama, and explicit offline demo mode."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool


def _clean_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val or val.startswith("your_"):
        return ""
    return val


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str


class DemoToolCallingChatModel(BaseChatModel):
    """Deterministic tool-calling chat model used ONLY when --demo is explicitly enabled.

    It inspects the actual user query and live ToolMessage observations to
    invoke real tools (local_file_reader, python_calculator, web_search) across
    multiple reasoning steps so the full agent loop can be previewed without API keys.
    """

    bound_tools: list[dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "demo-tool-calling"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> "DemoToolCallingChatModel":
        formatted = [convert_to_openai_tool(t) for t in tools]
        return DemoToolCallingChatModel(bound_tools=formatted)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        user_queries = [m.content for m in messages if m.type == "human"]
        latest_query = str(user_queries[-1]) if user_queries else ""
        lower_q = latest_query.lower()

        step = len(tool_messages)

        # Compound demo flow: File Reader -> Calculator -> Web Search -> Final Answer
        if step == 0:
            if any(k in lower_q for k in ("sales", "csv", "notes", "file", "data", "margin", "profit", "budget")):
                target = "data/project_notes.md" if "notes" in lower_q else "data/quarterly_sales.csv"
                msg = AIMessage(
                    content=(
                        f"Thought: First, I should inspect '{target}' in the local workspace "
                        "to extract the exact figures and requirements."
                    ),
                    tool_calls=[
                        {
                            "name": "local_file_reader",
                            "args": {"file_path": target},
                            "id": "demo_call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            elif any(k in lower_q for k in ("search", "latest", "current", "news", "rate", "price", "who", "what")):
                msg = AIMessage(
                    content="Thought: I need up-to-date external information, so I will search the web first.",
                    tool_calls=[
                        {
                            "name": "web_search",
                            "args": {"query": latest_query, "max_results": 3},
                            "id": "demo_call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            else:
                msg = AIMessage(
                    content="Thought: I will compute the requested expression accurately with the Python calculator.",
                    tool_calls=[
                        {
                            "name": "python_calculator",
                            "args": {"expression": "2025 * 0.15"},
                            "id": "demo_call_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if step == 1:
            first_obs = str(tool_messages[0].content)
            first_name = tool_messages[0].name or ""
            if first_name == "local_file_reader":
                revenues = [int(m.group(1)) for m in re.finditer(r",(\d+),(\d+),\d+", first_obs)]
                expenses = [int(m.group(2)) for m in re.finditer(r",(\d+),(\d+),\d+", first_obs)]
                if revenues and expenses:
                    expr = (
                        f"rev = {sum(revenues)}; exp = {sum(expenses)}; "
                        "net = rev - exp; margin = (net / rev) * 100; "
                        "rnd = net * 0.15; round(rnd, 2)"
                    )
                    thought = (
                        "Thought: Now that I have all 8 quarterly rows from quarterly_sales.csv, "
                        "I will use python_calculator to compute total revenue, expenses, net profit, "
                        "profit margin, and the 15% R&D budget."
                    )
                else:
                    expr = "round(1562000 * 0.15, 2)"
                    thought = "Thought: Let me calculate the 15% benchmark using python_calculator."
                msg = AIMessage(
                    content=thought,
                    tool_calls=[
                        {
                            "name": "python_calculator",
                            "args": {"expression": expr},
                            "id": "demo_call_2",
                            "type": "tool_call",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=msg)])

        if step == 2 and any(k in lower_q for k in ("search", "web", "eur", "exchange", "benchmark", "industry")):
            msg = AIMessage(
                content=(
                    "Thought: Next, I will run a real-time web search for the current USD to EUR "
                    "exchange rate so we can express the R&D budget in EUR as well."
                ),
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": "USD to EUR exchange rate today", "max_results": 3},
                        "id": "demo_call_3",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        summary_lines = ["Here is the synthesized result based on the verified tool observations:"]
        for idx, tm in enumerate(tool_messages, start=1):
            preview = str(tm.content).strip().splitlines()[0] if str(tm.content).strip() else "(empty)"
            summary_lines.append(f"- Step {idx} (`{tm.name}`): {preview}")

        if len(tool_messages) >= 2 and tool_messages[1].name == "python_calculator":
            summary_lines.append(
                "\nFinal Calculation Output: " + str(tool_messages[1].content)
            )
        if len(tool_messages) >= 3 and tool_messages[2].name == "web_search":
            summary_lines.append(
                "\nWeb Context Retrieved:\n" + str(tool_messages[2].content)[:600]
            )

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="\n".join(summary_lines)))]
        )


def create_llm(
    provider: str = "auto",
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[BaseChatModel, LLMConfig]:
    """Instantiate a LangChain chat model from environment config or explicit provider."""
    chosen = provider.strip().lower()

    if chosen == "demo":
        return DemoToolCallingChatModel(), LLMConfig(provider="demo", model="demo-tool-router")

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
                "No LLM credentials configured. Set GEMINI_API_KEY, OPENAI_API_KEY, or "
                "OLLAMA_MODEL in your .env file (or run with `--provider demo` to preview "
                "the multi-tool reasoning loop offline)."
            )

    if chosen == "gemini":
        if not gemini_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required for provider 'gemini'.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        resolved_model = model or _clean_env("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        llm_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "google_api_key": gemini_key,
        }
        if temperature is not None and "gemini-3.5" not in resolved_model and "gemini-2.5" not in resolved_model:
            llm_kwargs["temperature"] = temperature
        llm = ChatGoogleGenerativeAI(**llm_kwargs)
        return llm, LLMConfig(provider="gemini", model=resolved_model)

    if chosen == "openai":
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is required for provider 'openai'.")
        from langchain_openai import ChatOpenAI

        resolved_model = model or _clean_env("OPENAI_MODEL") or "gpt-4o-mini"
        base_url = _clean_env("OPENAI_BASE_URL") or None
        llm = ChatOpenAI(
            model=resolved_model,
            api_key=openai_key,
            base_url=base_url,
            temperature=temperature,
        )
        return llm, LLMConfig(provider="openai", model=resolved_model)

    if chosen == "ollama":
        from langchain_ollama import ChatOllama

        resolved_model = model or ollama_model or "llama3.1"
        base_url = _clean_env("OLLAMA_BASE_URL") or "http://localhost:11434"
        llm = ChatOllama(
            model=resolved_model,
            base_url=base_url,
            temperature=temperature,
        )
        return llm, LLMConfig(provider="ollama", model=resolved_model)

    raise ValueError(f"Unsupported provider '{provider}'. Choose from: auto, gemini, openai, ollama, demo.")
