"""LangChain tool-bound autonomous agent executor with Thought -> Action -> Observation trace."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from src.tools import DEFAULT_TOOLS

SYSTEM_PROMPT = """You are an Autonomous Multi-Tool Research AI Agent.
You have access to three specialized tools:
1. `web_search`: Real-time DuckDuckGo/Tavily web search for current facts, news, exchange rates, or documentation.
2. `python_calculator`: Safe Python math evaluator for exact arithmetic, percentages, statistics, and multi-step formulas.
3. `local_file_reader`: Reads local workspace files (CSV, Markdown, TXT, JSON, Python, DOCX) or lists workspace directories.

Operating Rules:
- Always break compound questions into clear steps and invoke the right tools instead of guessing numbers, dates, or file contents.
- Before calling one or more tools, briefly state a concise `Thought:` sentence explaining what information you need and why you chose the tool(s).
- Never fabricate tool outputs. If a tool returns an error, inspect the error and retry with corrected inputs.
- Only provide your final answer once all necessary observations have been gathered and verified. Cite exact numbers, file paths, and URLs when applicable.
"""


@dataclass
class ToolInvocationTrace:
    """Single tool call and its observed output."""

    tool_name: str
    args: dict[str, Any]
    observation: str
    tool_call_id: str


@dataclass
class ReasoningStep:
    """One Thought -> Action(s) -> Observation(s) iteration of the agent loop."""

    step_number: int
    thought: str
    invocations: list[ToolInvocationTrace] = field(default_factory=list)


@dataclass
class AgentRunResult:
    """Structured result returned after the agent completes a query."""

    query: str
    final_answer: str
    steps: list[ReasoningStep]
    tools_used: list[str]
    elapsed_seconds: float
    reached_max_iterations: bool = False


class TraceListener(Protocol):
    """Optional callback listener for live console rendering of reasoning steps."""

    def on_thought(self, step_number: int, thought: str) -> None: ...
    def on_action(self, step_number: int, tool_name: str, args: dict[str, Any]) -> None: ...
    def on_observation(self, step_number: int, tool_name: str, observation: str) -> None: ...
    def on_final_answer(self, result: AgentRunResult) -> None: ...


def _extract_text_content(content: Any) -> str:
    """Extract clean plain text from string or structured LangChain message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "thinking" and item.get("thinking"):
                    parts.append(str(item["thinking"]))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip()


def _format_thought(raw_text: str, tool_calls: list[dict[str, Any]]) -> str:
    cleaned = raw_text.strip()
    if cleaned.lower().startswith("thought:"):
        cleaned = cleaned[len("thought:") :].strip()
    if cleaned:
        return cleaned
    if not tool_calls:
        return "Synthesizing final answer from gathered observations."
    names = ", ".join(tc.get("name", "unknown") for tc in tool_calls)
    return f"Invoking tool(s): {names} to gather the required facts."


class AutonomousToolAgent:
    """LangChain agent binding tools to an LLM and running a transparent reasoning loop."""

    def __init__(
        self,
        llm: BaseChatModel,
        tools: Sequence[BaseTool] | None = None,
        max_iterations: int = 10,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.tools: list[BaseTool] = list(tools if tools is not None else DEFAULT_TOOLS)
        self.tool_map: dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.bound_llm = self.llm.bind_tools(self.tools)
        self.max_iterations = max(1, max_iterations)
        self.system_prompt = system_prompt

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        tool_obj = self.tool_map.get(tool_name)
        if tool_obj is None:
            available = ", ".join(self.tool_map.keys())
            return f"Tool Error: Unknown tool '{tool_name}'. Available tools: {available}."
        try:
            result = tool_obj.invoke(args)
            return str(result)
        except Exception as exc:
            return f"Tool Execution Error ({tool_name}): {exc}"

    def run(
        self,
        query: str,
        chat_history: list[BaseMessage] | None = None,
        listener: TraceListener | None = None,
    ) -> AgentRunResult:
        """Execute the Thought -> Action -> Observation -> Final Answer loop."""
        start_time = time.perf_counter()
        messages: list[BaseMessage] = [SystemMessage(content=self.system_prompt)]
        if chat_history:
            messages.extend(chat_history)
        messages.append(HumanMessage(content=query))

        steps: list[ReasoningStep] = []
        tools_used: list[str] = []
        final_answer = ""
        reached_limit = False

        for step_idx in range(1, self.max_iterations + 1):
            ai_message = self.bound_llm.invoke(messages)
            if not isinstance(ai_message, AIMessage):
                ai_message = AIMessage(content=_extract_text_content(getattr(ai_message, "content", ai_message)))

            messages.append(ai_message)
            tool_calls = list(getattr(ai_message, "tool_calls", []) or [])
            raw_text = _extract_text_content(ai_message.content)

            if not tool_calls:
                final_answer = raw_text or "No answer was generated by the model."
                if raw_text:
                    thought = "All required observations are complete; formulating the final answer."
                    if listener:
                        listener.on_thought(step_idx, thought)
                    steps.append(ReasoningStep(step_number=step_idx, thought=thought))
                break

            thought = _format_thought(raw_text, tool_calls)
            if listener:
                listener.on_thought(step_idx, thought)

            step_record = ReasoningStep(step_number=step_idx, thought=thought)

            for call_idx, tc in enumerate(tool_calls, start=1):
                tool_name = str(tc.get("name", ""))
                raw_args = tc.get("args", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {"raw_input": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {"value": raw_args}

                call_id = str(tc.get("id") or f"call_{step_idx}_{call_idx}")
                if listener:
                    listener.on_action(step_idx, tool_name, parsed_args)

                observation = self._execute_tool(tool_name, parsed_args)
                if tool_name not in tools_used:
                    tools_used.append(tool_name)

                if listener:
                    listener.on_observation(step_idx, tool_name, observation)

                step_record.invocations.append(
                    ToolInvocationTrace(
                        tool_name=tool_name,
                        args=parsed_args,
                        observation=observation,
                        tool_call_id=call_id,
                    )
                )
                messages.append(
                    ToolMessage(
                        content=observation,
                        tool_call_id=call_id,
                        name=tool_name,
                    )
                )

            steps.append(step_record)
        else:
            reached_limit = True
            wrap_up_prompt = HumanMessage(
                content=(
                    "Maximum tool iterations reached. Provide the best possible Final Answer "
                    "using only the observations already gathered."
                )
            )
            messages.append(wrap_up_prompt)
            summary_msg = self.llm.invoke(messages)
            final_answer = _extract_text_content(getattr(summary_msg, "content", summary_msg)) or (
                "Stopped after reaching maximum iterations without a final synthesis."
            )

        elapsed = round(time.perf_counter() - start_time, 3)
        result = AgentRunResult(
            query=query,
            final_answer=final_answer,
            steps=steps,
            tools_used=tools_used,
            elapsed_seconds=elapsed,
            reached_max_iterations=reached_limit,
        )
        if listener:
            listener.on_final_answer(result)
        return result
