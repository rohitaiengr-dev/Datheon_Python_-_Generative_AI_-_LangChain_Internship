"""Integration tests for AutonomousToolAgent, reasoning trace, and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

import main as cli_main
from src.agent import AgentRunResult, AutonomousToolAgent
from src.tools import DEFAULT_TOOLS


class ScriptedToolChatModel(BaseChatModel):
    """Scripted chat model for deterministic multi-step LangChain agent tests."""

    responses: list[AIMessage]
    call_count: int = 0
    bound_tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> "ScriptedToolChatModel":
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return ScriptedToolChatModel(responses=self.responses, bound_tool_names=names)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


class RecordingListener:
    def __init__(self) -> None:
        self.events: list[tuple[str, int, str]] = []
        self.result: AgentRunResult | None = None

    def on_thought(self, step_number: int, thought: str) -> None:
        self.events.append(("thought", step_number, thought))

    def on_action(self, step_number: int, tool_name: str, args: dict[str, Any]) -> None:
        self.events.append(("action", step_number, tool_name))

    def on_observation(self, step_number: int, tool_name: str, observation: str) -> None:
        self.events.append(("observation", step_number, observation))

    def on_final_answer(self, result: AgentRunResult) -> None:
        self.result = result
        self.events.append(("final", len(result.steps), result.final_answer))


def test_multi_step_reasoning_chain(monkeypatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("WORKSPACE_ROOT", str(repo_root))

    scripted = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="Thought: I should read data/project_notes.md first to verify the target R&D rate.",
                tool_calls=[
                    {
                        "name": "local_file_reader",
                        "args": {"file_path": "data/project_notes.md"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content=[{"type": "text", "text": "Thought: Compute 15% of 1,662,000 net profit."}],
                tool_calls=[
                    {
                        "name": "python_calculator",
                        "args": {"expression": "1662000 * 0.15"},
                        "id": "call_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The 15% R&D reinvestment budget is $249,300."),
        ]
    )

    agent = AutonomousToolAgent(llm=scripted, tools=DEFAULT_TOOLS, max_iterations=5)
    listener = RecordingListener()
    result = agent.run("Calculate the 15% R&D budget from project notes.", listener=listener)

    assert result.tools_used == ["local_file_reader", "python_calculator"]
    assert "249,300" in result.final_answer
    assert not result.reached_max_iterations
    assert len(result.steps) == 3

    event_types = [e[0] for e in listener.events]
    assert event_types == [
        "thought",
        "action",
        "observation",
        "thought",
        "action",
        "observation",
        "thought",
        "final",
    ]
    assert "249300" in result.steps[1].invocations[0].observation


def test_unknown_tool_error_recovery_and_max_iterations() -> None:
    scripted = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="Thought: Try a nonexistent tool.",
                tool_calls=[
                    {
                        "name": "nonexistent_tool",
                        "args": {"x": 1},
                        "id": "bad_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="Thought: Fallback to python_calculator.",
                tool_calls=[
                    {
                        "name": "python_calculator",
                        "args": {"expression": "6 * 7"},
                        "id": "good_2",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )

    # max_iterations=2 forces wrap-up after the second tool call
    agent = AutonomousToolAgent(llm=scripted, tools=DEFAULT_TOOLS, max_iterations=2)
    result = agent.run("Test recovery and max iterations")

    assert result.reached_max_iterations is True
    assert "Unknown tool 'nonexistent_tool'" in result.steps[0].invocations[0].observation
    assert "Result: 42" in result.steps[1].invocations[0].observation


def test_cli_demo_mode_and_missing_key_error(monkeypatch, capsys) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("WORKSPACE_ROOT", str(repo_root))
    monkeypatch.setattr(cli_main, "load_dotenv", lambda *a, **kw: False)
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OLLAMA_MODEL", "GEMINI_MODEL"):
        monkeypatch.delenv(key, raising=False)

    # Without keys in auto mode, CLI exits cleanly with code 1 and actionable message
    exit_code_err = cli_main.main(["--provider", "auto", "-q", "Hello"])
    assert exit_code_err == 1

    # Demo mode runs real local_file_reader + python_calculator without network/API key
    exit_code_demo = cli_main.main(
        [
            "--provider",
            "demo",
            "-q",
            "Read data/quarterly_sales.csv and calculate total 2025 net profit and 15% R&D budget.",
        ]
    )
    assert exit_code_demo == 0
    captured = capsys.readouterr()
    assert "234300" in captured.out
    assert "Final Answer" in captured.out
