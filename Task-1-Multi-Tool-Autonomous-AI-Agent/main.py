"""Console entrypoint for the Multi-Tool Autonomous AI Agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from src.agent import AgentRunResult, AutonomousToolAgent
from src.llm_factory import create_llm
from src.tools import DEFAULT_TOOLS

# Ensure UTF-8 output on Windows consoles when possible
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

console = Console()


class RichConsoleTraceLogger:
    """Renders Thought -> Action -> Observation -> Final Answer cleanly in the terminal."""

    def __init__(self, target_console: Console, max_obs_chars: int = 800) -> None:
        self.console = target_console
        self.max_obs_chars = max_obs_chars

    def on_thought(self, step_number: int, thought: str) -> None:
        self.console.print(f"\n[bold cyan][Step {step_number}] Thought:[/bold cyan] {escape(thought)}")

    def on_action(self, step_number: int, tool_name: str, args: dict[str, Any]) -> None:
        args_str = json.dumps(args, ensure_ascii=False)
        self.console.print(
            f"[bold yellow][Step {step_number}] Action:[/bold yellow] "
            f"[bold]{tool_name}[/bold]({args_str})"
        )

    def on_observation(self, step_number: int, tool_name: str, observation: str) -> None:
        preview = observation.strip()
        if len(preview) > self.max_obs_chars:
            preview = preview[: self.max_obs_chars] + "\n... [truncated for display]"
        self.console.print(
            Panel(
                Text(preview),
                title=f"[bold green][Step {step_number}] Observation ({tool_name})[/bold green]",
                border_style="green",
                expand=False,
            )
        )

    def on_final_answer(self, result: AgentRunResult) -> None:
        tools_summary = ", ".join(result.tools_used) if result.tools_used else "none"
        footer = (
            f"Steps: {len(result.steps)} | Tools used: {tools_summary} | "
            f"Time: {result.elapsed_seconds:.2f}s"
        )
        self.console.print()
        self.console.print(
            Panel(
                Text(result.final_answer),
                title="[bold magenta]Final Answer[/bold magenta]",
                subtitle=f"[dim]{footer}[/dim]",
                border_style="magenta",
                expand=False,
            )
        )


def _print_banner(provider: str, model: str) -> None:
    tool_names = ", ".join(t.name for t in DEFAULT_TOOLS)
    console.print(
        Panel(
            f"[bold]Provider:[/bold] {provider} ({model})\n"
            f"[bold]Tools:[/bold] {tool_names}\n"
            f"[bold]Commands:[/bold] 'tools', 'clear', 'help', 'exit'",
            title="[bold blue]Multi-Tool Autonomous AI Agent[/bold blue]",
            border_style="blue",
            expand=False,
        )
    )


def _print_tools_help() -> None:
    for tool_obj in DEFAULT_TOOLS:
        console.print(f"- [bold cyan]{tool_obj.name}[/bold cyan]: {tool_obj.description}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Console Multi-Tool Autonomous AI Agent (LangChain + DuckDuckGo + Python Calculator + Local File Reader)"
    )
    parser.add_argument("-q", "--query", type=str, help="Run a single research query and exit.")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "gemini", "openai", "ollama", "demo"],
        help="LLM backend provider (default: auto-detect from .env/environment).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override the model name for the selected provider.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=int(os.getenv("AGENT_MAX_ITERATIONS", "10")),
        help="Maximum reasoning iterations per query (default: 10).",
    )
    parser.add_argument(
        "--workspace-root",
        type=str,
        default=None,
        help="Override WORKSPACE_ROOT for local_file_reader.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    if args.workspace_root:
        os.environ["WORKSPACE_ROOT"] = str(Path(args.workspace_root).resolve())

    try:
        llm, config = create_llm(provider=args.provider, model=args.model)
    except Exception as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        return 1

    agent = AutonomousToolAgent(
        llm=llm,
        tools=DEFAULT_TOOLS,
        max_iterations=args.max_iterations,
    )
    listener = RichConsoleTraceLogger(console)
    _print_banner(config.provider, config.model)

    if args.query:
        console.print(f"\n[bold white]Query:[/bold white] {args.query}")
        agent.run(args.query, listener=listener)
        return 0

    chat_history: list[BaseMessage] = []
    console.print("\n[dim]Enter a compound research query (or 'exit' to quit).[/dim]")

    while True:
        try:
            user_input = console.input("\n[bold blue]You>[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        if lowered == "clear":
            chat_history.clear()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if lowered == "tools":
            _print_tools_help()
            continue
        if lowered == "help":
            console.print(
                "Example query: Read data/quarterly_sales.csv, calculate total 2025 net profit "
                "and 15% R&D budget, then search the web for the current USD to EUR exchange rate."
            )
            continue

        result = agent.run(user_input, chat_history=chat_history, listener=listener)
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=result.final_answer))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
