"""LangChain tools for the Agent Chatbot mode (web search, safe calculator, local file reader)."""

from __future__ import annotations

import ast
import math
import operator
import os
from pathlib import Path
from typing import Any

import requests
from ddgs import DDGS
from langchain_core.tools import tool
from pydantic import BaseModel, Field

_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 500
_IGNORED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "chroma_db"}

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_factorial(n: int | float) -> int:
    if isinstance(n, float):
        if not n.is_integer():
            raise ValueError("factorial() requires an integer argument.")
        n = int(n)
    if n < 0 or n > _MAX_FACTORIAL:
        raise ValueError(f"factorial() argument must be between 0 and {_MAX_FACTORIAL}.")
    return math.factorial(n)


_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": _safe_factorial,
}

_SAFE_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown variable: '{node.id}'")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(elt, env) for elt in node.elts]
    if isinstance(node, ast.UnaryOp):
        fn = _UNARY_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        return fn(_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp):
        fn = _BINARY_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safety limit ({_MAX_EXPONENT}).")
        return fn(left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed.")
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function '{node.func.id}' is not permitted.")
        return fn(*[_eval_node(a, env) for a in node.args])
    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def evaluate_math(expression: str) -> str:
    cleaned = expression.strip()
    if not cleaned:
        return "Calculator Error: Empty expression."
    try:
        tree = ast.parse(cleaned, mode="exec")
        env: dict[str, Any] = {}
        last_val: Any = None
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                last_val = _eval_node(stmt.value, env)
                env[stmt.targets[0].id] = last_val
            elif isinstance(stmt, ast.Expr):
                last_val = _eval_node(stmt.value, env)
            else:
                return f"Calculator Error: Unsupported statement '{type(stmt).__name__}'."
        if isinstance(last_val, float) and last_val.is_integer():
            return f"Result: {int(last_val)}"
        return f"Result: {last_val:.10g}" if isinstance(last_val, float) else f"Result: {last_val}"
    except Exception as exc:
        return f"Calculator Error: {exc}"


class CalcInput(BaseModel):
    expression: str = Field(description="Mathematical expression, e.g. '(3873000 - 2311000) * 0.15'.")


@tool("python_calculator", args_schema=CalcInput)
def python_calculator(expression: str) -> str:
    """Safely evaluate exact mathematical or financial expressions in Python."""
    return evaluate_math(expression)


class FileInput(BaseModel):
    file_path: str = Field(description="Workspace-relative file path (e.g. 'data/quarterly_sales.csv') or directory (e.g. 'data').")


@tool("local_file_reader", args_schema=FileInput)
def local_file_reader(file_path: str) -> str:
    """Read a workspace text/CSV/Markdown file or list files in a workspace directory."""
    root = Path(os.getenv("WORKSPACE_ROOT", ".")).resolve()
    candidate = Path((file_path or ".").strip())
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return f"File Reader Error: Access denied outside workspace root '{root}'."
    if not resolved.exists():
        return f"File Reader Error: Path '{file_path}' does not exist."
    if resolved.is_dir():
        items = [
            f"{'[DIR] ' if p.is_dir() else '[FILE]'} {p.relative_to(root).as_posix()}"
            for p in sorted(resolved.iterdir(), key=lambda x: x.name.lower())
            if p.name not in _IGNORED_DIRS
        ]
        return "\n".join(items) if items else "Directory is empty."
    content = resolved.read_text(encoding="utf-8", errors="replace")
    return content[:10000]


class SearchInput(BaseModel):
    query: str = Field(description="Concise web search query.")
    max_results: int = Field(default=4, ge=1, le=8)


@tool("web_search", args_schema=SearchInput)
def web_search(query: str, max_results: int = 4) -> str:
    """Search the web in real time using DuckDuckGo (or Tavily if TAVILY_API_KEY is configured)."""
    cleaned = query.strip()
    if not cleaned:
        return "Web Search Error: Query cannot be empty."
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    try:
        if tavily_key and not tavily_key.startswith("your_"):
            resp = requests.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": cleaned, "max_results": max_results},
                timeout=15,
            )
            resp.raise_for_status()
            rows = [
                {"title": r.get("title", ""), "href": r.get("url", ""), "body": r.get("content", "")}
                for r in resp.json().get("results", [])
            ]
        else:
            with DDGS() as ddgs:
                rows = list(ddgs.text(cleaned, max_results=max_results))
        if not rows:
            return f"No web results found for '{cleaned}'."
        return "\n".join(
            f"{i}. {r.get('title', '')}\n   URL: {r.get('href', r.get('url', ''))}\n   {r.get('body', r.get('snippet', ''))}"
            for i, r in enumerate(rows, start=1)
        )
    except Exception as exc:
        return f"Web Search Error: {exc}"


AGENT_TOOLS = [web_search, python_calculator, local_file_reader]
