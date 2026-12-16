"""Tests for calculator, local file reader, and web search tools."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.tools.calculator import evaluate_math_expression, python_calculator
from src.tools.file_reader import local_file_reader, read_local_file_content
from src.tools.web_search import run_web_search, web_search


class TestCalculatorTool:
    def test_basic_and_math_functions(self) -> None:
        assert evaluate_math_expression("(12 + 8) * 3") == "Result: 60"
        assert evaluate_math_expression("sqrt(144) + pow(2, 3)") == "Result: 20 (float: 20.0)"
        assert evaluate_math_expression("round(pi, 4)") == "Result: 3.1416"

    def test_multi_step_variables(self) -> None:
        expr = "rev = 3873000; exp = 2211000; net = rev - exp; round(net * 0.15, 2)"
        assert python_calculator.invoke({"expression": expr}) == "Result: 249300 (float: 249300.0)"

    def test_comprehensions_indexing_and_print(self) -> None:
        expr = (
            "data = [(485000, 310000), (312000, 215000)]\n"
            "rev = sum(r[0] for r in data)\n"
            "exp = sum(r[1] for r in data)\n"
            "print(f'Net: {rev - exp}')"
        )
        assert python_calculator.invoke({"expression": expr}) == "Result:\nNet: 272000"

    def test_safety_and_error_handling(self) -> None:
        assert "Division by zero" in evaluate_math_expression("10 / 0")
        assert "not permitted" in evaluate_math_expression("__import__('os')")
        assert "Only direct function calls are allowed" in evaluate_math_expression("__import__('os').system('dir')")
        assert "exceeds safety limit" in evaluate_math_expression("10 ** 5000")
        assert "between 0 and 500" in evaluate_math_expression("factorial(1000)")
        assert "Invalid syntax" in evaluate_math_expression("2 + * 3")


class TestFileReaderTool:
    def test_reads_sample_csv_and_line_ranges(self, monkeypatch) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        monkeypatch.setenv("WORKSPACE_ROOT", str(repo_root))

        full = local_file_reader.invoke({"file_path": "data/quarterly_sales.csv"})
        assert "Q1-2025,North America,485000,310000,1240" in full
        assert "Q4-2025,Europe,468000,268000,1305" in full

        sliced = local_file_reader.invoke(
            {"file_path": "data/quarterly_sales.csv", "start_line": 1, "end_line": 3}
        )
        assert "1: quarter,region,revenue_usd,expenses_usd,active_customers" in sliced
        assert "3: Q1-2025,Europe,312000,215000,830" in sliced
        assert "Q2-2025" not in sliced

    def test_directory_listing_and_missing_file(self, tmp_path: Path) -> None:
        (tmp_path / "notes.md").write_text("# Hello", encoding="utf-8")
        listing = read_local_file_content("." , workspace_root=tmp_path)
        assert "[FILE] notes.md" in listing

        missing = read_local_file_content("does_not_exist.txt", workspace_root=tmp_path)
        assert "does not exist" in missing

    def test_blocks_path_traversal(self, tmp_path: Path) -> None:
        result = read_local_file_content("../../outside_secret.txt", workspace_root=tmp_path)
        assert "Access denied" in result


class TestWebSearchTool:
    def test_empty_query(self) -> None:
        assert "cannot be empty" in run_web_search("   ")

    def test_duckduckgo_formatting(self, monkeypatch) -> None:
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.text.return_value = [
            {
                "title": "LangChain Docs",
                "href": "https://python.langchain.com/",
                "body": "Framework for building LLM applications.",
            }
        ]
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_ddgs_instance
        mock_cm.__exit__.return_value = False

        with patch("src.tools.web_search.DDGS", return_value=mock_cm):
            output = web_search.invoke({"query": "LangChain documentation", "max_results": 3})

        assert "DuckDuckGo" in output
        assert "LangChain Docs" in output
        assert "https://python.langchain.com/" in output

    def test_tavily_fallback_to_duckduckgo(self, monkeypatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_ddgs_instance = MagicMock()
        mock_ddgs_instance.text.return_value = [
            {
                "title": "Fallback Result",
                "href": "https://example.com/fallback",
                "body": "Returned via DuckDuckGo fallback.",
            }
        ]
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value = mock_ddgs_instance
        mock_cm.__exit__.return_value = False

        with (
            patch("src.tools.web_search._search_tavily", side_effect=RuntimeError("network error")),
            patch("src.tools.web_search.DDGS", return_value=mock_cm),
        ):
            output = run_web_search("test query", max_results=2)

        assert "DuckDuckGo (fallback)" in output
        assert "Fallback Result" in output
