"""Real-time web search tool (DuckDuckGo default, optional Tavily) for LangChain."""

from __future__ import annotations

import os
from typing import Any

import requests
from ddgs import DDGS
from langchain_core.tools import tool
from pydantic import BaseModel, Field


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict[str, Any]]:
    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "include_answer": False,
        },
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    return [
        {
            "title": item.get("title", "Untitled"),
            "href": item.get("url", ""),
            "body": item.get("content", ""),
        }
        for item in payload.get("results", [])
    ]


def _search_duckduckgo(query: str, max_results: int) -> list[dict[str, Any]]:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        {
            "title": item.get("title", "Untitled"),
            "href": item.get("href", item.get("url", "")),
            "body": item.get("body", item.get("snippet", "")),
        }
        for item in results
    ]


def run_web_search(query: str, max_results: int = 5) -> str:
    """Execute a real-time web search using Tavily (if configured) or DuckDuckGo."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Web Search Error: Query cannot be empty."

    clamped_results = max(1, min(max_results, 10))
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    provider = "DuckDuckGo"
    try:
        if tavily_key and not tavily_key.startswith("your_"):
            provider = "Tavily"
            results = _search_tavily(cleaned_query, clamped_results, tavily_key)
        else:
            results = _search_duckduckgo(cleaned_query, clamped_results)
    except Exception as exc:
        if provider == "Tavily":
            try:
                provider = "DuckDuckGo (fallback)"
                results = _search_duckduckgo(cleaned_query, clamped_results)
            except Exception as ddg_exc:
                return f"Web Search Error: Tavily failed ({exc}) and DuckDuckGo failed ({ddg_exc})."
        else:
            return f"Web Search Error ({provider}): {exc}"

    if not results:
        return f"No web results found via {provider} for query: '{cleaned_query}'."

    formatted = [f"Web Search Results ({provider}) for '{cleaned_query}':"]
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled").strip()
        href = item.get("href", "").strip()
        body = item.get("body", "").strip()
        formatted.append(f"{idx}. {title}\n   URL: {href}\n   Summary: {body}")
    return "\n".join(formatted)


class WebSearchInput(BaseModel):
    query: str = Field(description="Concise search query for real-time web information.")
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10).",
    )


@tool("web_search", args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web in real time using DuckDuckGo (or Tavily if TAVILY_API_KEY is set)."""
    return run_web_search(query=query, max_results=max_results)
