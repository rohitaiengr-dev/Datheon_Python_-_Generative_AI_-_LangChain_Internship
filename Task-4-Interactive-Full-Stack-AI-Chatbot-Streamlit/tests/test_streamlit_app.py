"""Streamlit AppTest integration tests for app.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _run_app_offline(monkeypatch) -> AppTest:
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "OLLAMA_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WORKSPACE_ROOT", str(Path(__file__).resolve().parent.parent))
    with patch("dotenv.load_dotenv", return_value=False):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()
    return at


def test_initial_render_and_rag_chat_turn(monkeypatch) -> None:
    at = _run_app_offline(monkeypatch)
    assert not at.exception
    assert at.session_state["assistant_mode"] == "RAG Docs"

    # Force demo provider explicitly to stay deterministic even if .env was loaded at module import
    at.sidebar.selectbox(key="provider_choice").select("demo").run()
    assert not at.exception

    at.chat_input[0].set_value("What is the Home Office Stipend amount?").run()
    assert not at.exception

    open_id = at.session_state["chat_id"]
    msgs = at.session_state["chats"][open_id]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert "1,200" in msgs[1]["content"]
    assert len(at.dataframe) >= 1


def test_agent_mode_and_session_management(monkeypatch) -> None:
    at = _run_app_offline(monkeypatch)
    at.sidebar.selectbox(key="provider_choice").select("demo").run()

    # Switch to Multi-Tool Agent mode
    at.sidebar.segmented_control(key="assistant_mode").set_value("Multi-Tool Agent").run()
    assert not at.exception
    assert at.session_state["assistant_mode"] == "Multi-Tool Agent"

    at.chat_input[0].set_value("Read data/quarterly_sales.csv and calculate net profit.").run()
    assert not at.exception
    open_id = at.session_state["chat_id"]
    msgs = at.session_state["chats"][open_id]
    assert len(msgs) == 2
    assert "234300" in msgs[1]["content"]

    # Create a new chat thread and verify previous thread stays saved
    first_chat_id = open_id
    at.sidebar.button(key="new_chat_btn").click().run()
    assert not at.exception
    assert at.session_state["chat_id"] != first_chat_id
    assert len(at.session_state["chats"][first_chat_id]) == 2
    assert len(at.session_state["chats"][at.session_state["chat_id"]]) == 0


def test_custom_file_upload_and_clear_chat(monkeypatch) -> None:
    at = _run_app_offline(monkeypatch)
    at.sidebar.selectbox(key="provider_choice").select("demo").run()

    custom_txt = b"QuantumGate release v4.2 launches on December 20, 2026 with zero-downtime migration."
    at.sidebar.file_uploader(key="uploaded_docs").upload("release_notes.txt", custom_txt).run()
    assert not at.exception

    at.chat_input[0].set_value("When does QuantumGate release v4.2 launch?").run()
    assert not at.exception
    open_id = at.session_state["chat_id"]
    reply = at.session_state["chats"][open_id][1]["content"]
    assert "December 20, 2026" in reply

    at.sidebar.button(key="clear_chat_btn").click().run()
    assert not at.exception
    assert at.session_state["chats"][open_id] == []
