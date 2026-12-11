"""What both pages of the app share, built once per app run (Streamlit caches): the agent with its
memory, the app's own history, the start figures and the model server status.

Functions are called through their modules (graph.build_agent, tools.get_store, ...) so the
tests can replace them.
"""

from __future__ import annotations

import streamlit as st

import src.tools as tools
from src.agent import graph, llm
from src.config import get_settings
from src.ui import dashboard, overview
from src.ui.history import History


@st.cache_resource(show_spinner="Loading the sales data and the ML models (about 20 seconds)...")
def agent_and_memory():
    """The data, the models and the memory database, shared by every rerun and browser tab."""
    store = tools.get_store()
    _ = store.churn_scores  # the slowest part: score every active customer now, not mid-chat
    checkpointer = graph.make_checkpointer()
    return graph.build_agent(checkpointer=checkpointer), checkpointer


@st.cache_resource
def history() -> History:
    return History(get_settings().memory_db_path)


@st.cache_data(show_spinner=False)
def headline() -> tuple[str, list[overview.Card]]:
    return overview.headline(tools.get_store())


@st.cache_data(show_spinner=False)
def alerts() -> list[overview.Alert]:
    return overview.alerts(tools.get_store())


@st.cache_data(show_spinner="Reading the data...")
def dashboard_panels(period: str) -> dict[str, dict]:
    return dashboard.panels(tools.get_store(), period)


@st.cache_data(ttl=30, show_spinner=False)
def model_status() -> tuple[bool, str]:
    """Checked again at most every 30 seconds, so a page never waits on the server."""
    return llm.server_status(get_settings())


def masked(text: str) -> str:
    """Screenshots never show the full tunnel address."""
    settings = get_settings()
    return text.replace(settings.ollama_base_url, llm.masked_url(settings.ollama_base_url))
