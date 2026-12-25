"""What both pages of the app share, built once per app run (Streamlit caches): the agent with its
memory, the app's own history, the start figures and the model server status.

Functions are called through their modules (graph.build_agent, tools.get_store, ...) so the
tests can replace them.
"""

from __future__ import annotations

import streamlit as st

import src.tools as tools
from src.agent import graph, llm, prompts
from src.config import get_settings
from src.tools.customers import customer_profile as profile_tool
from src.tools.products import bought_together as bought_together_tool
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


@st.cache_data(show_spinner=False)
def customer_options():
    """Every known customer (country and segment), biggest all-time spenders first."""
    customers = tools.get_store().customers
    return customers.sort_values("monetary", ascending=False)[["country", "segment"]]


@st.cache_data(show_spinner="Building the profile...")
def customer_profile(customer_id: int) -> dict:
    return profile_tool(tools.get_store(), customer_id)


@st.cache_data(show_spinner=False)
def watch() -> object:
    """The last trading days with the anomaly model's flags (Insights)."""
    return dashboard.watch_frame(tools.get_store().unusual_days)


@st.cache_data(show_spinner="Finding products bought together...")
def bought_together(product: str = "") -> dict:
    return bought_together_tool(tools.get_store(), product, top_n=6)


@st.cache_data(show_spinner=False)
def product_name(code: str) -> str:
    return str(tools.get_store().products.at[code, "product"])


@st.cache_data(show_spinner=False)
def basket_products() -> list[str]:
    """Products to pick on Insights: the 40 most ordered in the last 12 months."""
    store = tools.get_store()
    baskets, _ = store.basket_rules(store.period("last_12_months"))
    counts = baskets.matrix.sum(axis=0).A1
    top = counts.argsort()[::-1][:40]
    return [str(baskets.codes[i]) for i in top]


@st.cache_data(show_spinner=False)
def system_instruction() -> str:
    """The system prompt exactly as the agent gets it, with today's date filled in."""
    store = tools.get_store()
    return prompts.system_prompt(store.today, store.data_start)


@st.cache_data(ttl=30, show_spinner=False)
def model_status() -> tuple[bool, str]:
    """Checked again at most every 30 seconds, so a page never waits on the server."""
    return llm.server_status(get_settings())


def masked(text: str) -> str:
    """Screenshots never show the full tunnel address."""
    settings = get_settings()
    return text.replace(settings.ollama_base_url, llm.masked_url(settings.ollama_base_url))
