"""Retail Manager Assistant: the app.

    streamlit run app.py

Four pages in the sidebar: the assistant (views/chat.py), Insights, a dashboard
(views/dashboard.py), Customers, one customer's profile (views/customers.py), and Settings
(views/settings.py). The app, the data, the ML models and
the conversation memory run on this computer. The LLM (qwen2.5:7b) runs on a Kaggle GPU
(notebooks/03_ollama_server.ipynb), reached through the OLLAMA_BASE_URL and OLLAMA_API_TOKEN
settings in .env. The colours, font and the light and dark themes are in .streamlit/config.toml;
the layout touches the theme cannot set are in src/ui/theme.py.
"""

import streamlit as st

from src.config import PROJECT_ROOT
from src.ui.theme import STYLE

st.set_page_config(
    page_title="Retail Manager Assistant",
    page_icon=str(PROJECT_ROOT / "assets" / "logo.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Retail Manager Assistant: AIGW201 coursework (LangGraph + Ollama)."},
)
st.logo(str(PROJECT_ROOT / "assets" / "logo.svg"), size="large")
st.html(STYLE)

page = st.navigation(
    [
        st.Page("views/chat.py", title="Assistant", icon=":material/smart_toy:", default=True),
        st.Page("views/dashboard.py", title="Insights", icon=":material/space_dashboard:"),
        st.Page("views/customers.py", title="Customers", icon=":material/badge:"),
        st.Page("views/settings.py", title="Settings", icon=":material/settings:"),
    ],
    position="sidebar",
)
page.run()
