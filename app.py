"""Retail Manager Assistant: the app.

    streamlit run app.py

Two pages: the assistant (views/chat.py) and a dashboard (views/dashboard.py). The app, the
data, the ML models and the conversation memory run on this computer. The LLM (qwen2.5:7b) runs
on a Kaggle GPU (notebooks/03_ollama_server.ipynb), reached through the OLLAMA_BASE_URL and
OLLAMA_API_TOKEN settings in .env. The colours, font and the light and dark themes are in
.streamlit/config.toml; the few layout touches the theme cannot set are below.
"""

import streamlit as st

STYLE = """
<style>
/* A readable line length on wide screens (the chat box follows). */
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] {
    max-width: 68rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}
[data-testid="stMainBlockContainer"] { padding-top: 4.5rem; }

/* A soft blue glow behind the page and frosted-glass cards and chat box over it. */
[data-testid="stAppViewContainer"] {
    background-image: radial-gradient(ellipse 80% 45% at 50% -5%,
        rgba(37, 125, 224, 0.13), transparent 70%);
}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"],
[data-testid="stChatInput"] {
    background-color: rgba(127, 127, 127, 0.05);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}

/* A larger target for the conversation menu (an icon-only button). */
.st-key-conversation-menu button { padding: 0.25rem 0.5rem; }

/* The saved conversations in the sidebar: one line each, left-aligned, cut with "...". */
[class*="st-key-open-"] button {
    justify-content: flex-start; padding: 0.3rem 0.75rem;
}
[class*="st-key-open-"] button:hover { background: rgba(127, 127, 127, 0.1); }
[class*="st-key-open-"] button > div, [class*="st-key-open-"] button > div > span {
    justify-content: flex-start; min-width: 0;
}
[class*="st-key-open-"] button p {
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left;
}

/* While an answer is written: three moving dots, a shop word and a clock (views/chat.py). */
.thinking { display: flex; align-items: center; gap: 0.6rem; line-height: 1.6; }
.thinking .dots { display: inline-flex; gap: 0.2rem; }
.thinking .dots i {
    width: 0.35rem; height: 0.35rem; border-radius: 50%; background: #3b82f6;
    animation: thinking-dot 1.2s ease-in-out infinite;
}
.thinking .dots i:nth-child(2) { animation-delay: 0.15s; }
.thinking .dots i:nth-child(3) { animation-delay: 0.3s; }
.thinking .word { animation: thinking-word 2.4s ease-in-out infinite; }
.thinking .clock { opacity: 0.55; font-size: 0.9em; font-variant-numeric: tabular-nums; }
@keyframes thinking-dot {
    0%, 80%, 100% { opacity: 0.3; transform: translateY(0); }
    40% { opacity: 1; transform: translateY(-0.2rem); }
}
@keyframes thinking-word { 0%, 100% { opacity: 0.6; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) {
    .thinking .dots i, .thinking .word { animation: none; opacity: 1; }
}

/* Small icon actions under an answer: copy (plain HTML) next to Streamlit's buttons. */
.copy-answer {
    border: none; background: transparent; color: inherit; opacity: 0.65; cursor: pointer;
    padding: 0.2rem 0.35rem; border-radius: 0.5rem; line-height: 1;
}
.copy-answer:hover { opacity: 1; background: rgba(127, 127, 127, 0.15); }
.copy-answer span { font-family: "Material Symbols Rounded"; font-size: 1.15rem; }
.copy-answer.done span::after { content: " Copied"; font-family: Inter, sans-serif;
    font-size: 0.8rem; }
</style>
"""

st.set_page_config(
    page_title="Retail Manager Assistant",
    page_icon=":material/storefront:",
    layout="wide",
    menu_items={"About": "Retail Manager Assistant: AIGW201 coursework (LangGraph + Ollama)."},
)
st.html(STYLE)

page = st.navigation(
    [
        st.Page("views/chat.py", title="Assistant", icon=":material/forum:", default=True),
        st.Page("views/dashboard.py", title="Dashboard", icon=":material/monitoring:"),
    ],
    position="top",
)
page.run()
