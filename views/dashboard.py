"""The dashboard page: where the shop stands, at a glance, without asking.

Every panel is a tool result shown as a chart or a table (src/ui/dashboard.py), so it needs no
language model. Each panel's "Ask" button opens a new conversation with a question about it.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from src.ui import resources
from src.ui.chat import new_thread_id
from src.ui.dashboard import PERIODS, questions
from src.ui.results import has_partial_point, number_columns, result_chart, result_table

READABLE = st.column_config.NumberColumn(format="localized")


def ask(question: str) -> None:
    st.session_state.thread = new_thread_id()
    st.session_state.pending = question
    st.session_state.source = "dashboard"


def panel(
    title: str,
    key: str,
    question: str,
    result: dict,
    name: str,
    note: str = "",
    table: bool = False,
    control: Callable[[dict], dict] | None = None,
) -> None:
    """A card with a title, an Ask button, then the result's chart (or its table). `control`
    draws a switch next to the title and returns the result to show."""
    with st.container(border=True, height="stretch"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            st.markdown(f"**{title}**", width="content")
            with st.container(
                horizontal=True, vertical_alignment="center", width="content", gap="medium"
            ):
                if control:
                    result = control(result)
                if st.button(
                    "Ask",
                    key=f"ask-{key}",
                    icon=":material/forum:",
                    type="tertiary",
                    help=question,
                ):
                    ask(question)
                    st.switch_page("views/chat.py")
        chart = None if table else result_chart(name, result)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        else:
            table = result_table(name, result)
            if table is not None:
                columns = dict.fromkeys(number_columns(table), READABLE)
                st.dataframe(table, hide_index=True, column_config=columns, height=300)
        if note:
            st.caption(note)


def leave_out_uk(result: dict) -> dict:
    """The UK dwarfs every other country: a switch to compare the rest."""
    if not st.toggle("Without the UK", key="without-uk"):
        return result
    return {**result, "items": [i for i in result["items"] if i["country"] != "United Kingdom"]}


with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
    with st.container(width="content", gap=None):
        st.markdown("## Dashboard")
        st.caption("Straight from the sales data and the ML models. Data up to 9 Dec 2011.")
    period = st.segmented_control(
        "Period for the rankings",
        list(PERIODS),
        default="Last 12 months",
        required=True,
        key="period",
    )
tool_period, words = PERIODS[period]
asks = questions(words)
data = resources.dashboard_panels(tool_period)

month, cards = resources.headline()
for card, column in zip(cards, st.columns(len(cards)), strict=True):
    with column:
        st.metric(
            card.label,
            card.value,
            card.delta,
            help=card.help,
            border=True,
            chart_data=card.trend or None,
            chart_type="area",
            delta_description=card.compared_with,
            delta_color="off" if card.neutral else "normal",
            delta_arrow="off" if card.neutral else "auto",
            height="stretch",
        )

PARTIAL = "A hollow point covers only part of its month (the data ends on 9 Dec 2011)."
partial = PARTIAL if has_partial_point(data["trend"]) else ""
panel("Monthly revenue, all data", "trend", asks["trend"], data["trend"], "sales_trend", partial)

left, right = st.columns(2)
with left:
    panel(f"Top products, {period.lower()}", "products", asks["products"], data["products"],
          "top_performers")  # fmt: skip
with right:
    uk_note = "The UK is the shop's home market and brings most of its revenue."
    panel(f"Top countries, {period.lower()}", "countries", asks["countries"], data["countries"],
          "top_performers", uk_note, control=leave_out_uk)  # fmt: skip

left, right = st.columns(2)
with left:
    panel("Customer segments (ML model)", "segments", asks["segments"], data["segments"],
          "customer_segments", "Share of all-time revenue per segment.")  # fmt: skip
with right:
    panel("Revenue forecast (ML model)", "forecast", asks["forecast"], data["forecast"],
          "revenue_forecast", "Grey line: the likely range.")  # fmt: skip

panel(f"Top customers, {period.lower()}", "customers", asks["customers"], data["customers"],
      "top_performers", "Segment and churn risk from the ML models.", table=True)  # fmt: skip
panel("Customers most at risk of leaving (ML model)", "at_risk", asks["at_risk"],
      data["at_risk"], "churn_risk", "Ranked by value at risk: churn probability x spend in "
      "the last 12 months.", table=True)  # fmt: skip

rated = resources.history().summary()
if rated["up"] or rated["down"]:
    st.caption(f"Answer ratings so far: {rated['up']} thumbs up, {rated['down']} thumbs down.")
