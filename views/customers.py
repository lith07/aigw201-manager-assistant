"""The Customers page: one customer's profile, from the sales data and the ML models.

Pick a customer (search by ID, country or segment), or open the page from a customer's name on
Insights (customers?id=14646). The profile is the customer_profile tool's result, the same one
the assistant reads, so the page needs no language model.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui import export, layout, resources, theme
from src.ui.dashboard import profile_chart, profile_sheets
from src.ui.overview import short_gbp

layout.page_header("Customers", "One customer at a glance: history, segment and risk.")
layout.sidebar_footer()

options = resources.customer_options()
ids = options.index.tolist()
asked = st.query_params.get("id")
if asked and asked.isdigit() and int(asked) in options.index:
    st.session_state["customer"] = int(asked)
st.session_state.setdefault("customer", ids[0])


def describe(customer_id: int) -> str:
    row = options.loc[customer_id]
    return f"Customer {customer_id} · {row['country']} · {row['segment']}"


def follow_choice() -> None:
    st.query_params["id"] = str(st.session_state["customer"])


with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    st.selectbox(
        "Customer",
        ids,
        format_func=describe,
        key="customer",
        on_change=follow_choice,
        help="Type an ID, a country or a segment. Sorted by all-time spend.",
        width=460,
    )
    customer_id = int(st.session_state["customer"])
    profile = resources.customer_profile(customer_id)
    st.download_button(
        "Export profile",
        export.to_excel(profile_sheets(profile)),
        file_name=f"customer_{customer_id}.xlsx",
        mime=export.EXCEL_MIME,
        icon=":material/download:",
        type="tertiary",
    )

all_time, recent = profile["all_time"], profile["last_12_months"]
churn = profile["churn"]
probability = churn.get("churn_probability")
colour = theme.segment_colour(profile["segment"])

left, right = st.columns([1.7, 1], gap="medium")
with left, st.container(border=True, key="card-profile", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.html(
            theme.who(
                f"Customer {customer_id}",
                f"{profile['segment']} · {profile['country']} · customer since "
                f"{pd.Timestamp(profile['first_order']):%b %Y}",
                colour,
            ),
            width="content",
        )
        st.button(
            "Ask",
            key="ask-profile",
            icon=":material/auto_awesome:",
            type="tertiary",
            on_click=layout.ask_in_new_chat,
            args=(f"Tell me about customer {customer_id}.",),
            help=f"Ask the assistant: Tell me about customer {customer_id}.",
        )
    st.html(
        theme.kpi_strip(
            [
                theme.Kpi(
                    "Spend, 12 months",
                    short_gbp(recent["spend_gbp"]),
                    theme.INDIGO,
                    recent["spend_change_vs_year_before_pct"],
                    "vs the 12 months before"
                    if recent["spend_change_vs_year_before_pct"] is not None
                    else "no orders in the 12 months before",
                ),
                theme.Kpi(
                    "Orders, 12 months",
                    f"{recent['orders']:,}",
                    theme.SKY,
                    note=f"{all_time['orders']:,} in all",
                ),
                theme.Kpi(
                    "Average order",
                    short_gbp(all_time["average_order_value_gbp"]),
                    theme.HONEY,
                    note=f"all time, {all_time['spend_rank']}",
                ),
            ]
        )
    )
    st.altair_chart(profile_chart(profile), width="stretch")
    st.caption(
        f"Spend per month. Last order on {pd.Timestamp(profile['last_order']):%d %b %Y} "
        f"({profile['days_since_last_order']} days before the data ends)."
    )

with right, st.container(border=True, key="card-churn", height="stretch"):
    st.subheader("Chance of leaving", anchor=False)
    if probability is None:
        st.markdown(f"**Not scored.** {churn['risk'].split(': ', 1)[-1].capitalize()}.")
    else:
        st.html(
            f'<div class="big-share">{probability:.0%}</div>'
            f'<div class="big-share-label">{churn["risk"].capitalize()} risk of no order in '
            "the next 90 days (ML churn model)</div>"
            + theme.risk_bar(probability, theme.risk_colour(probability))
        )
        reasons = [("Raises the risk", r) for r in churn.get("raises_risk", [])]
        reasons += [("Lowers the risk", r) for r in churn.get("lowers_risk", [])]
        if reasons:
            st.html(theme.legend([(theme.CORAL if k.startswith("Raises") else theme.GREEN, r, "")
                                  for k, r in reasons]))  # fmt: skip
            st.caption("Main reasons, from SHAP values of the churn model.")
    st.divider()
    st.markdown(f"**{profile['segment']}**: {profile['meaning']}")
    st.caption(f"Suggested action: {profile['suggested_action']}")
    st.button(
        "What should we do?",
        key="ask-action",
        icon=":material/auto_awesome:",
        on_click=layout.ask_in_new_chat,
        args=(f"Why is customer {customer_id} at risk, and what should we do?",),
        width="stretch",
    )

with st.container(border=True, key="card-favourites"):
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.subheader("Favourite products", anchor=False, width="content")
        st.button(
            "Ask",
            key="ask-favourites",
            icon=":material/auto_awesome:",
            type="tertiary",
            on_click=layout.ask_in_new_chat,
            args=(f"What does customer {customer_id} buy most, and what goes with it?",),
        )
    rows = [
        [
            theme.who(p["product"], f"stock code {p['stock_code']}", theme.SKY, badge=str(n)),
            f"{p['units']:,}",
            f"{p['orders']:,}",
            f"£{p['spend_gbp']:,.0f}",
        ]
        for n, p in enumerate(profile["top_products"], start=1)
    ]
    st.html(
        theme.people_table(
            [("Product", False), ("Units", True), ("Orders", True), ("Spend", True)], rows
        )
    )
    st.caption(
        f"All time: {all_time['different_products']:,} different products, "
        f"{short_gbp(all_time['spend_gbp'])} in {all_time['orders']:,} orders."
    )
