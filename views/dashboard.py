"""The Insights page: where the shop stands, at a glance, without asking.

Every card is a tool result shown as a chart, big numbers or a table (src/ui/dashboard.py), so
it needs no language model. Each card's "Ask" button opens a new conversation with a question
about it.
"""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from src.ui import export, layout, resources, theme
from src.ui.dashboard import (
    PERIOD_HELP,
    PERIODS,
    actual_and_forecast,
    donut_chart,
    forecast_chart,
    insights_sheets,
    questions,
    ranking_chart,
    revenue_chart,
    segments_frame,
    watch_chart,
    year_over_year,
)

period = st.session_state.get("period") or "12M"
tool_period, words, title_words = PERIODS[period]
asks = questions(words)
data = resources.dashboard_panels(tool_period)


def export_button() -> None:
    st.download_button(
        "",
        export.to_excel(insights_sheets(data, title_words)),
        file_name="insights.xlsx",
        mime=export.EXCEL_MIME,
        icon=":material/download:",
        type="tertiary",
        help="Export every table on this page to Excel",
        key="export-insights",
    )


layout.page_header(
    "Insights", "From the sales data and the ML models, up to 9 Dec 2011.", extra=export_button
)
layout.sidebar_footer()


# The 3D icon in front of each card's title (assets/3d).
CARD_ICONS = {
    "trend": "money-bag",
    "forecast": "rocket",
    "segments": "chart",
    "customers": "crown",
    "products": "bag",
    "countries": "map-pin",
    "unusual": "flash",
    "baskets": "gift",
    "at_risk": "fire",
}


def card_header(title: str, key: str, extra: Callable[[], None] | None = None) -> None:
    """A card's 3D icon and title on the left; its controls and the Ask button on the right."""
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        layout.card_title(title, CARD_ICONS[key])
        with st.container(
            horizontal=True, width="content", vertical_alignment="center", gap="small"
        ):
            if extra:
                extra()
            st.button(
                "Ask",
                key=f"ask-{key}",
                icon=":material/auto_awesome:",
                type="tertiary",
                help=f"Ask the assistant: {asks[key]}",
                on_click=layout.ask_in_new_chat,
                args=(asks[key],),
            )


# --- row 1: revenue with the headline numbers | forecast and segments --------------------------

month, cards = resources.headline()
by_label = {card.label.split(",")[0]: card for card in cards}
left, right = st.columns([1.7, 1], gap="medium")

with left, st.container(border=True, key="card-revenue", height="stretch"):
    card_header("Revenue", "trend")
    yoy = year_over_year(data["trend"])
    if not yoy.empty:
        st.html(
            theme.legend(
                [(theme.INDIGO, "Last 12 months", ""), (theme.SKY, "The 12 months before", "")],
                row=True,
            )
        )
        st.altair_chart(revenue_chart(yoy), width="stretch")
    kpis = []
    for name, colour in (("Revenue", theme.INDIGO), ("Orders", theme.SKY)):
        card = by_label.get(name)
        if card:
            note = f"{month} {card.compared_with or ''}".strip()
            kpis.append(theme.Kpi(name, card.value, colour, card.change_pct, note))
    risky = by_label.get("High churn risk")
    if risky:
        kpis.append(
            theme.Kpi("Likely to leave", risky.value, theme.CORAL,
                      note=f"{risky.delta} of active customers, churn chance 70%+")
        )  # fmt: skip
    if kpis:
        st.html('<div class="rule"></div>' + theme.kpi_strip(kpis))

with right:
    with st.container(border=True, key="card-forecast"):
        card_header("Forecast", "forecast")
        bars = actual_and_forecast(data["trend"], data["forecast"])
        st.html(
            theme.legend([(theme.SKY, "Actual", ""), (theme.INDIGO, "Forecast", " ML model")],
                         row=True)
        )  # fmt: skip
        st.altair_chart(forecast_chart(bars), width="stretch")

    with st.container(border=True, key="card-segments"):
        card_header("Customer segments", "segments")
        segments = segments_frame(data["segments"])
        if not segments.empty:
            names = list(segments["segment"])
            chosen = names[st.session_state.get("segment-index", 0) % len(names)]
            row = segments.set_index("segment").loc[chosen]

            def move(step: int) -> None:
                st.session_state["segment-index"] = st.session_state.get("segment-index", 0) + step

            donut, info, arrows = st.columns([1, 1.55, 0.32], vertical_alignment="center")
            with donut:
                st.altair_chart(donut_chart(segments, chosen), width="content")
            with info:
                st.html(
                    f'<div class="big-share">{row["share_of_revenue_pct"]:.0f}%</div>'
                    f'<div class="big-share-label">of revenue from {theme.esc(chosen)}</div>'
                    + theme.legend(
                        [
                            (row["colour"], f"{int(row['customers']):,} customers", ""),
                            (theme.GREY, f"{row['share_of_customers_pct']:.0f}% of customers", ""),
                        ]
                    )
                )  # fmt: skip
            with arrows, st.container(key="segment-arrows", gap="xsmall"):
                st.button("", key="segment-up", icon=":material/keyboard_arrow_up:",
                          on_click=move, args=(-1,), help="Previous segment")  # fmt: skip
                st.button("", key="segment-down", icon=":material/keyboard_arrow_down:",
                          on_click=move, args=(1,), help="Next segment")  # fmt: skip
            st.caption(row["suggested_action"])

# --- row 2: top customers, with the period picker ------------------------------------------


def period_picker() -> None:
    st.segmented_control(
        "Period",
        list(PERIODS),
        default="12M",
        required=True,
        key="period",
        label_visibility="collapsed",
        format_func=str,
        help="Period for the rankings: " + "; ".join(f"{k} = {v}" for k, v in PERIOD_HELP.items()),
    )


with st.container(border=True, key="card-customers"):
    card_header(f"Top customers, {title_words}", "customers", period_picker)
    rows = []
    for item in data["customers"].get("items", []):
        segment = item.get("segment")
        probability = item.get("churn_probability")
        rows.append(
            [
                theme.who(
                    f"Customer {item['customer_id']}",
                    " · ".join(str(x) for x in (segment, item.get("country")) if x),
                    theme.segment_colour(segment),
                    href=theme.profile_link(item["customer_id"]),
                ),
                f"£{item['revenue_gbp']:,.0f}",
                f"{item.get('orders', ''):,}" if item.get("orders") is not None else "",
                f"{item.get('share_of_revenue_pct', 0):.1f}%",
                theme.risk_bar(probability, theme.risk_colour(probability)),
            ]
        )
    if rows:
        st.html(
            theme.people_table(
                [("Customer", False), ("Revenue", True), ("Orders", True),
                 ("Share", True), ("Chance of leaving (90 days)", False)],
                rows,
            )
        )  # fmt: skip
        st.caption(
            "Segment and chance of leaving come from the ML models. Click a customer for "
            "their profile."
        )

# --- row 3: top products | top countries ------------------------------------------------------


def leave_out_uk() -> None:
    st.toggle("Without the UK", key="without-uk")


left, right = st.columns(2, gap="medium")
with left, st.container(border=True, key="card-products", height="stretch"):
    card_header(f"Top products, {title_words}", "products")
    chart = ranking_chart(data["products"], theme.INDIGO)
    if chart is not None:
        st.altair_chart(chart, width="stretch")
with right, st.container(border=True, key="card-countries", height="stretch"):
    card_header(f"Top countries, {title_words}", "countries")
    countries = data["countries"]
    if st.session_state.get("without-uk"):  # the switch under the chart, set on the last run
        items = [i for i in countries.get("items", []) if i.get("country") != "United Kingdom"]
        countries = {**countries, "items": items}
    chart = ranking_chart(countries, theme.SKY)
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.caption("The UK is the shop's home market and brings most of its revenue.")
        leave_out_uk()

# --- row 4: unusual days (anomaly model) | products bought together (basket analysis) ---------

left, right = st.columns(2, gap="medium")
with left, st.container(border=True, key="card-unusual", height="stretch"):
    card_header("Unusual days", "unusual")
    st.html(
        theme.legend(
            [(theme.INDIGO, "Revenue", ""), (theme.GREY, "Usual for that weekday", ""),
             (theme.CORAL, "Unusual", "")],
            row=True,
        )
    )  # fmt: skip
    watched = resources.watch()
    st.altair_chart(watch_chart(watched), width="stretch")
    flagged = watched[watched["unusual"]]
    if len(flagged):
        days = ", ".join(f"{d:%a} {d.day} {d:%b}" for d in flagged["date"])
        st.caption(f"Flagged in the last 3 months: {days}. Isolation Forest on each day's "
                   "revenue, orders and order size against the same weekday.")  # fmt: skip
    else:
        st.caption("No unusual day in the last 3 months (Isolation Forest).")

product_codes = resources.basket_products()


def product_label(code: str) -> str:
    return "All products: top pairs" if not code else resources.product_name(code).capitalize()


with right, st.container(border=True, key="card-baskets", height="stretch"):
    card_header("Bought together", "baskets")
    chosen = st.selectbox(
        "Product",
        ["", *product_codes],
        format_func=product_label,
        key="basket-product",
        label_visibility="collapsed",
        help="The 40 most ordered products of the last 12 months",
    )
    together = resources.bought_together(chosen)
    rows = []
    if chosen:
        for item in together.get("also_bought", []):
            rows.append(
                [
                    theme.who(item["product"].capitalize(), f"{item['orders_together']:,} orders "
                              f"together · lift {item['lift']}", theme.SKY, badge="+"),
                    theme.risk_bar(item["in_pct_of_its_orders"] / 100, "#c9dcf5"),
                ]
            )  # fmt: skip
        headers = [("Also bought", False), ("In % of its orders", False)]
    else:
        for item in together.get("top_pairs", []):
            rows.append(
                [
                    theme.who(item["if_bought"].capitalize(),
                              "+ " + item["also_bought"].capitalize(), theme.INDIGO, badge="+"),
                    f"{item['orders_together']:,}",
                    f"{item['lift']}x",
                ]
            )  # fmt: skip
        headers = [("Pair", False), ("Orders", True), ("Lift", True)]
    if rows:
        st.html(theme.people_table(headers, rows))
    st.caption(
        f"Apriori association rules on {together.get('orders_analysed', 0):,} orders of the last "
        "12 months. Lift 2x = twice as likely as in any order."
    )

# --- row 5: customers most at risk --------------------------------------------------------

with st.container(border=True, key="card-at-risk"):
    card_header("Customers most at risk of leaving", "at_risk")
    rows = []
    for item in data["at_risk"].get("customers", []):
        probability = item.get("churn_probability")
        reasons = item.get("raises_risk") or []
        days = item.get("days_since_last_order")
        rows.append(
            [
                theme.who(
                    f"Customer {item['customer_id']}",
                    " · ".join(
                        str(x)
                        for x in (item.get("segment"),
                                  f"last order {days} days ago" if days is not None else None)
                        if x
                    ),
                    theme.segment_colour(item.get("segment")),
                    href=theme.profile_link(item["customer_id"]),
                ),
                f"£{item.get('spend_last_12_months_gbp', 0):,.0f}",
                theme.risk_bar(probability, theme.risk_colour(probability)),
                f'<span class="reason">{theme.esc(reasons[0]) if reasons else ""}</span>',
            ]
        )  # fmt: skip
    if rows:
        st.html(
            theme.people_table(
                [("Customer", False), ("Spend, 12 months", True),
                 ("Chance of leaving", False), ("Main reason", False)],
                rows,
            )
        )  # fmt: skip
        st.caption(
            "Ranked by value at risk: chance of leaving x spend in the last 12 months "
            "(ML churn model, with SHAP reasons)."
        )

rated = resources.history().summary()
if rated["up"] or rated["down"]:
    st.caption(f"Answer ratings so far: {rated['up']} thumbs up, {rated['down']} thumbs down.")
