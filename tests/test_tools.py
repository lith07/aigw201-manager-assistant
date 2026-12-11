"""Tests for src/tools on a synthetic shop where the expected answers can be worked out by hand.

Customers 1-20 are regulars, 21-35 are newcomers who first bought in Nov 2011, 36-50 bought once
in early 2010, and 51-70 bought regularly until Feb 2011 and then stopped (so the churn model
has churners to learn from). Some orders have no customer ID, like real guest checkouts.
"""

import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from src.models import churn as churn_model
from src.models.forecast import train_forecaster
from src.models.segmentation import train_segmentation
from src.pipeline.features import CHURN_FEATURES, build_churn_dataset, build_rfm
from src.tools import registry
from src.tools.common import ToolInputError
from src.tools.customers import churn_risk, customer_profile, customer_segments
from src.tools.forecasting import revenue_forecast
from src.tools.monitoring import business_brief, unusual_activity
from src.tools.products import bought_together
from src.tools.sales import sales_summary, sales_trend, top_performers
from src.tools.store import DataStore

PRODUCTS = {
    "85123A": ("HEART T-LIGHT HOLDER", 2.55),
    "22423": ("REGENCY CAKESTAND", 12.75),
    "84879": ("BIRD ORNAMENT", 1.69),
    "23084": ("RABBIT NIGHT LIGHT", 2.08),
}


def _orders(rng, customer, country, dates):
    rows = []
    for date in dates:
        invoice = f"{rng.integers(100000, 999999)}"
        for code in rng.choice(list(PRODUCTS), size=rng.integers(1, 4), replace=False):
            description, price = PRODUCTS[code]
            quantity = int(rng.integers(1, 25))
            rows.append(
                (
                    invoice,
                    code,
                    description,
                    quantity,
                    date + pd.Timedelta(hours=10),
                    price,
                    customer,
                    country,
                    quantity * price,
                )
            )
    return rows


def make_transactions(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(1, 21):
        country = "Germany" if c <= 4 else "United Kingdom"
        start = pd.Timestamp("2010-01-04") + pd.Timedelta(days=int(rng.integers(0, 10)))
        rows += _orders(rng, c, country, pd.date_range(start, "2011-12-09", freq="12D"))
    for c in range(21, 36):
        rows += _orders(rng, c, "France", pd.date_range("2011-11-01", periods=2, freq="20D"))
    for c in range(36, 51):
        rows += _orders(rng, c, "United Kingdom", [pd.Timestamp("2010-02-01")])
    for c in range(51, 71):
        rows += _orders(
            rng, c, "United Kingdom", pd.date_range("2010-03-01", "2011-02-15", freq="30D")
        )
    guests = pd.date_range("2010-01-05", "2011-12-09", freq="7D")
    rows += _orders(rng, pd.NA, "United Kingdom", guests)
    columns = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
        "revenue",
    ]
    tx = pd.DataFrame(rows, columns=columns)
    tx["customer_id"] = tx["customer_id"].astype("Int64")
    # Make invoice numbers unique per order and the last day exactly 2011-12-09.
    tx["invoice"] = tx.groupby(["invoice", "invoice_date", "customer_id"], dropna=False).ngroup()
    tx["invoice"] = (500000 + tx["invoice"]).astype(str)
    return tx.sort_values("invoice_date", ignore_index=True)


@pytest.fixture(scope="module")
def tx() -> pd.DataFrame:
    return make_transactions()


@pytest.fixture(scope="module")
def store(tx) -> DataStore:
    dataset = build_churn_dataset(tx, ["2011-03-01", "2011-06-01", "2011-08-01"])
    model = churn_model.make_pipeline("Logistic Regression").fit(
        dataset[CHURN_FEATURES], dataset["churned"]
    )
    churn_artifact = {
        "model": model,
        "model_name": "Logistic Regression",
        "lookback_days": 365,
        "horizon_days": 90,
        "test_metrics": {"roc_auc": 0.9, "recall": 0.9, "precision": 0.8},
    }
    return DataStore(
        transactions=tx,
        segmentation=train_segmentation(build_rfm(tx), k=3),
        churn=churn_artifact,
        forecast=train_forecaster(tx, ["2011-10-01", "2011-11-01"]),
    )


def revenue(tx, start, end, country=None):
    rows = tx[
        (tx["invoice_date"] >= start)
        & (tx["invoice_date"] < pd.Timestamp(end) + pd.Timedelta(days=1))
    ]
    if country:
        rows = rows[rows["country"] == country]
    return round(rows["revenue"].sum(), 2)


# --- store -----------------------------------------------------------------------------------


def test_store_treats_the_last_day_as_today(store):
    assert store.today == pd.Timestamp("2011-12-09")
    assert store.country("uk") == "United Kingdom"
    assert store.country("germany ") == "Germany"
    assert store.country("") is None and store.country("all") is None
    with pytest.raises(ToolInputError, match="Did you mean: France"):
        store.country("Frnace")


# --- sales -----------------------------------------------------------------------------------


def test_sales_summary_matches_a_direct_calculation(store, tx):
    result = sales_summary(store, "last_month")
    assert result["revenue_gbp"] == revenue(tx, "2011-11-01", "2011-11-30")
    nov = tx[tx["invoice_date"].dt.to_period("M") == "2011-11"]
    assert result["orders"] == nov["invoice"].nunique()
    assert result["customers"] == nov["customer_id"].nunique()  # guests not counted
    previous = result["vs_previous_period"]
    assert previous["revenue_gbp"] == revenue(tx, "2011-10-01", "2011-10-31")
    expected_change = round(100 * (result["revenue_gbp"] / previous["revenue_gbp"] - 1), 1)
    assert previous["revenue_change_pct"] == expected_change
    # The comparison has every figure the current period has, each with its change.
    for key in ("revenue_gbp", "orders", "customers", "units_sold", "average_order_value_gbp"):
        assert key in previous and key.removesuffix("_gbp") + "_change_pct" in previous
    assert "2010-11-01" in result["vs_same_period_last_year"]["period"]


def test_sales_summary_for_one_country(store, tx):
    result = sales_summary(store, "2011", "Germany")
    germany = revenue(tx, "2011-01-01", "2011-12-31", "Germany")
    assert result["country"] == "Germany"
    assert result["revenue_gbp"] == germany
    assert result["share_of_all_revenue_pct"] == round(
        100 * germany / revenue(tx, "2011-01-01", "2011-12-31"), 1
    )


def test_comparison_before_the_data_is_not_invented(store):
    result = sales_summary(store, "2010-01")
    assert result["vs_same_period_last_year"].startswith("not available")


def test_sales_trend_marks_the_partial_month(store, tx):
    result = sales_trend(store, "this_year")
    points = result["points"]
    assert [p["period"] for p in points][0] == "2011-01" and len(points) == 12
    assert points[-1]["partial"] is True and "partial" not in points[0]
    assert result["total_revenue_gbp"] == revenue(tx, "2011-01-01", "2011-12-09")
    assert result["highest"]["period"] != "2011-12"  # partial months are not compared
    with pytest.raises(ToolInputError, match="more than 60"):
        sales_trend(store, "this_year", granularity="day")


def test_top_products_are_sorted_and_shares_add_up(store, tx):
    result = top_performers(store, "product", "all", n=4)
    values = [item["revenue_gbp"] for item in result["items"]]
    assert values == sorted(values, reverse=True) and len(values) == 4
    assert sum(item["share_of_revenue_pct"] for item in result["items"]) == pytest.approx(
        100, abs=0.5
    )
    assert result["listed_share_of_revenue_pct"] == pytest.approx(100, abs=0.1)
    assert result["items"][0]["product"] == PRODUCTS[result["items"][0]["stock_code"]][0]


def test_top_customers_leave_out_guests(store):
    result = top_performers(store, "customer", "this_year", n=3)
    assert all(isinstance(item["customer_id"], int) for item in result["items"])
    # Each customer comes with the ML models' view, so no second tool call is needed.
    for item in result["items"]:
        assert item["segment"] in store.segment_names and "churn_risk" in item
    assert "without a customer ID" in result["notes"]


def test_top_countries_reject_a_country_filter(store):
    with pytest.raises(ToolInputError):
        top_performers(store, "country", country="Germany")
    countries = [i["country"] for i in top_performers(store, "country")["items"]]
    assert countries[0] == "United Kingdom" and set(countries) == {
        "United Kingdom",
        "Germany",
        "France",
    }


# --- customers -------------------------------------------------------------------------------


def test_segment_overview_covers_every_customer(store, tx):
    result = customer_segments(store)
    assert sum(s["customers"] for s in result["segments"]) == tx["customer_id"].nunique()
    assert all(s["suggested_action"] for s in result["segments"])


def test_segment_lookup_by_id_and_by_name(store):
    result = customer_segments(store, customer_ids=[1, 40, 999])
    assert [c["customer_id"] for c in result["customers"]] == [1, 40]
    assert result["not_found"] == [999]
    regular, one_off = result["customers"]
    assert regular["segment"] != one_off["segment"]
    by_name = customer_segments(store, segment=regular["segment"].lower(), top_n=3)
    assert by_name["segment"] == regular["segment"]


def test_only_made_up_customer_ids_give_an_error_with_a_hint(store):
    for tool in (customer_segments, churn_risk):
        with pytest.raises(ToolInputError, match="top_performers"):
            tool(store, customer_ids=[12345, 67890])


def test_churn_risk_for_named_customers(store):
    result = churn_risk(store, customer_ids=[1, 60, 40, 999])
    scored = {c["customer_id"]: c for c in result["customers"]}
    assert scored[60]["churn_probability"] > scored[1]["churn_probability"]
    assert all(0 <= c["churn_probability"] <= 1 for c in scored.values())
    assert scored[60]["raises_risk"]  # SHAP reasons in plain words
    assert [c["customer_id"] for c in result["not_scored_lapsed"]] == [40]  # no order in 12 months
    assert result["not_found"] == [999]


def test_churn_risk_list_holds_predicted_churners(store):
    result = churn_risk(store, top_n=5, rank_by="probability")
    probabilities = [c["churn_probability"] for c in result["customers"]]
    assert probabilities == sorted(probabilities, reverse=True)
    if result["predicted_to_churn_in_segment"]:
        assert min(probabilities) >= 0.5
    with pytest.raises(ToolInputError):
        churn_risk(store, rank_by="loudest")


# --- forecast --------------------------------------------------------------------------------


def test_forecast_finishes_the_current_month(store, tx):
    result = revenue_forecast(store, months=2)
    december, january = result["forecasts"]
    assert december["month"] == "Dec 2011" and january["month"] == "Jan 2012"
    assert december["actual_so_far_gbp"] == revenue(tx, "2011-12-01", "2011-12-09")
    assert december["forecast_total_gbp"] > december["actual_so_far_gbp"]
    low, high = december["likely_range_gbp"]
    assert december["actual_so_far_gbp"] <= low < december["forecast_total_gbp"] < high
    january_low, january_high = january["likely_range_gbp"]
    error = store.forecast["mape_model"] / 100  # nothing of January is known yet
    assert january_low == pytest.approx(january["forecast_total_gbp"] * (1 - error), abs=0.02)
    assert january_high == pytest.approx(january["forecast_total_gbp"] * (1 + error), abs=0.02)
    assert december["same_month_last_year_gbp"] == revenue(tx, "2010-12-01", "2010-12-31")
    with pytest.raises(ToolInputError):
        revenue_forecast(store, months=6)


# --- the tools as the LLM sees them ----------------------------------------------------------


@pytest.fixture
def tools(store, monkeypatch):
    monkeypatch.setattr(registry, "get_store", lambda: store)
    return registry.TOOLS_BY_NAME


def test_every_tool_has_a_usable_schema():
    names = [tool.name for tool in registry.ALL_TOOLS]
    assert len(names) == len(set(names)) == 10
    for tool in registry.ALL_TOOLS:
        schema = convert_to_openai_tool(tool)["function"]
        assert schema["description"] and schema["parameters"]["type"] == "object"


@pytest.mark.parametrize(
    "name, args",
    [
        ("sales_summary", {"period": "last_month", "country": "UK"}),
        ("sales_trend", {"period": "last_90_days", "granularity": "week"}),
        ("top_performers", {"category": "customer", "n": 3}),
        ("customer_segments", {}),
        ("churn_risk", {"customer_ids": "1, 60"}),  # small models sometimes send text
        ("revenue_forecast", {"months": 1}),
        ("customer_profile", {"customer_id": "customer 5"}),
        ("bought_together", {"product": "heart"}),
        ("bought_together", {}),
        ("unusual_activity", {"period": "this_year"}),
        ("business_brief", {}),
    ],
)
def test_tools_return_json(tools, name, args):
    result = tools[name].invoke(args)
    assert "error" not in result
    json.dumps(result)  # what the agent sends back to the LLM


def test_bad_arguments_come_back_as_errors(tools):
    assert "Did you mean" in tools["sales_summary"].invoke({"country": "Germny"})["error"]
    assert "revenue_forecast" in tools["sales_trend"].invoke({"period": "next month"})["error"]


def test_an_argument_the_tool_does_not_have_is_an_error(tools):
    with pytest.raises(ValidationError, match="country"):  # the agent's ToolNode reports it
        tools["churn_risk"].invoke({"country": "United Kingdom"})


def test_alerts_read_the_data_and_the_models(store):
    from src.ui.overview import alerts

    found = alerts(store)
    titles = [a.title for a in found]
    assert titles[0].startswith("Revenue in Nov 2011: £")
    assert any("may stop buying" in title for title in titles)
    assert titles[-1].startswith("Dec 2011 forecast: £")
    assert all(a.question.endswith("?") for a in found)


# --- customer profile, products bought together, unusual days, the brief --------------------


def test_customer_profile_matches_the_orders(store, tx):
    profile = customer_profile(store, 5)
    mine = tx[tx["customer_id"] == 5]
    assert profile["all_time"]["orders"] == mine["invoice"].nunique()
    assert profile["all_time"]["spend_gbp"] == round(mine["revenue"].sum(), 2)
    assert profile["country"] == "United Kingdom"
    assert profile["first_order"] == f"{mine['invoice_date'].min():%Y-%m-%d}"
    assert (
        len(profile["monthly_spend"]) == 12 and profile["monthly_spend"][-1]["month"] == "2011-12"
    )
    assert profile["top_products"][0]["spend_gbp"] >= profile["top_products"][-1]["spend_gbp"]
    assert "churn_probability" in profile["churn"]
    # A customer who stopped buying in early 2010 is not scored for churn.
    assert "not scored" in customer_profile(store, 40)["churn"]["risk"]
    with pytest.raises(ToolInputError, match="customer IDs"):
        customer_profile(store, 99999)


def test_products_are_found_by_words_or_code(store):
    assert store.product("heart t-light") == "85123A"
    assert store.product("cakestands") == "22423"  # plural
    assert store.product("23084") == "23084"
    with pytest.raises(ToolInputError, match="Did you mean"):
        store.product("rabbit nite lite")


@pytest.fixture(scope="module")
def basket_store(store, tx) -> DataStore:
    """The same shop, plus a planted pattern: every second order with the heart holder in 2011
    also has a red heart holder, which is never bought without it (a lift well above 1)."""
    heart = tx[(tx["stock_code"] == "85123A") & (tx["invoice_date"] >= "2011-01-01")]
    red = heart.drop_duplicates("invoice").iloc[::2].assign(
        stock_code="21733", description="RED HANGING HEART T-LIGHT HOLDER", quantity=1,
        price=2.95, revenue=2.95,
    )  # fmt: skip
    return DataStore(
        transactions=pd.concat([tx, red], ignore_index=True).sort_values("invoice_date"),
        segmentation=store.segmentation,
        churn=store.churn,
        forecast=store.forecast,
    )


def test_bought_together_measures_add_up(basket_store):
    tx = basket_store.transactions
    result = bought_together(basket_store, "85123A", period="2011")
    orders = tx[(tx["invoice_date"] >= "2011-01-01")].groupby("invoice")["stock_code"].apply(set)
    with_heart = orders[orders.apply(lambda s: "85123A" in s)]
    assert result["product"]["orders_with_it"] == len(with_heart)
    [red] = result["also_bought"]  # the other products are bought less often with it
    assert red["product"] == "RED HANGING HEART T-LIGHT HOLDER"
    both = int(with_heart.apply(lambda s: "21733" in s).sum())
    assert red["orders_together"] == both == (len(with_heart) + 1) // 2
    assert red["in_pct_of_its_orders"] == round(100 * both / len(with_heart), 1)
    support = orders.apply(lambda s: "21733" in s).mean()
    assert red["lift"] == round(both / len(with_heart) / support, 1) > 1.5
    overview = bought_together(basket_store)
    assert overview["top_pairs"] and overview["rules_found"] > 0
    # Without a pattern: random baskets have no product with a lift above 1.
    assert bought_together(basket_store, "cakestand", period="2011")["also_bought"] == []
    with pytest.raises(ToolInputError, match="too few"):
        bought_together(basket_store, period="2011-12-09")


def test_unusual_activity_lists_flagged_days_only(store):
    result = unusual_activity(store, "all", top_n=10)
    flagged = store.unusual_days[store.unusual_days["unusual"]]
    assert result["unusual_days_found"] == len(flagged) > 0
    for day in result["days"]:
        assert flagged.index.strftime("%Y-%m-%d").str.contains(day["date"]).any()
        assert day["largest_order"]["share_of_day_pct"] <= 100
    dates = [d["date"] for d in result["days"]]
    assert dates == sorted(dates, reverse=True)  # newest first


def test_the_brief_repeats_the_tools_figures(store):
    brief = business_brief(store)
    assert brief["last_month"]["revenue_gbp"] == sales_summary(store, "last_month")["revenue_gbp"]
    forecast = revenue_forecast(store, months=1)["forecasts"][0]
    assert brief["forecast_this_month"]["forecast_total_gbp"] == forecast["forecast_total_gbp"]
    assert len(brief["top_products_last_month"]) <= 3
    json.dumps(brief)


@pytest.mark.parametrize(
    "name, args",
    [
        ("customer_profile", {"customer_id": 5}),
        ("bought_together", {"product": "heart"}),
        ("bought_together", {}),
        ("unusual_activity", {"period": "all"}),
        ("business_brief", {}),
    ],
)
def test_the_app_shows_and_exports_the_new_tools(tools, basket_store, monkeypatch, name, args):
    from src.agent.graph import ToolStep, Turn
    from src.ui.chat import _ideas
    from src.ui.export import conversation_tables, to_excel
    from src.ui.results import TOOL_TITLES, result_chart, result_table

    if name == "bought_together":
        monkeypatch.setattr(registry, "get_store", lambda: basket_store)
    result = tools[name].invoke(args)
    table = result_table(name, result)
    assert table is not None and len(table) > 0
    # A chart where there is a shape to see; the brief and the top pairs are tables only.
    charted = name != "business_brief" and args != {}
    assert (result_chart(name, result) is not None) == charted
    step = ToolStep(name, args, result)
    assert _ideas(step)  # follow-up questions under the answer
    sheets = conversation_tables([("?", Turn("...", [step]))])
    assert list(sheets) == [f"1 {TOOL_TITLES[name].split(' (')[0]}"]
    assert to_excel(sheets)
