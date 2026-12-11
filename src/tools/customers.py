"""ML tools about customers: segments (RFM + KMeans) and churn risk (classifier + SHAP)."""

from __future__ import annotations

import pandas as pd

from src.models.churn import churn_drivers
from src.tools.common import ToolInputError, money, pct, pct_change
from src.tools.store import DataStore

# What each segment name means and what a manager can do about it.
# Covers every name segmentation.SEGMENT_NAMES can give, whichever k was chosen.
SEGMENT_GUIDE = {
    "Champions": (
        "Buy often, spend the most and bought recently.",
        "Reward and keep them: loyalty perks, early access to new stock.",
    ),
    "Loyal customers": (
        "Regular buyers with good spend.",
        "Upsell and cross-sell; invite them to a loyalty scheme.",
    ),
    "Potential loyalists": (
        "Recent buyers with above-average value.",
        "Encourage a regular buying rhythm with reminders and bundles.",
    ),
    "Promising newcomers": (
        "Bought recently but only a few times so far.",
        "Welcome series and a second-order incentive to build the habit.",
    ),
    "New customers": (
        "First purchases were recent.",
        "Onboarding emails and product recommendations.",
    ),
    "At-risk big spenders": (
        "Used to buy well, but have not ordered for months.",
        "Win them back now: personal contact and offers on their usual products.",
    ),
    "At-risk customers": (
        "Bought before, quiet for a while.",
        "Reactivation offer before they are lost.",
    ),
    "Hibernating": (
        "Bought once or twice, long ago, with low spend.",
        "Only cheap mass reactivation campaigns; do not overspend.",
    ),
    "Lost customers": (
        "Lowest recency, frequency and spend.",
        "Low priority; include in occasional broad campaigns.",
    ),
}
FEATURE_LABELS = {
    "recency_days": "days since last order",
    "frequency": "orders in the last 12 months",
    "monetary": "spend in the last 12 months (GBP)",
    "n_products": "different products bought in the last 12 months",
    "tenure_days": "days since first ever order",
    "days_between_orders": "average days between orders",
    "orders_last_90d": "orders in the last 90 days",
    "revenue_last_90d": "spend in the last 90 days (GBP)",
    "is_uk": "UK customer (1 = yes)",
}
RISK_BANDS = ((0.7, "high"), (0.5, "medium"), (0.0, "low"))


def _guide(segment: str) -> dict:
    meaning, action = SEGMENT_GUIDE.get(segment, ("", "Review this group's buying pattern."))
    return {"meaning": meaning, "suggested_action": action}


def _customer_row(customer_id: int, row: pd.Series) -> dict:
    return {
        "customer_id": int(customer_id),
        "segment": row["segment"],
        "country": row["country"],
        "days_since_last_order": int(row["recency"]),
        "orders": int(row["frequency"]),
        "total_spend_gbp": money(row["monetary"]),
    }


def customer_segments(
    store: DataStore, customer_ids: list[int] | None = None, segment: str = "", top_n: int = 10
) -> dict:
    """Overview of all segments, the segment of given customers, or one segment's top customers."""
    customers = store.customers
    as_of = f"All-time purchases up to {store.today:%Y-%m-%d}."

    if customer_ids:
        known, unknown = store.customer_ids(customer_ids)
        rows = [_customer_row(i, customers.loc[i]) for i in known]
        found = sorted({row["segment"] for row in rows})
        return {
            "customers": rows,
            "not_found": unknown,
            "segment_guide": {name: _guide(name) for name in found},
            "notes": as_of,
        }

    name = store.segment(segment)
    if name:
        members = customers[customers["segment"] == name]
        top = members.sort_values("monetary", ascending=False).head(max(1, min(int(top_n), 20)))
        return {
            "segment": name,
            **_guide(name),
            "customers_in_segment": len(members),
            f"top_{len(top)}_by_spend": [_customer_row(i, row) for i, row in top.iterrows()],
            "notes": as_of,
        }

    total_revenue = customers["monetary"].sum()
    overview = []
    for name, group in customers.groupby("segment"):
        overview.append(
            {
                "segment": name,
                "customers": len(group),
                "share_of_customers_pct": pct(len(group), len(customers)),
                "share_of_revenue_pct": pct(group["monetary"].sum(), total_revenue),
                "median_days_since_last_order": int(group["recency"].median()),
                "median_orders": int(group["frequency"].median()),
                "median_spend_gbp": money(group["monetary"].median()),
                **_guide(name),
            }
        )
    overview.sort(key=lambda s: s["share_of_revenue_pct"], reverse=True)
    return {
        "method": "RFM (recency, frequency, monetary) -> log + scaling -> KMeans "
        f"with k={store.segmentation['k']} (silhouette {store.segmentation['silhouette']:.2f})",
        "segments": overview,
        "notes": as_of + " Customers without an ID are not segmented.",
    }


def _risk(probability: float) -> str:
    return next(band for floor, band in RISK_BANDS if probability >= floor)


def model_view(store: DataStore, customer_id: int) -> dict:
    """A customer's segment and churn risk, added to top_performers' customer lists.

    The live evaluation showed the 7B model asking for top_performers and churn_risk in the
    same step, before it had the customer IDs, so churn_risk got made-up IDs. With these
    fields one call answers "our top customers: are any of them likely to leave?"."""
    view = {"segment": store.customers.at[customer_id, "segment"]}
    if customer_id in store.churn_scores.index:
        probability = float(store.churn_scores.at[customer_id, "churn_probability"])
        view |= {"churn_probability": round(probability, 3), "churn_risk": _risk(probability)}
    else:
        view["churn_risk"] = "not scored: no order in the last 12 months"
    return view


def _reasons(drivers: pd.Series, features: pd.Series) -> dict:
    """The features that push this customer's risk up the most, and the one that lowers it most."""

    def describe(feature: str) -> str:
        value = features[feature]
        shown = f"{value:,.0f}" if feature != "is_uk" else str(int(value))
        return f"{FEATURE_LABELS.get(feature, feature)}: {shown}"

    ordered = drivers.sort_values(ascending=False)
    up = [describe(f) for f, v in ordered.items() if v > 0][:2]
    down = [describe(f) for f, v in ordered[::-1].items() if v < 0][:1]
    return {"raises_risk": up, "lowers_risk": down}


def churn_risk(
    store: DataStore,
    customer_ids: list[int] | None = None,
    segment: str = "",
    top_n: int = 10,
    rank_by: str = "value_at_risk",
) -> dict:
    """Churn probability (no purchase in the next 90 days) with the main reasons per customer."""
    if rank_by not in ("value_at_risk", "probability"):
        raise ToolInputError("rank_by must be value_at_risk or probability.")
    scores = store.churn_scores
    artifact = store.churn
    horizon = artifact.get("horizon_days", 90)
    metrics = artifact.get("test_metrics", {})
    summary = {
        "model": f"{artifact.get('model_name', 'classifier')} "
        f"(test ROC-AUC {metrics.get('roc_auc', float('nan')):.2f}, "
        f"recall {metrics.get('recall', float('nan')):.2f}, "
        f"precision {metrics.get('precision', float('nan')):.2f})",
        "churn_means": f"no purchase in the {horizon} days after {store.today:%Y-%m-%d}",
        "customers_scored": len(scores),
        "predicted_to_churn": int((scores["churn_probability"] >= 0.5).sum()),
        "share_predicted_to_churn_pct": pct(
            (scores["churn_probability"] >= 0.5).sum(), len(scores)
        ),
        "how_to_read": "Probability 0.5 (50%) or more means predicted to churn. The model "
        "catches most real churners but also flags some who stay, so treat the list as "
        "customers worth contacting, not certain losses.",
    }
    not_scored_note = (
        "Only customers who bought in the last 12 months are scored; older customers have "
        "already lapsed."
    )

    if customer_ids:
        known, unknown = store.customer_ids(customer_ids)
        selected = [i for i in known if i in scores.index]
        lapsed = [i for i in known if i not in scores.index]
        result = {"summary": summary, "customers": _scored_rows(store, scores.loc[selected])}
        if lapsed:
            result["not_scored_lapsed"] = [
                {"customer_id": i, "days_since_last_order": int(store.customers.at[i, "recency"])}
                for i in lapsed
            ]
            result["notes"] = not_scored_note
        if unknown:
            result["not_found"] = unknown
        return result

    name = store.segment(segment)
    pool = scores if not name else scores[scores["segment"] == name]
    at_risk = pool[pool["churn_probability"] >= 0.5]
    candidates = at_risk if len(at_risk) else pool  # rank predicted churners first
    value_at_risk = candidates["churn_probability"] * candidates["monetary"]
    order = value_at_risk if rank_by == "value_at_risk" else candidates["churn_probability"]
    top = candidates.loc[order.sort_values(ascending=False).index[: max(1, min(int(top_n), 20))]]
    return {
        "summary": summary,
        "segment": name or "All segments",
        "customers_in_segment_scored": len(pool),
        "predicted_to_churn_in_segment": len(at_risk),
        "listed": (
            "customers predicted to churn"
            if len(at_risk)
            else "no customer here is predicted to churn; these are the highest-risk ones"
        )
        + ", ranked by "
        + (
            "value at risk (probability x spend in the last 12 months)"
            if rank_by == "value_at_risk"
            else "churn probability"
        ),
        "customers": _scored_rows(store, top),
        "notes": not_scored_note,
    }


def _scored_rows(store: DataStore, rows: pd.DataFrame) -> list[dict]:
    if rows.empty:
        return []
    drivers = churn_drivers(store.churn_explainer, store.churn["model"], rows)
    out = []
    for customer_id, row in rows.iterrows():
        probability = float(row["churn_probability"])
        out.append(
            {
                "customer_id": int(customer_id),
                "churn_probability": round(probability, 3),
                "risk": _risk(probability),
                "segment": row["segment"],
                "days_since_last_order": int(row["recency_days"]),
                "orders_last_12_months": int(row["frequency"]),
                "spend_last_12_months_gbp": money(row["monetary"]),
                **_reasons(drivers.loc[customer_id], row),
            }
        )
    return out


def customer_profile(store: DataStore, customer_id: int) -> dict:
    """Everything about one customer: buying history, segment, churn risk and favourite products."""
    known, _ = store.customer_ids([int(customer_id)])
    cid = known[0]
    info = store.customers.loc[cid]
    rows = store.transactions[store.transactions["customer_id"] == cid]
    orders = rows.groupby("invoice").agg(date=("invoice_date", "min"), revenue=("revenue", "sum"))
    spend = float(orders["revenue"].sum())
    rank = int((store.customers["monetary"] > info["monetary"]).sum()) + 1

    year_ago = store.snapshot - pd.DateOffset(years=1)
    two_years_ago = store.snapshot - pd.DateOffset(years=2)
    recent = orders[orders["date"] >= year_ago]
    before = orders[(orders["date"] >= two_years_ago) & (orders["date"] < year_ago)]

    months = pd.period_range(store.today - pd.DateOffset(months=11), store.today, freq="M")
    monthly = orders.groupby(orders["date"].dt.to_period("M"))["revenue"].sum()
    monthly = monthly.reindex(months, fill_value=0.0)

    products = rows.groupby("stock_code").agg(
        product=("description", "first"),
        units=("quantity", "sum"),
        orders=("invoice", "nunique"),
        spend=("revenue", "sum"),
    )
    favourites = products.sort_values("spend", ascending=False).head(5)

    result = {
        "customer_id": cid,
        "country": info["country"],
        "segment": info["segment"],
        **_guide(info["segment"]),
        "first_order": f"{orders['date'].min():%Y-%m-%d}",
        "last_order": f"{orders['date'].max():%Y-%m-%d}",
        "days_since_last_order": int(info["recency"]),
        "all_time": {
            "orders": int(len(orders)),
            "spend_gbp": money(spend),
            "average_order_value_gbp": money(spend / len(orders)),
            "different_products": int(len(products)),
            "spend_rank": f"{rank:,} of {len(store.customers):,} customers",
        },
        "last_12_months": {
            "orders": int(len(recent)),
            "spend_gbp": money(recent["revenue"].sum()),
            "spend_change_vs_year_before_pct": pct_change(
                recent["revenue"].sum(), before["revenue"].sum()
            ),
        },
        "monthly_spend": [
            {"month": f"{month.start_time:%Y-%m}", "spend_gbp": money(value)}
            for month, value in monthly.items()
        ],
        "top_products": [
            {
                "stock_code": str(code),
                "product": row["product"],
                "units": int(row["units"]),
                "orders": int(row["orders"]),
                "spend_gbp": money(row["spend"]),
            }
            for code, row in favourites.iterrows()
        ],
    }
    if cid in store.churn_scores.index:
        scored = _scored_rows(store, store.churn_scores.loc[[cid]])[0]
        result["churn"] = {
            "churn_probability": scored["churn_probability"],
            "risk": scored["risk"],
            "raises_risk": scored["raises_risk"],
            "lowers_risk": scored["lowers_risk"],
        }
    else:
        result["churn"] = {"risk": "not scored: no order in the last 12 months (already lapsed)"}
    result["notes"] = (
        "Segment and churn come from the ML models; churn probability 0.5 (50%) or more = "
        f"predicted to stop buying in the next 90 days. Data up to {store.today:%Y-%m-%d}."
    )
    return result
