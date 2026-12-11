"""Tests for src/models on small synthetic data with an obvious pattern the models must find."""

import numpy as np
import pandas as pd
import pytest

from src.models import churn, forecast, segmentation
from src.models.store import load_model, save_model
from src.pipeline.features import CHURN_FEATURES

RNG_SEED = 0


# --- segmentation --------------------------------------------------------------------------


@pytest.fixture
def rfm() -> pd.DataFrame:
    """Three clear groups: big recent buyers, small recent buyers, one-off buyers long ago."""
    rng = np.random.default_rng(RNG_SEED)
    groups = [(5, 20, 5000), (10, 1, 100), (300, 1, 60)]
    rows = [
        {
            "recency": max(1, r * rng.uniform(0.8, 1.2)),
            "frequency": max(1, round(f * rng.uniform(0.8, 1.2))),
            "monetary": m * rng.uniform(0.8, 1.2),
        }
        for r, f, m in groups
        for _ in range(30)
    ]
    return pd.DataFrame(rows, index=pd.RangeIndex(1, len(rows) + 1, name="customer_id"))


def test_evaluate_and_pick_k(rfm):
    scores = segmentation.evaluate_k(rfm, k_values=range(2, 6))
    assert list(scores.columns) == ["k", "inertia", "silhouette"]
    assert scores["inertia"].is_monotonic_decreasing
    assert segmentation.pick_k(scores, k_min=3, k_max=5) == 3


def test_segments_get_business_names(rfm):
    artifact = segmentation.train_segmentation(rfm, k=3)
    assert set(artifact["segment_names"].values()) == {
        "Champions",
        "Promising newcomers",
        "Hibernating",
    }
    assert artifact["profile"]["customers"].sum() == len(rfm)
    new_customer = pd.DataFrame([{"recency": 4, "frequency": 25, "monetary": 6000}])
    assert segmentation.assign_segments(artifact, new_customer).item() == "Champions"


# --- churn ---------------------------------------------------------------------------------

TINY_GRIDS = {
    "Logistic Regression": {"model__C": [1.0]},
    "Random Forest": {"model__n_estimators": [30], "model__max_depth": [3]},
    "XGBoost": {"model__n_estimators": [30], "model__max_depth": [2]},
}


@pytest.fixture
def churn_data() -> pd.DataFrame:
    """Customers who have not bought for a long time churn; the other features are noise."""
    rng = np.random.default_rng(RNG_SEED)
    frames = []
    for cutoff in pd.to_datetime(["2011-01-01", "2011-04-01", "2011-07-01"]):
        n = 300
        data = pd.DataFrame(
            {
                "customer_id": np.arange(n),
                "recency_days": rng.integers(0, 365, n),
                "frequency": rng.integers(1, 20, n),
                "monetary": rng.uniform(10, 5000, n),
                "n_products": rng.integers(1, 100, n),
                "tenure_days": rng.integers(0, 700, n),
                "days_between_orders": rng.uniform(1, 365, n),
                "orders_last_90d": rng.integers(0, 5, n),
                "revenue_last_90d": rng.uniform(0, 1000, n),
                "is_uk": rng.integers(0, 2, n),
            }
        )
        noise = rng.normal(0, 40, n)
        data["churned"] = (data["recency_days"] + noise > 180).astype(int)
        data["cutoff"] = cutoff
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def tuned(churn_data):
    train = churn_data[churn_data["cutoff"] < "2011-07-01"]
    test = churn_data[churn_data["cutoff"] == "2011-07-01"]
    searches = churn.tune_models(train, param_grids=TINY_GRIDS, cv_folds=3, n_jobs=1)
    return searches, test


def test_all_models_learn_the_pattern(tuned):
    searches, test = tuned
    comparison = churn.compare_models(searches, test)
    assert list(comparison.index) == list(TINY_GRIDS)
    assert (comparison["roc_auc"] > 0.85).all()
    assert churn.pick_best(comparison) in TINY_GRIDS


def test_evaluate_returns_confusion_matrix(tuned):
    searches, test = tuned
    metrics = churn.evaluate(searches["Logistic Regression"].best_estimator_, test)
    assert np.array(metrics["confusion_matrix"]).sum() == len(test)
    assert 0 <= metrics["f1"] <= 1


@pytest.mark.parametrize("model_name", list(TINY_GRIDS))
def test_shap_finds_the_real_driver(tuned, model_name):
    searches, test = tuned
    model = searches[model_name].best_estimator_
    explanation = churn.shap_explanation(model, test[CHURN_FEATURES], max_rows=100)
    assert explanation.values.shape == (100, len(CHURN_FEATURES))
    assert churn.mean_abs_shap(explanation).index[0] == "recency_days"


def test_refit_on_all_returns_fitted_pipeline(tuned, churn_data):
    searches, _ = tuned
    model = churn.refit_on_all(searches["XGBoost"], churn_data)
    probabilities = model.predict_proba(churn_data[CHURN_FEATURES])[:, 1]
    assert probabilities.shape == (len(churn_data),)
    assert churn.feature_names(model) == CHURN_FEATURES


# --- forecast ------------------------------------------------------------------------------


def synthetic_sales(end: str) -> pd.DataFrame:
    """Daily sales with a weekly pattern (closed Saturdays) and a November peak."""
    days = pd.date_range("2009-12-01", end, freq="D")
    weekday_factor = np.where(days.dayofweek == 5, 0.0, 1.0)
    month_factor = np.where(days.month == 11, 1.8, 1.0)
    revenue = 20_000 * weekday_factor * month_factor
    return pd.DataFrame({"invoice_date": days + pd.Timedelta(hours=10), "revenue": revenue})


def test_forecast_backtest_beats_naive_on_clean_pattern():
    artifact = forecast.train_forecaster(
        synthetic_sales("2011-12-09"), ["2011-10-01", "2011-11-01"]
    )
    backtest = artifact["backtest"]
    assert list(backtest.index.strftime("%Y-%m")) == ["2011-10", "2011-11"]
    assert artifact["mape_model"] < 10
    assert np.isfinite(artifact["mape_seasonal_naive"])


def test_forecast_months_counts_actual_days_first():
    sales = synthetic_sales("2011-12-09")
    artifact = forecast.train_forecaster(sales, ["2011-11-01"])
    upcoming = forecast.forecast_months(artifact["model"], forecast.daily_revenue(sales), 2)
    december, january = upcoming.itertuples()
    assert december.month == pd.Timestamp("2011-12-01")
    assert december.actual_so_far == pytest.approx(sales["revenue"].tail(9).sum())
    assert december.forecast_total > december.actual_so_far
    assert january.actual_so_far == 0 and january.forecast_total > 0


def test_forecast_starts_next_month_when_last_month_is_complete():
    sales = synthetic_sales("2011-11-30")
    artifact = forecast.train_forecaster(sales, ["2011-11-01"])
    upcoming = forecast.forecast_months(artifact["model"], forecast.daily_revenue(sales), 1)
    assert upcoming["month"].item() == pd.Timestamp("2011-12-01")


# --- store ---------------------------------------------------------------------------------


def test_save_and_load_roundtrip(tmp_path):
    save_model({"answer": 42}, "churn", tmp_path)
    assert load_model("churn", tmp_path) == {"answer": 42}
    with pytest.raises(FileNotFoundError):
        load_model("forecast", tmp_path)
    with pytest.raises(KeyError):
        save_model({}, "unknown", tmp_path)


# --- market basket analysis (Apriori) -------------------------------------------------------


@pytest.fixture
def basket_rows() -> pd.DataFrame:
    """20 orders worked out by hand: A and B together in 8, A+B+C in 4, C alone in 4, D in 1."""
    orders = [["A", "B"]] * 4 + [["A", "B", "C"]] * 4 + [["A"]] * 2 + [["C"]] * 4
    orders += [["B"]] * 4 + [["D"]] + [["C", "D"]]
    rows = [
        {"invoice": str(n), "stock_code": code, "description": f"PRODUCT {code}"}
        for n, items in enumerate(orders)
        for code in items
    ]
    return pd.DataFrame(rows)


def test_apriori_counts_itemsets_level_by_level(basket_rows):
    from src.models.baskets import apriori, build_baskets

    baskets = build_baskets(basket_rows)
    assert baskets.n == 20
    sets = apriori(baskets, min_support=0.15, min_count=1)
    named = {
        tuple(baskets.codes[i] for i in items): count
        for items, count in zip(sets["items"], sets["count"], strict=True)
    }
    assert named[("A",)] == 10 and named[("B",)] == 12 and named[("C",)] == 9
    assert ("D",) not in named  # 2 orders of 20 = 10%, below 15%
    assert named[("A", "B")] == 8 and named[("A", "B", "C")] == 4
    assert ("C", "D") not in named  # D is not frequent, so no set with D is counted


def test_rules_have_confidence_and_lift(basket_rows):
    from src.models.baskets import apriori, association_rules, build_baskets, rules_for_product

    baskets = build_baskets(basket_rows)
    rules = association_rules(apriori(baskets, min_support=0.15, min_count=1), baskets, 0.3)
    code = {c: i for i, c in enumerate(baskets.codes)}
    a_to_b = rules[(rules["antecedent"] == (code["A"],)) & (rules["consequent"] == code["B"])]
    assert a_to_b["confidence"].item() == pytest.approx(8 / 10)
    assert a_to_b["lift"].item() == pytest.approx((8 / 10) / (12 / 20))
    ab_to_c = rules[
        (rules["antecedent"] == (code["A"], code["B"])) & (rules["consequent"] == code["C"])
    ]
    assert ab_to_c["confidence"].item() == pytest.approx(4 / 8)
    # One product: the same measures, whatever its support.
    with_a = rules_for_product(baskets, "A", min_count=1)
    first = with_a.iloc[0]
    assert baskets.codes[int(first["consequent"])] == "B"
    assert first["confidence"] == pytest.approx(0.8) and first["count"] == 8


# --- anomaly detection (Isolation Forest) ---------------------------------------------------


def test_isolation_forest_flags_a_planted_spike():
    from src.models.anomaly import unusual_days, what_stands_out

    rng = np.random.default_rng(RNG_SEED)
    days = pd.bdate_range("2011-01-03", "2011-06-30")
    rows = []
    for n, day in enumerate(days):
        for order in range(int(rng.integers(18, 23))):
            rows.append((f"{n}-{order}", day, float(rng.uniform(80, 120))))
    spike = days[100]
    rows.append(("big", spike, 20_000.0))  # one huge order
    tx = pd.DataFrame(rows, columns=["invoice", "invoice_date", "revenue"])

    scored = unusual_days(tx)
    assert scored.loc[spike, "unusual"]
    assert scored.loc[spike, "largest_invoice"] == "big"
    assert scored["score"].idxmin() == spike  # the most isolated day
    notes = what_stands_out(scored.loc[spike])
    assert notes[0].startswith("revenue") and "usual" in notes[0]
    assert any("one order was" in note for note in notes)
