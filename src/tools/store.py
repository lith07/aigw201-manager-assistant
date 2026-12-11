"""Loads the cleaned data and the trained models once and shares them between the tools.

The first tool call takes a few seconds (reading about 1 million rows and scoring every
customer); later calls reuse what is cached here.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import pandas as pd

from src.config import get_settings
from src.models import anomaly
from src.models import baskets as basket_model
from src.models import churn as churn_model
from src.models import forecast as forecast_model
from src.models.segmentation import assign_segments
from src.models.store import load_model
from src.pipeline.features import CHURN_FEATURES, build_churn_features, build_rfm, reference_date
from src.tools.common import ToolInputError, is_blank, match_name
from src.tools.periods import Period, parse_period

# Keys are lower case with spaces and punctuation removed (see common.match_name).
COUNTRY_ALIASES = {
    "uk": "United Kingdom",
    "gb": "United Kingdom",
    "britain": "United Kingdom",
    "greatbritain": "United Kingdom",
    "england": "United Kingdom",
    "us": "United States",
    "usa": "United States",
    "america": "United States",
    "unitedstatesofamerica": "United States",
    "holland": "Netherlands",
    "thenetherlands": "Netherlands",
    "eire": "Ireland",
    "republicofireland": "Ireland",
}


@dataclass
class DataStore:
    """Cleaned transactions plus the three trained model artefacts (dicts from models/*.joblib)."""

    transactions: pd.DataFrame
    segmentation: dict
    churn: dict
    forecast: dict
    _baskets: dict = field(default_factory=dict, repr=False)  # period dates -> mined rules

    def __post_init__(self) -> None:
        dates = self.transactions["invoice_date"]
        self.today = dates.max().normalize()  # last day in the data = "today" for the assistant
        self.data_start = dates.min().normalize()
        self.snapshot = reference_date(self.transactions)  # the day after "today"
        self.countries = sorted(self.transactions["country"].dropna().unique())

    @classmethod
    def load(cls) -> DataStore:
        settings = get_settings()
        path = settings.data_dir / "processed" / "transactions.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run `python -m src.pipeline.run`, or extract "
                "aigw201_outputs.zip from the Kaggle training notebook into the project."
            )
        return cls(
            transactions=pd.read_parquet(path),
            segmentation=load_model("segmentation", settings.models_dir),
            churn=load_model("churn", settings.models_dir),
            forecast=load_model("forecast", settings.models_dir),
        )

    # --- arguments the LLM sends --------------------------------------------------------

    def period(self, text: str | None) -> Period:
        return parse_period(text, self.today, self.data_start)

    def country(self, name: str | None) -> str | None:
        """The country's name as written in the data, or None for "all countries"."""
        if is_blank(name):
            return None
        return match_name(name, self.countries, "country", COUNTRY_ALIASES)

    def segment(self, name: str | None) -> str | None:
        if is_blank(name):
            return None
        return match_name(name, self.segment_names, "segment")

    def product(self, text: str | None) -> str:
        """The stock code of a product named by its code or by words of its description.

        Several matches: the most ordered one (the others are in `product_matches`)."""
        if is_blank(text):
            raise ToolInputError("Name a product, e.g. 'WHITE HANGING HEART T-LIGHT HOLDER'.")
        matches = self.product_matches(text)
        if matches:
            return matches[0]
        names = self.products["product"].head(2000).tolist()
        close = difflib.get_close_matches(str(text).upper(), names, n=3, cutoff=0.5)
        hint = f" Did you mean: {'; '.join(close)}?" if close else ""
        raise ToolInputError(
            f"No product matches '{text}'.{hint} Use words from the product name, or its "
            "stock code from a tool result."
        )

    def product_matches(self, text: str) -> list[str]:
        """Stock codes whose description holds every word of `text`, most ordered first."""
        products = self.products
        code = str(text).strip().upper()
        if code in products.index:
            return [code]
        names = products["product"].str.lower()
        words = re.findall(r"[a-z0-9]+", str(text).lower())
        for variant in (words, [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]):
            mask = pd.Series(bool(variant), index=products.index)
            for word in variant:
                mask &= names.str.contains(word, regex=False)
            if mask.any():
                return products.index[mask].tolist()
        return []

    def select(self, period: Period, country: str | None = None) -> pd.DataFrame:
        rows = self.transactions
        mask = period.contains(rows["invoice_date"])
        if country:
            mask &= rows["country"] == country
        return rows[mask]

    # --- results cached after the first use ---------------------------------------------

    @cached_property
    def segment_names(self) -> list[str]:
        return list(dict.fromkeys(self.segmentation["segment_names"].values()))

    @cached_property
    def customers(self) -> pd.DataFrame:
        """One row per known customer: all-time RFM, main country and segment."""
        rfm = build_rfm(self.transactions, self.snapshot)
        rfm.index = rfm.index.astype("int64")
        return rfm.assign(segment=assign_segments(self.segmentation, rfm))

    @cached_property
    def churn_scores(self) -> pd.DataFrame:
        """Churn probability for every customer who bought in the last 365 days."""
        features = build_churn_features(
            self.transactions, self.snapshot, self.churn.get("lookback_days", 365)
        )
        features.index = features.index.astype("int64")
        model = self.churn["model"]
        scores = features.assign(
            churn_probability=model.predict_proba(features[CHURN_FEATURES])[:, 1],
            segment=self.customers["segment"].reindex(features.index),
        )
        return scores

    @cached_property
    def churn_explainer(self):
        return churn_model.make_explainer(self.churn["model"], self.churn_scores)

    @cached_property
    def daily_revenue(self) -> pd.Series:
        return forecast_model.daily_revenue(self.transactions)

    @cached_property
    def products(self) -> pd.DataFrame:
        """One row per stock code: its name and how many orders had it, most ordered first."""
        groups = self.transactions.groupby("stock_code")
        table = pd.DataFrame(
            {"product": groups["description"].first(), "orders": groups["invoice"].nunique()}
        )
        return table.sort_values("orders", ascending=False)

    @cached_property
    def unusual_days(self) -> pd.DataFrame:
        """Every trading day scored by the anomaly model (src/models/anomaly.py)."""
        return anomaly.unusual_days(self.transactions)

    def basket_rules(self, period: Period) -> tuple[basket_model.Baskets, pd.DataFrame]:
        """Orders as baskets and the association rules mined from them (cached per period)."""
        key = f"{period.start:%Y-%m-%d}:{period.end:%Y-%m-%d}"
        if key not in self._baskets:
            baskets = basket_model.build_baskets(self.select(period))
            itemsets = basket_model.apriori(baskets)
            rules = basket_model.association_rules(itemsets, baskets)
            self._baskets[key] = (baskets, rules)
        return self._baskets[key]

    def customer_ids(self, ids: list[int]) -> tuple[list[int], list[int]]:
        """Split requested IDs into known and unknown customers."""
        if len(ids) > 50:
            raise ToolInputError("Ask about at most 50 customers at a time.")
        known = [i for i in dict.fromkeys(ids) if i in self.customers.index]
        unknown = [i for i in dict.fromkeys(ids) if i not in self.customers.index]
        if not known:
            # Usually IDs the model made up before it had a tool result: tell it where to
            # find real ones, so it can call again with them.
            raise ToolInputError(
                f"None of these customer IDs exist: {unknown}. Use the customer_id values "
                "from a tool result, for example top_performers(category='customer')."
            )
        return known, unknown


@lru_cache(maxsize=1)
def get_store() -> DataStore:
    """The shared store used by the tools (loaded on first use)."""
    return DataStore.load()
