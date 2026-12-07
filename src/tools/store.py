"""Loads the cleaned data and the trained models once and shares them between the tools.

The first tool call takes a few seconds (reading about 1 million rows and scoring every
customer); later calls reuse what is cached here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import pandas as pd

from src.config import get_settings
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
