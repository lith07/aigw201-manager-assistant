"""Customer segmentation: RFM -> log1p + StandardScaler -> KMeans.

KMeans groups customers whose (log-scaled) recency, frequency and spend are similar.
The number of clusters k is chosen with the elbow method and the silhouette score,
and each cluster gets a business name from where its centre sits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.pipeline.features import RFM_COLUMNS
from src.pipeline.transform import make_rfm_preprocessor

RANDOM_STATE = 42

# Names by quadrant, best first. "Recent" = bought more recently than average,
# "valuable" = orders more often and spends more than average.
SEGMENT_NAMES = {
    (True, True): ["Champions", "Loyal customers", "Potential loyalists"],
    (True, False): ["Promising newcomers", "New customers"],
    (False, True): ["At-risk big spenders", "At-risk customers"],
    (False, False): ["Hibernating", "Lost customers"],
}


def evaluate_k(rfm: pd.DataFrame, k_values=range(2, 9)) -> pd.DataFrame:
    """Inertia (for the elbow plot) and silhouette score for each candidate k."""
    features = make_rfm_preprocessor().fit_transform(rfm[RFM_COLUMNS])
    rows = []
    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(features)
        rows.append(
            {
                "k": k,
                "inertia": kmeans.inertia_,
                "silhouette": silhouette_score(features, kmeans.labels_),
            }
        )
    return pd.DataFrame(rows)


def pick_k(scores: pd.DataFrame, k_min: int = 3, k_max: int = 6) -> int:
    """Best silhouette among k values a manager can act on (3 to 6 segments)."""
    usable = scores[scores["k"].between(k_min, k_max)]
    return int(usable.loc[usable["silhouette"].idxmax(), "k"])


def build_segmentation_model(k: int) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_rfm_preprocessor()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)),
        ]
    )


def name_segments(model: Pipeline) -> dict[int, str]:
    """Name each cluster from its centre in the scaled space (0 = average customer)."""
    centres = pd.DataFrame(model.named_steps["kmeans"].cluster_centers_, columns=RFM_COLUMNS)
    centres["value"] = centres[["frequency", "monetary"]].mean(axis=1)
    centres["recent"] = centres["recency"] < 0  # lower recency = bought more recently
    centres["valuable"] = centres["value"] > 0

    names: dict[int, str] = {}
    for (recent, valuable), group in centres.groupby(["recent", "valuable"]):
        options = SEGMENT_NAMES[(bool(recent), bool(valuable))]
        ranked = group.sort_values("value", ascending=False).index
        for position, cluster in enumerate(ranked):
            name = options[position] if position < len(options) else f"{options[-1]} {position}"
            names[int(cluster)] = name
    return dict(sorted(names.items()))


def profile_segments(rfm: pd.DataFrame, labels: np.ndarray, names: dict[int, str]) -> pd.DataFrame:
    """Size, typical RFM values and revenue share of each segment."""
    data = rfm.assign(segment=[names[int(label)] for label in labels])
    profile = data.groupby("segment").agg(
        customers=("recency", "size"),
        median_recency_days=("recency", "median"),
        median_orders=("frequency", "median"),
        median_spend=("monetary", "median"),
        total_revenue=("monetary", "sum"),
    )
    profile["share_of_customers"] = profile["customers"] / profile["customers"].sum()
    profile["share_of_revenue"] = profile["total_revenue"] / profile["total_revenue"].sum()
    return profile.sort_values("median_spend", ascending=False)


def train_segmentation(rfm: pd.DataFrame, k: int) -> dict:
    """Fit KMeans with k clusters and return the artefact saved to models/segmentation.joblib."""
    model = build_segmentation_model(k).fit(rfm[RFM_COLUMNS])
    labels = model.named_steps["kmeans"].labels_
    names = name_segments(model)
    scaled = model.named_steps["prep"].transform(rfm[RFM_COLUMNS])
    return {
        "model": model,
        "segment_names": names,
        "k": k,
        "silhouette": float(silhouette_score(scaled, labels)),
        "profile": profile_segments(rfm, labels, names),
    }


def assign_segments(artifact: dict, rfm: pd.DataFrame) -> pd.Series:
    """Segment name for each customer row in `rfm`."""
    clusters = artifact["model"].predict(rfm[RFM_COLUMNS])
    return pd.Series(
        [artifact["segment_names"][int(c)] for c in clusters], index=rfm.index, name="segment"
    )
