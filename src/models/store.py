"""Save and load trained models (.joblib files in the models/ folder)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.config import get_settings

MODEL_FILES = {
    "segmentation": "segmentation.joblib",
    "churn": "churn_model.joblib",
    "forecast": "forecast_model.joblib",
}


def model_path(name: str, models_dir: Path | None = None) -> Path:
    if name not in MODEL_FILES:
        raise KeyError(f"Unknown model {name!r}; expected one of {sorted(MODEL_FILES)}")
    return (models_dir or get_settings().models_dir) / MODEL_FILES[name]


def save_model(artifact: Any, name: str, models_dir: Path | None = None) -> Path:
    """Save a model artefact (a dict holding the fitted pipeline plus its metadata)."""
    path = model_path(name, models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    return path


def load_model(name: str, models_dir: Path | None = None) -> Any:
    path = model_path(name, models_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it with notebooks/02_train_models.ipynb.")
    return joblib.load(path)
