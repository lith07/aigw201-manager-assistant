"""Smoke tests: the environment is installed correctly and the project skeleton imports."""

import importlib

import pytest

from src.config import PROJECT_ROOT, get_settings

REQUIRED_PACKAGES = [
    "pandas",
    "numpy",
    "sklearn",
    "xgboost",
    "shap",
    "joblib",
    "openpyxl",
    "pyarrow",
    "matplotlib",
    "seaborn",
    "plotly",
    "langchain_core",
    "langchain_ollama",
    "langgraph",
    "langgraph.checkpoint.sqlite",
    "streamlit",
    "dotenv",
]


@pytest.mark.parametrize("package", REQUIRED_PACKAGES)
def test_required_package_imports(package):
    importlib.import_module(package)


@pytest.mark.parametrize("module", ["src.pipeline", "src.tools", "src.agent"])
def test_project_packages_import(module):
    importlib.import_module(module)


def test_settings_have_sensible_values():
    settings = get_settings()
    assert settings.ollama_base_url.startswith(("http://", "https://"))
    assert not settings.ollama_base_url.endswith("/")
    assert settings.ollama_model
    for path in (settings.data_dir, settings.models_dir, settings.memory_db_path):
        assert path.is_absolute()
    assert PROJECT_ROOT.joinpath("src").is_dir()
