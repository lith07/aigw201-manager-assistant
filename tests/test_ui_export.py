"""Tests for src/ui/export.py: the CSV and Excel files behind the download buttons."""

import io

import pandas as pd

from src.agent.graph import ToolStep, Turn
from src.ui.export import conversation_tables, sheet_name, to_csv, to_excel

TABLE = pd.DataFrame({"Product": ["CAKESTAND £", "HEART"], "Revenue (£)": [12.75, 2.55]})


def test_csv_keeps_the_pound_sign_for_excel():
    data = to_csv(TABLE)
    assert data.startswith(b"\xef\xbb\xbf")  # the byte order mark Excel looks for
    assert pd.read_csv(io.BytesIO(data), encoding="utf-8-sig").equals(TABLE)


def test_sheet_names_are_valid_and_unique():
    taken: set[str] = set()
    assert sheet_name("Sales: Nov/Dec [2011]?", taken) == "Sales  Nov Dec  2011"
    long = "A very long title that Excel would refuse as a sheet name"
    first, second = sheet_name(long, taken), sheet_name(long, taken)
    assert len(first) == len(second) == 31 and first != second and second.endswith("(2)")
    assert sheet_name("sales  nov dec  2011", taken) == "sales  nov dec  2011 (2)"  # any case


def test_workbook_has_one_sheet_per_table():
    data = to_excel({"Top products": TABLE, "Top products ": TABLE.head(1)})
    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
    assert list(sheets) == ["Top products", "Top products (2)"]
    assert sheets["Top products"].equals(TABLE)


def test_a_conversation_exports_every_table_once():
    step = ToolStep(
        "top_performers",
        {"category": "product"},
        {"items": [{"rank": 1, "product": "HEART", "revenue_gbp": 2.55}]},
    )
    failed = ToolStep("sales_summary", {}, {"error": "Unknown country"})
    turns = [("Best products?", Turn("HEART.", [step, step])), ("And?", Turn("Hi", [failed]))]
    sheets = conversation_tables(turns)
    assert list(sheets) == ["1 Top performers", "1 Top performers 2"]
    assert sheets["1 Top performers"]["Product"].tolist() == ["HEART"]
