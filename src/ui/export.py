"""Tables to files the manager opens in Excel: CSV for one table, a workbook for several.

Plain functions without Streamlit, so they are tested without a browser.
"""

from __future__ import annotations

import io
import re

import pandas as pd

from src.agent.graph import Turn
from src.ui.results import TOOL_TITLES, result_table

EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MAX_SHEET_NAME = 31  # Excel's limit


def to_csv(table: pd.DataFrame) -> bytes:
    """UTF-8 with a byte order mark, so Excel shows £ and accents correctly."""
    return table.to_csv(index=False).encode("utf-8-sig")


def sheet_name(title: str, taken: set[str]) -> str:
    """A unique, valid Excel sheet name (no []:*?/\\, at most 31 characters)."""
    base = re.sub(r"[\[\]:*?/\\]", " ", title).strip()[:MAX_SHEET_NAME] or "Sheet"
    name, number = base, 2
    while name.lower() in {t.lower() for t in taken}:
        suffix = f" ({number})"
        name, number = base[: MAX_SHEET_NAME - len(suffix)] + suffix, number + 1
    taken.add(name)
    return name


def to_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    """One sheet per table, with the header row frozen and columns wide enough to read."""
    buffer = io.BytesIO()
    taken: set[str] = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for title, table in sheets.items():
            name = sheet_name(title, taken)
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            for cells in sheet.columns:
                longest = max(
                    len(str(cell.value)) if cell.value is not None else 0 for cell in cells
                )
                sheet.column_dimensions[cells[0].column_letter].width = min(
                    60, max(10, longest + 2)
                )
    return buffer.getvalue()


def conversation_tables(turns: list[tuple[str, Turn]]) -> dict[str, pd.DataFrame]:
    """Every table behind a conversation's answers, named by question number and tool."""
    sheets: dict[str, pd.DataFrame] = {}
    for number, (_, turn) in enumerate(turns, start=1):
        for step in turn.steps:
            table = result_table(step.name, step.result)
            if table is not None:
                title = f"{number} " + TOOL_TITLES.get(step.name, step.name).split(" (")[0]
                key, copy = title, 2
                while key in sheets:  # the same tool twice in one answer
                    key, copy = f"{title} {copy}", copy + 1
                sheets[key] = table
    return sheets
