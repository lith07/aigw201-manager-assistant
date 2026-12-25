"""Descriptive statistics of the cleaned sales lines, for the report's dataset overview.

    python -m src.pipeline.describe            # prints the tables as Markdown
    python -m src.pipeline.describe --figure   # also draws report/figures/00_dataset_overview.png

The tables describe data/processed/transactions.parquet, the lines the tools and models use.
The figure adds the raw file's size and missing values from the EDA (report/eda_summary.json).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

NUMERIC = {"quantity": "Quantity (units)", "price": "Price (£)", "revenue": "Revenue (£)"}
CATEGORIES = {
    "invoice": "Invoice",
    "stock_code": "StockCode",
    "description": "Description",
    "customer_id": "Customer ID",
    "country": "Country",
}


def numeric_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """count, mean, std, min, quartiles, max and skewness of each numeric column."""
    columns = lines[list(NUMERIC)]
    table = columns.describe().T
    table["skew"] = columns.skew()
    return table.rename(index=NUMERIC)


def category_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """For each text or ID column: filled lines, distinct values and the most common value."""
    rows = {}
    for column, label in CATEGORIES.items():
        values = lines[column].dropna()
        counts = values.value_counts()
        rows[label] = {
            "filled": len(values),
            "missing": len(lines) - len(values),
            "distinct": values.nunique(),
            "most_common": counts.index[0],
            "its_lines": int(counts.iloc[0]),
            "its_share": counts.iloc[0] / len(values),
        }
    return pd.DataFrame(rows).T


def order_and_customer_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """The same statistics one level up: per order (invoice) and per known customer."""
    orders = lines.groupby("invoice")
    customers = lines.dropna(subset=["customer_id"]).groupby("customer_id")
    levels = {
        "Lines per order": orders.size(),
        "Units per order": orders["quantity"].sum(),
        "Order value (£)": orders["revenue"].sum(),
        "Orders per customer": customers["invoice"].nunique(),
        "Spend per customer (£)": customers["revenue"].sum(),
    }
    summary = pd.DataFrame({name: values.describe() for name, values in levels.items()}).T
    summary["skew"] = [values.skew() for values in levels.values()]
    return summary


def _number(value: float) -> str:
    if abs(value) >= 100 or float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _stats_table(table: pd.DataFrame, first: str) -> str:
    header = f"| {first} | Count | Mean | Std | Min | 25% | Median | 75% | Max | Skew |"
    rows = [header, "|---|" + "---:|" * 9]
    for name, row in table.iterrows():
        cells = [f"{row['count']:,.0f}"]
        cells += [_number(row[key]) for key in ("mean", "std", "min", "25%", "50%", "75%", "max")]
        cells.append(f"{row['skew']:.1f}")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def markdown_tables(lines: pd.DataFrame) -> str:
    categories = category_summary(lines)
    category_rows = [
        "| Column | Filled lines | Missing | Distinct values | Most common value | Its lines |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for name, row in categories.iterrows():
        common = row["most_common"]
        common = f"{int(common)}" if name == "Customer ID" else str(common)
        category_rows.append(
            f"| {name} | {int(row['filled']):,} | {int(row['missing']):,} "
            f"| {int(row['distinct']):,} | {common} "
            f"| {int(row['its_lines']):,} ({row['its_share']:.1%}) |"
        )
    dates = lines["invoice_date"]
    return "\n\n".join([
        _stats_table(numeric_summary(lines), "Column"),
        "\n".join(category_rows),
        f"InvoiceDate: {dates.min():%d %b %Y %H:%M} to {dates.max():%d %b %Y %H:%M}, "
        f"{dates.dt.normalize().nunique():,} days with orders.",
        _stats_table(order_and_customer_summary(lines), "Level"),
    ])  # fmt: skip


# The raw file's columns: (name, type) in file order.
RAW_COLUMNS = [
    ("Invoice", "text"),
    ("StockCode", "text"),
    ("Description", "text"),
    ("Quantity", "whole number"),
    ("InvoiceDate", "date and time"),
    ("Price", "decimal, £"),
    ("Customer ID", "whole number"),
    ("Country", "text"),
]
# eda_summary.json names its missing-value checks like this.
MISSING_CHECKS = {"Description": "Missing Description", "Customer ID": "Missing Customer ID"}


def overview_figure(lines: pd.DataFrame, eda: dict, path: Path) -> Path:
    """The dataset at a glance: its size, and how complete each raw column is."""
    import matplotlib.pyplot as plt

    from src.viz import GRID, INK, INK_SOFT, PALETTE, apply_style, use_x_grid

    apply_style()
    raw_rows = eda["rows_raw"]
    first, last = (pd.Timestamp(day) for day in eda["period"])
    tiles = [  # (number, label, share of the figure's width)
        (f"{raw_rows:,}", "rows in the raw file", 0.17),
        (f"{len(RAW_COLUMNS)}", "columns", 0.10),
        ("25", f"months\n{first:%b %Y} to {last:%b %Y}", 0.16),
        (f"{lines['invoice'].nunique():,}", "orders", 0.15),
        (f"{lines['stock_code'].nunique():,}", "products", 0.14),
        (f"{lines['customer_id'].nunique():,}", "customers", 0.14),
        (f"{lines['country'].nunique()}", "countries", 0.14),
    ]
    fig = plt.figure(figsize=(9, 5.8))
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 3.6], hspace=0.3, left=0.255, right=0.99)
    top = fig.add_subplot(grid[0])
    top.axis("off")
    fig.text(0.01, top.get_position().y1 + 0.02, "Online Retail II at a glance",
             fontsize=12, fontweight="bold", color=INK)  # fmt: skip
    x = 0.01
    middle = top.get_position().y0 + top.get_position().height * 0.45
    for i, (number, label, share) in enumerate(tiles):
        fig.text(x, middle, number, fontsize=15, fontweight="bold", color=INK)
        fig.text(x, middle - 0.012, label, fontsize=8, color=INK_SOFT, va="top")
        if i == 3:
            note = f"these four are counted in the cleaned data ({len(lines):,} lines)"
            fig.text(x, middle - 0.045, note, fontsize=8, color=INK_SOFT, va="top", style="italic")
        x += share * 0.98

    ax = fig.add_subplot(grid[1])
    names = [f"{name}  ({kind})" for name, kind in RAW_COLUMNS][::-1]
    missing = [
        eda["data_quality"][MISSING_CHECKS[name]]["rows"] if name in MISSING_CHECKS else 0
        for name, _ in RAW_COLUMNS
    ][::-1]
    filled = [raw_rows - m for m in missing]
    ax.barh(names, filled, height=0.6, color=PALETTE[0], edgecolor="white", linewidth=2,
            label="Filled")  # fmt: skip
    ax.barh(names, missing, left=filled, height=0.6, color=PALETTE[1], edgecolor="white",
            linewidth=2, label="Missing")  # fmt: skip
    for y, gone in enumerate(missing):
        text = f"{gone:,} missing ({gone / raw_rows:.1%})" if gone else "complete"
        ax.text(raw_rows * 1.01, y, text, va="center", fontsize=9,
                color=INK if gone else INK_SOFT)  # fmt: skip
    ax.set_xlim(0, raw_rows * 1.27)
    ticks = [0, 250_000, 500_000, 750_000, 1_000_000]
    ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
    ax.set_xlabel("Rows in the raw file")
    ax.set_title("The 8 columns: filled and missing values", pad=8)
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.grid(color=GRID)
    use_x_grid(ax)
    ax.legend(loc="lower right", ncols=2, fontsize=9, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    import json

    from src.config import PROJECT_ROOT, get_settings

    settings = get_settings()
    lines = pd.read_parquet(settings.data_dir / "processed" / "transactions.parquet")
    print(markdown_tables(lines))
    if "--figure" in sys.argv[1:]:
        report = PROJECT_ROOT / "report"
        eda = json.loads((report / "eda_summary.json").read_text(encoding="utf-8"))
        print(overview_figure(lines, eda, report / "figures" / "00_dataset_overview.png"))
