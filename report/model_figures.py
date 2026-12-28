"""Figures 20 and 21 of the report: the two ML methods that run inside the app, on the real data.

    python report/model_figures.py

Figure 20 shows the products bought together (Apriori and association rules, last 12 months)
and figure 21 the trading days the Isolation Forest flags. Both read the same data store as
the chatbot's tools, so the figures show exactly what the tools return. Needs data/processed/
and models/ (see the README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tools.store import DataStore  # noqa: E402
from src.viz import AXIS, INK_SOFT, PALETTE, apply_style, save_fig, use_x_grid  # noqa: E402

FIGURES = ROOT / "report" / "figures"


def short(name: str, size: int = 34) -> str:
    """A product name in title case, cut to fit a chart label."""
    name = " ".join(name.split()).title()
    return name if len(name) <= size else name[: size - 1].rstrip() + "…"


def bought_together_figure(store: DataStore, top_n: int = 10) -> Path:
    """The pairs in the most orders, with the confidence and lift of each rule."""
    baskets, rules = store.basket_rules(store.period("last_12_months"))
    pairs = rules[rules["antecedent"].map(len) == 1].copy()
    pairs["pair"] = pairs.apply(
        lambda r: tuple(sorted((r["antecedent"][0], r["consequent"]))), axis=1
    )
    # One row per pair: the direction with the higher confidence.
    pairs = pairs.sort_values("confidence", ascending=False).drop_duplicates("pair")
    pairs = pairs.nlargest(top_n, "count").iloc[::-1]
    names = baskets.names
    labels = [
        f"{short(names[baskets.codes[r.antecedent[0]]])}  →  "
        f"{short(names[baskets.codes[r.consequent]])}"
        for r in pairs.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(labels, pairs["count"], color=PALETTE[0], height=0.62)
    for bar, row in zip(bars, pairs.itertuples(), strict=True):
        ax.text(
            bar.get_width() + 8,
            bar.get_y() + bar.get_height() / 2,
            f"{row.count:,} orders · {100 * row.confidence:.0f}% · lift {row.lift:.1f}",
            va="center",
            fontsize=8.5,
            color=INK_SOFT,
        )
    use_x_grid(ax)
    ax.set_xlim(0, pairs["count"].max() * 1.55)
    ax.set_xlabel("Orders that hold both products (last 12 months)")
    ax.tick_params(axis="y", labelsize=8.5, length=0)
    ax.set_title(
        f"Products most often bought together ({baskets.n:,} orders, Dec 2010 to Nov 2011)"
    )
    return save_fig(fig, FIGURES, "20_bought_together", show=False)


def unusual_days_figure(store: DataStore, labels: int = 6) -> Path:
    """Each day's revenue divided by the usual revenue for that weekday, with the flagged days.

    The ratio is the model's main feature, so busy and quiet days stand out whatever the
    season. The most unusual flagged days are labelled, at most one per 40 days."""
    days = store.unusual_days
    ratio = days["revenue"] / days["usual_revenue"]
    flagged = days[days["unusual"]]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(1, color=AXIS, linewidth=1.2, zorder=1)
    ax.scatter(
        days.index,
        ratio,
        s=9,
        color=PALETTE[0],
        alpha=0.55,
        linewidth=0,
        label=f"Trading day ({len(days)} days with a baseline)",
    )
    ax.scatter(
        flagged.index,
        ratio[flagged.index],
        s=48,
        color=PALETTE[1],
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label=f"Flagged by the Isolation Forest ({len(flagged)} days)",
    )
    shown: list[pd.Timestamp] = []
    for date in flagged.sort_values("score").index:
        if len(shown) == labels:
            break
        if any(abs((date - other).days) < 40 for other in shown):
            continue
        shown.append(date)
        value = ratio[date]
        ax.annotate(
            f"{date:%d %b %Y}: {value:.1f}x",
            (date, value),
            xytext=(0, 9 if value >= 1 else -11),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 1 else "top",
            fontsize=8,
            color=INK_SOFT,
        )
    ax.set_yscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 4]
    ax.set_yticks(ticks, [f"{t:g}x" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.06, 7)
    ax.set_xlim(days.index.min() - pd.Timedelta(days=8), days.index.max() + pd.Timedelta(days=8))
    ax.set_ylabel("Revenue ÷ usual revenue for that weekday")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Unusual trading days, January 2010 to December 2011")
    return save_fig(fig, FIGURES, "21_unusual_days", show=False)


def main() -> None:
    apply_style()
    store = DataStore.load()
    print(bought_together_figure(store))
    print(unusual_days_figure(store))


if __name__ == "__main__":
    main()
