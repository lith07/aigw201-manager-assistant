"""The app's look: colours, the page CSS, the chart style and small HTML building blocks.

A calm dashboard style: near-black ink on white (or white on near-black in the dark theme), thin
grey lines, large round corners, big numbers with small green or red changes, and a few soft
accent colours for charts and icons. The Streamlit theme (colours, font, radius) is in
.streamlit/config.toml; this module adds what the theme cannot set.

The HTML blocks use the page's own text colour (`currentColor`) and see-through greys, so the
same HTML reads well in the light and the dark theme. Plain strings and functions without
Streamlit, so they are tested without a browser.
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass
from functools import cache

import altair as alt

from src.config import PROJECT_ROOT

# 3D icons from 3dicons (CC0 licence), see assets/3d/README.md.
ICONS_3D = PROJECT_ROOT / "assets" / "3d"

# --- colours ---------------------------------------------------------------------------------

INDIGO = "#5c74f0"
SKY = "#8ec9db"
CORAL = "#ec7162"
HONEY = "#f5b94a"
GREEN = "#2f9565"
VIOLET = "#a58bf5"
PINK = "#e98fb5"
GREY = "#8a8a8a"  # axis labels and secondary marks, readable on white and on near-black
ACCENTS = [INDIGO, SKY, CORAL, HONEY, GREEN, VIOLET, PINK, GREY]  # = chartCategoricalColors

UP, DOWN = "#2f9565", "#e0604f"  # a change for the better or the worse (text on both themes)

# One colour per customer segment, the same on every chart, table and icon.
SEGMENT_COLOURS = {
    "Champions": INDIGO,
    "At-risk big spenders": CORAL,
    "Promising newcomers": SKY,
    "Hibernating": HONEY,
}


def segment_colour(segment: str | None) -> str:
    return SEGMENT_COLOURS.get(segment or "", GREY)


# --- the page CSS ----------------------------------------------------------------------------
# Streamlit names its parts with data-testid attributes; containers created with key="card-..."
# get the class "st-key-card-...", which is how the cards below are styled.

STYLE = """
<style>
/* Page width and spacing. */
[data-testid="stMainBlockContainer"] {
    max-width: 82rem; padding: 3rem 2.75rem 4rem;
}
[data-testid="stBottomBlockContainer"] { max-width: 56rem; padding-left: 2.75rem;
    padding-right: 2.75rem; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { letter-spacing: -0.02em; }

/* Sidebar: logo with the app's name, then the pages as soft pills. */
[data-testid="stSidebarHeader"] { padding-top: 1.5rem; }
[data-testid="stSidebarHeader"] [data-testid="stLogo"] { height: 2.25rem; }
[data-testid="stSidebarHeader"] > div:first-child::after {
    content: "Retail Assistant"; font-weight: 700; font-size: 1.05rem;
    letter-spacing: -0.01em; margin-left: 0.65rem; white-space: nowrap;
}
[data-testid="stSidebarHeader"] > div:first-child { display: flex; align-items: center; }
[data-testid="stSidebarNav"] { padding-top: 0.5rem; }
[data-testid="stSidebarNavLink"] {
    border-radius: 0.75rem; padding: 0.55rem 0.75rem; margin: 0.1rem 0;
}
[data-testid="stSidebarNavLink"] span { font-weight: 500; opacity: 0.62; }
[data-testid="stSidebarNavLink"][aria-current="page"] span { opacity: 1; font-weight: 600; }
[data-testid="stSidebarNavLink"]:hover span { opacity: 1; }
[data-testid="stSidebarNavSeparator"] { display: none; }

/* Cards: rounded, thin border, roomy. */
[class*="st-key-card-"] {
    border-radius: 1.5rem !important; padding: 1.35rem 1.5rem !important;
}
[class*="st-key-card-"] h3 { font-size: 1.05rem; font-weight: 600; padding: 0; }

/* Page header: title on the left, round icon buttons on the right. */
.st-key-page-header { margin-bottom: 0.75rem; }
.st-key-page-header h1 { font-size: 2rem; line-height: 1.2; padding: 0 0 0.15rem; }
.st-key-page-header [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-page-header [data-testid="stCaptionContainer"] { margin-top: 0.1rem; }
.st-key-page-header button[kind="tertiary"],
.st-key-page-header [data-testid="stPopoverButton"] {
    width: 2.6rem; height: 2.6rem; min-height: 2.6rem; padding: 0; border-radius: 0.85rem;
    justify-content: center; border: none; background: transparent;
}
.st-key-page-header button[kind="tertiary"]:hover,
.st-key-page-header [data-testid="stPopoverButton"]:hover { background: rgba(127, 127, 127, 0.12); }
.st-key-page-header [data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }
.st-key-page-header button [data-testid="stIconMaterial"] { font-size: 1.4rem; }
.st-key-header-brief button {
    height: 2.6rem; min-height: 2.6rem; padding: 0 1.05rem; border-radius: 999px; border: none;
    margin-right: 0.35rem; font-weight: 600; white-space: nowrap;
}
.st-key-alerts button { position: relative; }
.st-key-alerts button::after {
    content: ""; position: absolute; top: 0.6rem; right: 0.65rem; width: 0.45rem;
    height: 0.45rem; border-radius: 50%; background: #ec7162;
}
.st-key-page-header .st-key-avatar button {
    width: 2.5rem; height: 2.5rem; min-height: 2.5rem; padding: 0; border-radius: 50% !important;
    border: 2px solid rgba(127, 127, 127, 0.25) !important; color: #fff !important;
    background: linear-gradient(135deg, #8ec9db 0%, #5c74f0 100%) !important;
    font-weight: 700; justify-content: center;
}
.st-key-avatar button:hover { filter: brightness(1.06); }

/* Segmented controls and pills: black (or indigo) selected pill on a quiet track. */
[data-testid="stButtonGroup"] button { border-radius: 0.7rem !important; }

/* A thin line between a chart and the numbers under it. */
.rule { border-top: 1px solid rgba(127, 127, 127, 0.2); margin: 0.4rem 0 1rem; }

/* Big numbers with a small coloured change, as in the KPI strip. */
.kpis { display: flex; gap: 1rem; flex-wrap: wrap; }
.kpi { flex: 1 1 10rem; min-width: 9rem; }
.kpi .label { display: flex; align-items: center; gap: 0.5rem; font-weight: 500; }
.kpi .dot { width: 0.8rem; height: 0.8rem; border-radius: 0.25rem; flex: none; }
.kpi .value { font-size: 2.6rem; font-weight: 650; letter-spacing: -0.03em; line-height: 1.15;
    margin-top: 0.35rem; display: flex; align-items: flex-start; gap: 0.45rem; }
.kpi .note { font-size: 0.8rem; opacity: 0.62; margin-top: 0.15rem; }
.delta { font-size: 0.78rem; font-weight: 600; letter-spacing: 0; margin-top: 0.55rem;
    white-space: nowrap; }
.delta.up { color: #2f9565; } .delta.down { color: #e0604f; } .delta.flat { opacity: 0.6; }

/* Legends next to a chart. */
.legend { display: flex; flex-direction: column; gap: 0.55rem; }
.legend.row { flex-direction: row; flex-wrap: wrap; gap: 1rem; }
.legend .item { display: flex; align-items: center; gap: 0.5rem; font-weight: 500;
    font-size: 0.9rem; }
.legend .dot { width: 0.8rem; height: 0.8rem; border-radius: 0.25rem; flex: none; }
.legend .muted { opacity: 0.62; font-weight: 400; }
.big-share { font-size: 2.7rem; font-weight: 650; letter-spacing: -0.03em; line-height: 1; }
.big-share-label { opacity: 0.62; font-size: 0.82rem; margin: 0.35rem 0 0.75rem; }
.st-key-card-segments .legend .item { font-size: 0.84rem; }

/* People tables: an icon tile, a name with a line under it, numbers and a risk bar. */
.people { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.people th { text-align: left; font-weight: 500; opacity: 0.55; font-size: 0.8rem;
    padding: 0 0.75rem 0.85rem 0; border-bottom: 1px solid rgba(127, 127, 127, 0.18); }
.people td { padding: 0.85rem 0.75rem 0.85rem 0; vertical-align: middle;
    border-bottom: 1px solid rgba(127, 127, 127, 0.14); }
.people tr:last-child td { border-bottom: none; }
.people .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.who { display: flex; align-items: center; gap: 0.85rem; }
.who .name { font-weight: 600; }
.people .name a { color: inherit; text-decoration: none; }
.people .name a:hover { text-decoration: underline; }
.who .sub, .people .sub { opacity: 0.6; font-size: 0.8rem; margin-top: 0.1rem; }
.people .reason { opacity: 0.75; font-size: 0.82rem; }
.tile { width: 2.6rem; height: 2.6rem; border-radius: 0.8rem; display: flex; flex: none;
    align-items: center; justify-content: center; color: #fff; font-weight: 700;
    font-size: 0.85rem; letter-spacing: 0.02em; }
.risk { display: flex; align-items: center; gap: 0.6rem; min-width: 9rem; }
.risk .track { flex: 1; height: 1.15rem; border-radius: 0.3rem; overflow: hidden;
    background: rgba(127, 127, 127, 0.12); }
.risk .fill { height: 100%; border-radius: 0.3rem;
    background-image: repeating-linear-gradient(90deg, rgba(0, 0, 0, 0.55) 0 1.5px,
        transparent 1.5px 7px);
    background-size: 7px 100%; background-position: 4px 0; background-repeat: repeat-x; }
.risk .pct { width: 2.6rem; text-align: right; font-weight: 600;
    font-variant-numeric: tabular-nums; }

/* Chat: one readable column; the assistant's icon as an indigo tile; the user's questions as
   soft bubbles on the right, without an icon. */
[data-testid="stChatMessage"], [class*="st-key-next-"], .st-key-chat-column {
    max-width: 52rem; margin-left: auto !important; margin-right: auto !important; width: 100%;
}
[data-testid="stChatMessageAvatarCustom"] {
    background: #5c74f0; color: #fff; border-radius: 0.7rem;
}
/* The assistant's 3D avatar: the picture itself, without a tile behind it. */
[data-testid="stChatMessage"] img[alt="assistant avatar"] {
    background: transparent; border-radius: 0; object-fit: contain;
}
.icon3d { display: block; filter: drop-shadow(0 2px 3px rgba(0, 0, 0, 0.12)); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: transparent; justify-content: flex-end; padding-right: 0;
}
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stChatMessageContent"] {
    flex: 0 1 auto; max-width: 80%; background: rgba(127, 127, 127, 0.1);
    padding: 0.65rem 1.05rem; border-radius: 1.2rem 0.4rem 1.2rem 1.2rem;
}
[data-testid="stChatInput"] { border-radius: 1.25rem; }
[data-testid="stChatInput"] > div { border-radius: 1.25rem; }

/* The empty conversation: a narrower column in the middle. */
.st-key-start-body { max-width: 46rem; margin: 0 auto; }
.st-key-start-body h1 { font-size: 2.6rem; padding-bottom: 0.25rem; }

/* Suggestions as soft chips. */
.st-key-starter [data-testid="stButtonGroup"] button,
[class*="st-key-next-"] button {
    border-radius: 999px !important; padding: 0.35rem 0.95rem;
}

/* The saved conversations in the sidebar: a thin guide line, one line each, cut with "...". */
.st-key-conversation-list { border-left: 1px solid rgba(127, 127, 127, 0.25);
    margin-left: 1.05rem; padding-left: 0.5rem; }
[class*="st-key-open-"] button {
    justify-content: flex-start; padding: 0.3rem 0.7rem; min-height: 2.1rem;
}
[class*="st-key-open-"] button:hover { background: rgba(127, 127, 127, 0.1); }
[class*="st-key-open-"] button > div, [class*="st-key-open-"] button > div > span {
    justify-content: flex-start; min-width: 0;
}
[class*="st-key-open-"] button p {
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left;
    font-size: 0.88rem;
}
.st-key-conversation-menu button { padding: 0.25rem 0.5rem; }

/* The model status at the bottom of the sidebar. */
.model-chip { display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.8rem;
    padding: 0.3rem 0.7rem; border-radius: 999px; background: rgba(127, 127, 127, 0.1); }
.model-chip i { width: 0.5rem; height: 0.5rem; border-radius: 50%; display: inline-block; }

/* While an answer is written: three moving dots, a shop word and a clock (views/chat.py). */
.thinking { display: flex; align-items: center; gap: 0.6rem; line-height: 1.6; }
.thinking .dots { display: inline-flex; gap: 0.2rem; }
.thinking .dots i {
    width: 0.35rem; height: 0.35rem; border-radius: 50%; background: #5c74f0;
    animation: thinking-dot 1.2s ease-in-out infinite;
}
.thinking .dots i:nth-child(2) { animation-delay: 0.15s; }
.thinking .dots i:nth-child(3) { animation-delay: 0.3s; }
.thinking .word { animation: thinking-word 2.4s ease-in-out infinite; }
.thinking .clock { opacity: 0.55; font-size: 0.9em; font-variant-numeric: tabular-nums; }
@keyframes thinking-dot {
    0%, 80%, 100% { opacity: 0.3; transform: translateY(0); }
    40% { opacity: 1; transform: translateY(-0.2rem); }
}
@keyframes thinking-word { 0%, 100% { opacity: 0.6; } 50% { opacity: 1; } }
@media (prefers-reduced-motion: reduce) {
    .thinking .dots i, .thinking .word { animation: none; opacity: 1; }
}

/* Small icon actions under an answer: copy (plain HTML) next to Streamlit's buttons. */
.copy-answer {
    border: none; background: transparent; color: inherit; opacity: 0.65; cursor: pointer;
    padding: 0.2rem 0.35rem; border-radius: 0.5rem; line-height: 1;
}
.copy-answer:hover { opacity: 1; background: rgba(127, 127, 127, 0.15); }
.copy-answer span { font-family: "Material Symbols Rounded"; font-size: 1.15rem; }
.copy-answer.done span::after { content: " Copied"; font-family: Inter, sans-serif;
    font-size: 0.8rem; }

/* Small screens: less padding, smaller numbers. */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 3rem; }
    .kpi .value { font-size: 2rem; }
}
</style>
"""


# --- charts ----------------------------------------------------------------------------------


# Axis labels in pounds, the way the assistant writes money: £1.5M, £950K, £120.
# (d3 number formats know only the $ sign, so the label is built with a Vega expression.)
MONEY_LABELS = (
    "abs(datum.value) >= 1e6 ? '£' + format(datum.value / 1e6, '.1~f') + 'M' : "
    "abs(datum.value) >= 1e3 ? '£' + format(datum.value / 1e3, '.0f') + 'K' : "
    "'£' + format(datum.value, ',.0f')"
)


def axis(title: str | None = None, money: bool = False, **extra) -> alt.Axis:
    """A quiet axis: no line or ticks, light labels, faint grid lines."""
    options = {
        "title": title,
        "domain": False,
        "ticks": False,
        "labelColor": GREY,
        "titleColor": GREY,
        "labelFontSize": 11,
        "titleFontWeight": 500,
        "labelPadding": 8,
        "gridColor": "rgba(127, 127, 127, 0.16)",
        "gridDash": [3, 3],
        **({"labelExpr": MONEY_LABELS} if money else {}),
        **extra,
    }
    # labelColor=None: keep the theme's text colour (for names rather than numbers)
    options = {k: v for k, v in options.items() if v is not None or k == "title"}
    return alt.Axis(**options)


def finish(chart, height: int):
    """The size and the frame every chart shares."""
    return chart.properties(height=height).configure_view(stroke=None)


# --- HTML building blocks --------------------------------------------------------------------


def esc(value) -> str:
    return html.escape(str(value))


@cache
def _png(name: str) -> str:
    return base64.b64encode((ICONS_3D / f"{name}.png").read_bytes()).decode()


def icon3d(name: str, size: int = 30) -> str:
    """One of the 3D icons in assets/3d, inline (no file server needed); decorative, so no alt."""
    return (
        f'<img class="icon3d" src="data:image/png;base64,{_png(name)}" '
        f'width="{size}" height="{size}" alt="">'
    )


def delta(pct: float | None, better_when_up: bool = True, suffix: str = "%") -> str:
    """▲ 32% in green, ▼ 12% in red; a fall is green when lower is better (churn)."""
    if pct is None:
        return ""
    if abs(pct) < 0.05:
        return f'<span class="delta flat">0{suffix}</span>'
    up = pct > 0
    good = up == better_when_up
    arrow = "▲" if up else "▼"
    return f'<span class="delta {"up" if good else "down"}">{arrow} {abs(pct):.1f}{suffix}</span>'


@dataclass(frozen=True)
class Kpi:
    label: str
    value: str
    colour: str
    change_pct: float | None = None
    note: str = ""
    better_when_up: bool = True


def kpi_strip(kpis: list[Kpi]) -> str:
    """A row of big numbers, each with a colour square, its change and a short note."""
    blocks = []
    for k in kpis:
        blocks.append(
            '<div class="kpi">'
            f'<div class="label"><span class="dot" style="background:{k.colour}"></span>'
            f"{esc(k.label)}</div>"
            f'<div class="value">{esc(k.value)}{delta(k.change_pct, k.better_when_up)}</div>'
            f'<div class="note">{esc(k.note)}</div></div>'
        )
    return f'<div class="kpis">{"".join(blocks)}</div>'


def legend(items: list[tuple[str, str, str]], row: bool = False) -> str:
    """Colour squares with a label and a muted detail: [(colour, label, detail), ...]."""
    rows = "".join(
        f'<div class="item"><span class="dot" style="background:{colour}"></span>{esc(label)}'
        f'<span class="muted">{esc(detail)}</span></div>'
        for colour, label, detail in items
    )
    return f'<div class="legend{" row" if row else ""}">{rows}</div>'


def initials(name: str) -> str:
    """'Customer 14646' -> '46'; 'At-risk big spenders' -> 'AR'; 'Germany' -> 'GE'."""
    digits = "".join(ch for ch in name if ch.isdigit())
    if digits:
        return digits[-2:]
    words = [w for w in name.replace("-", " ").split() if w[:1].isalpha()]
    if len(words) >= 2:
        return (words[0][0] + words[1][0]).upper()
    return name[:2].upper()


def tile(text: str, colour: str) -> str:
    return f'<div class="tile" style="background:{colour}">{esc(text)}</div>'


def risk_bar(probability: float | None, colour: str = HONEY) -> str:
    """A striped bar filled to the churn probability, with the percentage next to it."""
    if probability is None:
        return '<span class="sub">n/a</span>'
    pct = max(0.0, min(1.0, float(probability))) * 100
    return (
        '<div class="risk"><div class="track">'
        f'<div class="fill" style="width:{pct:.0f}%;background-color:{colour}"></div></div>'
        f'<span class="pct">{pct:.0f}%</span></div>'
    )


def risk_colour(probability: float | None) -> str:
    """Soft coral from 50% (predicted to leave), honey from 30%, sage below."""
    if probability is None:
        return GREY
    return "#f7beb4" if probability >= 0.5 else "#fde1b1" if probability >= 0.3 else "#dfe8d9"


def people_table(headers: list[tuple[str, bool]], rows: list[list[str]]) -> str:
    """A table of ready-made HTML cells. headers: (title, is_number)."""
    head = "".join(
        f'<th class="{"num" if number else ""}">{esc(title)}</th>' for title, number in headers
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{"num" if number else ""}">{cell}</td>'
            for cell, (_, number) in zip(row, headers, strict=True)
        )
        + "</tr>"
        for row in rows
    )
    return f'<table class="people"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def who(
    title: str, subtitle: str, colour: str, badge: str | None = None, href: str | None = None
) -> str:
    """The first cell of a people table: an icon tile, a name (a link with `href`) and a line
    under it."""
    name = esc(title)
    if href:
        name = f'<a href="{esc(href)}" target="_self">{name}</a>'
    return (
        f'<div class="who">{tile(badge or initials(title), colour)}<div>'
        f'<div class="name">{name}</div><div class="sub">{esc(subtitle)}</div></div></div>'
    )


def profile_link(customer_id: int) -> str:
    """The Customers page opened on this customer."""
    return f"customers?id={int(customer_id)}"


def model_chip(online: bool, model: str) -> str:
    colour = UP if online else DOWN
    text = f"{model} online" if online else "Model offline"
    return f'<span class="model-chip"><i style="background:{colour}"></i>{esc(text)}</span>'
