"""Build the coursework PDF: the report (report/report.md) followed by all the source code.

    python report/build_pdf.py          # writes report/AIGW201_report.pdf
    python report/build_pdf.py --html   # only report/build/report.html, to check in a browser

The PDF has the three parts the brief asks for: Part 1 the report (ReadMe), Part 2 the trained
model artifact (shared link, files, checksums) and Part 3 the code repository (every file).

The report is written in a small part of Markdown, converted here so that no extra library is
needed: headings (with an optional {#id}), paragraphs, bullet and numbered lists, tables, code
blocks, notes (> ...), figures (![caption](path){#fig-id width=80%}), numbered references
(@fig-id, @tab-id), page numbers ({{page:id}}), boxes (:::name ... :::) and excerpts of the
real code (<<< path#function, see INCLUDE). Microsoft Edge (or
Google Chrome) then prints the HTML to PDF in headless mode, so all text, including the code,
stays selectable. Page numbers are read back from the printed PDF, so it is printed twice.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "report"
BUILD_DIR = REPORT_DIR / "build"
OUTPUT_PDF = REPORT_DIR / "AIGW201_report.pdf"
MAX_PDF_MB = 5.0
LOGO = REPORT_DIR / "assets" / "greenwich_fpt_logo.png"  # the university's cover logo

BROWSERS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]

# Part 3: every source and configuration file, in the order a reader meets them.
# A pattern with * is expanded and sorted.
LISTING: list[tuple[str, list[str]]] = [
    ("Repository README", ["README.md"]),
    (
        "Configuration",
        [
            "requirements.txt",
            "requirements-dev.txt",
            "pyproject.toml",
            ".env.example",
            ".streamlit/config.toml",
            ".gitignore",
        ],
    ),
    (
        "Kaggle notebooks (EDA, model training, Ollama server)",
        [
            "notebooks/01_eda.ipynb",
            "notebooks/02_train_models.ipynb",
            "notebooks/03_ollama_server.ipynb",
        ],
    ),
    (
        "Settings and data pipeline",
        [
            "src/__init__.py",
            "src/config.py",
            "src/pipeline/__init__.py",
            "src/pipeline/ingest.py",
            "src/pipeline/clean.py",
            "src/pipeline/features.py",
            "src/pipeline/transform.py",
            "src/pipeline/run.py",
            "src/pipeline/describe.py",
            "src/viz.py",
        ],
    ),
    (
        "Machine-learning models",
        [
            "src/models/__init__.py",
            "src/models/segmentation.py",
            "src/models/churn.py",
            "src/models/forecast.py",
            "src/models/baskets.py",
            "src/models/anomaly.py",
            "src/models/store.py",
        ],
    ),
    (
        "Tools for function calling",
        [
            "src/tools/__init__.py",
            "src/tools/common.py",
            "src/tools/periods.py",
            "src/tools/store.py",
            "src/tools/sales.py",
            "src/tools/customers.py",
            "src/tools/forecasting.py",
            "src/tools/products.py",
            "src/tools/monitoring.py",
            "src/tools/registry.py",
        ],
    ),
    (
        "Agent (LangGraph + Ollama)",
        [
            "src/agent/__init__.py",
            "src/agent/llm.py",
            "src/agent/prompts.py",
            "src/agent/language.py",
            "src/agent/graph.py",
            "src/agent/__main__.py",
            "src/agent/evaluate.py",
        ],
    ),
    (
        "Streamlit app",
        [
            "app.py",
            "views/chat.py",
            "views/dashboard.py",
            "views/customers.py",
            "views/settings.py",
            "src/ui/__init__.py",
            "src/ui/theme.py",
            "src/ui/layout.py",
            "src/ui/resources.py",
            "src/ui/overview.py",
            "src/ui/dashboard.py",
            "src/ui/results.py",
            "src/ui/export.py",
            "src/ui/chat.py",
            "src/ui/history.py",
        ],
    ),
    ("Automated tests", ["tests/*.py"]),
    (
        "Report builder",
        [
            "report/build_pdf.py",
            "report/style.css",
            "report/build_docx.py",
            "report/model_figures.py",
        ],
    ),
]
# Folders whose Python files must all appear in Part 3 (checked at build time).
CODE_FOLDERS = ["src", "views", "tests", "report"]

# What a file is for, in the file index of Part 3 (Python files use their docstring instead).
FILE_PURPOSES = {
    "README.md": "The repository's README: setup, how to run, every step and its results",
    "requirements.txt": "The libraries the app needs, with pinned versions",
    "requirements-dev.txt": "requirements.txt plus pytest, ruff and ipykernel",
    "pyproject.toml": "Project settings for ruff and pytest",
    ".env.example": "Template for the .env file: every setting, no secrets",
    ".streamlit/config.toml": "Streamlit theme (light and dark); the app listens on localhost only",
    ".gitignore": "Files kept out of git: secrets, data, build output",
    "report/style.css": "Print style of this PDF",
}

# Part 2: the trained model files at the shared link.
MODELS_DIR = ROOT / "models"
MODEL_FILES = {  # file: (what it holds, which tools use it)
    "segmentation.joblib": (
        "log1p + StandardScaler + KMeans (k = 4), segment names and profiles",
        "`customer_segments`, `top_performers`",
    ),
    "churn_model.joblib": (
        "log1p + StandardScaler + XGBoost, its 9 features, threshold, test metrics",
        "`churn_risk`, `top_performers`",
    ),
    "forecast_model.joblib": (
        "calendar features + PoissonRegressor, backtest, the forecast",
        "`revenue_forecast`",
    ),
    "metrics.json": (
        "every metric, the library versions and the code commit of the training run",
        "the report, the tests",
    ),
}

LEXERS = {
    ".py": "python",
    ".toml": "toml",
    ".css": "css",
    ".example": "bash",
    ".json": "json",
    ".md": "markdown",
}

HEADING = re.compile(r"^(#{1,4})\s+(.*?)\s*$")
HEADING_ID = re.compile(r"^(?P<text>.*?)\s*\{#(?P<id>[\w-]+)\}$")
MARKER = re.compile(r"^<!--\s*(?P<name>[\w-]+)\s*-->$")  # where generated HTML goes
# <<< src/pipeline/clean.py#find_reversed_purchases: the real code of functions, classes,
# methods (Class.method) or constants, or a line range (#L10-L20), several joined by commas.
INCLUDE = re.compile(r"^<<<\s+(?P<path>[^#\s]+)#(?P<names>\S+)$")
PAGE_REF = re.compile(r"\{\{page:([\w-]+)\}\}")
ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
FIGURE = re.compile(r"^!\[(?P<caption>[^\]]*)\]\((?P<path>[^)]+)\)(?:\{(?P<attrs>[^}]*)\})?$")
TABLE_CAPTION = re.compile(r"^Table:\s*(?P<caption>.*?)\s*(?:\{#(?P<id>[\w-]+)\})?$")
REF = re.compile(r"@((?:fig|tab)-[\w-]+)")
CODE_SPAN = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
BARE_URL = re.compile(r"(?<![(\">=/])(https?://[^\s<)]+)")
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


# --- numbering of figures and tables -----------------------------------------------------


class Numbering:
    """Figure and table numbers, found in a first pass so text can refer ahead (@fig-x)."""

    def __init__(self, text: str = "") -> None:
        self.numbers: dict[str, str] = {}
        self.counts = {"fig": 0, "tab": 0}
        for line in text.splitlines():
            line = line.strip()
            figure = FIGURE.match(line)
            caption = TABLE_CAPTION.match(line)
            if figure:
                self.next("fig", _attributes(figure["attrs"]).get("id"))
            elif caption:
                self.next("tab", caption["id"])
        self.counts = {"fig": 0, "tab": 0}  # counted again while converting

    def next(self, kind: str, label: str | None) -> str:
        self.counts[kind] += 1
        name = f"{'Figure' if kind == 'fig' else 'Table'} {self.counts[kind]}"
        if label:
            self.numbers[label] = name
        return name

    def link(self, label: str) -> str:
        if label not in self.numbers:
            raise KeyError(f"Unknown reference @{label}")
        return f'<a href="#{label}">{self.numbers[label]}</a>'


def _attributes(text: str | None) -> dict[str, str]:
    """{#fig-x width=70% .shot} -> {"id": "fig-x", "width": "70%", "class": "shot"}."""
    attributes: dict[str, str] = {}
    for token in (text or "").split():
        if token.startswith("#"):
            attributes["id"] = token[1:]
        elif token.startswith("."):
            attributes["class"] = (attributes.get("class", "") + " " + token[1:]).strip()
        elif "=" in token:
            key, value = token.split("=", 1)
            attributes[key] = value
    return attributes


# --- Markdown subset -> HTML ---------------------------------------------------------------


def code_block(source: str, language: str = "") -> str:
    try:
        lexer = get_lexer_by_name(language or "text")
    except ClassNotFound:
        lexer = get_lexer_by_name("text")
    if lexer.name == "Text only":
        return f'<pre class="plain">{html.escape(source)}</pre>'
    return highlight(source, lexer, HtmlFormatter(cssclass="highlight"))


def _defines(node: ast.stmt, name: str) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == name
    return False


def excerpt(path_text: str, names: str) -> tuple[str, list[tuple[int, int]]]:
    """The source of the named parts of a file and their line ranges (see INCLUDE)."""
    path = ROOT / path_text
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    pieces, ranges = [], []
    for name in names.split(","):
        if span := re.fullmatch(r"L(\d+)-L(\d+)", name):
            start, end = int(span[1]), int(span[2])
        else:
            body, node = tree.body, None
            for part in name.split("."):  # Class.method
                node = next((n for n in body if _defines(n, part)), None)
                if node is None:
                    raise SystemExit(f"{path_text} has no {name!r} to show in the report")
                body = getattr(node, "body", [])
            decorators = getattr(node, "decorator_list", [])
            start = min([node.lineno, *(d.lineno for d in decorators)])
            end = node.end_lineno or node.lineno
        pieces.append(textwrap.dedent("\n".join(lines[start - 1 : end])))
        ranges.append((start, end))
    return "\n\n\n".join(pieces), ranges


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text).lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "section"


class Markdown:
    """Converts the Markdown subset used by report.md (see the module docstring)."""

    def __init__(
        self,
        numbering: Numbering | None = None,
        section_breaks: bool = False,
        headings_as_text: bool = False,
        pages: dict[str, int] | None = None,
    ) -> None:
        self.numbering = numbering or Numbering()
        # A # heading starts a part on a new page, and so does a numbered ## ("3. Dataset").
        self.section_breaks = section_breaks
        self.headings_as_text = headings_as_text  # notebook headings stay out of the outline
        self.pages = pages or {}  # page of each id, read from the previous print
        self.page_refs: set[str] = set()
        self.excerpts = 0  # code excerpts are numbered Code 1, Code 2, ...
        self.toc: list[tuple[int, str, str]] = []
        self.ids: set[str] = set()
        self.table_caption: tuple[str, str | None] | None = None

    # inline -----------------------------------------------------------------------------

    def inline(self, text: str) -> str:
        parts = CODE_SPAN.split(text)  # odd positions are `code`
        return "".join(
            f"<code>{html.escape(part)}</code>" if i % 2 else self._inline_text(part)
            for i, part in enumerate(parts)
        )

    def _inline_text(self, text: str) -> str:
        text = html.escape(text, quote=False)
        text = LINK.sub(lambda m: f'<a href="{m[2]}">{m[1]}</a>', text)
        text = BARE_URL.sub(_bare_link, text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
        text = PAGE_REF.sub(lambda m: self.page_link(m[1]), text)
        return REF.sub(lambda m: self.numbering.link(m[1]), text)

    def page_link(self, anchor: str) -> str:
        """The page number of an id; a link, so the PDF keeps a destination for it."""
        self.page_refs.add(anchor)
        return f'<a class="pageref" href="#{anchor}">{self.pages.get(anchor, "00")}</a>'

    # blocks -----------------------------------------------------------------------------

    def convert(self, text: str) -> str:
        lines = text.splitlines()
        out: list[str] = []
        paragraph: list[str] = []

        def flush() -> None:
            if paragraph:
                out.append(f"<p>{self.inline(' '.join(paragraph))}</p>")
                paragraph.clear()

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                flush()
                i += 1
                continue
            if stripped.startswith(("```", ":::", "|", ">", "<")) or HEADING.match(line):
                flush()
            if stripped.startswith("```"):
                end = _find(lines, i + 1, lambda s: s.strip() == "```")
                source = "\n".join(lines[i + 1 : end])
                keep = " keep" if end - i < 16 else ""  # short blocks are not split across pages
                block = code_block(source, stripped[3:].strip())
                out.append(f'<div class="body-code{keep}">{block}</div>')
                i = end + 1
            elif stripped.startswith(":::"):
                end = _find(lines, i + 1, lambda s: s.strip() == ":::")
                inner = self.convert("\n".join(lines[i + 1 : end]))
                out.append(f'<div class="{html.escape(stripped[3:].strip())}">{inner}</div>')
                i = end + 1
            elif match := HEADING.match(line):
                out.append(self.heading(len(match[1]), match[2]))
                i += 1
            elif match := TABLE_CAPTION.match(stripped):
                flush()
                self.table_caption = (match["caption"], match["id"])
                i += 1
            elif stripped.startswith("|"):
                end = _find(lines, i, lambda s: not s.strip().startswith("|"))
                out.append(self.table(lines[i:end]))
                i = end
            elif match := FIGURE.match(stripped):
                flush()
                out.append(self.figure(match))
                i += 1
            elif ITEM.match(line):
                flush()
                end = self._list_end(lines, i)
                out.append(self.list(lines[i:end]))
                i = end
            elif stripped.startswith(">"):
                end = _find(lines, i, lambda s: not s.strip().startswith(">"))
                inner = "\n".join(re.sub(r"^\s*> ?", "", s) for s in lines[i:end])
                out.append(f'<div class="note">{self.convert(inner)}</div>')
                i = end
            elif match := INCLUDE.match(stripped):
                out.append(self.code_excerpt(match["path"], match["names"]))
                i += 1
            elif stripped.startswith("<"):
                end = _find(lines, i, lambda s: not s.strip())
                if marker := MARKER.match(stripped):  # generated part: its entries go here
                    self.toc.append((0, marker["name"], ""))
                out.append("\n".join(lines[i:end]))
                i = end
            else:
                paragraph.append(stripped)
                i += 1
        flush()
        return "\n".join(out)

    def heading(self, level: int, text: str) -> str:
        anchor = None
        if match := HEADING_ID.match(text):  # ## 3. Dataset {#sec-dataset}
            text, anchor = match["text"], match["id"]
        content = self.inline(text)
        if self.headings_as_text:
            return f'<div class="nb-heading">{content}</div>'
        anchor = anchor or slugify(text)
        while anchor in self.ids:
            anchor += "-x"
        self.ids.add(anchor)
        if level <= 3:
            self.toc.append((level, anchor, content))
        css = ""
        if self.section_breaks and level == 1:
            css = ' class="part"'
        elif self.section_breaks and level == 2 and text[:1].isdigit():
            css = ' class="section"'
        return f'<h{level} id="{anchor}"{css}>{content}</h{level}>'

    def code_excerpt(self, path_text: str, names: str) -> str:
        """Real code from the project, with its file, its lines and the page of the full file."""
        source, ranges = excerpt(path_text, names)
        self.excerpts += 1
        spans = ", ".join(f"{a}–{b}" if a != b else str(a) for a, b in ranges)
        label = "line" if len(ranges) == 1 and ranges[0][0] == ranges[0][1] else "lines"
        full_file = self.page_link(file_id(ROOT / path_text))
        head = (
            f'<div class="excerpt-head"><b>Code {self.excerpts}:</b> '
            f"<code>{html.escape(path_text)}</code>, {label} {spans} "
            f'<span class="full">(whole file on page {full_file})</span></div>'
        )
        language = LEXERS.get(Path(path_text).suffix, "text")
        keep = " keep" if source.count("\n") < 30 else ""  # short excerpts stay on one page
        return f'<div class="excerpt{keep}">{head}{code_block(source, language)}</div>'

    def table(self, rows: list[str]) -> str:
        cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
        header, aligns, body = cells[0], cells[1], cells[2:]
        classes = [_alignment(spec) for spec in aligns]

        def row_html(row: list[str], tag: str) -> str:
            pairs = zip(row, classes, strict=True)
            return (
                "<tr>" + "".join(f"<{tag}{c}>{self.inline(t)}</{tag}>" for t, c in pairs) + "</tr>"
            )

        caption = ""
        if self.table_caption:
            text, label = self.table_caption
            name = self.numbering.next("tab", label)
            anchor = f' id="{label}"' if label else ""
            caption = f'<div class="caption"{anchor}><b>{name}:</b> {self.inline(text)}</div>'
            self.table_caption = None
        head = row_html(header, "th")
        lines = "".join(row_html(row, "td") for row in body)
        return f"{caption}<table><thead>{head}</thead><tbody>{lines}</tbody></table>"

    def figure(self, match: re.Match) -> str:
        attributes = _attributes(match["attrs"])
        name = self.numbering.next("fig", attributes.get("id"))
        path = (REPORT_DIR / match["path"]).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Figure not found: {path}")
        width = attributes.get("width", "100%")
        if path.suffix == ".svg":  # inline, so its text is real, selectable text in the PDF
            svg = re.sub(r"<\?xml[^>]*\?>", "", path.read_text(encoding="utf-8"))
            image = svg.replace("<svg ", f'<svg style="width:{width}" ', 1)
        else:
            css = f' class="{attributes["class"]}"' if "class" in attributes else ""
            image = f'<img src="{path.as_uri()}" style="width:{width}"{css} alt="">'
        anchor = f' id="{attributes["id"]}"' if "id" in attributes else ""
        caption = self.inline(match["caption"])
        return f"<figure{anchor}>{image}<figcaption><b>{name}:</b> {caption}</figcaption></figure>"

    @staticmethod
    def _list_end(lines: list[str], start: int) -> int:
        """A list runs until a blank line that is not followed by another item."""
        i = start
        while i < len(lines):
            if not lines[i].strip():
                following = _find(lines, i, lambda s: bool(s.strip()))
                if following < len(lines) and ITEM.match(lines[following]):
                    i = following
                    continue
                return i
            i += 1
        return i

    def list(self, lines: list[str]) -> str:
        lines = [line for line in lines if line.strip()]
        base = _indent(lines[0])
        first = ITEM.match(lines[0])
        items: list[list[str]] = []
        for line in lines:
            match = ITEM.match(line)
            if match and _indent(line) == base:
                items.append([match[3]])
            else:
                items[-1].append(line)
        html_items = []
        for item in items:
            text, nested = [item[0]], []
            for line in item[1:]:
                if nested or ITEM.match(line):
                    nested.append(line)
                else:
                    text.append(line.strip())
            body = self.inline(" ".join(text)) + (self.list(nested) if nested else "")
            html_items.append(f"<li>{body}</li>")
        if first[2][0].isdigit():
            start = int(first[2][:-1])
            return f'<ol start="{start}">{"".join(html_items)}</ol>'
        return f"<ul>{''.join(html_items)}</ul>"


def _find(lines: list[str], start: int, test) -> int:
    """Index of the first line at or after start that passes test (len(lines) if none)."""
    return next((i for i in range(start, len(lines)) if test(lines[i])), len(lines))


def _alignment(spec: str) -> str:
    """Table alignment row: ---: is right-aligned, :---: is centred."""
    if spec.startswith(":") and spec.endswith(":"):
        return ' class="c"'
    if spec.endswith(":"):
        return ' class="r"'
    return ""


def _bare_link(match: re.Match) -> str:
    url = match[1].rstrip(".,;:")
    rest = match[1][len(url) :]
    return f'<a href="{url}">{url}</a>{rest}'


# --- report parts ---------------------------------------------------------------------------


def read_report(path: Path, generated: dict[str, str]) -> tuple[dict[str, str], str]:
    """Front matter (key: value lines between --- lines) and the Markdown body.

    {{name}} in the body is replaced by a front-matter value or a generated Markdown table.
    """
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.S)
    if not match:
        raise ValueError("report.md must start with a --- front matter block")
    meta = {}
    for line in match[1].splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    values = {**meta, **generated}
    body = PLACEHOLDER.sub(lambda m: values.get(m[1], m[0]), text[match.end() :])
    return meta, body


def take_box(body: str, name: str) -> tuple[str, str]:
    """Cut a :::name ... ::: box out of the body; returns (box text, rest of the body)."""
    match = re.search(rf"^:::{name}\n(.*?)\n:::\n", body, flags=re.S | re.M)
    if not match:
        return "", body
    return match[1], body.replace(match[0], "")


def cover(meta: dict[str, str], kind: str = "COURSEWORK") -> str:
    """The University of Greenwich cover: logo, module box on a band, title, student details."""
    rows = [
        ("Student name", meta.get("student_name", "")),
        ("ID number (00xxxxxxx)", meta.get("student_id", "")),
        ("Lecturer/Tutor name", meta.get("lecturer", "")),
        ("Student submission date", meta.get("date", "")),
    ]
    table = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{Markdown().inline(v)}</td></tr>" for k, v in rows
    )
    subtitle = meta.get("subtitle", "")
    return f"""
<section class="cover">
  <img class="logo" src="{LOGO.as_uri()}" alt="University of Greenwich and FPT Education">
  <div class="band"><div class="stripe"></div></div>
  <div class="box">
    <div class="uni">UNIVERSITY OF GREENWICH</div>
    <div class="module">{html.escape(meta.get("module", ""))}</div>
    <div class="kind">{html.escape(kind)}</div>
  </div>
  <h1 class="title">{html.escape(meta.get("title", ""))}</h1>
  {f'<div class="subtitle">{html.escape(subtitle)}</div>' if subtitle else ""}
  <table class="meta">{table}</table>
</section>"""


def table_of_contents(entries: list[tuple[int, str, str]], pages: dict[str, int]) -> str:
    """One column, a dotted leader to each page number, as in the university's template."""
    items = "".join(
        f'<li class="h{level}"><a class="t" href="#{a}">{t}</a><span class="dots"></span>'
        f'<a class="pg" href="#{a}">{pages.get(a, "00")}</a></li>'
        for level, a, t in entries
    )
    return f'<nav class="toc"><h2 id="contents">Table of Contents</h2><ol>{items}</ol></nav>'


def expand(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        found = sorted(ROOT.glob(pattern)) if "*" in pattern else [ROOT / pattern]
        files.extend(found)
    return files


def check_listing_is_complete(listed: list[Path]) -> None:
    every_file = {p for folder in CODE_FOLDERS for p in (ROOT / folder).rglob("*.py")}
    every_file.add(ROOT / "app.py")
    missing = sorted(p.relative_to(ROOT).as_posix() for p in every_file - set(listed))
    if missing:
        raise SystemExit("Add these files to LISTING in build_pdf.py: " + ", ".join(missing))


def notebook(path: Path) -> str:
    """Markdown cells as notes, code cells as highlighted Python (outputs are not stored)."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    parts, number = [], 0
    for cell in cells:
        source = "".join(cell["source"]).rstrip()
        if not source:
            continue
        if cell["cell_type"] == "markdown":
            text = Markdown(headings_as_text=True).convert(source)
            parts.append(f'<div class="nb-md">{text}</div>')
        elif cell["cell_type"] == "code":
            number += 1
            label = f'<div class="nb-cell-label">In [{number}]:</div>'
            parts.append(label + code_block(source, "python"))
    return "\n".join(parts)


def file_id(path: Path) -> str:
    return "file-" + slugify(path.relative_to(ROOT).as_posix())


def group_id(group: str) -> str:
    return "code-" + slugify(group)


def purpose(path: Path) -> str:
    """One line on what a file is for: its docstring, its notebook title or FILE_PURPOSES."""
    name = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    if name in FILE_PURPOSES:
        line = FILE_PURPOSES[name]
    elif path.suffix == ".ipynb":
        cells = json.loads(text)["cells"]
        first = next(c for c in cells if c["cell_type"] == "markdown")
        line = "Kaggle notebook: " + "".join(first["source"]).splitlines()[0].lstrip("# ")
    elif not text.strip():
        line = "Empty: marks the folder as a Python package"
    else:
        docstring = ast.get_docstring(ast.parse(text)) or ""
        line = " ".join(docstring.split("\n\n")[0].split())
    line = line.rstrip(":").replace("|", "/")
    if len(line) > 115:
        line = line[:112].rsplit(" ", 1)[0] + " ..."
    return line


def file_index() -> str:
    """Markdown table of every file in Part 3, by group, with the page where it starts."""
    rows = ["| File | Lines | What it is | Page |", "|---|---:|---|---:|"]
    for group, patterns in LISTING:
        rows.append(f"| **{group}** | | | {{{{page:{group_id(group)}}}}} |")
        for path in expand(patterns):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            name = path.relative_to(ROOT).as_posix()
            rows.append(f"| `{name}` | {lines} | {purpose(path)} | {{{{page:{file_id(path)}}}}} |")
    return "\n".join(rows)


def model_files() -> str:
    """Markdown table of the trained model files: size and SHA-256 checksum."""
    rows = [
        "| File | Size | SHA-256 (first 16 characters) | What it holds | Used by |",
        "|---|---:|---|---|---|",
    ]
    for name, (contents, used_by) in MODEL_FILES.items():
        data = (MODELS_DIR / name).read_bytes()
        checksum = hashlib.sha256(data).hexdigest()[:16]
        size = f"{len(data) / 1024:.1f} KB"  # no line break inside
        rows.append(f"| `{name}` | {size} | `{checksum}` | {contents} | {used_by} |")
    return "\n".join(rows)


def source_listing() -> tuple[str, list[tuple[int, str, str]]]:
    """The files of Part 3 and their entries for the table of contents."""
    parts = ['<div class="page-break"></div>']
    toc = []
    listed: list[Path] = []
    for group, patterns in LISTING:
        anchor = group_id(group)
        parts.append(f'<h2 id="{anchor}" class="code-group">{html.escape(group)}</h2>')
        toc.append((2, anchor, html.escape(group)))
        for path in expand(patterns):
            listed.append(path)
            name = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            info = f"{len(text.splitlines())} lines"
            if path.suffix == ".ipynb":
                content = notebook(path)
                info = "Jupyter notebook: markdown cells (grey) and code cells"
            elif not text.strip():
                content, info = "", "empty file (marks the folder as a Python package)"
            else:
                language = LEXERS.get(path.suffix, "text")
                content = code_block(text.rstrip(), language)
            parts.append(
                f'<div class="listing"><h3 id="{file_id(path)}">{html.escape(name)}</h3>'
                f'<div class="file-info">{info}</div>{content}</div>'
            )
    check_listing_is_complete(listed)
    return "\n".join(parts), toc


def evaluation_transcript(path: Path) -> tuple[str, list[tuple[int, str, str]]]:
    """Appendix A: the 17 questions of the final live evaluation, with tool calls and answers."""
    results = json.loads(path.read_text(encoding="utf-8"))
    parts = [
        '<h2 class="section" id="appendix-a">Appendix A: Chatbot answers in the final evaluation'
        "</h2>",
        "<p>The 17 questions of the final evaluation run (<code>report/agent_eval.json</code>), "
        "answered live by qwen2.5:7b on the Kaggle GPU. Questions with the same number belong "
        "to one conversation, so later ones rely on memory. Each answer shows the tool calls the "
        "model chose and the four automatic checks.</p>",
    ]
    answer = Markdown(headings_as_text=True)  # the model's own headings stay out of the outline
    for result in results:
        calls = "<br>".join(
            html.escape(f"{c['tool']}({_format_args(c['args'])})") for c in result["called"]
        )
        checks = []
        for key, label in (
            ("tools_ok", "right tools"),
            ("args_ok", "right arguments"),
            ("answer_ok", "fact in answer"),
            ("grounded_ok", "every number from a tool"),
        ):
            ok = result[key]
            checks.append(label + (": ok" if ok else ': <span class="fail">fail</span>'))
        if result.get("unsupported_numbers"):
            numbers = ", ".join(result["unsupported_numbers"])
            checks.append(f"not found in a tool result: {html.escape(numbers)}")
        tag = " (new wording after run 1)" if result.get("new") else ""
        parts.append(
            f'<div class="qa"><div class="q">[{result["conversation"]}] '
            f'{html.escape(result["question"])}<span class="tag">{tag}</span></div>'
            f'<div class="calls">{calls or "no tool call"}</div>'
            f'<div class="answer">{answer.convert(result["answer"])}</div>'
            f'<div class="checks">{" · ".join(checks)} · {result["seconds"]} s</div></div>'
        )
    return "\n".join(parts), [(2, "appendix-a", "Appendix A: Chatbot answers in the evaluation")]


def _format_args(args: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


def system_instruction() -> str:
    """The system prompt exactly as the model gets it, with the data's dates filled in."""
    sys.path.insert(0, str(ROOT))
    import pandas as pd

    from src.agent.prompts import system_prompt

    text = system_prompt(pd.Timestamp("2011-12-09"), pd.Timestamp("2009-12-01"))
    return "```text\n" + text.rstrip() + "\n```"


def build_html(pages: dict[str, int], quiet: bool = False) -> tuple[Path, set[str]]:
    """Write the HTML; returns its path and every id whose page number it shows."""
    generated = {
        "model_files": model_files(),
        "file_index": file_index(),
        "system_prompt": system_instruction(),
    }
    meta, body = read_report(REPORT_DIR / "report.md", generated)
    summary_text, body = take_box(body, "summary")
    checklist_text, body = take_box(body, "checklist")

    markdown = Markdown(Numbering(body), section_breaks=True, pages=pages)
    main = markdown.convert(body)
    checklist = Markdown(pages=pages)
    checklist_html = checklist.convert(checklist_text)

    # The evaluation answers and the code are generated; report.md marks where they go.
    inserts = {
        "appendix-a": evaluation_transcript(REPORT_DIR / "agent_eval.json"),
        "source-code": source_listing(),
    }
    toc: list[tuple[int, str, str]] = []
    for level, anchor, text in markdown.toc:
        if level:
            toc.append((level, anchor, text))
            continue
        if anchor not in inserts:
            raise SystemExit(f"report.md has an unknown marker <!-- {anchor} -->")
        part_html, part_toc = inserts.pop(anchor)
        main = main.replace(f"<!-- {anchor} -->", part_html, 1)
        toc.extend(part_toc)
    if inserts:
        raise SystemExit("report.md is missing these markers: " + ", ".join(inserts))

    css = HtmlFormatter(style="default").get_style_defs(".highlight")
    css += "\n.highlight .err { border: none; }\n"
    css += (REPORT_DIR / "style.css").read_text(encoding="utf-8")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(meta.get("title", "Report"))}</title>
<style>{css}</style>
</head>
<body>
{cover(meta)}
{table_of_contents(toc, pages)}
<section class="checklist">
<div class="summary-box">{Markdown().convert(summary_text)}</div>
{checklist_html}
</section>
<main>{main}</main>
</body>
</html>"""
    BUILD_DIR.mkdir(exist_ok=True)
    out = BUILD_DIR / "report.html"
    out.write_text(page, encoding="utf-8")

    missing = [k for k, v in meta.items() if v.startswith("[")]
    if missing and not quiet:
        print("Still to fill in report.md (front matter): " + ", ".join(missing))
    return out, markdown.page_refs | checklist.page_refs | {a for _, a, _ in toc}


# --- printing ------------------------------------------------------------------------------


def find_browser() -> Path:
    for candidate in BROWSERS:
        if candidate.exists():
            return candidate
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        if found := shutil.which(name):
            return Path(found)
    raise SystemExit("Microsoft Edge or Google Chrome is needed to print the PDF.")


def print_pdf(page: Path, pdf: Path) -> None:
    """Headless Edge/Chrome prints the page; the contents page links to every section."""
    pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        command = [
            str(find_browser()),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            # Tagging adds an accessibility object for every coloured piece of code, which
            # made the PDF 12 MB; without it the text is still real, selectable text.
            "--disable-pdf-tagging",
            f"--print-to-pdf={pdf}",
            page.as_uri(),
        ]
        subprocess.run(command, check=True, timeout=300, capture_output=True)
    if not pdf.exists():
        raise SystemExit("The browser did not write the PDF.")


def page_numbers(pdf: Path) -> dict[str, int]:
    """Page of every link target in a PDF printed by Edge/Chrome.

    The browser writes a /Dests dictionary (id -> [page object ...]); the page tree gives the
    order of the page objects.
    """
    if not pdf.exists():
        return {}
    data = pdf.read_bytes()
    starts = {int(m[1]): m.end() for m in re.finditer(rb"(?m)^(\d+) 0 obj", data)}

    def body(number: int) -> bytes:
        return data[starts[number] : data.index(b"endobj", starts[number])]

    catalog = re.search(rb"/Type\s*/Catalog(.*?)endobj", data, flags=re.S)
    if not catalog or b"/Dests" not in catalog[1]:
        return {}
    pages_root = int(re.search(rb"/Pages\s+(\d+) 0 R", catalog[1])[1])
    dests = int(re.search(rb"/Dests\s+(\d+) 0 R", catalog[1])[1])

    order: list[int] = []

    def walk(number: int) -> None:
        node = body(number)
        kids = re.search(rb"/Kids\s*\[([^\]]*)\]", node)
        if kids and re.search(rb"/Type\s*/Pages\b", node):
            for kid in re.findall(rb"(\d+) 0 R", kids[1]):
                walk(int(kid))
        else:
            order.append(number)

    walk(pages_root)
    page_of = {number: index for index, number in enumerate(order, start=1)}
    found = {}
    for name, number in re.findall(rb"/([^\s/\[\]<>()]+)\s*\[(\d+) 0 R", body(dests)):
        name = re.sub(rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m[1], 16)]), name)
        if int(number) in page_of:
            found[name.decode()] = page_of[int(number)]
    return found


def describe_pdf(pdf: Path) -> None:
    data = pdf.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page(?![s\w])", data))
    size_mb = len(data) / 1024 / 1024
    print(f"{pdf.relative_to(ROOT)}: {pages} pages, {size_mb:.2f} MB")
    if size_mb > MAX_PDF_MB:
        raise SystemExit(f"The PDF is larger than the {MAX_PDF_MB:.0f} MB limit.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", action="store_true", help="only build the HTML")
    args = parser.parse_args(argv)
    pages = page_numbers(OUTPUT_PDF)  # from the last build: right unless the layout moved
    page, wanted = build_html(pages)
    print(f"HTML: {page.relative_to(ROOT)}")
    if args.html:
        return
    for _ in range(4):  # print until the page numbers shown are the pages things are on
        print_pdf(page, OUTPUT_PDF)
        found = page_numbers(OUTPUT_PDF)
        if all(pages.get(a) == found.get(a) for a in wanted):
            break
        pages = found
        page, wanted = build_html(pages, quiet=True)
    else:
        print("Warning: the page numbers did not settle after 4 prints.")
    unknown = sorted(a for a in wanted if a not in pages)
    if unknown:
        raise SystemExit("Page numbers for unknown ids: " + ", ".join(unknown))
    describe_pdf(OUTPUT_PDF)


if __name__ == "__main__":
    sys.exit(main())
