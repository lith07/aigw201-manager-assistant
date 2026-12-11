"""Export the report as a Word document: report/AIGW201_report.docx.

    python report/build_docx.py

The Word file has the same content as the PDF (build_pdf.py). The HTML that the PDF is printed
from is simplified for Word's HTML import: code colours become inline styles, ids become Word
bookmarks and the architecture diagram becomes a PNG. Microsoft Word (through PowerShell and
COM) then opens it, adds a real table of contents, page-number fields and a footer, embeds the
images and saves the .docx. Page numbers are Word fields, so they stay right after editing
(select all and press F9 to update them). Needs Microsoft Word on Windows.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import build_pdf as pdf
from PIL import Image
from pygments.formatters import HtmlFormatter

OUTPUT_DOCX = pdf.REPORT_DIR / "AIGW201_report.docx"
CHECK_PDF = pdf.BUILD_DIR / "docx_check.pdf"  # Word's own PDF of the .docx, to look at
WORD_HTML = pdf.BUILD_DIR / "word.html"
CONTENT_WIDTH_PX = 660  # A4 minus 17 mm margins, at 96 px per inch
PAGE_REF_MARK = "#"  # text of a link that Word turns into a PAGEREF field

WORD_CSS = """
body { font-family: "Segoe UI"; font-size: 10.5pt; color: #1d2330; }
p { margin: 0 0 6pt 0; line-height: 125%; }
li { margin: 0 0 2pt 0; }
h1 { font-size: 21pt; color: #1c6dd0; margin: 0 0 10pt 0; font-weight: bold; }
h2 { font-size: 15pt; color: #1d2330; margin: 16pt 0 6pt 0; font-weight: bold; }
h3 { font-size: 12pt; color: #1d2330; margin: 12pt 0 4pt 0; font-weight: bold; }
h4 { font-size: 10.5pt; margin: 8pt 0 3pt 0; font-weight: bold; }
a { color: #1c6dd0; text-decoration: none; }
table { border-collapse: collapse; margin: 0 0 8pt 0; }
th { background: #eef1f5; font-weight: bold; text-align: left; }
th, td { border: solid #c9cfd8 1pt; padding: 2pt 4pt; font-size: 9pt; vertical-align: top; }
td.r, th.r { text-align: right; }
td.c, th.c { text-align: center; }
code { font-family: Consolas; font-size: 9pt; color: #24292f; }
pre { font-family: Consolas; font-size: 8pt; line-height: 115%; margin: 0;
      background: #f5f7fa; border: solid #dde1e7 1pt; padding: 4pt; }
p.caption { font-size: 9pt; color: #5b6372; margin: 6pt 0 3pt 0; }
p.figcaption { font-size: 9pt; color: #5b6372; text-align: center; margin: 2pt 0 10pt 0; }
div.figure { text-align: center; }
p.excerpt-head { font-size: 8.5pt; color: #5b6372; background: #e8edf4;
                 margin: 6pt 0 0 0; padding: 2pt 4pt; }
p.listing-title { font-family: Consolas; font-size: 11pt; font-weight: bold; margin: 12pt 0 0 0; }
p.file-info, p.nb-cell-label { font-size: 8pt; color: #5b6372; margin: 0 0 3pt 0; }
div.nb-md p { font-size: 9pt; color: #5b6372; }
div.note, div.summary-box, div.link-box { background: #f5f7fa; border-left: solid #1c6dd0 3pt;
                                          padding: 4pt 8pt; margin: 0 0 8pt 0; }
div.summary-box { margin-top: 30pt; }
div.qa { border: solid #dde1e7 1pt; padding: 4pt 6pt; margin: 0 0 8pt 0; }
p.module { color: #1c6dd0; font-weight: bold; margin-top: 60pt; }
p.title { font-size: 26pt; font-weight: bold; margin: 12pt 0 6pt 0; }
p.subtitle { font-size: 13pt; color: #5b6372; margin: 0 0 24pt 0; }
p.toc-title { font-size: 15pt; font-weight: bold; margin: 0 0 8pt 0; }
"""

SPACER = '<p style="font-size:4pt;margin:0">&nbsp;</p>'
PAGE_BREAK = '<br clear="all" style="page-break-before:always">'


# --- HTML for Word ------------------------------------------------------------------------


def bookmark_names(page: str) -> dict[str, str]:
    """Word bookmarks: a letter first, then letters, digits or _, at most 40 characters."""
    names: dict[str, str] = {}
    used: set[str] = set()
    for anchor in dict.fromkeys(re.findall(r'\sid="([\w-]+)"', page)):
        name = ("r_" + re.sub(r"[^A-Za-z0-9]", "_", anchor))[:40]
        base, n = name, 1
        while name in used:
            n += 1
            name = f"{base[:36]}_{n}"
        used.add(name)
        names[anchor] = name
    return names


def svg_to_png(svg: str, out: Path) -> tuple[int, int]:
    """Screenshot an inline SVG with headless Edge/Chrome at twice its size; returns that size."""
    width, height = (
        int(float(v)) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups()
    )
    width, height = width * 2, height * 2
    svg = re.sub(r'<svg style="[^"]*"', "<svg", svg, count=1)
    svg = svg.replace("<svg ", f'<svg width="{width}" height="{height}" ', 1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "svg.html"
        page.write_text(
            f'<html><body style="margin:0;background:#fff">{svg}</body></html>', encoding="utf-8"
        )
        command = [
            str(pdf.find_browser()),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--user-data-dir={Path(tmp) / 'profile'}",
            f"--window-size={width},{height}",
            f"--screenshot={out}",
            page.as_uri(),
        ]
        subprocess.run(command, check=True, timeout=120, capture_output=True)
    return width, height


def inline_code_colours(page: str) -> str:
    """Pygments marks code with CSS classes; Word's import needs the styles inline."""
    styles = HtmlFormatter(style="default").class2style

    def span(match: re.Match) -> str:
        style = styles.get(match[1], ("",))[0]
        return f'<span style="{style}">' if style else "<span>"

    return re.sub(r'<span class="([\w-]+)">', span, page)


def word_html(page: str) -> str:
    """The PDF's HTML, simplified for Word's HTML import."""
    body = re.search(r"<body>(.*)</body>", page, flags=re.S)[1]

    # The diagram: Word does not read inline SVG.
    def diagram(match: re.Match) -> str:
        png = pdf.BUILD_DIR / "00_architecture.png"
        width_pct = re.search(r'style="width:([\d.]+)%', match[0])[1]
        svg_to_png(match[0], png)
        return f'<img src="{png.as_uri()}" style="width:{width_pct}%" alt="">'

    body = re.sub(r"<svg .*?</svg>", diagram, body, flags=re.S)

    # Pictures: width and height in pixels (Word keeps neither a percentage nor the ratio).
    def picture(match: re.Match) -> str:
        width = round(CONTENT_WIDTH_PX * float(match[2]) / 100)
        with Image.open(url2pathname(urlparse(match[1]).path)) as image:
            height = round(width * image.height / image.width)
        return f'<img src="{match[1]}" width="{width}" height="{height}"'

    body = re.sub(r'<img src="([^"]+)" style="width:([\d.]+)%"', picture, body)
    body = inline_code_colours(body)
    body = body.replace("</pre>", "</pre>" + SPACER)  # Word keeps no margin after code

    # Contents: Word builds its own, with page numbers.
    body = re.sub(
        r'<nav class="toc">.*?</nav>',
        f'{PAGE_BREAK}<p class="toc-title">Contents</p><p>[[TOC]]</p>',
        body,
        flags=re.S,
    )
    # Page numbers become PAGEREF fields (see the PowerShell script).
    body = re.sub(
        r'<a class="pageref" href="(#[\w-]+)">[^<]*</a>', rf'<a href="\1">{PAGE_REF_MARK}</a>', body
    )
    # File names in Part 3 are not headings, so they stay out of the contents.
    body = re.sub(
        r'<div class="listing"><h3 id="([\w-]+)">(.*?)</h3><div class="file-info">(.*?)</div>',
        r'<div class="listing"><p class="listing-title" id="\1">\2</p><p class="file-info">\3</p>',
        body,
    )
    body = re.sub(r'<div class="excerpt-head">(.*?)</div>', r'<p class="excerpt-head">\1</p>', body)
    body = re.sub(
        r'<div class="(caption|nb-cell-label)"([^>]*)>(.*?)</div>', r'<p class="\1"\2>\3</p>', body
    )
    body = body.replace("<figcaption>", '<p class="figcaption">').replace("</figcaption>", "</p>")
    body = re.sub(r"<figure([^>]*)>", r'<div class="figure"\1>', body).replace(
        "</figure>", "</div>"
    )
    body = re.sub(r"</?(?:section|nav|main)\b[^>]*>", "", body)
    body = re.sub(r'<div class="module">(.*?)</div>', r'<p class="module">\1</p>', body)
    body = re.sub(r'<h1 class="title">(.*?)</h1>', r'<p class="title">\1</p>', body)
    body = re.sub(r'<div class="subtitle">(.*?)</div>', r'<p class="subtitle">\1</p>', body)
    body = body.replace('<div class="spacer"></div>', "")

    # Page breaks: after the cover, before each part and each numbered section.
    body = re.sub(r'(<h2 id="submission-checklist")', rf"{PAGE_BREAK}\1", body, count=1)
    body = re.sub(
        r'<table class="meta">.*?</table>',  # the cover's details: no lines
        lambda m: m[0].replace("<td>", '<td style="border:none;padding:2pt 18pt 2pt 0">'),
        body,
        flags=re.S,
    )
    body = re.sub(r'(<h1 [^>]*class="part")', rf"{PAGE_BREAK}\1", body)
    body = re.sub(r'(</h1>\s*<h2 [^>]*?) class="section"', r"\1", body)  # part title + section
    body = re.sub(r'(<h2 [^>]*class="section")', rf"{PAGE_BREAK}\1", body)
    body = body.replace('<div class="page-break"></div>', PAGE_BREAK)

    # Ids become bookmarks (<a name>), and links point at them.
    names = bookmark_names(body)
    body = re.sub(
        r'<(\w+)([^>]*?)\sid="([\w-]+)"([^>]*)>',
        lambda m: f'<{m[1]}{m[2]}{m[4]}><a name="{names[m[3]]}"></a>',
        body,
    )
    body = re.sub(r'href="#([\w-]+)"', lambda m: f'href="#{names.get(m[1], m[1])}"', body)

    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<title>{html.escape(pdf.read_report(pdf.REPORT_DIR / 'report.md', {})[0]['title'])}"
        f"</title><style>{WORD_CSS}</style></head><body>{body}</body></html>"
    )


# --- Word ---------------------------------------------------------------------------------

POWERSHELL = r"""
param([string]$Html, [string]$Docx, [string]$CheckPdf)
$ErrorActionPreference = 'Stop'
$mm = 72 / 25.4
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Html, $false, $false, $false)
    $doc.ActiveWindow.View.Type = 3  # print layout

    $setup = $doc.PageSetup
    $setup.PaperSize = 7  # A4
    $setup.TopMargin = 18 * $mm; $setup.BottomMargin = 18 * $mm
    $setup.LeftMargin = 17 * $mm; $setup.RightMargin = 17 * $mm
    $setup.FooterDistance = 9 * $mm
    $setup.DifferentFirstPageHeaderFooter = -1  # no footer on the cover

    # Embed the pictures instead of linking to files on this computer.
    foreach ($shape in @($doc.InlineShapes)) {
        if ($shape.LinkFormat -ne $null) {
            $shape.LinkFormat.SavePictureWithDocument = $true
            $shape.LinkFormat.BreakLink()
        }
    }

    # Page numbers: links whose text is the mark become PAGEREF fields.
    $links = @($doc.Hyperlinks)
    for ($i = $links.Count - 1; $i -ge 0; $i--) {
        $link = $links[$i]
        if ($link.TextToDisplay -eq '#' -and $link.SubAddress) {
            $target = $link.SubAddress
            $range = $link.Range
            $link.Delete()
            $range.Text = ''
            $null = $doc.Fields.Add($range, 37, "$target \h", $false)
        }
    }

    # Contents: Word's own table of contents (headings 1 to 3).
    $find = $doc.Content
    if ($find.Find.Execute('[[TOC]]')) {
        $find.Text = ''
        $null = $doc.TablesOfContents.Add($find, $true, 1, 3)
    }

    # Footer: title on the left, "Page X of Y" on the right.
    $footer = $doc.Sections.Item(1).Footers.Item(1)
    $range = $footer.Range
    $range.Text = "AIGW201 Coursework: Retail Manager AI Assistant`tPage "
    $range.Font.Name = 'Segoe UI'; $range.Font.Size = 8; $range.Font.Color = 0x988F8A
    $range.ParagraphFormat.TabStops.ClearAll()
    $right = $setup.PageWidth - $setup.LeftMargin - $setup.RightMargin
    $null = $range.ParagraphFormat.TabStops.Add($right, 2)
    $range = $footer.Range; $range.MoveEnd(1, -1) | Out-Null; $range.Collapse(0)
    $null = $doc.Fields.Add($range, 33)
    $range = $footer.Range; $range.MoveEnd(1, -1) | Out-Null; $range.Collapse(0)
    $range.InsertAfter(' of ')
    $range = $footer.Range; $range.MoveEnd(1, -1) | Out-Null; $range.Collapse(0)
    $null = $doc.Fields.Add($range, 26)

    $doc.Repaginate()
    $null = $doc.TablesOfContents.Item(1).Update()
    $doc.Repaginate()
    $null = $doc.Fields.Update()

    $doc.SaveAs2($Docx, 16)
    $doc.ExportAsFixedFormat($CheckPdf, 17)
    Write-Output ("pages: " + $doc.ComputeStatistics(2))
    $doc.Close($false)
} finally {
    $word.Quit()
}
"""


def run_word(page: Path) -> None:
    script = pdf.BUILD_DIR / "word_export.ps1"
    script.write_text(POWERSHELL, encoding="utf-8-sig")  # BOM: Windows PowerShell reads UTF-8
    OUTPUT_DOCX.unlink(missing_ok=True)
    command = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-Html",
        str(page),
        "-Docx",
        str(OUTPUT_DOCX),
        "-CheckPdf",
        str(CHECK_PDF),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1200)
    if result.returncode != 0 or not OUTPUT_DOCX.exists():
        raise SystemExit("Word could not export the report:\n" + result.stderr + result.stdout)
    print(result.stdout.strip())


def main() -> None:
    page, _ = pdf.build_html(pdf.page_numbers(pdf.OUTPUT_PDF))
    WORD_HTML.write_text(word_html(page.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"HTML for Word: {WORD_HTML.relative_to(pdf.ROOT)}")
    run_word(WORD_HTML)
    size_mb = OUTPUT_DOCX.stat().st_size / 1024 / 1024
    print(f"{OUTPUT_DOCX.relative_to(pdf.ROOT)}: {size_mb:.2f} MB")


if __name__ == "__main__":
    sys.exit(main())
