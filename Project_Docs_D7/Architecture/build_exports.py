"""Export the architecture reference and runbook Markdown to standalone HTML and PDF.

Documentation-only dependencies: reportlab and pillow (and matplotlib for
make_diagrams.py). Run from any directory after editing README.md or RUNBOOK.md:

    python Project_Docs_D7/Architecture/make_diagrams.py
    python Project_Docs_D7/Architecture/build_exports.py

Writes index.html + Architecture_Reference.pdf (from README.md) and
runbook.html + Operations_Runbook.pdf (from RUNBOOK.md).
"""
from html import escape
from pathlib import Path, PurePosixPath
import re

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image, KeepTogether, LongTable, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, TableStyle,
)

HERE = Path(__file__).resolve().parent
REPOSITORY_URL = "https://github.com/urvib3/csci-401-capstone-histopathology/blob/main/"
FOLDER_IN_REPOSITORY = PurePosixPath("Project_Docs_D7/Architecture")
PAGE_WIDTH = 504  # points of usable width on a letter page with 54 pt margins

DOCUMENTS = [
    {"source": "README.md", "html": "index.html", "pdf": "Architecture_Reference.pdf",
     "title": "Architecture and Maintenance Reference"},
    {"source": "RUNBOOK.md", "html": "runbook.html", "pdf": "Operations_Runbook.pdf",
     "title": "Operations Runbook"},
]

# Links between the exported documents, as they should appear on the website.
HTML_LINKS = {
    "README.md": "index.html",
    "RUNBOOK.md": "runbook.html",
    "../PanNuke/README.md": "../PanNuke/index.html",
    "../BCSS/README.md": "../BCSS/index.html",
    "Architecture_Reference.pdf": "Architecture_Reference.pdf",
    "Operations_Runbook.pdf": "Operations_Runbook.pdf",
}


# ---------------------------------------------------------------- Markdown parsing

def parse_markdown(text):
    """Split the small Markdown subset used by these documents into (kind, value) blocks."""
    lines = text.splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        if line.startswith("```"):
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code_lines.append(lines[index])
                index += 1
            blocks.append(("code", "\n".join(code_lines)))
            index += 1
            continue

        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                row = split_table_row(lines[index])
                is_separator = all(re.fullmatch(r":?-+:?", cell) for cell in row)
                if not is_separator:
                    rows.append(row)
                index += 1
            blocks.append(("table", rows))
            continue

        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            blocks.append(("image", image_match.groups()))
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("heading", (level, line[level:].strip())))
        elif line.startswith("- "):
            blocks.append(("bullet", line[2:]))
        elif re.match(r"^\d+\. ", line):
            blocks.append(("number", line))
        else:
            blocks.append(("paragraph", line))
        index += 1
    return blocks


def split_table_row(line):
    """Split a Markdown table row on |, ignoring | inside `code`."""
    cells = []
    current = ""
    inside_code = False
    for character in line.strip().strip("|"):
        if character == "`":
            inside_code = not inside_code
        if character == "|" and not inside_code:
            cells.append(current.strip())
            current = ""
        else:
            current += character
    cells.append(current.strip())
    return cells


def heading_anchor(title):
    plain = re.sub(r"[`*]", "", title.lower())
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


# ---------------------------------------------------------------- links

def github_url(target):
    """Turn a link relative to this folder into a GitHub URL on main."""
    path, anchor = target.split("#", 1) if "#" in target else (target, "")
    resolved = []
    for part in (FOLDER_IN_REPOSITORY / path).parts:
        if part == "..":
            resolved.pop()
        else:
            resolved.append(part)
    url = REPOSITORY_URL + "/".join(resolved)
    if anchor:
        url += "#" + anchor
    return url


def html_link_target(target):
    if target.startswith(("http://", "https://", "#")):
        return target
    path, hash_mark, anchor = target.partition("#")
    if path in HTML_LINKS:
        return HTML_LINKS[path] + hash_mark + anchor
    return github_url(target)


def pdf_link_target(target):
    """PDF readers open web links reliably; in-document anchors are dropped."""
    if target.startswith(("http://", "https://")):
        return target
    if target.startswith("#"):
        return None
    return github_url(target)


# ---------------------------------------------------------------- inline formatting

def inline_html(text):
    text = escape(text, quote=False)

    def link(match):
        label, target = match.group(1), match.group(2)
        return f'<a href="{escape(html_link_target(target), quote=True)}">{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def inline_pdf(text):
    text = escape(text, quote=False)

    def link(match):
        label, target = match.group(1), match.group(2)
        url = pdf_link_target(target)
        if url is None:
            return label
        return f'<link href="{escape(url, quote=True)}" color="#195375">{label}</link>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" size="8.2">\1</font>', text)
    return text


# ---------------------------------------------------------------- HTML export

STYLE = """
body{font:16px/1.6 Arial,Helvetica,sans-serif;color:#24313a;background:#fff;margin:0}
main{max-width:1080px;margin:auto;padding:32px 28px 64px}
h1{font-size:32px;line-height:1.25}h2{font-size:25px;margin-top:44px}h3{font-size:20px;margin-top:30px}
a{color:#195375}
nav{background:#f5f7f8;padding:18px 24px;margin:28px 0}nav ol{columns:2;padding-left:22px;margin:8px 0 0}
pre{background:#f4f6f8;padding:16px;overflow:auto;line-height:1.45;font-size:13px}
code{font-family:Consolas,Menlo,monospace;font-size:.9em;overflow-wrap:anywhere}
.table-scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}
th,td{border-bottom:1px solid #ccd4da;text-align:left;vertical-align:top;padding:9px 11px}
th{background:#f4f6f8}
figure{margin:25px 0}img{max-width:100%;height:auto}
figcaption{font-size:13px;color:#576873;margin-top:6px}
ul,ol.steps{padding-left:24px}
@media(max-width:650px){main{padding:18px}nav ol{columns:1}h1{font-size:26px}}
@media print{nav{display:none}main{padding:0}pre{white-space:pre-wrap}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}}
"""


def export_html(document, blocks):
    body = []
    contents = []
    open_list = None  # "ul" or "ol" while consecutive list items are being written

    for kind, value in blocks:
        list_kind = {"bullet": "ul", "number": "ol"}.get(kind)
        if open_list and list_kind != open_list:
            body.append(f"</{open_list}>")
            open_list = None
        if list_kind and not open_list:
            body.append("<ul>" if list_kind == "ul" else '<ol class="steps">')
            open_list = list_kind

        if kind == "heading":
            level, title = value
            anchor = heading_anchor(title)
            body.append(f'<h{level} id="{anchor}">{inline_html(title)}</h{level}>')
            if level == 2:
                contents.append(f'<li><a href="#{anchor}">{inline_html(title)}</a></li>')
        elif kind == "code":
            body.append("<pre><code>" + escape(value) + "</code></pre>")
        elif kind == "table":
            rows_html = []
            for row_number, row in enumerate(value):
                tag = "th" if row_number == 0 else "td"
                cells = "".join(f"<{tag}>{inline_html(cell)}</{tag}>" for cell in row)
                rows_html.append(f"<tr>{cells}</tr>")
            body.append('<div class="table-scroll"><table>' + "".join(rows_html) + "</table></div>")
        elif kind == "image":
            alt, path = value
            body.append(f'<figure><img src="{escape(path, quote=True)}" alt="{escape(alt, quote=True)}">'
                        f"<figcaption>{escape(alt)}</figcaption></figure>")
        elif kind == "bullet":
            body.append(f"<li>{inline_html(value)}</li>")
        elif kind == "number":
            body.append(f"<li>{inline_html(value.split('. ', 1)[1])}</li>")
        else:
            body.append(f"<p>{inline_html(value)}</p>")
    if open_list:
        body.append(f"</{open_list}>")

    navigation = '<nav aria-label="Contents"><strong>Contents</strong><ol>' + "".join(contents) + "</ol></nav>"
    # Put the contents box after the title and the two introductory paragraphs.
    body.insert(3, navigation)

    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(document["title"])}</title><style>{STYLE}</style></head>'
            '<body><main>' + "\n".join(body) + "</main></body></html>\n")
    (HERE / document["html"]).write_text(page)
    print("wrote", HERE / document["html"])


# ---------------------------------------------------------------- PDF export

def pdf_styles():
    sample = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=sample["BodyText"], fontName="Helvetica",
                          fontSize=9.6, leading=13.2, spaceAfter=5, textColor=colors.HexColor("#24313a"))
    return {
        "body": body,
        "bullet": ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4),
        "cell": ParagraphStyle("cell", parent=body, fontSize=7.9, leading=10, spaceAfter=0),
        "header_cell": ParagraphStyle("header_cell", parent=body, fontSize=7.9, leading=10,
                                      spaceAfter=0, fontName="Helvetica-Bold"),
        "code": ParagraphStyle("code", parent=body, fontName="Courier", fontSize=7.4, leading=9.2,
                               backColor=colors.HexColor("#f4f6f8"), borderPadding=6,
                               leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=9),
        "caption": ParagraphStyle("caption", parent=body, fontSize=8, textColor=colors.HexColor("#576873")),
        1: ParagraphStyle("h1", parent=sample["Heading1"], fontSize=20, leading=24, spaceAfter=10),
        2: ParagraphStyle("h2", parent=sample["Heading2"], fontSize=14.5, leading=18,
                          spaceBefore=14, spaceAfter=6, textColor=colors.HexColor("#1f3b4d")),
        3: ParagraphStyle("h3", parent=sample["Heading3"], fontSize=11.5, leading=14,
                          spaceBefore=10, spaceAfter=4),
        4: ParagraphStyle("h4", parent=sample["Heading4"], fontSize=10, leading=13),
    }


def column_widths(rows):
    """Share the page width between columns by their longest text, within limits."""
    column_count = len(rows[0])
    lengths = []
    for column in range(column_count):
        longest = 0
        for row in rows:
            if column < len(row):
                longest = max(longest, min(len(row[column]), 260))
        lengths.append(max(longest, 12))
    total = sum(lengths)
    widths = [PAGE_WIDTH * length / total for length in lengths]
    minimum = 48
    widths = [max(width, minimum) for width in widths]
    scale = PAGE_WIDTH / sum(widths)
    return [width * scale for width in widths]


def pdf_table(rows, styles):
    data = []
    for row_number, row in enumerate(rows):
        style = styles["header_cell"] if row_number == 0 else styles["cell"]
        data.append([Paragraph(inline_pdf(cell), style) for cell in row])
    table = LongTable(data, colWidths=column_widths(rows), repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f4")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd4da")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def pdf_image(path, caption, styles, heading=None):
    """Use the PNG rendered next to each SVG; reportlab cannot draw SVG directly."""
    png_path = HERE / Path(path).with_suffix(".png")
    with PillowImage.open(png_path) as picture:
        pixel_width, pixel_height = picture.size
    width = PAGE_WIDTH
    height = width * pixel_height / pixel_width
    figure = [Image(str(png_path), width=width, height=height),
              Paragraph(escape(caption), styles["caption"]), Spacer(1, 6)]
    if heading is not None:
        figure.insert(0, heading)
    return KeepTogether(figure)


def export_pdf(document, blocks):
    styles = pdf_styles()
    story = []
    for kind, value in blocks:
        if kind == "heading":
            level, title = value
            story.append(Paragraph(inline_pdf(title), styles[min(level, 4)]))
        elif kind == "code":
            # Keep a short command block intact rather than splitting its recipe.
            story.append(KeepTogether([Preformatted(value, styles["code"],
                                                    maxLineLength=104, newLineChars="  ")]))
        elif kind == "table":
            story.append(pdf_table(value, styles))
            story.append(Spacer(1, 8))
        elif kind == "image":
            alt, path = value
            heading = None
            if story and isinstance(story[-1], Paragraph) and story[-1].style.name in ("h1", "h2", "h3", "h4"):
                heading = story.pop()
            story.append(pdf_image(path, alt, styles, heading))
        elif kind == "bullet":
            story.append(Paragraph(inline_pdf(value), styles["bullet"], bulletText="•"))
        elif kind == "number":
            number, text = value.split(". ", 1)
            story.append(Paragraph(inline_pdf(text), styles["bullet"], bulletText=number + "."))
        else:
            story.append(Paragraph(inline_pdf(value), styles["body"]))

    def footer(canvas, pdf_document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#6b7a84"))
        canvas.drawString(54, 30, f"histo-wcsp · {document['title']}")
        canvas.drawRightString(letter[0] - 54, 30, f"Page {pdf_document.page}")
        canvas.restoreState()

    output = HERE / document["pdf"]
    pdf = SimpleDocTemplate(str(output), pagesize=letter, leftMargin=54, rightMargin=54,
                            topMargin=50, bottomMargin=50, title=document["title"],
                            author="Abhishek Kakolla")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", output)


def check_local_assets(blocks):
    for kind, value in blocks:
        if kind == "image":
            path = value[1]
            for candidate in (HERE / path, (HERE / path).with_suffix(".png")):
                if not candidate.exists():
                    raise FileNotFoundError(f"missing image {candidate}; run make_diagrams.py first")


if __name__ == "__main__":
    for document in DOCUMENTS:
        blocks = parse_markdown((HERE / document["source"]).read_text())
        check_local_assets(blocks)
        export_html(document, blocks)
        export_pdf(document, blocks)
