"""Export the Markdown handoff guide to standalone HTML and a readable PDF.

Documentation-only dependencies: reportlab and pillow. Run from any directory.
"""
from html import escape
from pathlib import Path
import re

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    Flowable, Image, KeepTogether, LongTable, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, TableStyle,
)

HERE = Path(__file__).resolve().parent
WIDTH = 504


def tokens(text):
    lines = text.splitlines()
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith('```'):
            code = []
            index += 1
            while index < len(lines) and not lines[index].startswith('```'):
                code.append(lines[index])
                index += 1
            result.append(('code', '\n'.join(code)))
            index += 1
            continue
        if line.startswith('|'):
            rows = []
            while index < len(lines) and lines[index].startswith('|'):
                row = [cell.strip() for cell in lines[index].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', cell) for cell in row):
                    rows.append(row)
                index += 1
            result.append(('table', rows))
            continue
        match = re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)', line)
        if match:
            result.append(('image', match.groups()))
        elif line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            result.append(('heading', (level, line[level:].strip())))
        elif line.startswith('- '):
            result.append(('bullet', line[2:]))
        elif re.match(r'^\d+\. ', line):
            result.append(('number', line))
        else:
            result.append(('paragraph', line))
        index += 1
    return result


def rich(text, html=False):
    text = escape(text, quote=False)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)',
                  lambda match: '<a href="' + escape(match[2], quote=True) + '">' + match[1] + '</a>' if html
                  else '<link href="' + escape(match[2], quote=True) + '" color="#234d65">' + match[1] + '</link>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'`([^`]+)`', r'<code>\1</code>' if html else r'<font name="Courier">\1</font>', text)
    return text


def html_export(parts):
    body = []
    anchors = []
    for kind, value in parts:
        if kind == 'heading':
            level, title = value
            anchor = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
            body.append(f'<h{level} id="{anchor}">{rich(title, True)}</h{level}>')
            if level == 2:
                anchors.append(f'<li><a href="#{anchor}">{escape(title)}</a></li>')
        elif kind == 'code':
            body.append('<pre><code>' + escape(value) + '</code></pre>')
        elif kind == 'table':
            table = ['<div class="table-scroll"><table>']
            for index, row in enumerate(value):
                tag = 'th' if index == 0 else 'td'
                table.append('<tr>' + ''.join(f'<{tag}>{rich(cell, True)}</{tag}>' for cell in row) + '</tr>')
            table.append('</table></div>')
            body.append(''.join(table))
        elif kind == 'image':
            alt, path = value
            body.append(f'<figure><img src="{escape(path, quote=True)}" alt="{escape(alt, quote=True)}"><figcaption>{escape(alt)}</figcaption></figure>')
        else:
            prefix = '• ' if kind == 'bullet' else ''
            body.append('<p>' + prefix + rich(value, True) + '</p>')
    style = '''body{font:16px/1.6 Arial,sans-serif;color:#24313a;background:#fff;margin:0}main{max-width:1050px;margin:auto;padding:32px 28px 64px}h1{font-size:32px;line-height:1.25}h2{font-size:25px;margin-top:44px}h3{font-size:20px;margin-top:30px}a{color:#195375}nav{background:#f5f7f8;padding:18px 24px;margin:28px 0}nav ol{columns:2;padding-left:22px}pre{background:#f4f6f8;padding:16px;overflow:auto;line-height:1.45;font-size:13px}code{font-family:Consolas,monospace;overflow-wrap:anywhere}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{border-bottom:1px solid #ccd4da;text-align:left;vertical-align:top;padding:10px 12px}th{background:#f4f6f8}figure{margin:25px 0}img{max-width:100%;height:auto}figcaption{font-size:13px;color:#576873;margin-top:6px}@media(max-width:650px){main{padding:18px}nav ol{columns:1}h1{font-size:26px}}@media print{nav{display:none}main{padding:0}pre{white-space:pre-wrap}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}}'''
    navigation = '<nav aria-label="Guide contents"><strong>Contents</strong><ol>' + ''.join(anchors) + '</ol></nav>'
    body.insert(3, navigation)
    (HERE / 'index.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PanNuke Developer How-To Guide</title><style>' + style + '</style></head><body><main>' + '\n'.join(body) + '</main></body></html>')


class Pipeline(Flowable):
    def __init__(self):
        super().__init__()
        self.width = WIDTH
        self.height = 138

    def draw(self):
        canvas = self.canv
        steps = [(['256 x 256 patch', 'Frozen HoVer-Net']),
                 (['Masks + six TP', 'probabilities']),
                 (['Pool each nucleus', 'Joint type-set WCSP']),
                 (['Same masks', 'Revised types'])]
        for index, labels in enumerate(steps):
            x = index * 130
            canvas.setFillColor(colors.HexColor('#f5f7f8'))
            canvas.setStrokeColor(colors.HexColor('#647783'))
            canvas.rect(x, 70, 114, 48, fill=1, stroke=1)
            canvas.setFillColor(colors.HexColor('#202b35'))
            canvas.setFont('Helvetica', 8)
            canvas.drawCentredString(x + 57, 99, labels[0])
            canvas.drawCentredString(x + 57, 85, labels[1])
            if index < 3:
                canvas.line(x + 114, 94, x + 127, 94)
                canvas.line(x + 123, 97, x + 127, 94)
                canvas.line(x + 123, 91, x + 127, 94)
        canvas.setFont('Helvetica', 8)
        canvas.drawCentredString(317, 40, 'Breast fit GT: learn type-set prior')
        canvas.line(317, 48, 317, 65)
        canvas.line(314, 61, 317, 65)
        canvas.line(320, 61, 317, 65)
        canvas.drawCentredString(WIDTH / 2, 13, 'Background stays fixed. Optimization reads only the current patch.')


def pdf_export(parts):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='GuideTitle', fontName='Helvetica-Bold', fontSize=23, leading=28, spaceAfter=14))
    styles.add(ParagraphStyle(name='GuideH2', fontName='Helvetica-Bold', fontSize=15, leading=19, spaceBefore=19, spaceAfter=9, keepWithNext=True))
    styles.add(ParagraphStyle(name='GuideH3', fontName='Helvetica-Bold', fontSize=11, leading=15, spaceBefore=13, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle(name='GuideBody', fontName='Helvetica', fontSize=9.5, leading=14, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle(name='GuideCell', fontName='Helvetica', fontSize=8.5, leading=11.5, splitLongWords=True))
    styles.add(ParagraphStyle(name='GuideCaption', fontName='Helvetica-Oblique', fontSize=8, leading=11, textColor=colors.HexColor('#596871'), spaceAfter=12))
    story = []
    skip = set()
    for part_index, (kind, value) in enumerate(parts):
        if part_index in skip:
            continue
        if kind == 'heading':
            level, title = value
            style = styles['GuideTitle' if level == 1 else 'GuideH2' if level == 2 else 'GuideH3']
            story.append(Paragraph(rich(title), style))
        elif kind == 'code':
            maximum = max([stringWidth(line, 'Courier', 7.5) for line in value.splitlines()] or [0])
            size = min(7.5, 7.5 * (WIDTH - 16) / max(maximum, 1))
            size = max(6, round(size * 2) / 2)
            style = ParagraphStyle('CodeBlock', fontName='Courier', fontSize=size, leading=size * 1.4,
                                   backColor=colors.HexColor('#f4f6f8'), borderPadding=7, spaceBefore=3, spaceAfter=12)
            story.append(KeepTogether([Preformatted(value, style)]))
        elif kind == 'table':
            count = len(value[0])
            widths = {2: [150, 354], 3: [180, 95, 229], 4: [105, 189, 65, 145]}.get(count, [WIDTH / count] * count)
            if value[0][0] == 'Stage':
                widths = [110, 254, 140]
            rows = [[Paragraph(rich(cell), styles['GuideCell']) for cell in row] for row in value]
            table = LongTable(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eef2f5')),
                ('LINEBELOW', (0, 0), (-1, -1), .35, colors.HexColor('#cdd5da')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LEFTPADDING', (0, 0), (-1, -1), 7), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
                ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.extend([KeepTogether([table]) if len(value) <= 10 else table, Spacer(1, 10)])
        elif kind == 'image':
            alt, path = value
            if path.endswith('.svg'):
                picture = Pipeline()
            else:
                with PillowImage.open(HERE / path) as image:
                    width, height = image.size
                scale = min(WIDTH / width, 265 / height)
                picture = Image(str(HERE / path), width=width * scale, height=height * scale)
            group = [picture, Paragraph(escape(alt), styles['GuideCaption'])]
            if part_index + 1 < len(parts) and parts[part_index + 1][0] == 'paragraph':
                group.append(Paragraph(rich(parts[part_index + 1][1]), styles['GuideBody']))
                skip.add(part_index + 1)
            story.append(KeepTogether(group))
        else:
            prefix = '• ' if kind == 'bullet' else ''
            story.append(Paragraph(prefix + rich(value), styles['GuideBody']))
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#667782'))
        canvas.drawString(54, 30, 'PanNuke developer guide   /   2 December 2026')
        canvas.drawRightString(558, 30, str(doc.page))
    doc = SimpleDocTemplate(str(HERE / 'PanNuke_HowTo.pdf'), pagesize=letter, leftMargin=54, rightMargin=54,
                            topMargin=45, bottomMargin=48, title='PanNuke Developer How-To Guide', author='CSCI 401 PanNuke workstream')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parts = tokens((HERE / 'README.md').read_text())
    html_export(parts)
    pdf_export(parts)
    print('Exported index.html and PanNuke_HowTo.pdf from README.md')


if __name__ == '__main__':
    main()
