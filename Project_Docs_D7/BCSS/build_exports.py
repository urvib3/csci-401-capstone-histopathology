"""Rebuild index.html and BCSS_HowTo.pdf from README.md.

Needs markdown-it-py (installed with the BCSS requirements) and, for the PDF,
Google Chrome or Chromium. Run from any directory.
"""
from pathlib import Path
import re
import shutil
import subprocess

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
CHROME = next((path for path in ('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                                 shutil.which('google-chrome'), shutil.which('chromium')) if path and Path(path).exists()), None)
STYLE = ('body{font:16px/1.6 Arial,sans-serif;color:#24313a;background:#fff;margin:0}main{max-width:1050px;margin:auto;padding:32px 28px 64px}'
         'h1{font-size:32px;line-height:1.25}h2{font-size:25px;margin-top:44px}h3{font-size:20px;margin-top:30px}a{color:#195375}'
         'pre{background:#f4f6f8;padding:16px;overflow:auto;line-height:1.45;font-size:13px}code{font-family:Consolas,Menlo,monospace;overflow-wrap:anywhere}'
         '.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}'
         'th,td{border-bottom:1px solid #ccd4da;text-align:left;vertical-align:top;padding:10px 12px}th{background:#f4f6f8}img{max-width:100%;height:auto}'
         '@media(max-width:650px){main{padding:18px}h1{font-size:26px}}'
         '@media print{body{font-size:11pt}main{padding:0;max-width:none}pre{white-space:pre-wrap;font-size:9pt}table{font-size:9pt}'
         'h2,h3{break-after:avoid}img,tr,pre{break-inside:avoid}}@page{margin:16mm 14mm}')


def main():
    body = MarkdownIt('commonmark').enable('table').render((HERE / 'README.md').read_text())
    body = re.sub(r'<(h[1-3])>(.*?)</\1>', lambda m: f'<{m[1]} id="{re.sub(r"[^a-z0-9]+", "-", re.sub(r"<.*?>", "", m[2]).lower()).strip("-")}">{m[2]}</{m[1]}>', body)
    body = body.replace('<table>', '<div class="table-scroll"><table>').replace('</table>', '</table></div>')
    (HERE / 'index.html').write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>BCSS Developer How-To Guide</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>\n')
    if not CHROME:
        raise SystemExit('index.html written. Chrome or Chromium not found, so the PDF was not rebuilt.')
    subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                    f'--print-to-pdf={HERE / "BCSS_HowTo.pdf"}', (HERE / 'index.html').as_uri()], check=True)


if __name__ == '__main__':
    main()
