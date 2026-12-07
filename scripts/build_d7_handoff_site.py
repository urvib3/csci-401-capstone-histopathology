"""Publish the existing D7 guide exports into the GitHub Pages /docs tree.

Run from the repository root: python3 scripts/build_d7_handoff_site.py
This copies public documentation only; it does not run model or solver code.
"""
from html import escape
from pathlib import Path
from urllib.parse import urlsplit, unquote
import hashlib
import json
import os
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'Project_Docs_D7'
SITE = ROOT / 'docs/site'
GITHUB = 'https://github.com/urvib3/csci-401-capstone-histopathology/'
FOLDERS = ('PanNuke', 'BCSS', 'Architecture')
PAGES = {'PanNuke/README.md':'PanNuke/index.html', 'BCSS/README.md':'BCSS/index.html',
         'Architecture/README.md':'Architecture/index.html', 'Architecture/RUNBOOK.md':'Architecture/runbook.html'}

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rewrite_link(target, source_file, output_file, copied):
    parts = urlsplit(target)
    if target.startswith(GITHUB + 'blob/main/Project_Docs_D7/'):
        destination = ROOT / unquote(parts.path.split('/blob/main/', 1)[1])
    elif parts.scheme or parts.netloc or not parts.path:
        return target
    else:
        destination = (source_file.parent / unquote(parts.path)).resolve()
    try:
        relative = destination.relative_to(SOURCE).as_posix()
    except ValueError:
        relative = None
    if relative in PAGES:
        mapped = SITE / PAGES[relative]
    elif destination in copied:
        mapped = copied[destination]
    else:
        try:
            path = destination.relative_to(ROOT).as_posix()
        except ValueError:
            raise ValueError(f'Unexpected documentation target: {target}')
        kind = 'tree' if destination.is_dir() else 'blob'
        return GITHUB + kind + '/main/' + path + ('#' + parts.fragment if parts.fragment else '')
    return os.path.relpath(mapped, output_file.parent) + ('#' + parts.fragment if parts.fragment else '')

def main():
    SITE.mkdir(parents=True, exist_ok=True)
    copied = {}
    records = []
    for folder in FOLDERS:
        for source in sorted((SOURCE / folder).rglob('*')):
            if not source.is_file() or source.suffix not in ('.html','.pdf','.png','.svg','.json'):
                continue
            output = SITE / source.relative_to(SOURCE)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, output)
            copied[source.resolve()] = output
    for source, output in copied.items():
        if source.suffix == '.html':
            text = source.read_text()
            text = re.sub(r'href="([^"]+)"', lambda m: 'href="' + escape(rewrite_link(m.group(1), source, output, copied), quote=True) + '"', text)
            home = os.path.relpath(SITE/'index.html', output.parent)
            results = os.path.relpath(ROOT/'docs/deliverable7/index.html', output.parent)
            source_url = GITHUB+'tree/main/'+source.parent.relative_to(ROOT).as_posix()
            bar = (f'<div class="handoff-navigation" style="font:14px/1.5 Arial,sans-serif;display:flex;flex-wrap:wrap;gap:16px;border-bottom:1px solid #dce3eb;padding:0 0 16px;margin:0 0 24px" aria-label="Project navigation">'
                   f'<a href="{home}">Documentation home</a><a href="{results}">Research results</a><a href="{source_url}">Source and verification</a></div>')
            text = text.replace('<main>', '<main>'+bar, 1)
            output.write_text(text)
        records.append({'source':source.relative_to(ROOT).as_posix(), 'source_sha256':sha256(source),
                        'output':output.relative_to(ROOT).as_posix(),'output_sha256':sha256(output)})
    manifest = {'scope':'Public D7 guide exports; no data/model/cache copies',
                'architecture_origin_commit':'55a4dff79f889b08e01765f0446151155e839815',
                'integration_note':'Architecture maintenance corrections applied during website integration; see Project_Docs_D7/Architecture/HANDOFF.md.',
                'files':records}
    (SITE/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Published {len(records)} guide assets into docs/site; source/output hashes recorded.')

if __name__ == '__main__':
    main()
