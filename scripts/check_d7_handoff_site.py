"""Read-only validation of the D7 handoff site and its generated guide copies."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
SITE = DOCS / 'site'

class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.ids = []
        self.missing_alt = []
        self.feed(path.read_text())
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.append(attrs['id'])
        for key in ('href', 'src'):
            if attrs.get(key):
                self.links.append(attrs[key])
        if tag == 'img' and not attrs.get('alt'):
            self.missing_alt.append(attrs.get('src'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    errors = []
    checked = 0
    files = sorted(SITE.rglob('*.html')) + [DOCS/'deliverable7/index.html']
    for file in files:
        page = Page(file)
        if len(page.ids) != len(set(page.ids)):
            errors.append(f'Duplicate IDs: {file.relative_to(ROOT)}')
        if page.missing_alt:
            errors.append(f'Images missing alt text: {file.relative_to(ROOT)}')
        for target in page.links:
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            destination = (file.parent/unquote(url.path)).resolve() if url.path else file
            if destination.is_dir():
                destination = destination/'index.html'
            checked += 1
            if not destination.is_file():
                errors.append(f'{file.relative_to(ROOT)}: missing {target}')
            elif url.fragment and destination.suffix == '.html' and unquote(url.fragment) not in Page(destination).ids:
                errors.append(f'{file.relative_to(ROOT)}: missing anchor {target}')
    manifest = json.loads((SITE/'source_manifest.json').read_text())
    for row in manifest['files']:
        for key in ('source','output'):
            path = ROOT/row[key]
            if not path.is_file() or digest(path) != row[key+'_sha256']:
                errors.append(f'Stale manifest entry: {row[key]}')
        if row['source'].endswith('.pdf') and (ROOT/row['source']).read_bytes() != (ROOT/row['output']).read_bytes():
            errors.append(f'PDF copy differs: {row["output"]}')
    result = {'passed':not errors,'html_pages_checked':len(files),'local_references_checked':checked,
              'guide_files_hashed':len(manifest['files']),'errors':errors,
              'scope':'Local explicit href/src targets, HTML anchors, duplicate IDs, image alt text, guide hashes and byte-identical PDFs; external links and browser rendering are separate checks.'}
    print(json.dumps(result,indent=2))
    if errors:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
