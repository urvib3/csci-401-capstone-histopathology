"""Recover the exact November 22 BCSS sources without changing the checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[3]
BASE = '476d1b97ab80f3a14b75e0bcca221a273bc80768'
DEFAULT = REPO/'data/runtime/bcss_20261122'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(destination=DEFAULT):
    destination = destination.absolute()
    protocol = json.loads((REPO/'data/fullres_corrections_20261122/protocol.json').read_text())
    manifest = {}
    for name, expected in protocol['files'].items():
        if name.startswith('data/'):
            if sha((REPO/name).read_bytes()) != expected:
                raise ValueError(f'Frozen fit artifact changed: {name}')
            continue
        source = (REPO/name).read_bytes()
        if sha(source) != expected:
            source = subprocess.check_output(['git', 'show', f'{BASE}:{name}'], cwd=REPO)
        if sha(source) != expected:
            raise ValueError(f'Cannot recover exact frozen source: {name}')
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source:
            raise ValueError(f'Refusing to replace an existing runtime source: {target}')
        if not target.exists():
            target.write_bytes(source)
        manifest[name] = expected
    # Python package initializers outside the frozen source list.
    for name in ['experiments/__init__.py', 'experiments/bcss_wcsp/__init__.py',
                 'experiments/bcss_wcsp/multiscale/__init__.py', 'benchmarks/__init__.py',
                 'benchmarks/bcss/__init__.py']:
        source = REPO/name
        if source.exists():
            target = destination/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
    data = destination/'data'
    if not data.exists():
        data.symlink_to(REPO/'data', target_is_directory=True)
    if data.resolve() != (REPO/'data').resolve():
        raise ValueError('Runtime data link points to another checkout')
    # This new runner is separately hashed by its validation protocol.
    runner = REPO/'experiments/bcss_wcsp/multiscale/fullres_followup_validation.py'
    if runner.exists():
        target = destination/runner.relative_to(REPO)
        if target.exists() and target.read_bytes() != runner.read_bytes():
            raise ValueError('Runner changed; create a new runtime rather than mutating this one')
        if not target.exists():
            shutil.copyfile(runner, target)
        manifest[str(runner.relative_to(REPO))] = sha(runner.read_bytes())
    record = dict(base_commit=BASE, sources=manifest)
    path = destination/'runtime.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError('Runtime manifest changed')
    path.write_text(json.dumps(record, indent=2)+'\n')
    print(f'Exact frozen BCSS runtime: {destination} ({len(manifest)} sources)')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=DEFAULT)
    build(parser.parse_args().destination)
