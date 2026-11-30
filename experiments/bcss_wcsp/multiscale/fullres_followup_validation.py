"""Fixed-choice validation of the November 22 presence and region candidates.

Run inside the exact recovered runtime produced by frozen_runtime.py. Cached
predictions are reused; no inference, fitting, or validation tuning occurs.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.bcss_wcsp.multiscale import fullres_corrections as correction
from experiments.bcss_wcsp.multiscale.fullres_expanded import digest, save_arrays, save_json
from experiments.bcss_wcsp.multiscale.convergence_solver import make_solver
from experiments.bcss_wcsp.multiscale.correction_methods import presence_problem, solve_with_regions, edit_counts
from wcsp.config import ProblemConfig
from wcsp.model import build_problem
from wcsp.evaluate.pixel import pixel_report
from wcsp.evaluate.compare import paired_bootstrap
from wcsp.solve.instrumentation import capture_events, iteration_totals

ROOT = REPO/'data/fullres_followup_val_20261129'
DEV = REPO/'data/fullres_corrections_20261122'
VALIDATION = REPO/'data/fullres_multiscale_val_20261115'
NAMES = ('temp1_mu0', 'temp1_mu1', 'presence4000_mu1', 'regions_components_mu0')


def selected_treatments(protocol):
    rows = {row['name']: row for row in protocol['treatments']}
    result = [copy.deepcopy(rows[name]) for name in NAMES]
    for row in result:
        row['config']['dataset']['split'] = 'val'
    return result


def freeze(root, dev_root=DEV, validation=VALIDATION):
    if (root/'protocol.json').exists():
        verify(root)
        return
    source = correction.verify(dev_root)
    old = json.loads((validation/'protocol.json').read_text())
    records = old['samples']
    if (old['validation_tiles'] != 4028 or len(records) != 3229 or len(old['ignored_tiles']) != 799
            or len({r['id'] for r in records}) != 3229
            or len({r['index'] for r in records}) != 3229
            or len({r['roi'] for r in records}) != 45):
        raise ValueError('Expected the complete original full-validation population')
    if {r['roi'] for r in records} & {r['roi'] for r in source['samples']}:
        raise ValueError('Development and validation ROIs overlap')
    for name in ('presence4000_mu1', 'regions_components_mu0'):
        directory = dev_root/'runs'/name/'dev/samples'
        if len(list(directory.glob('*.json'))) != 185:
            raise ValueError(f'Selected candidate lacks complete development results: {name}')
    protocol = dict(created=datetime.now(timezone.utc).isoformat(), split='val',
        source_root=str(validation.resolve()), source_protocol_sha256=digest(validation/'protocol.json'),
        dev_root=str(dev_root.resolve()), dev_protocol_sha256=digest(dev_root/'protocol.json'),
        runner_sha256=digest(Path(__file__)), model_sha256=source['model_sha256'],
        samples=records, ignored_tiles=old['ignored_tiles'], validation_tiles=4028,
        baseline=old['baseline'], treatments=selected_treatments(source),
        selection='Fixed before these runs: presence gamma=4000, mu=1; connected-region moves mu=0; uncapped mu=0/1 controls. No validation search.',
        interpretation='Follow-up on a previously inspected validation cohort; exploratory confirmation, not a new unseen test set.',
        source_recovery='Exact November 22 correction source hashes, recovered from base commit 476d1b9 where needed.',
        region_budget=source['region_budget'])
    save_json(root/'protocol.json', protocol)
    print(f'Frozen four arms on {len(records)} scored validation tiles, 799 ignored.', flush=True)


def verify(root):
    protocol = json.loads((root/'protocol.json').read_text())
    correction.verify(Path(protocol['dev_root']))
    for path, checksum in [(Path(protocol['source_root'])/'protocol.json', protocol['source_protocol_sha256']),
                           (Path(protocol['dev_root'])/'protocol.json', protocol['dev_protocol_sha256']),
                           (Path(__file__), protocol['runner_sha256'])]:
        if digest(path) != checksum:
            raise ValueError(f'Frozen validation provenance changed: {path}')
    return protocol


def solve(root, treatment, shard=0, shards=256, smoke=False):
    protocol = verify(root)
    row = protocol['treatments'][treatment]
    directory = root/('smoke' if smoke else 'runs')/row['name']/'val/samples'
    directory.mkdir(parents=True, exist_ok=True)
    prior = json.loads((Path(protocol['dev_root'])/'presence_prior.json').read_text())['cost']
    checksum = digest(root/'protocol.json')
    records = protocol['samples'][:1] if smoke else protocol['samples'][shard::shards]
    for record in records:
        path = directory/f"{record['index']:04d}.json"
        if path.exists() and path.with_suffix('.npz').exists():
            old = json.loads(path.read_text())
            if (old['id'] != record['id'] or old['protocol_sha256'] != checksum
                    or not old['converged'] or old['audit']['improving_variables']):
                raise ValueError('Invalid existing completion record')
            continue
        source = Path(protocol['source_root'])/'inputs'/f"{record['index']:04d}.npz"
        if digest(source) != record['sha256']:
            raise ValueError(f'Cached validation input changed: {source}')
        with np.load(source) as z:
            if str(z['id']) != record['id'] or z['probs'].shape != (5,512,512):
                raise ValueError('Wrong validation tile or resolution')
            probs, target = z['probs'].astype(np.float32), z['target']
        initial = probs.argmax(0)
        problem = build_problem(probs, ProblemConfig.from_dict(row['config']['problem']))
        presence = None
        if row['family'] == 'presence':
            problem, presence = presence_problem(problem, prior, row['gamma'])
        solver = make_solver(row['config']['solver'])
        print(f"START {row['name']} {record['index']:04d}", flush=True)
        attempt = uuid.uuid4().hex
        with path.with_suffix('.iterations.jsonl').open('a', buffering=1) as stream:
            def sink(event):
                stream.write(json.dumps(dict(timestamp=time.time(), attempt_id=attempt, id=record['id'], **event))+'\n')
            with capture_events(sink):
                init = problem.unary.argmin(-1)
                result = (solve_with_regions(solver, problem, init) if row['family'] == 'region_moves'
                          else solver.solve(problem, init))
        if not result.stats['converged'] or result.stats['audit']['improving_variables']:
            raise ValueError('Refusing an unaudited completion')
        if presence is not None:
            presence['forbidden_pixels'] = int(sum((result.labels==k).sum() for k in range(5)
                                                  if not presence['chosen'] & (1 << k)))
            if presence['forbidden_pixels']:
                raise ValueError('Presence exclusion was violated')
        save_arrays(path.with_suffix('.npz'), record, initial, result.labels, result.levels, target)
        save_json(path, dict(id=record['id'], index=record['index'], roi=record['roi'],
            treatment=row['name'], protocol_sha256=checksum, converged=True,
            audit=result.stats['audit'], seconds=result.seconds, rounds=result.stats['rounds'],
            hierarchy_energy=result.energy, presence=presence, edits=edit_counts(initial,result.labels,target),
            **iteration_totals(result.stats), stats=result.stats))
        print(f"DONE {row['name']} {record['index']:04d}: {result.seconds:.1f}s", flush=True)


def read_completion(directory, record, checksum):
    path = directory/f"{record['index']:04d}.json"
    if not path.exists() or not path.with_suffix('.npz').exists():
        return None
    out = json.loads(path.read_text())
    if (out['id'] != record['id'] or out['index'] != record['index']
            or out['protocol_sha256'] != checksum or not out['converged']
            or out['audit']['improving_variables']):
        raise ValueError(f'Invalid audited result: {path}')
    with np.load(path.with_suffix('.npz')) as z:
        if str(z['id']) != record['id']:
            raise ValueError('Confusion matrix ID mismatch')
        return out, z['argmax_confusion'], z['wcsp_confusion']


def report(root):
    protocol = verify(root)
    checksum = digest(root/'protocol.json')
    groups = [r['roi'] for r in protocol['samples']]
    rows, matrices = [], {}
    for treatment in protocol['treatments']:
        directory = root/'runs'/treatment['name']/'val/samples'
        with ThreadPoolExecutor(max_workers=16) as pool:
            found = list(pool.map(lambda r: read_completion(directory,r,checksum), protocol['samples']))
        present = [r for r in found if r is not None]
        row = dict(name=treatment['name'], control=treatment['control'], samples=len(present),
                   expected=len(found), status='Complete' if len(present)==len(found) else 'Incomplete')
        if row['status']=='Complete':
            outputs, before, after = zip(*present)
            before, after = np.array(before), np.array(after)
            if not np.isclose(pixel_report(before.sum(0))['mIoU'], protocol['baseline']['mIoU'], atol=1e-12):
                raise ValueError('Validation baseline population mismatch')
            row.update(metrics=pixel_report(after.sum(0)),
                mean_seconds=float(np.mean([r['seconds'] for r in outputs])),
                mean_rounds=float(np.mean([r['rounds'] for r in outputs])),
                icm_sweeps=sum(r['icm_sweeps'] for r in outputs),
                vs_unet=paired_bootstrap(before, after, groups),
                edits={k:sum(r['edits']['all'][k] for r in outputs)
                       for k in ('fixes','breaks','changed','wrong_to_wrong')})
            matrices[row['name']] = after
        rows.append(row)
    for row in rows:
        if row['name'] in matrices and row['control'] in matrices:
            row['vs_control'] = paired_bootstrap(matrices[row['control']],matrices[row['name']],groups)
    summary = dict(created=datetime.now(timezone.utc).isoformat(), split='val',
                   validation_tiles=protocol['validation_tiles'], scored=len(protocol['samples']),
                   ignored=len(protocol['ignored_tiles']), baseline=protocol['baseline'],
                   protocol_sha256=checksum, interpretation=protocol['interpretation'], results=rows)
    save_json(root/'summary.json',summary)
    np.savez_compressed(root/'confusions.npz', ids=np.array([r['id'] for r in protocol['samples']]),
                        rois=np.array(groups), **matrices)
    lines=['# BCSS fixed-choice full-validation follow-up','',protocol['interpretation'],'',
           '| Method | Completed | mIoU | Mean seconds | Status |', '|---|---:|---:|---:|---|']
    for row in rows:
        score=f"{row['metrics']['mIoU']:.6f}" if 'metrics' in row else '—'
        seconds=f"{row['mean_seconds']:.1f}" if 'mean_seconds' in row else '—'
        lines.append(f"| {row['name']} | {row['samples']}/{row['expected']} | {score} | {seconds} | {row['status']} |")
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze','verify','solve','smoke','report'])
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--treatment',type=int,default=0)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=256)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards or not 0<=args.treatment<len(NAMES):
        parser.error('Invalid treatment or shard')
    root=args.root.resolve()
    if args.command=='freeze': freeze(root)
    elif args.command=='verify': verify(root); print('Frozen follow-up protocol verified')
    elif args.command=='report': report(root)
    elif args.command=='smoke':
        for t in range(4): solve(root,t,smoke=True)
        save_json(root/'smoke_passed.json',dict(passed=True,treatments=list(NAMES)))
    else: solve(root,args.treatment,args.shard,args.shards)
