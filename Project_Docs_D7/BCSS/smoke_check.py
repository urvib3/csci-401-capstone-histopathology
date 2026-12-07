"""Check the shared BCSS inputs and run the four validated WCSP methods on one tile.

No dataset download, GPU or U-Net inference: it reads the Git LFS probability
tiles in data/fullres_multiscale_20261115/. Needs the BCSS requirements
(experiments/bcss_wcsp/requirements-training.txt). Read-only unless --output is given.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.bcss_wcsp.multiscale.convergence_solver import make_solver  # noqa: E402
from experiments.bcss_wcsp.multiscale.correction_methods import presence_problem, solve_with_regions  # noqa: E402
from wcsp.config import ProblemConfig  # noqa: E402
from wcsp.evaluate.pixel import pixel_confusion, pixel_report  # noqa: E402
from wcsp.model import build_problem  # noqa: E402

BUNDLE = REPO / 'data/fullres_multiscale_20261115'
MODEL = REPO / 'models/bcss_fullres_unet'
RESULTS = REPO / 'experiments/bcss_wcsp/results'
CROP = 256  # shortcut: solves the top-left 256 px to keep the check near four minutes; the experiments solve all 512


def sha256(path):
    with path.open('rb') as stream:
        if stream.read(40).startswith(b'version https://git-lfs'):
            raise SystemExit(f'{path} is a Git LFS pointer. Run: git lfs pull')
        stream.seek(0)
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tile', type=int, default=0, help='index in protocol.json (0-184)')
    parser.add_argument('--output', type=Path, help='also write the JSON report here')
    args = parser.parse_args()

    # 1. The published checkpoint and all 185 inputs are the frozen ones.
    wanted = dict(line.split()[::-1] for line in (MODEL / 'SHA256SUMS').read_text().splitlines())
    assert sha256(MODEL / 'best.pt') == wanted['best.pt'], 'Checkpoint differs from SHA256SUMS'
    protocol = json.loads((BUNDLE / 'protocol.json').read_text())
    baseline = np.zeros((5, 5), dtype=np.int64)
    for record in protocol['samples']:
        path = BUNDLE / 'inputs' / f"{record['index']:04d}.npz"
        assert sha256(path) == record['sha256'], f'{path} differs from protocol.json'
        with np.load(path) as tile:
            baseline += pixel_confusion(tile['probs'].argmax(0), tile['target'])
    dev_miou = pixel_report(baseline)['mIoU']
    assert abs(dev_miou - protocol['baseline']['mIoU']) < 1e-12, 'U-Net baseline not reproduced'

    # 2. Solve one tile with the four fixed validation arms, as fullres_followup_validation.py does.
    arms = json.loads((RESULTS / 'full512_20261129/validation_protocol.json').read_text())['treatments']
    prior = json.loads((RESULTS / 'full512_20261123/presence_prior.json').read_text())['cost']
    record = protocol['samples'][args.tile]
    with np.load(BUNDLE / 'inputs' / f"{record['index']:04d}.npz") as tile:
        probs = tile['probs'].astype(np.float32)[:, :CROP, :CROP]
        target = tile['target'][:CROP, :CROP]
    unet = probs.argmax(0)
    methods = {}
    for arm in arms:
        problem = build_problem(probs, ProblemConfig.from_dict(arm['config']['problem']))
        if arm['family'] == 'presence':
            problem, _ = presence_problem(problem, prior, arm['gamma'])
        solver, initial = make_solver(arm['config']['solver']), problem.unary.argmin(-1)
        result = (solve_with_regions(solver, problem, initial) if arm['family'] == 'region_moves'
                  else solver.solve(problem, initial))
        energies = [step['energy'] for step in result.trace]
        assert result.labels.shape == (CROP, CROP) and result.labels.max() < 5
        assert np.all(np.diff(energies) <= 1e-6), f"{arm['name']}: energy increased"
        # Same acceptance rule as the experiments: no single-variable move may still lower the energy.
        assert result.stats['converged'] and not result.stats['audit']['improving_variables']
        methods[arm['name']] = {
            'energy_before': energies[0], 'energy_after': result.energy,
            'changed_pixels': int((result.labels != unet).sum()),
            'pixel_accuracy': pixel_report(pixel_confusion(result.labels, target))['pixel_acc'],
            'hierarchy_rounds': result.stats['rounds'], 'seconds': round(result.seconds, 1),
        }
    report = {
        'passed': True,
        'scope': 'Shared dev inputs and four method solves on one cropped tile; not model inference or a full experiment',
        'checkpoint_sha256_ok': True, 'inputs_verified': len(protocol['samples']),
        'dev_unet_miou': dev_miou,
        'tile': {'index': record['index'], 'id': record['id'], 'crop': CROP,
                 'unet_pixel_accuracy': pixel_report(pixel_confusion(unet, target))['pixel_acc']},
        'methods': methods,
        'python': sys.version.split()[0], 'numpy': np.__version__,
        'not_run': ['dataset download', 'U-Net inference', 'full 512 px solve',
                    'development or validation sweeps'],
    }
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
