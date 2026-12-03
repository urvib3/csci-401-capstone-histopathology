"""Read-only checks of the committed Breast split, provenance and saved results.

No model inference, tuning, test rerun or cache writes. Requires NumPy only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def pooled_iou(matrix):
    pooled = matrix.sum(axis=0) if matrix.ndim == 3 else matrix
    correct = np.diag(pooled)
    union = pooled.sum(axis=0) + pooled.sum(axis=1) - correct
    return np.divide(correct, union, out=np.zeros(6), where=union > 0)


def check_repository(repo):
    folder = repo / 'experiments/pannuke_wcsp/organ_wcsp/breast'
    split = read_json(folder / 'split.json')
    groups = {name: {row['image_index'] for row in split[name]}
              for name in ['fit', 'dev', 'test']}
    for first, second in [('fit', 'dev'), ('fit', 'test'), ('dev', 'test')]:
        assert not groups[first].intersection(groups[second]), 'Overlapping splits'
    used = set().union(*groups.values())
    assert not used.intersection(split['excluded_ids']), 'Excluded ID reused'
    assert [len(groups[name]) for name in ['fit', 'dev', 'test']] == [168, 84, 169]
    assert len(split['excluded_ids']) == 1235
    frozen = read_json(folder / 'frozen.json')
    evaluation = read_json(folder / 'evaluation.json')
    assert len(frozen['families']) == len(evaluation['results']) == 8
    assert not frozen['test_used']
    receipt = read_json(folder / 'test_receipt.json')
    digest = hashlib.sha256((folder / 'frozen.json').read_bytes()).hexdigest()
    assert receipt['frozen_sha256'] == digest, 'Frozen configuration changed'
    for name, digest in read_json(folder / 'protocol.json')['sources'].items():
        assert hashlib.sha256((repo / name).read_bytes()).hexdigest() == digest, name
    tables = read_json(folder / 'priors_and_tables.json')
    assert set(tables['fit_patch_ids']) == groups['fit']
    counts = np.asarray(tables['type_set']['counts'])
    assert counts.sum() == 168
    assert (counts.sum(axis=1) >= 10).all()
    with np.load(folder / 'all_confusions.npz', allow_pickle=False) as archive:
        matrices = {name: archive[name] for name in archive.files}
    scores = {}
    for name, matrix in matrices.items():
        assert matrix.shape == (169, 6, 6), name
        np.testing.assert_array_equal(matrix.sum(axis=(1, 2)), 256 * 256)
        np.testing.assert_array_equal(matrix.sum(axis=2), matrices['raw_tp'].sum(axis=2))
        values = pooled_iou(matrix)
        scores[name] = float(values[1:].mean())
        np.testing.assert_allclose(scores[name], evaluation['methods'][name]['bio_miou'])
        np.testing.assert_allclose(values[1:], evaluation['methods'][name]['per_class_iou'])
    for family, result in evaluation['results'].items():
        assert result['config'] == frozen['families'][family]
        for comparison in result['comparisons'].values():
            delta = scores['breast_' + family] - scores[comparison['method']]
            np.testing.assert_allclose(delta, comparison['delta'], atol=1e-14)
            assert sum(comparison[key] for key in ['wins', 'losses', 'ties']) == 169
    # Independently reproduce the winner's three ordinary paired intervals.
    draws = np.random.default_rng(20261122).integers(169, size=(5000, 169))
    weights = np.zeros((5000, 169), dtype=np.int64)
    np.add.at(weights, (np.arange(5000)[:, None], draws), 1)
    bootstrap = {}
    for name in ['breast_type_set', 'raw_tp', 'vote', 'global_type_set']:
        pooled = (weights @ matrices[name].reshape(169, -1)).reshape(5000, 6, 6)
        correct = np.diagonal(pooled, axis1=1, axis2=2)
        union = pooled.sum(axis=1) + pooled.sum(axis=2) - correct
        values = np.divide(correct, union, out=np.zeros_like(correct, dtype=float), where=union > 0)
        bootstrap[name] = values[:, 1:].mean(axis=1)
    for label in ['raw_tp', 'matched_control', 'global']:
        comparison = evaluation['results']['type_set']['comparisons'][label]
        differences = bootstrap['breast_type_set'] - bootstrap[comparison['method']]
        np.testing.assert_allclose(np.quantile(differences, [.025, .975]), comparison['ci95'])
    return {
        'passed': True,
        'scope': 'Read-only saved-artifact smoke check; not a new inference or independent setup validation',
        'counts': {name: len(values) for name, values in groups.items()},
        'exclusions': len(split['excluded_ids']),
        'eight_frozen_configs_checked': True,
        'source_hashes_and_receipt_checked': True,
        'fit_only_prior_ids_checked': True,
        'saved_methods_checked': len(matrices),
        'winner_ci_replicates': 5000,
        'raw_tp': scores['raw_tp'],
        'vote': scores['vote'],
        'breast_type_set': scores['breast_type_set'],
        'gain_vs_raw_tp': scores['breast_type_set'] - scores['raw_tp'],
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'not_run': ['checkpoint download/verification', 'data extraction', 'HoVer-Net inference',
                    'WCSP tuning or protected test rerun', 'full cache-dependent validation.py'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, help='Optional report path outside the experiment archive')
    args = parser.parse_args()
    result = check_repository(args.repo.resolve())
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        output = args.output.resolve()
        archive = args.repo.resolve() / 'experiments'
        if output.is_relative_to(archive):
            parser.error('--output must not point into the experiment archive')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
    print(text, end='')


if __name__ == '__main__':
    main()
