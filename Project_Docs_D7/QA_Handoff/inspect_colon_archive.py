"""Check the preserved Colon archive before publication, without rerunning test."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    relative = "experiments/pannuke_wcsp/organ_wcsp/colon"
    folder = repo / relative
    assert not git(repo, "status", "--porcelain"), "Colon working tree is not clean"
    split = read(folder / "split.json")
    frozen = read(folder / "frozen.json")
    evaluation = read(folder / "evaluation.json")
    development = read(folder / "development.json")
    sets = {name: set(split[name]) for name in ["fit", "dev", "test"]}
    assert {name: len(values) for name, values in sets.items()} == {"fit": 105, "dev": 52, "test": 106}
    for name, values in sets.items():
        assert len(values) == len(split[name])
        assert not values.intersection(split["excluded_ids"])
    assert not (sets["fit"] & sets["dev"] or sets["fit"] & sets["test"] or sets["dev"] & sets["test"])
    previous = read(repo / "experiments/pannuke_wcsp/presence_scale_20261114/split.json")
    excluded = set(previous["excluded_ids"]) | {row["image_index"] for row in previous["test"]}
    assert set(split["excluded_ids"]) == excluded and len(excluded) == 1235
    expected_hashes = {
        "split_sha256": "split.json", "tables_sha256": "priors_and_tables.json",
        "development_sha256": "development.json", "script_sha256": "run_all.py",
    }
    for key, name in expected_hashes.items():
        assert frozen[key] == digest(folder / name), name
    assert evaluation["frozen_sha256"] == digest(folder / "frozen.json")
    assert evaluation["test_ids"] == split["test"]
    assert len(development) == 252
    assert all(row["patch_ids"] == split["dev"] for row in development)
    assert len(frozen["winners"]) == 8
    assert len(evaluation["methods"]) == 26
    with (folder / "per_patch.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2756
    keys = {(int(row["patch_id"]), row["method"]) for row in rows}
    expected = {(patch, method) for patch in split["test"] for method in evaluation["methods"]}
    assert len(keys) == len(rows) and keys == expected
    for value in evaluation["methods"].values():
        iou = value["per_class_iou"]
        assert len(iou) == 6 and all(0 <= item <= 1 for item in iou)
        assert math.isclose(sum(iou[1:]) / 5, value["biological_miou"], abs_tol=1e-12)
        assert math.isclose(sum(iou[index] for index in [1, 2, 3, 5]) / 4,
                            value["miou_without_dead"], abs_tol=1e-12)
    files = git(repo, "ls-files", relative).splitlines()
    changes = git(repo, "diff", "--name-status", "main...HEAD").splitlines()
    assert len(files) == len(changes) == 14
    assert all(line.startswith("A\t" + relative + "/") for line in changes)
    assert not any("/cache/" in name or name.endswith((".pth", ".pt", ".zip")) for name in files)
    inventory = [{"path": name, "bytes": (repo / name).stat().st_size,
                  "sha256": digest(repo / name)} for name in files]
    print(json.dumps({
        "checked_at": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "passed": True, "source_commit": git(repo, "rev-parse", "HEAD"),
        "branch": git(repo, "branch", "--show-current"),
        "worktree_location": "${WORKSPACE}/colon-wcsp", "clean": True,
        "counts": {name: len(values) for name, values in sets.items()},
        "exclusions": len(excluded), "development_rows": len(development),
        "frozen_families": len(frozen["winners"]), "method_patch_rows": len(rows),
        "hash_chain_matches": True, "changes_vs_main": changes, "files": inventory,
        "not_verified": ["Fresh inference", "Metric recount from raw pixels/confusions",
                         "Bootstrap intervals", "Patient independence", "Fold tissue labels from raw data"],
    }, indent=2))


if __name__ == "__main__":
    main()
