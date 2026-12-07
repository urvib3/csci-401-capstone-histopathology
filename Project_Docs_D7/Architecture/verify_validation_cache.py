"""Check a restored BCSS validation cache against the November 29 protocol.

The November 29 validation replay reads per-tile U-Net predictions from
<root>/inputs/<index>.npz and the source protocol from <root>/protocol.json.
Neither is in Git. This script checks a restored copy against the hashes
recorded in experiments/bcss_wcsp/results/full512_20261129/validation_protocol.json.
It only reads files; it never runs a model or changes the cache.

Usage (from the repository root):
    python3 Project_Docs_D7/Architecture/verify_validation_cache.py --root data/fullres_multiscale_val_20261115

Exit status is 0 only when every scored tile is present and matches.
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO / "experiments/bcss_wcsp/results/full512_20261129/validation_protocol.json"
DEFAULT_ROOT = REPO / "data/fullres_multiscale_val_20261115"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_cache(root, protocol):
    missing = []
    mismatched = []

    source_protocol = root / "protocol.json"
    if not source_protocol.exists():
        missing.append(str(source_protocol))
    elif file_sha256(source_protocol) != protocol["source_protocol_sha256"]:
        mismatched.append(str(source_protocol))

    samples = protocol["samples"]
    for count, sample in enumerate(samples, start=1):
        tile_path = root / "inputs" / f"{sample['index']:04d}.npz"
        if not tile_path.exists():
            missing.append(str(tile_path))
        elif file_sha256(tile_path) != sample["sha256"]:
            mismatched.append(str(tile_path))
        if count % 500 == 0:
            print(f"checked {count}/{len(samples)} tiles", flush=True)

    return missing, mismatched


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="restored validation cache directory (contains protocol.json and inputs/)")
    args = parser.parse_args()

    protocol = json.loads(PROTOCOL_PATH.read_text())
    missing, mismatched = check_cache(args.root, protocol)

    report = {
        "passed": not missing and not mismatched,
        "root": str(args.root),
        "scored_tiles_expected": len(protocol["samples"]),
        "missing_count": len(missing),
        "mismatched_count": len(mismatched),
        "first_missing": missing[:5],
        "first_mismatched": mismatched[:5],
    }
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
