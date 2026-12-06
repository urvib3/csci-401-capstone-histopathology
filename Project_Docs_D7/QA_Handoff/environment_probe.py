"""Record installed versions and optionally check PanNuke's fixed source layout."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform


PACKAGES = [
    "numpy", "pillow", "pytest", "pytoulbar2", "torch", "torchvision",
    "tiatoolbox", "numba", "scipy", "pandas", "pyyaml", "matplotlib",
    "scikit-image", "opencv-python", "opencv-python-headless",
]
TP_LABELS = {
    0: "Background", 1: "Neoplastic", 2: "Inflammatory", 3: "Connective",
    4: "Dead", 5: "Non-Neoplastic Epithelial",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", choices=["pannuke", "bcss"], default="pannuke")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "pipeline": args.pipeline, "packages": packages,
        "scope": "Installed metadata; no model inference or native-library import test",
    }
    if args.pipeline == "pannuke":
        import yaml

        base = args.repo / ".venv/lib/python3.12/site-packages/tiatoolbox"
        receipt_path = args.repo / "experiments/pannuke_wcsp/organ_wcsp/breast/inference_dev.json"
        receipt = json.loads(receipt_path.read_text())
        hashes = {}
        for name in ["utils.py", "hovernet.py"]:
            source = base / "models/architecture" / name
            hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        assert hashes == receipt["architecture_sha256"], "Architecture hash mismatch"
        model_config = yaml.safe_load((base / "data/pretrained_model.yaml").read_text())
        mapping = model_config["hovernet_fast-pannuke"]["architecture"]["kwargs"]["nuc_type_dict"]
        assert mapping == TP_LABELS, "Unexpected TP channel IDs or labels"
        result.update({"architecture_hashes_match": True, "architecture_sha256": hashes,
                       "tp_channel_mapping": mapping})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
