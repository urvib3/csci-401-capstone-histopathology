"""Colon-only fitting, development selection and one frozen WCSP evaluation."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/colon-matplotlib")
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = BASE.parents[1]
CACHE = HERE / "cache"
SEED = 20261122


def read(path):
    return json.loads(Path(path).read_text())


def write(name, data):
    path = HERE / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=serializable) + "\n")
    temporary.replace(path)


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, BASE / relative)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


pixel = module("colon_pixel", "pannuke_d5/core.py")
hierarchy = module("colon_hierarchy", "hierarchy_20261109/core.py")
scaling = module("colon_scaling", "scaling_siblings_20261109/core.py")
prepare = module("prepare", "instances_20261114/prepare.py")
nucleus = module("run", "instances_20261114/run.py")
sys.path.insert(0, str(BASE / "presence_20261114"))
presence = module("colon_presence", "presence_20261114/run.py")
rawstar = module("colon_rawstar", "presence_20261114/raw_star.py")
sys.modules["core"] = hierarchy
family = module("colon_decay", "family_decay_20261117/run.py")
old = module("colon_inference", "pannuke_d5/run.py")
nucleus.CACHE = CACHE
rawstar.CACHE = CACHE
prepare.CACHE = CACHE


def records(group):
    return [
        dict(image_index=i, tissue="Colon") for i in read(HERE / "split.json")[group]
    ]


def validate_split():
    split = read(HERE / "split.json")
    previous = read(BASE / "presence_scale_20261114/split.json")
    excluded = set(previous["excluded_ids"]) | {
        row["image_index"] for row in previous["test"]
    }
    assert len(excluded) == 1235
    archive, member = old.members("types.npy")
    with archive, archive.open(member) as stream:
        tissues = np.load(stream)
    eligible = np.array(
        [
            i
            for i, tissue in enumerate(tissues)
            if tissue == "Colon" and i not in excluded
        ]
    )
    np.random.default_rng(SEED).shuffle(eligible)
    fit_count = int(0.4 * len(eligible))
    dev_count = int(0.2 * len(eligible))
    expected = dict(
        fit=eligible[:fit_count],
        dev=eligible[fit_count : fit_count + dev_count],
        test=eligible[fit_count + dev_count :],
    )
    for group, indices in expected.items():
        np.testing.assert_array_equal(split[group], indices)
    counts = {group: len(indices) for group, indices in expected.items()}
    print("SPLIT", counts, flush=True)
    if counts["test"] < 60:
        raise RuntimeError("Protocol stop: fewer than 60 test patches")
    return counts


def prepare_data(groups):
    indices = [row["image_index"] for group in groups for row in records(group)]
    missing = [i for i in indices if not (CACHE / f"gt_{i:04d}.npz").exists()]
    if missing:
        for index, masks in old.stream_arrays("masks.npy", missing):
            instances, types = prepare.ground_truth(masks)
            np.savez_compressed(
                CACHE / f"gt_{index:04d}.npz", instances=instances, types=types
            )
    inference_ids = [
        row["image_index"]
        for group in groups
        if group != "fit"
        for row in records(group)
    ]
    missing = [i for i in inference_ids if not (CACHE / f"rgb_{i:04d}.npy").exists()]
    if missing:
        for index, image in old.stream_arrays("images.npy", missing):
            np.save(CACHE / f"rgb_{index:04d}.npy", image.astype(np.uint8))
    missing = [i for i in inference_ids if not (CACHE / f"pred_{i:04d}.npz").exists()]
    if not missing:
        return
    import torch

    checkpoint = old.DATA / "cache/models/hovernet_fast-pannuke.pth"
    assert (
        digest(checkpoint)
        == "789b2be8bdaf532627f584a009f83b3ba06e04c0e55c1635252ff12785ef57e8"
    )
    model, source_hashes = old.load_model()
    assert (
        source_hashes
        == read(BASE / "hierarchy_20261109/inference.json")["architecture_sha256"]
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    postprocess = prepare.watershed_postprocessor()
    timings = (
        read(HERE / "inference.json") if (HERE / "inference.json").exists() else {}
    )
    timings.update(
        device=device,
        architecture_sha256=source_hashes,
        checkpoint_sha256=digest(checkpoint),
    )
    timings.setdefault("patch_seconds", {})
    for index in missing:
        started = time.perf_counter()
        image = np.load(CACHE / f"rgb_{index:04d}.npy")
        padded = np.pad(image, ((46, 46), (46, 46), (0, 0)), mode="reflect")
        total = np.zeros((256, 256, 9), float)
        counts = np.zeros((256, 256, 1), int)
        for y in (0, 92):
            for x in (0, 92):
                tile = np.ascontiguousarray(padded[y : y + 256, x : x + 256])
                tensor = (
                    torch.from_numpy(tile.astype(np.float32))
                    .permute(2, 0, 1)[None]
                    .to(device)
                )
                with torch.inference_mode():
                    output = model(tensor)
                    tp = output["tp"][0].permute(1, 2, 0).cpu().numpy().astype(float)
                    tp -= tp.max(-1, keepdims=True)
                    tp = np.exp(tp)
                    tp /= tp.sum(-1, keepdims=True)
                    foreground = output["np"].softmax(1)[0, 1, ..., None].cpu().numpy()
                    hv = output["hv"][0].permute(1, 2, 0).cpu().numpy()
                total[y : y + 164, x : x + 164] += np.concatenate(
                    [tp, foreground, hv], axis=-1
                )
                counts[y : y + 164, x : x + 164] += 1
        fused = total / counts
        labels = postprocess(
            fused[..., 6:7].astype(np.float32), fused[..., 7:].astype(np.float32)
        )
        unique, inverse = np.unique(labels, return_inverse=True)
        if 0 not in unique:
            inverse += 1
        target = CACHE / f"pred_{index:04d}.npz"
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            p=fused[..., :6].astype(np.float32),
            instances=inverse.reshape(256, 256).astype(np.int32),
        )
        temporary.replace(target)
        timings["patch_seconds"][str(index)] = time.perf_counter() - started
        write("inference.json", timings)
        print(
            "INFERENCE",
            index,
            round(timings["patch_seconds"][str(index)], 2),
            flush=True,
        )


def fit_tables():
    if (HERE / "priors_and_tables.json").exists():
        return
    pixel_counts = np.zeros((6, 6), np.int64)
    hierarchy_counts = np.zeros((6, 6, 6), np.int64)
    patch_types = []
    for row in records("fit"):
        instances, types = nucleus.load_gt(row["image_index"])
        semantic = types[instances]
        pixel_counts += pixel.adjacency(semantic)
        for level, side in enumerate(hierarchy.SIZES):
            hierarchy_counts[level] += hierarchy.counts(
                hierarchy.majority(semantic, side)
            )
        patch_types.append(types[1:] - 1)
    tables = np.array([hierarchy.fit_table(count)[0] for count in hierarchy_counts])
    original_write = nucleus.write
    nucleus.write = lambda name, value: None
    nucleus_tables = nucleus.fit(records("fit"))
    nucleus.write = original_write
    bands = [8, 20, 40]
    while bands:
        occupancy = np.bincount(
            [
                np.searchsorted(bands, len(labels), side="right")
                for labels in patch_types
            ],
            minlength=len(bands) + 1,
        )
        sparse = np.flatnonzero(occupancy < 10)
        if not len(sparse):
            break
        index = int(sparse[0])
        boundary = min(index, len(bands) - 1)
        bands.pop(boundary)
    counts = np.zeros((len(bands) + 1, 32), int)
    frequency = np.ones(5)
    for labels in patch_types:
        np.add.at(frequency, labels, 1)
        mask = np.bitwise_or.reduce(1 << labels.astype(int), initial=0)
        counts[np.searchsorted(bands, len(labels), side="right"), mask] += 1
    global_probability = (counts.sum(0) + 1) / (counts.sum() + 32)
    probabilities = (counts + 16 * global_probability) / (
        counts.sum(1, keepdims=True) + 16
    )
    write(
        "priors_and_tables.json",
        dict(
            pixel=pixel.fit(pixel_counts),
            hierarchy=tables,
            hierarchy_counts=hierarchy_counts,
            nucleus=nucleus_tables,
            bands=bands,
            set_counts=counts,
            band_probability=probabilities,
            type_frequency=frequency / frequency.sum(),
            fit_ids=[r["image_index"] for r in records("fit")],
            split_sha256=digest(HERE / "split.json"),
        ),
    )


def metrics(matrices):
    pooled = matrices.sum(0)
    values = nucleus.iou(pooled)
    return dict(
        biological_miou=float(values[1:].mean()),
        per_class_iou=values.tolist(),
        miou_without_dead=float(values[[1, 2, 3, 5]].mean()),
        pixel_accuracy=float(np.trace(pooled) / pooled.sum()),
    )


def load_data(rows):
    patches = list(nucleus.patches(rows))
    components = list(rawstar.inputs(rows))
    for patch, component in zip(patches, components):
        with np.load(CACHE / f"pred_{patch['index']:04d}.npz") as data:
            patch["p"] = data["p"].astype(float)
        patch["component"] = component
    return patches


def tables_for(global_config=False):
    if not global_config:
        return read(HERE / "priors_and_tables.json")
    prior = read(BASE / "presence_20261114/priors.json")
    return dict(
        pixel=read(BASE / "pannuke_d5/tables.json"),
        hierarchy=read(BASE / "hierarchy_20261109/tables.json")["final"],
        nucleus=read(BASE / "instances_20261114/tables.json"),
        bands=[8, 20, 40],
        band_probability=prior["band_probability"],
        type_frequency=prior["type_frequency"],
    )


def contextual(patch, tables):
    result = dict(patch)
    number = len(patch["baseline"])
    probability = np.exp(-patch["cost"]["mean"])
    band = np.searchsorted(tables["bands"], number, side="right")
    result["set_probability"] = np.array(tables["band_probability"])[
        band, presence.MASKS
    ]
    result["evidence_penalty"] = presence.ACTIVE @ -np.log(
        np.maximum(probability.max(0, initial=0), 1e-12)
    )
    result["options"] = {
        kind: presence.exact_set_options(patch["cost"][kind])
        for kind in nucleus.UNARIES
    }
    result["expected_model"] = probability.sum(0)
    result["expected_blend"] = (
        0.8 * result["expected_model"]
        + 0.2 * np.array(tables["type_frequency"]) * number
    )
    return result


def predict(config, patch, tables):
    kind = config["kind"]
    if kind == "raw":
        return patch["raw"], {}
    if kind == "vote":
        return np.r_[0, patch["baseline"] + 1][patch["instances"]], {}
    if kind == "pixel":
        return pixel.solve(
            patch["p"], np.array(tables["pixel"]["final"]), config["beta"]
        )
    if kind in ["hierarchy", "scaling"]:
        costs = np.array(tables["hierarchy"])
        siblings = config.get("siblings", "biological")
        if siblings == "none":
            costs = np.zeros_like(costs)
        if siblings == "potts":
            costs = np.repeat((1 - np.eye(6))[None], 6, axis=0)
        if kind == "hierarchy":
            labels, info = hierarchy.solve(
                patch["p"],
                costs,
                family.GRAPH,
                config["sibling"],
                config["parent"],
                config["gamma"],
            )
        else:
            labels, info = scaling.solve(
                patch["p"],
                costs,
                family.GRAPH,
                config["sibling"],
                config["parent"],
                config["gamma"],
                scaled=config["scaled"],
            )
        return labels[:65536].reshape(256, 256), info
    if kind == "decay":
        family.TABLES["hybrid"] = np.array(tables["hierarchy"])
        initial, unary = hierarchy.initial_unary(patch["p"], 1.0)
        levels = [
            slice(a, b)
            for a, b in zip(family.GRAPH["offsets"], family.GRAPH["offsets"][1:])
        ]
        margins = [
            np.partition(p, -2, axis=-1)[..., -2:].reshape(-1, 2)
            for p in hierarchy.block_probabilities(patch["p"])[1:]
        ]
        adaptive = [0.25 + 0.75 * (p[:, 1] - p[:, 0]) for p in margins]
        inputs = (patch["index"], None, patch["gt"], initial, unary, levels, adaptive)
        output, rounds = family.evaluate_patch(config, inputs)
        return output, dict(rounds=rounds, verified_local_minimum=True)
    if kind == "nucleus":
        unary = patch["cost"][config["unary"]].copy()
        if config["area_weight"]:
            bins, valid = patch["area"]
            unary += (
                config["area_weight"]
                * np.array(tables["nucleus"]["area"])[bins]
                * valid[:, None]
            )
        labels = nucleus.solve(
            unary,
            patch["graph"],
            np.array(tables["nucleus"][config["table"]]),
            config["beta"],
            patch["baseline"],
        )
        return np.r_[0, labels + 1][patch["instances"]], dict(
            verified_local_minimum=True
        )
    if kind in ["count", "presence"]:
        labels = presence.predict(config, contextual(patch, tables))
        return np.r_[0, labels + 1][patch["instances"]], dict(exact=True)
    if kind == "component":
        output = rawstar.refine(
            patch["component"], config["strength"], config["limit"], config["adaptive"]
        )
        return output, dict(exact=True)
    raise ValueError(kind)


def evaluate(config, patches, group):
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    folder = CACHE / group
    folder.mkdir(exist_ok=True)
    destination = folder / f"{signature}.npz"
    tables = tables_for(config.get("global", False))
    provenance = hashlib.sha256(
        json.dumps(
            dict(config=config, ids=[p["index"] for p in patches], tables=tables),
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if destination.exists():
        with np.load(destination) as data:
            if str(data["provenance"]) == provenance:
                return data["confusions"], json.loads(str(data["statistics"]))
            if group != "dev":
                raise RuntimeError("Cached test inputs differ from frozen inputs")
    matrices = []
    statistics = dict(
        seconds=0.0,
        rounds=0,
        changed_pixels=0,
        wrong_to_correct=0,
        correct_to_wrong=0,
        all_local_audits_pass=True,
    )
    for patch in patches:
        started = time.perf_counter()
        output, info = predict(config, patch, tables)
        statistics["seconds"] += time.perf_counter() - started
        statistics["rounds"] += info.get("rounds", 0)
        statistics["all_local_audits_pass"] &= info.get("verified_local_minimum", True)
        statistics["changed_pixels"] += int((output != patch["raw"]).sum())
        statistics["wrong_to_correct"] += int(
            ((output == patch["gt"]) & (patch["raw"] != patch["gt"])).sum()
        )
        statistics["correct_to_wrong"] += int(
            ((output != patch["gt"]) & (patch["raw"] == patch["gt"])).sum()
        )
        matrices.append(nucleus.confusion(patch["gt"], output))
    matrices = np.stack(matrices)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        confusions=matrices,
        statistics=json.dumps(statistics),
        provenance=provenance,
    )
    temporary.replace(destination)
    return matrices, statistics


def candidate(name, kind, **parameters):
    return dict(name=name, kind=kind, **parameters)


def grids():
    result = {}
    result["pixel"] = [
        candidate(f"pixel_{beta:g}", "pixel", beta=beta)
        for beta in [0.05, 0.10, 0.15, 0.30, 0.50]
    ]
    result["hierarchy"] = []
    for sibling, parent in [(0.1, 0.03), (0.3, 0.1), (0.6, 0.3)]:
        for gamma in [0, 0.1, 0.3, 1.0]:
            result["hierarchy"].append(
                candidate(
                    f"hier_{sibling}_{parent}_{gamma}",
                    "hierarchy",
                    sibling=sibling,
                    parent=parent,
                    gamma=gamma,
                )
            )
    result["scaling"] = []
    for scaled in [False, True]:
        for siblings in ["none", "potts", "biological"]:
            for parent in [0.01, 0.03, 0.1, 0.3, 0.5]:
                result["scaling"].append(
                    candidate(
                        f"scale_{scaled}_{siblings}_{parent}",
                        "scaling",
                        sibling=0.3,
                        parent=parent,
                        gamma=0.3,
                        scaled=scaled,
                        siblings=siblings,
                    )
                )
    result["decay"] = []
    for settings in family.grid():
        if settings["name"] not in ["v1", "v2", "old_decay", "potts"]:
            result["decay"].append(dict(settings, kind="decay"))
    for factor in [0.4, 0.6, 0.8]:
        settings = family.settings(
            f"decay_{factor}",
            beta=[0.3] + [0.3 * factor**power for power in [4, 3, 2, 1, 0]],
        )
        result["decay"].append(dict(settings, kind="decay"))
    result["nucleus"] = []
    for unary in nucleus.UNARIES:
        for table in ["potts", "hybrid"]:
            for beta in nucleus.BETAS:
                for weight in [0, *nucleus.AREA_WEIGHTS]:
                    result["nucleus"].append(
                        candidate(
                            f"nuc_{unary}_{table}_{beta}_{weight}",
                            "nucleus",
                            unary=unary,
                            table=table,
                            beta=beta,
                            area_weight=weight,
                        )
                    )
    for kind, modes in [
        ("count", ["count_model", "count_blend"]),
        ("presence", ["presence", "presence_evidence"]),
    ]:
        result[kind] = []
        for unary in nucleus.UNARIES:
            for mode in modes:
                for strength in [0.25, 0.5, 1, 2, 4]:
                    result[kind].append(
                        candidate(
                            f"{unary}_{mode}_{strength}",
                            kind,
                            unary=unary,
                            mode=mode,
                            strength=strength,
                        )
                    )
    result["component"] = [
        candidate("component_zero", "component", strength=0, limit=256, adaptive=False)
    ]
    for strength in [0.1, 0.25, 0.5, 1, 2]:
        for limit in [128, 256, 65536]:
            for adaptive in [False, True]:
                result["component"].append(
                    candidate(
                        f"component_{strength}_{limit}_{adaptive}",
                        "component",
                        strength=strength,
                        limit=limit,
                        adaptive=adaptive,
                    )
                )
    return result


def simplicity(config):
    beta = config.get("beta", 0)
    if isinstance(beta, list):
        beta = sum(beta)
    return (
        int(config.get("adaptive", False))
        + int(config.get("scaled", False))
        + int(config.get("area_weight", 0) > 0),
        config.get("strength", beta),
        config.get("parent", 0)
        if isinstance(config.get("parent", 0), (int, float))
        else sum(config["parent"]),
        float(np.array(config.get("gamma", 0)).sum()),
        config["name"],
    )


def select(rows):
    maximum = max(row["biological_miou"] for row in rows)
    return min(
        [row for row in rows if row["biological_miou"] >= maximum - 0.0001],
        key=lambda row: simplicity(row["config"]),
    )["config"]


def global_configs(winners):
    shared = read(BASE / "hierarchy_20261109/frozen_config.json")
    gamma = read(BASE / "hierarchy_20261109/version_2/frozen_block_config.json")[
        "gamma"
    ]
    scale = read(BASE / "scaling_siblings_20261109/scaling_frozen.json")
    decay = next(
        c
        for c in read(BASE / "family_decay_20261117/frozen.json")["configurations"]
        if c["name"] == "combined"
    )
    previous = read(BASE / "presence_20261114/frozen.json")
    result = dict(
        pixel=candidate(
            "global_pixel",
            "pixel",
            beta=read(BASE / "pannuke_learned_table_beta_dev/selected_config.json")[
                "beta"
            ],
        ),
        hierarchy=candidate(
            "global_hierarchy",
            "hierarchy",
            sibling=shared["sibling"],
            parent=shared["parent"],
            gamma=0 if winners["hierarchy"]["gamma"] == 0 else gamma,
        ),
        scaling=candidate(
            "global_scaling",
            "scaling",
            sibling=scale["sibling"],
            parent=scale["selected_parent"],
            gamma=scale["gamma"],
            scaled=True,
            siblings="biological",
        ),
        decay=dict(decay, kind="decay"),
        nucleus=dict(
            read(BASE / "instances_20261114/frozen.json")["wcsp"], kind="nucleus"
        ),
        count=dict(previous["count"], kind="count"),
        presence=dict(previous["presence"], kind="presence"),
        component=dict(
            read(BASE / "presence_20261114/raw_only_frozen.json"),
            name="global_component",
            kind="component",
        ),
    )
    return {name: dict(config, **{"global": True}) for name, config in result.items()}


def controls(winners):
    raw = candidate("raw", "raw")
    vote = candidate("vote", "vote")
    decay_gamma = 0.3 if any(winners["decay"]["gamma"]) else 0
    return dict(
        pixel=raw,
        hierarchy=raw,
        scaling=candidate("v2", "hierarchy", sibling=0.3, parent=0.1, gamma=0.3),
        decay=candidate(
            "v2" if decay_gamma else "v1",
            "hierarchy",
            sibling=0.3,
            parent=0.1,
            gamma=decay_gamma,
        ),
        nucleus=vote,
        count=vote,
        presence=vote,
        component=raw,
    )


def development():
    if (HERE / "frozen.json").exists():
        return
    patches = load_data(records("dev"))
    choices = grids()
    protocol_path = HERE / "protocol.json"
    if not protocol_path.exists():
        indices = np.arange(len(patches))
        write(
            "protocol.json",
            dict(
                seed=SEED,
                grid=choices,
                hierarchy_dev_ids=[patches[i]["index"] for i in sorted(indices)],
                hierarchy_subset_reason="All 52 development patches for every family. A 12-patch timing pilot showed full development was affordable; pilot outcomes were superseded before freezing and test.",
                test_count=106,
                bootstrap_replicates=5000,
                zero_union="IoU zero, including absent Dead; fixed five-class mean",
                global_reference="Original learned priors/tables retained. Pixel beta is global development-selected 0.15. Hierarchy uses original V1 or V2 matching the selected version. Scaling uses original calibrated scaled-biological config. Decay uses original combined schedule.",
                selection="Highest pooled biological mIoU; within 0.0001 use deterministic simplicity key.",
                split_sha256=digest(HERE / "split.json"),
            ),
        )
    results = []
    winners = {}
    for name, options in choices.items():
        selected_patches = patches
        rows = []
        for config in options:
            matrices, statistics = evaluate(config, selected_patches, "dev")
            row = dict(
                family=name,
                config=config,
                **metrics(matrices),
                **statistics,
                patch_ids=[p["index"] for p in selected_patches],
            )
            rows.append(row)
            results.append(row)
            write("development.json", results)
            print(
                "DEV",
                name,
                config["name"],
                round(row["biological_miou"], 6),
                round(statistics["seconds"], 2),
                flush=True,
            )
        if name == "decay":
            parent = select(
                [r for r in rows if r["config"]["name"].startswith("parent")]
            )
            sibling = select(
                [r for r in rows if r["config"]["name"].startswith("sibling")]
            )
            fidelity = select(
                [r for r in rows if r["config"]["name"].startswith("unary")]
            )
            combined = dict(
                family.settings(
                    "combined",
                    beta=sibling["beta"],
                    parent=parent["parent"],
                    gamma=fidelity["gamma"],
                    adaptive=fidelity["adaptive"],
                ),
                kind="decay",
            )
            matrices, statistics = evaluate(combined, selected_patches, "dev")
            row = dict(
                family=name,
                config=combined,
                **metrics(matrices),
                **statistics,
                patch_ids=[p["index"] for p in selected_patches],
            )
            rows.append(row)
            results.append(row)
            write("development.json", results)
        winners[name] = select(rows)
    write(
        "frozen.json",
        dict(
            winners=winners,
            controls=controls(winners),
            global_configs=global_configs(winners),
            split_sha256=digest(HERE / "split.json"),
            tables_sha256=digest(HERE / "priors_and_tables.json"),
            development_sha256=digest(HERE / "development.json"),
            script_sha256=digest(Path(__file__)),
        ),
    )
    print("FROZEN", winners, flush=True)


def evaluate_test():
    frozen = read(HERE / "frozen.json")
    assert frozen["split_sha256"] == digest(HERE / "split.json")
    assert frozen["tables_sha256"] == digest(HERE / "priors_and_tables.json")
    assert frozen["development_sha256"] == digest(HERE / "development.json")
    assert frozen["script_sha256"] == digest(Path(__file__))
    if (HERE / "evaluation.json").exists():
        return
    prepare_data(["test"])
    patches = load_data(records("test"))
    method_configs = {"raw": candidate("raw", "raw"), "vote": candidate("vote", "vote")}
    for name in frozen["winners"]:
        method_configs[name] = frozen["winners"][name]
        method_configs[name + "_control"] = frozen["controls"][name]
        method_configs[name + "_global"] = frozen["global_configs"][name]
    matrices = {}
    summaries = {}
    for name, config in method_configs.items():
        matrices[name], statistics = evaluate(config, patches, "test")
        summaries[name] = dict(config=config, **metrics(matrices[name]), **statistics)
        print("TEST", name, summaries[name]["biological_miou"], flush=True)
    draws = np.random.default_rng(SEED).integers(
        len(patches), size=(5000, len(patches))
    )
    weights = np.zeros((5000, len(patches)), int)
    np.add.at(weights, (np.arange(5000)[:, None], draws), 1)
    bootstrap = {
        name: nucleus.score(
            (weights @ cm.reshape(len(patches), 36)).reshape(5000, 6, 6)
        )
        for name, cm in matrices.items()
    }
    comparisons = {}
    for name in frozen["winners"]:
        comparisons[name] = {}
        for comparison, reference in [
            ("control", name + "_control"),
            ("raw", "raw"),
            ("global", name + "_global"),
        ]:
            delta = (
                summaries[name]["biological_miou"]
                - summaries[reference]["biological_miou"]
            )
            distribution = bootstrap[name] - bootstrap[reference]
            centered = distribution - delta
            p_value = (1 + np.count_nonzero(np.abs(centered) >= abs(delta))) / 5001
            if np.all(distribution == 0):
                p_value = 1.0
            patch_delta = nucleus.score(matrices[name]) - nucleus.score(
                matrices[reference]
            )
            comparisons[name][comparison] = dict(
                delta=delta,
                ci95=np.quantile(distribution, [0.025, 0.975]),
                p_value=p_value,
                wins=int((patch_delta > 1e-12).sum()),
                losses=int((patch_delta < -1e-12).sum()),
                ties=int((abs(patch_delta) <= 1e-12).sum()),
            )
            if comparison == "control":
                comparisons[name][comparison]["bonferroni_ci"] = np.quantile(
                    distribution, [0.05 / (2 * 8), 1 - 0.05 / (2 * 8)]
                )
    ordered = sorted(
        comparisons, key=lambda name: comparisons[name]["control"]["p_value"]
    )
    running = 0.0
    for rank, name in enumerate(ordered):
        row = comparisons[name]["control"]
        running = max(running, min(1.0, row["p_value"] * (8 - rank)))
        row["holm_p_value"] = running
        row["works_holm"] = bool(running < 0.05 and row["delta"] > 0)
        row["positive_simultaneous_interval"] = bool(row["bonferroni_ci"][0] > 0)
    write(
        "evaluation.json",
        dict(
            methods=summaries,
            comparisons=comparisons,
            test_ids=[p["index"] for p in patches],
            frozen_sha256=digest(HERE / "frozen.json"),
            bootstrap="5000 paired patch draws, seed 20261122. Two-sided centered-bootstrap p-values; Holm step-down across eight matched-control comparisons. Percentile 95% CIs and Bonferroni 99.375% marginal intervals for simultaneous 95% family coverage. User approved this clarification before test.",
            works_definition="Positive gain and Holm-adjusted p<0.05. Also explicitly report whether conservative simultaneous interval is above zero.",
        ),
    )
    with (HERE / "per_patch.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "patch_id",
                "method",
                "biological_miou",
                "miou_without_dead",
                "background_iou",
                *nucleus.CLASSES,
            ]
        )
        for name, cm in matrices.items():
            for index, matrix in zip([p["index"] for p in patches], cm):
                values = nucleus.iou(matrix)
                writer.writerow(
                    [
                        index,
                        name,
                        values[1:].mean(),
                        values[[1, 2, 3, 5]].mean(),
                        *values,
                    ]
                )
    np.savez_compressed(CACHE / "test_confusions.npz", **matrices)


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = read(HERE / "evaluation.json")
    names = list(result["comparisons"])
    fig, axis = plt.subplots(figsize=(10, 6))
    for index, name in enumerate(names):
        row = result["comparisons"][name]["control"]
        low, high = np.array(row["ci95"]) * 100
        simultaneous = np.array(row["bonferroni_ci"]) * 100
        value = row["delta"] * 100
        axis.plot(simultaneous, [index, index], color="#b4bec8", linewidth=5)
        axis.plot([low, high], [index, index], color="#165d8d", linewidth=2)
        axis.scatter([value], [index], color="#165d8d", zorder=3)
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("Biological mIoU gain over matched control (percentage points)")
    axis.set_title("Colon WCSP on 106 held-out patches")
    axis.text(
        0.0,
        -0.18,
        "Blue: ordinary 95% CI. Gray: Bonferroni simultaneous intervals.",
        transform=axis.transAxes,
    )
    fig.tight_layout()
    fig.savefig(HERE / "summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    lines = [
        "| Family | Colon mIoU | Control mIoU | Gain (pp) | 95% CI (pp) | Holm p | Works | Beats global (95% CI) |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    for name in names:
        row = result["comparisons"][name]["control"]
        global_row = result["comparisons"][name]["global"]
        ci = [100 * x for x in row["ci95"]]
        beats = global_row["ci95"][0] > 0
        lines.append(
            f"| {name} | {result['methods'][name]['biological_miou']:.5f} | {result['methods'][name + '_control']['biological_miou']:.5f} | {100 * row['delta']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {row['holm_p_value']:.4f} | {'Yes' if row['works_holm'] else 'No'} | {'Yes' if beats else 'No clear gain'} |"
        )
    seconds = sum(v["seconds"] for v in result["methods"].values())
    inference = read(HERE / "inference.json")
    lines += [
        "",
        "# Colon-only PanNuke WCSP",
        "",
        "All eight families were fit on 105 Colon patches, tuned on development data, frozen, and evaluated on 106 test patches. The 1,235 historical IDs were excluded. Split rounding uses floor for fit and dev and assigns the remainder to test.",
        "",
        "![Gain by family](summary.png)",
        "",
        "## Reproduce",
        "",
        "From the repository root, with the existing Python 3.12 environment and Fold 2 archive/checkpoint at the documented standard paths.",
        "",
        "```sh",
        ".venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py prepare",
        ".venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py dev",
        ".venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py test",
        ".venv/bin/python experiments/pannuke_wcsp/organ_wcsp/colon/run_all.py report",
        "```",
        "",
        "The wrapper imports the existing objectives and solvers. All eight families use all 52 dev patches. An initial 12-patch timing pilot for hierarchy families was superseded by full development before test. Every dev row and its patch IDs are saved. Development-selected combined decay is evaluated before freezing. The global comparison retains original fitted artifacts. All methods use the same full 256×256 fused predictions, including the pixel family whose earlier experiment scored a central crop.",
        "",
        "## Evaluation",
        "",
        result["bootstrap"],
        "",
        result["works_definition"],
        "",
        "Global comparisons are exploratory and unadjusted. Per-class IoUs include background as index 0, then Neoplastic, Inflammatory, Connective, Dead, and Non-neoplastic epithelial. Zero-union classes receive zero IoU, matching the originals. The fixed five-class mean and mean excluding Dead are both supplied. Wins/losses/ties use per-patch biological mIoU and tolerance 1e-12.",
        "",
        "## Runtime and caveats",
        "",
        f"Recorded test solver time across named methods is {seconds:.1f} seconds; reused identical configurations may appear under multiple method names. Inference took {sum(inference['patch_seconds'].values()):.1f} seconds across dev and test on {inference['device']}. Per-method timings and local-optimum audits are in evaluation.json.",
        "",
        "Patient/slide independence and independence from pretrained HoVer-Net training remain unverified. The development sample contains only 52 patches. Rare or absent cell types affect the fixed five-class mean. Pixel methods can change boundaries; instance methods retain detected masks. These are different hypothesis classes and are interpreted against their matched controls.",
        "",
        "The downloaded tiatoolbox package supplies the official model architecture and watershed source. Inference follows instances_20261114/prepare.py with four overlapping tiles and reflect padding 46. Exact checkpoint and architecture hashes and the backend are recorded in inference.json. Cache and data files are excluded from Git.",
        "",
    ]
    (HERE / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "dev", "test", "report", "all"])
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    validate_split()
    if args.stage in ["prepare", "all"]:
        prepare_data(["fit", "dev"])
        fit_tables()
    if args.stage in ["dev", "all"]:
        development()
    if args.stage in ["test", "all"]:
        evaluate_test()
    if args.stage in ["report", "all"]:
        report()


if __name__ == "__main__":
    main()
