"""Repeat the frozen 12-view DTU scan 1 pilot with matched training seeds."""

import argparse
import csv
from hashlib import file_digest
from itertools import combinations
import json
import os
from pathlib import Path
import random
import runpy
from statistics import mean
import subprocess
import sys
from time import perf_counter


ARMS = {"canonical": ("clean", "raw"), "mixed_raw": ("E3", "raw"),
        "global": ("E3", "global"), "global_local": ("E3", "local")}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def launch_upstream(seed, upstream, flags):
    if not 0 <= seed < 2**32:
        raise ValueError("Training seed must fit NumPy's unsigned 32-bit seed range")
    sys.path.insert(0, str(upstream.parent))
    import numpy as np
    import torch
    from utils import general_utils

    setup = general_utils.safe_state

    def seeded_setup(silent):
        setup(silent)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"Applied training RNG seed {seed} to Python, NumPy and PyTorch (CPU and CUDA).",
              file=sys.stderr, flush=True)

    general_utils.safe_state = seeded_setup
    sys.argv = [str(upstream), *flags]
    runpy.run_path(str(upstream), run_name="__main__")


def load_reference(root, pilot_scene, config, scene_id=1):
    import numpy as np
    from PIL import Image
    from backend import center_image
    from data import DTU
    from matching import Matches

    dataset = DTU(root / "work/data", scene_id, config["width"])
    directory = pilot_scene / "references"
    path = directory / "fixed_reference.npz"
    heldout = config["heldout_views"]
    frames, cameras, scan, pseudo = {}, {}, {}, {}
    with np.load(path, allow_pickle=False) as saved:
        for view in heldout:
            original, camera = dataset.image(view, config["canonical_light"])
            cameras[view] = camera
            centered, centered_camera, valid = center_image(original, camera)
            rgb_path = directory / f"heldout_{view:03d}.png"
            with Image.open(rgb_path) as image:
                target = np.asarray(image.convert("RGB"))
            if not np.array_equal(centered, target):
                raise ValueError(f"Centered held-out image {view} differs from the original pilot.")
            frames[view] = (target, centered_camera, valid)
            scan[view] = saved[f"scan_{view}"]
            pseudo[view] = tuple(saved[f"pseudo_{key}_{view}"] for key in ("uv", "depth", "sigma"))

        edges = {}
        for matcher in ("sift", "dense_secondary"):
            edges[matcher] = []
            for i, j in combinations(sorted(heldout), 2):
                prefix = f"{matcher}_{i}_{j}"
                if f"{prefix}_uv" in saved:
                    source = saved[f"{prefix}_uv"]
                    edges[matcher].append(Matches(i, j, source, saved[f"{prefix}_target"], np.ones(len(source))))
    return cameras, (frames, scan, pseudo, edges), sha256(path)


def inspect_inputs(name, pilot_scene, root, config, reference_hash):
    case, method = ARMS[name]
    arm = pilot_scene / case / method
    metrics = read_json(arm / "evaluation/metrics.json")
    manifest = read_json(pilot_scene / case / "manifest.json")
    expected = (1, config["training_views"], config["heldout_views"], reference_hash)
    actual = (int(manifest["dataset"].split("scan")[-1]), manifest["training_views"],
              manifest["heldout_views"], manifest["fixed_reference_sha256"])
    if actual != expected:
        raise ValueError(f"{name} has a different scene, camera split or reference hash")
    source = Path(metrics["command"][3])
    expected_source = root / "work/jobs/nested-pilot/scan1" / case / f"{method}_input"
    if source != expected_source:
        raise ValueError(f"Unexpected training input for {name}: {source}")
    images = sorted((source / "images").glob("*.png"))
    if sorted(int(image.stem) for image in images) != sorted(config["training_views"]):
        raise ValueError(f"Unexpected image split in {source}")
    metadata = [source / "sparse/0" / x for x in ("cameras.txt", "images.txt", "points3D.ply")]
    files = {p.relative_to(source).as_posix(): sha256(p) for p in [*images, *metadata]}
    if files["sparse/0/points3D.ply"] != metrics["exported_initialization_sha256"]:
        raise ValueError(f"Initialization checkpoint hash changed for {name}")
    if sha256(Path(metrics["checkpoint"])) != metrics["checkpoint_sha256"]:
        raise ValueError(f"Original training checkpoint hash changed for {name}")
    return metrics, source, files


def seed_zero_parity(saved, rendered):
    """Check that reloading the exact reference arrays preserves all primary seed-0 metrics."""
    for view, metrics in rendered["views"].items():
        old = saved["views"][str(view)]
        comparisons = [
            (metrics["scan_depth"][key], old["scan_depth"][key])
            for key in ("mae_m", "rmse_m", "signed_bias_m", "coverage", "reference_n")
        ]
        comparisons.append((metrics["free_space"]["0.02"]["mean"], old["free_space"]["0.02"]["mean"]))
        if max(abs(a-b) for a, b in comparisons) > 1e-7:
            raise ValueError(f"Reloaded evaluation diverged at held-out camera {view}: {comparisons}")


def train_run(seed, repo, root, recorded, destination):
    flags = recorded["command"][2:]
    # Copy the actual original CLI arguments and redirect the model output.
    flags[flags.index("-m")+1] = str(destination / "model")
    command = [sys.executable, str(Path(__file__).resolve()), "_train", str(seed),
               str(repo / "train.py"), *flags]
    destination.mkdir(parents=True)
    start = perf_counter()
    with (destination / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    elapsed = perf_counter() - start
    step = int(flags[flags.index("--iterations")+1])
    checkpoint = destination / "model/point_cloud" / f"iteration_{step}" / "point_cloud.ply"
    marker = f"Applied training RNG seed {seed} to Python, NumPy and PyTorch"
    if not checkpoint.is_file() or marker not in (destination / "train.log").read_text(encoding="utf-8"):
        raise ValueError(f"Training artifact or seed marker missing for {destination}")
    return checkpoint, command, elapsed


def per_view_rows(seed, arm, result):
    for view, m in result["views"].items():
        yield {"training_seed": seed, "arm": arm, "heldout_view": int(view),
               "scan_mae_mm": 1000*m["scan_depth"]["mae_m"],
               "scan_signed_bias_mm": 1000*m["scan_depth"]["signed_bias_m"],
               "scan_depth_coverage": m["scan_depth"]["coverage"],
               "scan_reference_pixels": m["scan_depth"]["reference_n"],
               "mean_premature_opacity_20mm": m["free_space"]["0.02"]["mean"],
               "pseudo_depth_mae_mm": 1000*m["pseudo_depth"]["mae_m"],
               "heldout_psnr_db": m["heldout_rgb"]["psnr_db"]}


def save_tables(directory, rows):
    seeds = sorted({row["training_seed"] for row in rows})
    summaries = []
    for seed in seeds:
        for arm in ARMS:
            views = [r for r in rows if r["training_seed"] == seed and r["arm"] == arm]
            if views:
                view_12 = next(r for r in views if r["heldout_view"] == 12)
                summaries.append({"training_seed": seed, "arm": arm, **{
                    key: mean(r[key] for r in views) for key in
                    ("scan_mae_mm", "scan_depth_coverage", "mean_premature_opacity_20mm",
                     "pseudo_depth_mae_mm", "heldout_psnr_db")},
                    "view12_scan_mae_mm": view_12["scan_mae_mm"],
                    "view12_signed_bias_mm": view_12["scan_signed_bias_mm"]})
    for name, table in (("per_view.csv", rows), ("by_seed.csv", summaries)):
        with (directory / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 1 <= x < 2**32 for x in args.seeds):
        parser.error("supply unique nonzero unsigned 32-bit seeds; the original seed 0 is reused")
    root = args.pilot_root.resolve()
    destination = args.run_dir.resolve()
    repo = root / "work/gaussian-splatting"
    vendor = root / "work/vendor"
    sys.path[:0] = [str(root / "outputs/research"), str(vendor)]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(vendor), os.environ.get("PYTHONPATH")]))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
        os.environ[name] = "1"
    import torch
    from backend import Renderer, renderer_version
    from pilot import evaluate

    original = root / "work/nested-pilot"
    original_run = read_json(original / "run.json")
    config = original_run["config"]
    scene = original / "scan1"
    revisions = renderer_version(repo)
    if revisions != original_run["renderer"]:
        raise ValueError("Renderer revision differs from nested pilot")
    cameras, references, reference_hash = load_reference(root, scene, config)
    inputs = {arm: inspect_inputs(arm, scene, root, config, reference_hash) for arm in ARMS}
    for filename in ("cameras.txt", "images.txt", "points3D.ply"):
        if len({files[f"sparse/0/{filename}"] for _, _, files in inputs.values()}) != 1:
            raise ValueError(f"{filename} must be identical across comparison arms")
    if len({tuple(m["command"][6:]) for m, _, _ in inputs.values()}) != 1:
        raise ValueError("Training settings differ between arms")

    destination.mkdir(parents=True)
    write_json(destination / "run.json", {
        "reused_seed": 0, "new_seeds": args.seeds, "config": config, "renderer": revisions,
        "frozen_reference_sha256": reference_hash, "nested_run_manifest_sha256": sha256(original / "run.json"),
        "sha256_by_training_input": {arm: entry[2] for arm, entry in inputs.items()},
        "launcher_sha256": sha256(Path(__file__)), "python": sys.version, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "evaluator_sha256": {name: sha256(root / "outputs/research" / name) for name in
                             ("backend.py", "data.py", "geometry.py", "matching.py", "pilot.py")}})
    renderer = Renderer(repo)
    rows = []
    for arm, (record, _, _) in inputs.items():
        evaluation_dir = destination / "seed_0_recheck" / arm
        evaluation_dir.mkdir(parents=True)
        evaluated = evaluate(renderer, Path(record["checkpoint"]), cameras, references, config, evaluation_dir)
        seed_zero_parity(record, evaluated)
        write_json(evaluation_dir / "metrics.json", evaluated)
        rows.extend(per_view_rows(0, arm, record))
        print(f"seed 0 {arm}: saved metrics reproduced", flush=True)
    save_tables(destination, rows)

    for seed in args.seeds:
        for arm, (record, _, files) in inputs.items():
            run = destination / f"seed_{seed}" / arm
            print(f"seed {seed} {arm}: training", flush=True)
            checkpoint, command, seconds = train_run(seed, repo, root, record, run)
            evaluation_dir = run / "evaluation"
            evaluation_dir.mkdir()
            start = perf_counter()
            metrics = evaluate(renderer, checkpoint, cameras, references, config, evaluation_dir)
            metrics.update(training_seed=seed, training_seconds=seconds, evaluation_seconds=perf_counter()-start,
                           checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                           source_checkpoint_sha256=record["checkpoint_sha256"],
                           frozen_reference_sha256=reference_hash, input_sha256=files, command=command)
            write_json(evaluation_dir / "metrics.json", metrics)
            rows.extend(per_view_rows(seed, arm, metrics))
            save_tables(destination, rows)
            print(f"seed {seed} {arm}: evaluated", flush=True)

    for arm, (_, source, files) in inputs.items():
        if any(sha256(source / path) != digest for path, digest in files.items()):
            raise RuntimeError(f"Frozen training export changed during the experiment: {arm}")
    write_json(destination / "verification.json", {"completed_reconstructions": len(args.seeds)*len(ARMS),
        "seed_0_primary_metrics_reproduced": True, "frozen_input_hashes_unchanged": True,
        "frozen_reference_hash_unchanged": sha256(scene / "references/fixed_reference.npz") == reference_hash,
        "heldout_rows_including_seed_0": len(rows)})


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "_train":
        launch_upstream(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    else:
        main()
