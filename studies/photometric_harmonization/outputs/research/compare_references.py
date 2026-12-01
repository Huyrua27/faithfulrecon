"""Compare scan- and triangulation-based free-space scores on exactly the same rays."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from backend import Renderer, center_image, renderer_version
from data import DTU, inside
from geometry import summary
from pilot import write_json


def compare(renderer, run, data):
    config = json.loads((run / "run.json").read_text(encoding="utf-8"))["config"]
    result = {}
    for scene_dir in sorted(run.glob("scan*")):
        scene = int(scene_dir.name.removeprefix("scan"))
        dtu = DTU(data, scene, config["width"])
        refs = {}
        with np.load(scene_dir / "references" / "fixed_reference.npz") as archive:
            for i in config["heldout_views"]:
                original, original_camera = dtu.image(i, config["canonical_light"])
                _, camera, _ = center_image(original, original_camera)
                points, depth, sigma = (archive[f"pseudo_{key}_{i}"] for key in ("uv", "depth", "sigma"))
                mask = inside(points, camera.width, camera.height) & (sigma < .006)
                uv = np.rint(points[mask]).astype(int)
                x, y = uv.T
                scan = archive[f"scan_{i}"]
                # At this resolution, report the nearest tracked Z in each sampled pixel.
                pseudo = np.full(scan.shape, np.inf)
                np.minimum.at(pseudo, (y, x), depth[mask])
                valid = np.isfinite(pseudo) & np.isfinite(scan)
                refs[i] = (camera, np.where(valid, scan, np.nan), np.where(valid, pseudo, np.nan))
        model_rows = {}
        for path in sorted(scene_dir.glob("*/*/evaluation/metrics.json")):
            method, case = path.parent.parent.name, path.parent.parent.parent.name
            model_key = f"{case}/{method}"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            model = renderer.model(metrics["checkpoint"])
            scene_values = []
            for camera, scan, pseudo in refs.values():
                if not np.isfinite(pseudo).any():
                    continue
                first = renderer.frame(model, camera, scan, (.02,), config["free_space_bin_m"])["free_space"][.02]
                second = renderer.frame(model, camera, pseudo, (.02,), config["free_space_bin_m"])["free_space"][.02]
                valid = np.isfinite(first) & np.isfinite(second)
                scene_values.append(np.column_stack((first[valid], second[valid])))
            values = np.concatenate(scene_values) if scene_values else np.empty((0, 2))
            a, b = values.T
            model_rows[model_key] = {"scan": summary(a), "pseudo": summary(b), "absolute_difference": summary(abs(a-b)),
                                     "fraction_threshold_disagreement_gt_0p1":
                                     float(np.mean((a > .1) != (b > .1))) if len(a) else None}
        pairs = [(x["scan"]["mean"], x["pseudo"]["mean"]) for x in model_rows.values() if x["scan"]["n"]]
        rank = None
        if len(pairs) >= 3 and np.ptp(np.asarray(pairs), axis=0).min() > 0:
            rank = float(spearmanr(*np.asarray(pairs).T).statistic)
        result[scene] = {"mode": "shared valid pixel rays", "tolerance_m": .02,
                         "pseudo_sigma_gate_m": .006, "per_model": model_rows,
                         "rank_correlation_model_means": rank}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new result filename")
    renderer_version(args.repo)
    write_json(args.output, compare(Renderer(args.repo), args.run, args.data))
