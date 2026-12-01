"""Trace a fixed-size sample of natural Gaussian candidates in the unmodified renderer."""

import argparse
import json
from pathlib import Path

import numpy as np

from backend import Renderer, center_image, renderer_version
from data import DTU, sample
from pilot import write_json


def score_sample(renderer, model, views, tolerance=.02, sample_count=24):
    torch = renderer.torch
    xyz = model.get_xyz.detach().cpu().numpy()
    opacity = model.get_opacity.detach().cpu().numpy().ravel()
    z_by_view, screening = [], []
    for camera, reference in views.values():
        uv, z = camera.project(xyz)
        surface = sample(reference, uv, order=0)
        screening.append(np.where((z > 0) & np.isfinite(surface), surface-z, np.nan))
        z_by_view.append(z)
    screen = np.asarray(screening)
    first_rank = np.sum(screen > tolerance, axis=0)
    negative_rank = np.sum(np.abs(screen) <= .01, axis=0)
    # Screen by center to limit computation. Report sampled controls as surface-proximate,
    # and retain the exact primitive contribution after all scene occluders.
    candidate = np.lexsort((np.arange(len(xyz)), -opacity, -first_rank))
    candidate = candidate[first_rank[candidate] > 0][:sample_count]
    controls = np.lexsort((np.arange(len(xyz)), -opacity, -negative_rank))
    controls = controls[(negative_rank[controls] > 0) & (first_rank[controls] == 0)][:sample_count]
    ids = np.r_[candidate, controls]
    totals = np.zeros((len(views), len(ids)))
    early = np.zeros_like(totals)
    for row, ((camera, reference), z) in enumerate(zip(views.values(), z_by_view)):
        viewer = renderer.camera(camera)
        valid = np.isfinite(reference)
        colors = torch.zeros_like(model.get_xyz)
        for start in range(0, len(ids), 3):
            group = ids[start:start+3]
            group_t = torch.as_tensor(group, device="cuda")
            channels = torch.arange(len(group), device="cuda")
            colors[group_t, channels] = 1
            with torch.no_grad():
                weights = renderer.render(viewer, model, renderer.pipe, renderer.black,
                                          override_color=colors)["render"].cpu().numpy()
            for channel, i in enumerate(group):
                totals[row, start+channel] = weights[channel][valid].sum(dtype=np.float64)
                early[row, start+channel] = weights[channel][valid & (z[i] < reference-tolerance)].sum(dtype=np.float64)
            colors[group_t, channels] = 0
    results = []
    for j, i in enumerate(ids):
        support = int((totals[:, j] >= .05).sum())
        total, front = totals[:, j].sum(), early[:, j].sum()
        suspicion = float(front / total) if total > 0 else None
        results.append({"primitive_id": int(i), "screened_as": "foreground" if j < len(candidate) else "surface-proximate",
                        "center_xyz_m": xyz[i].tolist(), "camera_ids": list(views),
                        "total_by_camera": totals[:, j].tolist(), "premature_by_camera": early[:, j].tolist(),
                        "total_weight": float(total), "premature_weight": float(front), "supporting_views": support,
                        "suspicion": suspicion, "flagged": bool(support >= 2 and suspicion >= .5)})
    return results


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
    renderer = Renderer(args.repo)
    config = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["config"]
    report = {}
    for scene in config["scenes"]:
        scene_dir = args.run / f"scan{scene}"
        dtu = DTU(args.data, scene, config["width"])
        views = {}
        with np.load(scene_dir / "references" / "fixed_reference.npz") as references:
            for i in config["heldout_views"]:
                image, camera = dtu.image(i, config["canonical_light"])
                _, centered, _ = center_image(image, camera)
                views[i] = (centered, references[f"scan_{i}"])
        for case, method in [("clean", "raw"), ("E3", "raw"), ("E3", "local")]:
            path = scene_dir / case / method / "evaluation" / "metrics.json"
            if not path.exists():
                continue
            info = json.loads(path.read_text(encoding="utf-8"))
            model = renderer.model(info["checkpoint"])
            key = f"scan{scene}/{case}/{method}"
            report[key] = {"checkpoint_sha256": info["checkpoint_sha256"], "model_primitives": info["gaussians"],
                           "sample": score_sample(renderer, model, views), "tolerance_m": .02,
                           "minimum_visible_weight_per_view": .05, "minimum_supporting_views": 2,
                           "suspicion_threshold": .5}
            print(key, flush=True)
    write_json(args.output, report)
