"""Audit and summarize the complete six-scene intervention, using scenes as replicates."""

import argparse
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

from expanded_geometry import arms, location, MAIN, SCENES
from replicate_training_seeds import read_json, sha256, write_json
from rescore_teammate import support
from summarize_gate import compare
from target_grid_score import audit_models


def score_images(root, scene, cfg):
    from data import DTU

    work = root / "work"
    dataset = DTU(work / "data", scene, cfg["width"])
    export = work / f"tone-exports/scan{scene}"
    record = read_json(export / "manifest.json")
    assert set(record["cameras"]) == set(cfg["training_views"])
    assert record["anchor"] == 18
    rows = []
    for v in cfg["training_views"]:
        name = f"{v:03}.png"
        raw, _ = dataset.image(v, cfg["mixed_lighting"][str(v)])
        target, _ = dataset.image(v, cfg["canonical_light"])
        target = target.astype(np.float32) / 255
        for arm in MAIN + ("tone_no_color",):
            p = export / arm / "predicted" / name
            assert sha256(p) == record["images"][arm][name]
            frame = np.asarray(Image.open(p).convert("RGB"))
            if arm == "raw" or v == 18:
                np.testing.assert_array_equal(frame, raw)
            diff = frame.astype(np.float32) / 255 - target
            rows.append(
                dict(
                    scene=scene,
                    view=v,
                    arm=arm,
                    mse=np.mean(diff**2),
                    mean_rgb_error=np.mean(diff),
                    saturation=np.mean((frame == 255).any(-1)),
                )
            )
    return rows


def collect(root, scene, included=None):
    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    photos = score_images(root, scene, cfg)
    _, masks, registration = support(root, scene)
    baseline = read_json(location(root, scene, "raw") / "manifest.json")
    audit = {"registration": registration, "runs": {}}
    by_view, models = [], []
    assert baseline["fixed_reference_sha256"] == sha256(src / "references/fixed_reference.npz")
    assert baseline["fixed_reference_sha256"] == registration["scan_reference_sha256"]
    assert baseline["seeds"] == [0, 1, 2] and baseline["steps"] == [6000]
    assert set(baseline["heldout"]) == {12, 19, 28}
    for arm in arms(scene) if included is None else included:
        run = location(root, scene, arm)
        manifest = read_json(run / "manifest.json")
        for key in (
            "scene",
            "seeds",
            "steps",
            "settings",
            "heldout",
            "fixed_reference_sha256",
            "source_manifest_sha256",
            "source_sha256",
            "renderer",
            "gpu",
            "torch",
            "cuda",
        ):
            assert manifest[key] == baseline[key], (scene, arm, key)
        assert read_json(run / "complete.json") == dict(
            runs=3, evaluations=3, inputs_and_reference_verified=True
        )
        inp = Path(manifest["inputs"][arm])
        for name, h in manifest["input_hashes"][arm].items():
            assert sha256(inp / name) == h
            if name.startswith("sparse/") or name == "images/018.png":
                assert h == baseline["input_hashes"]["raw"][name]
        views, records, hashes = audit_models(run, scene, arm, manifest["seeds"], masks)
        by_view.extend(views)
        models.extend(records)
        audit["runs"][arm] = dict(manifest=sha256(run / "manifest.json"), checkpoints_and_maps=hashes)
    return photos, by_view, models, audit


def main(root):
    import torch

    torch.set_num_threads(2)
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    dest = root / "outputs/expanded_preprocessing"
    photos, views, models, audit = [], [], [], {}
    for scene in SCENES:
        p, v, m, a = collect(root, scene)
        photos.extend(p)
        views.extend(v)
        models.extend(m)
        audit[str(scene)] = a
    assert len(models) == 60 and len(views) == 540 and len(photos) == 288
    write_json(dest / "geometry_audit.json", audit)
    photos = pd.DataFrame(photos)
    photos.to_csv(dest / "photos_by_camera.csv", index=False)
    p = (
        photos.query("view != 18")
        .groupby(["scene", "arm"])[["mse", "mean_rgb_error", "saturation"]]
        .mean()
    )
    p["rmse"] = np.sqrt(p.mse)
    p.to_csv(dest / "photometry.csv")
    models = pd.DataFrame(models)
    models.to_csv(dest / "reconstructions.csv", index=False)
    views = pd.DataFrame(views)
    views.to_csv(dest / "geometry_by_camera.csv", index=False)
    keys = ["scene", "region", "arm"]
    columns = ["mae_mm", "coverage", "opacity20", "bias_mm", "ssim", "psnr_db"]
    seeds = views.groupby([*keys, "seed"])[columns].mean().reset_index().assign(step=6000)
    seeds.to_csv(dest / "geometry_by_seed.csv", index=False)
    scenes = seeds.groupby(keys)[columns].mean().reset_index()
    scenes.to_csv(dest / "geometry_by_scene.csv", index=False)
    results = []
    for (scene, region), group in seeds.groupby(["scene", "region"]):
        for a, b in (
            ("tone_residual", "raw"),
            ("tone_residual", "selective"),
            ("selective", "raw"),
            ("tone_residual", "tone_no_color"),
        ):
            if b not in group.arm.values:
                continue
            comparison = compare(group.to_dict("records"), a, b, scene)
            assert comparison["n_seed"] == 3
            results.append(dict(region=region, **comparison))
    pairs = pd.DataFrame(results)
    pairs.to_csv(dest / "comparisons.csv", index=False)
    main_pairs = pairs.query(
        "candidate=='tone_residual' and reference in ['raw','selective'] and region!='remaining'"
    )
    assert len(main_pairs) == 24
    tests = []
    for (region, ref), g in main_pairs.groupby(["region", "reference"]):
        d = g.depth_gain_mm
        wins = int((d > 0).sum())
        n = int((d != 0).sum())
        tests.append(
            dict(
                region=region,
                reference=ref,
                mean_depth_gain_mm=float(d.mean()),
                wins=wins,
                non_tied=n,
                scene_gate_passes=int(g.meets_rule.sum()),
                one_sided_sign_p=sum(comb(n, k) for k in range(wins, n + 1)) / (2**n),
            )
        )
    passes = main_pairs.groupby("scene").meets_rule.all()
    write_json(
        dest / "verdict.json",
        dict(
            models=len(models),
            scenes=list(SCENES),
            signs=tests,
            jointly_passing_scenes=[int(s) for s in passes[passes].index],
            meets_general_benefit=bool(
                passes.sum() >= 4 and all(t["one_sided_sign_p"] < 0.05 for t in tests)
            ),
            protocol_sha256=sha256(dest / "protocol.md"),
        ),
    )
    print((dest / "verdict.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
