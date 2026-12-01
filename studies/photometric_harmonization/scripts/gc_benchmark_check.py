"""Independent physical scan and opacity checks for capped preprocessing versus both GC-ILA variants."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

SCENES = (105, 106, 110, 114, 118, 122)
VIEWS = (12, 19, 28)
BASELINES = ("gc_mixed", "gc_literal")
REGIONS = ("full scan", "object")
GROUPS = {"original": (0, 1, 2), "fresh": (3, 4, 5), "combined": (0, 1, 2, 3, 4, 5)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def datadir(root, scene, arm, seed):
    group = "original" if seed < 3 else "fresh"
    family = "shadow-cap-runs" if arm == "capped" else "gc-benchmark-runs"
    return root / f"work/{family}/scan{scene}/{arm}/{group}/seed_{seed}/{arm}/evaluation_6000"


def physical_scores(root, scene):
    from backend import center_image
    from cap_surface import projection, foreground
    from data import DTU

    dtu = DTU(root / "work/data", scene, 320)
    audit = read(root / f"outputs/fresh_scene_staging/audit_{scene}.json")
    fixed = root / f"work/extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
    assert hash_file(fixed) == audit["frozen_support"]["scan_reference_sha256"]
    # All produced means retain the same six seeds and three camera indices throughout.
    arms = ("capped", *BASELINES)
    score = {arm: np.empty((2, 6, 3, 3)) for arm in arms}  # support, seed, camera, MAE/opacity/coverage
    shared = {arm: np.empty((2, 6, 3, 2)) for arm in BASELINES}
    cameras = []
    overlaps = []
    with np.load(fixed) as archive:
        for vi, v in enumerate(VIEWS):
            zref = archive[f"scan_{v}"]
            measured = np.isfinite(zref) & (zref > 0)
            _, camera, _ = center_image(np.zeros((240, 320, 3), np.uint8), projection(dtu, v))
            obj, _ = foreground(root, scene, dtu, v, zref, camera, audit)
            for seed in range(6):
                preds = {}
                valid = {}
                for arm in arms:
                    ev = datadir(root, scene, arm, seed)
                    meta = read(ev / "metrics.json")
                    assert [meta[k] for k in ("scene", "arm", "seed", "step")] == [scene, arm, seed, 6000]
                    with np.load(ev / f"geometry_{v:03}.npz") as f:
                        np.testing.assert_array_equal(f["scan"], zref)
                        z = f["depth"].astype(np.float64)
                        alpha = f["premature_0.02"].astype(np.float64)
                    good = np.isfinite(z) & (z > 0)
                    preds[arm] = z
                    valid[arm] = good
                    for ri, mask in enumerate((measured, obj)):
                        ok = mask & good
                        assert ok.any() and np.isfinite(alpha[mask]).all()
                        score[arm][ri, seed, vi] = [
                            1000 * np.abs(z[ok] - zref[ok]).mean(),
                            alpha[mask].sum() / mask.sum(),
                            ok.sum() / mask.sum(),
                        ]
                        mae, opacity, coverage = score[arm][ri, seed, vi]
                        cameras.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                view=v,
                                arm=arm,
                                region=REGIONS[ri],
                                mae_mm=mae,
                                opacity20=opacity,
                                coverage=coverage,
                                rays=int(mask.sum()),
                            )
                        )
                for name in BASELINES:
                    for ri, mask in enumerate((measured, obj)):
                        ok = mask & valid["capped"] & valid[name]
                        err = np.abs(preds[name][ok] - zref[ok]) - np.abs(preds["capped"][ok] - zref[ok])
                        shared[name][ri, seed, vi] = [1000 * err.mean(), ok.sum() / mask.sum()]
                        delta, fraction = shared[name][ri, seed, vi]
                        overlaps.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                view=v,
                                comparator=name,
                                region=REGIONS[ri],
                                common_depth_gain_mm=delta,
                                common_fraction=fraction,
                                reference_rays=int(mask.sum()),
                                common_rays=int(ok.sum()),
                            )
                        )
    result = []
    for variant in BASELINES:
        for ri, region in enumerate(REGIONS):
            for group, ids in GROUPS.items():
                indices = list(ids)
                cap = score["capped"][ri, indices].mean(1)
                gc = score[variant][ri, indices].mean(1)
                gains = gc[:, 0] - cap[:, 0]
                opacity = float(np.mean(cap[:, 1] - gc[:, 1]))
                coverage = float(np.mean(cap[:, 2] - gc[:, 2]) * 100)
                common = shared[variant][ri, indices].mean((0, 1))
                wins = int((gains > 0).sum())
                result.append(
                    dict(
                        scene=scene,
                        comparator=variant,
                        region=region,
                        group=group,
                        capped_mae_mm=float(cap[:, 0].mean()),
                        comparator_mae_mm=float(gc[:, 0].mean()),
                        capped_opacity20=float(cap[:, 1].mean()),
                        comparator_opacity20=float(gc[:, 1].mean()),
                        depth_gain_mm=float(gains.mean()),
                        opacity20_delta=opacity,
                        coverage_delta_pp=coverage,
                        common_depth_gain_mm=float(common[0]),
                        common_fraction=float(common[1]),
                        positive_seeds=wins,
                        n_seeds=len(ids),
                        passes_triplet_gate=(
                            bool(gains.mean() >= 2 and wins >= 2 and opacity <= 0.005 and coverage >= -0.5)
                            if len(ids) == 3
                            else None
                        ),
                    )
                )
    return result, cameras, overlaps


def summarize(root):
    scene_rows, cameras, overlaps = [], [], []
    for scene in SCENES:
        a, b, c = physical_scores(root, scene)
        scene_rows.extend(a)
        cameras.extend(b)
        overlaps.extend(c)
    summary = []
    for variant in BASELINES:
        for group in GROUPS:
            for region in REGIONS:
                rows = [
                    r
                    for r in scene_rows
                    if (r["comparator"], r["group"], r["region"]) == (variant, group, region)
                ]
                d = np.array([r["depth_gain_mm"] for r in rows])
                wins = int((d > 0).sum())
                n = int((d != 0).sum())
                means = {
                    k: float(np.mean([r[k] for r in rows]))
                    for k in (
                        "depth_gain_mm",
                        "opacity20_delta",
                        "coverage_delta_pp",
                        "common_depth_gain_mm",
                        "capped_mae_mm",
                        "comparator_mae_mm",
                        "capped_opacity20",
                        "comparator_opacity20",
                    )
                }
                summary.append(
                    dict(
                        comparator=variant,
                        group=group,
                        region=region,
                        **means,
                        win_scenes=wins,
                        loss_scenes=n - wins,
                        tie_scenes=len(rows) - n,
                        p_one_sided=(
                            float(binomtest(wins, n, 0.5, alternative="greater").pvalue) if n else 1.0
                        ),
                        passes_triplet_gate=(
                            sum(r["passes_triplet_gate"] for r in rows) if group != "combined" else None
                        ),
                    )
                )
    joint = {}
    for variant in BASELINES:
        joint[variant] = {}
        for group in ("original", "fresh"):
            joint[variant][group] = [
                s
                for s in SCENES
                if all(
                    r["passes_triplet_gate"]
                    for r in scene_rows
                    if (r["scene"], r["comparator"], r["group"]) == (s, variant, group)
                )
            ]
        joint[variant]["both_triplets"] = sorted(
            set(joint[variant]["original"]) & set(joint[variant]["fresh"])
        )
    prim = [r for r in summary if r["comparator"] == "gc_mixed" and r["group"] == "combined"]
    return (
        dict(
            new_gc_models=72,
            reused_capped_models=36,
            independent_map_files=324,
            orientation="depth gain = GC MAE minus capped MAE; opacity delta = capped minus GC",
            passes_general_depth_criterion=all(r["p_one_sided"] < 0.05 for r in prim),
            joint_triplet_passes=joint,
            summary=summary,
            scenes=scene_rows,
        ),
        cameras,
        overlaps,
    )


def crosscheck(root, result, cameras, overlaps):
    out = root / "outputs/gc_benchmark"
    maximum = {}
    for fn, keys, rows, numeric, exact in [
        (
            "geometry_by_camera.csv",
            ("scene", "arm", "region", "seed", "view"),
            cameras,
            ("mae_mm", "opacity20", "coverage"),
            ("rays",),
        ),
        (
            "common_rays_by_camera.csv",
            ("scene", "comparator", "region", "seed", "view"),
            overlaps,
            ("common_depth_gain_mm", "common_fraction"),
            ("reference_rays", "common_rays"),
        ),
        (
            "paired_scenes.csv",
            ("scene", "comparator", "region", "group"),
            result["scenes"],
            ("depth_gain_mm", "opacity20_delta", "coverage_delta_pp", "common_depth_gain_mm"),
            ("positive_seeds", "n_seeds"),
        ),
        (
            "paired_summary.csv",
            ("comparator", "region", "group"),
            result["summary"],
            (
                "depth_gain_mm",
                "opacity20_delta",
                "coverage_delta_pp",
                "common_depth_gain_mm",
                "p_one_sided",
            ),
            ("win_scenes", "loss_scenes", "tie_scenes"),
        ),
    ]:
        with (out / fn).open(newline="") as f:
            table = {tuple(str(r[k]) for k in keys): r for r in csv.DictReader(f)}
        for r in rows:
            k = tuple(str(r[col]) for col in keys)
            actual = table[k]
            for col in numeric:
                delta = abs(r[col] - float(actual[col]))
                assert delta < (2e-7 if col in ("opacity20_delta", "opacity20") else 1e-7), (
                    fn,
                    k,
                    col,
                    delta,
                )
                maximum[col] = max(maximum.get(col, 0), delta)
            for col in exact:
                assert r[col] == int(actual[col]), (fn, k, col)
            if fn == "paired_scenes.csv" and r["group"] != "combined":
                assert r["passes_triplet_gate"] == (actual["passes_triplet_gate"].lower() == "true"), (
                    fn,
                    k,
                )
    verdict = out / "geometry_verdict.json"
    official = read(verdict)
    assert official["primary_advantage"] == result["passes_general_depth_criterion"]
    assert official["scenes"] == list(SCENES) and official["combined_seeds"] == list(range(6))
    assert [official[k] for k in ("actual_models", "new_gc_models", "reused_capped_models")] == [
        108,
        72,
        36,
    ]
    for variant in BASELINES:
        theirs = official["method_contrasts"][variant]
        ours = result["joint_triplet_passes"][variant]
        assert theirs["passing_both_supports_by_triplet"] == dict(
            original=ours["original"], fresh=ours["fresh"], both=ours["both_triplets"]
        )
        criteria = [
            r["p_one_sided"]
            for r in result["summary"]
            if r["comparator"] == variant and r["group"] == "combined"
        ]
        assert theirs["both_combined_sign_tests_below_005"] == all(p < 0.05 for p in criteria)
    assert len(cameras) == 648 and len(overlaps) == 432
    result["crosscheck"] = dict(
        camera_metric_rows_verified=648,
        camera_overlap_rows_verified=432,
        scene_rows_verified=72,
        summary_rows_verified=12,
        triplet_gate_decisions_verified=48,
        max_abs_differences=maximum,
        primary_verdict_sha256=hash_file(verdict),
        source_sha256=hash_file(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--crosscheck", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    report, cameras, overlaps = summarize(root)
    if args.crosscheck:
        crosscheck(root, report, cameras, overlaps)
        path = root / "outputs/gc_benchmark/independent_check.json"
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        os.replace(tmp, path)
    for item in report["summary"]:
        if item["group"] == "combined":
            print(item, flush=True)
