"""Recompute paired CHROMA geometry directly from physical scan, masks and rendered arrays."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

from gc_benchmark_check import GROUPS, REGIONS, SCENES, VIEWS, hash_file, read


def evaluation(root, scene, seed, arm):
    if arm == "capped":
        group = "original" if seed < 3 else "fresh"
        run = root / f"work/shadow-cap-runs/scan{scene}/capped/{group}"
    else:
        run = root / f"work/published-chroma-runs/scan{scene}"
    return run / f"seed_{seed}/{arm}/evaluation_6000"


def measure(root):
    from backend import center_image
    from cap_surface import foreground, projection
    from data import DTU

    cameras, overlap = {}, {}
    for scene in SCENES:
        dtu = DTU(root / "work/data", scene, 320)
        folder = root / f"work/extension-input-{scene}/scan{scene}/references"
        audit = read(root / f"outputs/fresh_scene_staging/audit_{scene}.json")
        ref = folder / "fixed_reference.npz"
        assert hash_file(ref) == audit["frozen_support"]["scan_reference_sha256"]
        with np.load(ref) as refs:
            for view in VIEWS:
                surface = refs[f"scan_{view}"]
                measured = np.isfinite(surface) & (surface > 0)
                _, cam, _ = center_image(np.zeros((240, 320, 3), np.uint8), projection(dtu, view))
                obj, _ = foreground(root, scene, dtu, view, surface, cam, audit)
                for seed in GROUPS["combined"]:
                    errors = {}
                    for arm in ("chroma", "capped"):
                        path = evaluation(root, scene, seed, arm)
                        meta = read(path / "metrics.json")
                        assert [meta[k] for k in ("scene", "seed", "step", "arm")] == [
                            scene,
                            seed,
                            6000,
                            arm,
                        ]
                        with np.load(path / f"geometry_{view:03}.npz") as maps:
                            np.testing.assert_array_equal(maps["scan"], surface)
                            z = maps["depth"].astype(np.float64)
                            probability = maps["premature_0.02"].astype(np.float64)
                        err = np.abs(z - surface) * 1000.0
                        err[~np.isfinite(z) | (z <= 0)] = np.nan
                        errors[arm] = err
                        for region, mask in zip(REGIONS, (measured, obj)):
                            ok = mask & np.isfinite(err)
                            assert ok.any() and np.isfinite(probability[mask]).all()
                            cameras[scene, seed, view, arm, region] = [
                                float(err[ok].mean()),
                                float(probability[mask].mean()),
                                float(ok.sum() / mask.sum()),
                            ]
                    for region, mask in zip(REGIONS, (measured, obj)):
                        ok = mask & np.isfinite(errors["chroma"]) & np.isfinite(errors["capped"])
                        assert ok.any()
                        overlap[scene, seed, view, region] = float(
                            (errors["chroma"][ok] - errors["capped"][ok]).mean()
                        )
    return cameras, overlap


def summarize(cameras, overlap):
    objects, report = {}, {}
    for cohort, seeds in GROUPS.items():
        report[cohort] = {}
        for region in REGIONS:
            for scene in SCENES:
                arms = {}
                for arm in ("chroma", "capped"):
                    arms[arm] = np.array(
                        [[cameras[scene, seed, v, arm, region] for v in VIEWS] for seed in seeds],
                        dtype=np.float64,
                    ).mean(axis=1)
                deltas = arms["chroma"] - arms["capped"]
                gains = deltas[:, 0]
                opacity, coverage = -float(deltas[:, 1].mean()), -100 * float(deltas[:, 2].mean())
                wins = int((gains > 0).sum())
                objects[cohort, scene, region] = dict(
                    depth_gain_mm=float(gains.mean()),
                    positive_seeds=wins,
                    opacity20_delta=opacity,
                    coverage_delta_pp=coverage,
                    capped_mae_mm=float(arms["capped"][:, 0].mean()),
                    chroma_mae_mm=float(arms["chroma"][:, 0].mean()),
                    common_depth_gain_mm=float(
                        np.mean([overlap[scene, seed, v, region] for seed in seeds for v in VIEWS])
                    ),
                    passes=(
                        bool(gains.mean() >= 2 and wins >= 2 and opacity <= 0.005 and coverage >= -0.5)
                        if len(seeds) == 3
                        else None
                    ),
                )
            rows = [objects[cohort, s, region] for s in SCENES]
            difs = [r["depth_gain_mm"] for r in rows]
            positive, nonzero = sum(v > 0 for v in difs), sum(v != 0 for v in difs)
            report[cohort][region] = {
                **{
                    k: float(np.mean([r[k] for r in rows]))
                    for k in (
                        "depth_gain_mm",
                        "common_depth_gain_mm",
                        "opacity20_delta",
                        "coverage_delta_pp",
                        "chroma_mae_mm",
                        "capped_mae_mm",
                    )
                },
                "positive_scenes": positive,
                "non_tied_scenes": nonzero,
                "one_sided_p": (
                    float(binomtest(positive, nonzero, alternative="greater").pvalue) if nonzero else 1.0
                ),
            }
    gates = {
        g: [s for s in SCENES if all(objects[g, s, r]["passes"] for r in REGIONS)]
        for g in ("original", "fresh")
    }
    gates["both_triplets"] = sorted(set(gates["original"]) & set(gates["fresh"]))
    return objects, {"cohorts": report, "joint_passes": gates}


def compare(out, cameras, objects, report):
    def table(name, key):
        with (out / name).open(encoding="utf-8-sig", newline="") as f:
            data = [r for r in csv.DictReader(f) if r["region"] in REGIONS]
        lookup = {key(r): r for r in data}
        assert len(lookup) == len(data), f"Duplicate rows in {name}"
        return lookup

    cam = table(
        "by_camera.csv",
        lambda r: (int(r["scene"]), int(r["seed"]), int(r["view"]), r["arm"], r["region"]),
    )
    assert cam.keys() == cameras.keys() and len(cam) == 432
    fields = ("mae_mm", "opacity20", "coverage")
    observed = np.array([[float(cam[key][k]) for k in fields] for key in cameras])
    discrepancies = np.abs(observed - np.array(list(cameras.values()))).max(axis=0)
    np.testing.assert_array_less(discrepancies, [1e-7, 2e-7, 1e-10])
    rows = table("contrasts.csv", lambda r: (r["group"], int(r["scene"]), r["region"]))
    assert rows.keys() == objects.keys()
    contrast_fields = ("depth_gain_mm", "common_depth_gain_mm", "opacity20_delta", "coverage_delta_pp")
    contrast_differences = {
        field: max(abs(float(rows[k][field]) - value[field]) for k, value in objects.items())
        for field in contrast_fields
    }
    assert max(contrast_differences.values()) < 2e-7
    for key, value in objects.items():
        assert int(rows[key]["positive_seeds"]) == value["positive_seeds"]
        if key[0] != "combined":
            assert rows[key]["meets_rule"].lower() == str(value["passes"]).lower()
    tests = table("sign_tests.csv", lambda r: (r["group"], r["region"]))
    assert set(tests) == {(g, r) for g in GROUPS for r in REGIONS}
    for (group, region), row in tests.items():
        independent = report["cohorts"][group][region]
        assert int(row["wins"]) == independent["positive_scenes"]
        assert int(row["non_tied"]) == independent["non_tied_scenes"]
        assert abs(float(row["one_sided_sign_p"]) - independent["one_sided_p"]) < 1e-12
    report.update(
        camera_rows=len(cam),
        scene_support_cohort_rows=len(rows),
        independently_recomputed_triplet_gates=24,
        max_camera_metric_discrepancy=dict(zip(fields, discrepancies.tolist())),
        sign_tests_verified=len(tests),
        max_scene_contrast_discrepancy=contrast_differences,
        sha256={n: hash_file(out / n) for n in ("by_camera.csv", "contrasts.csv", "sign_tests.csv")},
        checker_sha256=hash_file(Path(__file__)),
    )
    dest = out / "independent_check.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_THREADING_LAYER="SEQUENTIAL")
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    assert __debug__, "Auditing requires enabled assertions"
    cameras, overlap = measure(root)
    objects, report = summarize(cameras, overlap)
    compare(root / "outputs/published_comparison", cameras, objects, report)
    print(json.dumps(report, indent=2))
