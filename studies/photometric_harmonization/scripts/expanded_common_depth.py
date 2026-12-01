"""Sensitivity of paired depth gains to restricting both reconstructions to identical valid rays."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from expanded_geometry import location, SCENES


CANDIDATE = "tone_residual"
REFERENCES = ("raw", "selective")
REGIONS = ("full scan", "object")
SEEDS = (0, 1, 2)


def load_depth(root, scene, arm, seed, view, measured):
    path = location(root, scene, arm) / f"seed_{seed}/{arm}/evaluation_6000/geometry_{view:03d}.npz"
    with np.load(path) as stored:
        np.testing.assert_array_equal(stored["scan"], measured)
        depth = stored["depth"].astype(np.float64)
    if depth.shape != measured.shape:
        raise ValueError(f"Unexpected depth raster {path}")
    return depth


def contrast(candidate, ref, measured, mask):
    a = mask & np.isfinite(candidate) & (candidate > 0)
    b = mask & np.isfinite(ref) & (ref > 0)
    common = a & b
    if not common.any():
        raise ValueError("No shared positive finite prediction on a held-out support")

    def mae(depth, valid):
        return float(np.abs(depth[valid] - measured[valid]).mean() * 1000)

    own_a, own_b = mae(candidate, a), mae(ref, b)
    common_a, common_b = mae(candidate, common), mae(ref, common)
    ng, cg = own_b - own_a, common_b - common_a
    return dict(
        eligible_rays=int(mask.sum()), common_rays=int(common.sum()), candidate_only_rays=int((a & ~b).sum()),
        reference_only_rays=int((b & ~a).sum()), neither_rays=int((mask & ~a & ~b).sum()),
        candidate_own_mae_mm=own_a, reference_own_mae_mm=own_b, candidate_common_mae_mm=common_a,
        reference_common_mae_mm=common_b, own_gain_mm=ng, common_gain_mm=cg,
        common_minus_own_gain_mm=cg - ng,
    )


def collect(root, scene):
    from rescore_teammate import support

    _, supports, reg = support(root, scene)
    for arm in (CANDIDATE, *REFERENCES):
        run = location(root,scene,arm)
        done = json.loads((run / "complete.json").read_text())
        manifest = json.loads((run / "manifest.json").read_text())
        assert done == dict(runs=3,evaluations=3,inputs_and_reference_verified=True)
        assert manifest["fixed_reference_sha256"] == reg["scan_reference_sha256"]
        assert manifest["seeds"] == list(SEEDS) and manifest["steps"] == [6000]
    seed_rows, camera_rows = [], []
    for seed in SEEDS:
        for reference in REFERENCES:
            rows = {region: [] for region in REGIONS}
            for view, (_, measured, foreground) in supports.items():
                a = load_depth(root,scene,CANDIDATE,seed,view,measured)
                b = load_depth(root,scene,reference,seed,view,measured)
                for region, mask in (("full scan", np.isfinite(measured) & (measured > 0)), ("object", foreground)):
                    values = contrast(a,b,measured,mask)
                    rows[region].append(values)
                    camera_rows.append(dict(scene=scene,seed=seed,view=view,reference=reference,region=region,**values))
            for region, values in rows.items():
                data = {}
                for name in values[0]:
                    observations = [v[name] for v in values]
                    data[name] = sum(observations) if name.endswith("_rays") else float(np.mean(observations))
                assert len(values) == 3
                assert data["eligible_rays"] == sum(data[k] for k in ("common_rays", "candidate_only_rays", "reference_only_rays", "neither_rays"))
                data["common_coverage"] = data["common_rays"] / data["eligible_rays"]
                seed_rows.append(dict(scene=scene,seed=seed,reference=reference,region=region,**data))
    return seed_rows, camera_rows


def summarize(rows):
    own = np.array([r["own_gain_mm"] for r in rows])
    common = np.array([r["common_gain_mm"] for r in rows])
    delta = common - own
    return dict(n=len(rows), reversals=int((own * common < 0).sum()),
                tie_changes=int(((own == 0) != (common == 0)).sum()),
                threshold_changes=int(((own >= 2) != (common >= 2)).sum()),
                max_abs_delta=float(abs(delta).max()), mean_abs_delta=float(abs(delta).mean()))


def report(root):
    sys.path[:0] = [str(root / "outputs/research"),str(root / "work/vendor")]
    seeds, cameras = [], []
    for scene in SCENES:
        s,c = collect(root,scene)
        seeds.extend(s)
        cameras.extend(c)
    scenes = []
    for scene in SCENES:
        for reference in REFERENCES:
            for region in REGIONS:
                group = [r for r in seeds if (r["scene"],r["reference"],r["region"]) == (scene,reference,region)]
                assert len(group) == 3
                scenes.append(dict(scene=scene,reference=reference,region=region,
                                   **{k: float(np.mean([r[k] for r in group])) for k in ("own_gain_mm","common_gain_mm")}))
    assert (len(cameras),len(seeds),len(scenes)) == (216,72,24)
    dest = root / "outputs/expanded_preprocessing"
    if (dest / "comparisons.csv").is_file():
        with (dest / "comparisons.csv").open(newline="") as f:
            table = {(int(r["scene"]),r["reference"],r["region"]):float(r["depth_gain_mm"]) for r in csv.DictReader(f) if r["candidate"]==CANDIDATE}
        for r in scenes:
            np.testing.assert_allclose(r["own_gain_mm"],table[r["scene"],r["reference"],r["region"]],atol=1e-8)
    with (dest / "common_depth_by_seed.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(seeds[0]))
        writer.writeheader()
        writer.writerows(seeds)
    lines = [
        "# Depth gain on identical valid rays", "",
        "This secondary check compares the frozen tone-residual candidate with raw inputs and the frozen selective model. "
        "For every held-out camera in each paired seed, both reconstructions must return positive finite camera-Z on a ray with a physical scan reference. "
        "Each error uses the same fixed scan depth and the same registered region as the primary analysis. "
        "Gain is reference MAE minus candidate MAE, so a positive value favors the candidate. "
        "Camera effects are averaged equally within seed, then seeds equally within scene.", "",
        "| Unit | Paired effects | Sign reversals | To/from exact tie | Mean absolute change (mm) | Max absolute change (mm) |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for unit, rows in (("Camera within seed",cameras),("Seed within scene",seeds),("Scene",scenes)):
        q=summarize(rows)
        lines.append(f"| {unit} | {q['n']} | {q['reversals']} | {q['tie_changes']} | {q['mean_abs_delta']:.4f} | {q['max_abs_delta']:.4f} |")
    lines += ["", "Each row below weights the six scenes equally.", "",
              "| Reference | Support | Available-ray gain (mm) | Shared-ray gain (mm) | Scene sign reversals |",
              "|:--|:--|--:|--:|--:|"]
    for reference in REFERENCES:
        for region in REGIONS:
            group = [r for r in scenes if (r["reference"],r["region"]) == (reference,region)]
            own = np.mean([r["own_gain_mm"] for r in group])
            shared = np.mean([r["common_gain_mm"] for r in group])
            lines.append(f"| {reference} | {region} | {own:+.4f} | {shared:+.4f} | {summarize(group)['reversals']}/6 |")
    largest=max(scenes,key=lambda r: abs(r["own_gain_mm"]-r["common_gain_mm"]))
    min_cov=min(r["common_coverage"] for r in seeds)
    if all(abs(r["own_gain_mm"] - r["common_gain_mm"]) < 1e-10 for r in cameras):
        largest_effect = "The available-ray and shared-ray depth gains agree to within 1e-10 mm at every camera."
    else:
        largest_effect = (f"The largest scene-level difference occurs on scan {largest['scene']} against {largest['reference']} on {largest['region']} support. "
                          f"The primary available-ray gain is {largest['own_gain_mm']:+.4f} mm and the shared-ray gain is {largest['common_gain_mm']:+.4f} mm.")
    lines += ["", f"{largest_effect} Of 24 scene-level depth contrasts, {summarize(scenes)['threshold_changes']} crossed the predeclared 2 mm improvement threshold. "
              f"The minimum common coverage across scene, seed, reference and region was {min_cov:.3%}, calculated from the three cameras' ray counts.", "",
              "The accompanying CSV gives both MAEs, both paired gains and the counts of common, candidate-only, reference-only and mutually missing rays. "
              "Missing predicted depths carry no depth error on the shared mask. Coverage and premature opacity retain their original role in the primary decision.", "",
              "Reproduce with `python scripts/expanded_common_depth.py <experiment-root>` in the existing experiment environment. "
              "The source is included in the six-scene evidence archive.", ""]
    (dest / "COMMON_DEPTH.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root.resolve())
