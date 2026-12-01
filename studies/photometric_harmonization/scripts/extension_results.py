"""Verify new checkpoint and map evidence, then apply the original paired decision rule."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from replicate_training_seeds import sha256
from summarize_gate import compare, read, reduce_rows, table


BASE = ("mixed_raw", "canonical", "local_weak_prior", "oracle_grid", "chroma")
METRICS = ("mae_mm", "bias_mm", "opacity10", "opacity20", "opacity40", "coverage", "psnr_db", "pseudo_mae_mm")


def baseline_photometry(work):
    rows = []
    for scene in (63, 83):
        tag = f"scan{scene}"
        classical = read(work/"extension-base"/tag/"photos.json")["metrics"]
        arms = {name: entry["paired"] for name, entry in classical.items()}
        arms["chroma"] = read(work/"chroma-exports"/tag/"metrics.json")["paired"]
        arms["local_weak_prior"] = read(work/"prior-control-inputs"/tag/"fit.json")["paired"]
        oracle = read(work/"oracle-grid"/tag/"fit.json")["views"]
        arms["oracle_grid"] = {view: entry["paired"] for view, entry in oracle.items()}
        oracle_anchor = work/"oracle-grid"/tag/"input/images/018.png"
        raw_export = Path(read(work/"extension-base"/tag/"exports.json")["mixed_raw"])
        assert sha256(oracle_anchor) == sha256(raw_export/"images/018.png")
        arms["oracle_grid"]["18"] = arms["mixed_raw"]["18"]
        for arm, entries in arms.items():
            values = [v for i, v in entries.items() if int(i) != 18]
            assert len(values) == 11
            mse = mean(0.0 if v["exact"] else 10**(-v["psnr_db"]/10) for v in values)
            rows.append(dict(scene=scene, arm=arm, non_anchor_views=len(values), srgb_rmse=math.sqrt(mse),
                gradient_mae=mean(v["gradient_mae"] for v in values), ssim=mean(v["ssim"] for v in values),
                anchor_exact=entries["18"]["exact"]))
    return rows


def assess(root, network):
    work = root / "work"
    out = root / "outputs/teammate_extension"
    camera_rows = []
    audit = {}
    support = {}
    for scene in (63, 83):
        scene_dir = work / f"extension-input-{scene}/scan{scene}"
        ref = scene_dir / "references/fixed_reference.npz"
        with np.load(ref) as z:
            scans = {v: z[f"scan_{v}"] for v in (12, 19, 28)}
        ref_info = read(scene_dir/"references/reference_metrics.json")
        support[scene] = dict(pseudo_tracks=ref_info["track_accepted"], views={
            str(v): dict(scan_reference_rays=int(np.isfinite(z).sum()), scan_ref_fraction=float(np.isfinite(z).mean()),
                         pseudo_scan_overlap=ref_info["pseudo_scan_agreement"][str(v)]) for v,z in scans.items()})
        sparse_hashes = {}
        families = [(f"extension-runs-{scene}", BASE)]
        if network:
            families.append((f"extension-network-{scene}", ("learned_field",)))
        same = {}
        for name, arms in families:
            folder = work / name
            m = read(folder / "manifest.json")
            done = read(folder / "complete.json")
            assert set(arms) == set(m["inputs"]) and m["steps"] == [6000] and m["seeds"] == [0, 1, 2]
            assert done["evaluations"] == done["runs"] == len(arms)*3 and done["inputs_and_reference_verified"]
            assert m["fixed_reference_sha256"] == sha256(ref) and m["heldout"] == [12, 19, 28]
            for key in ("fixed_reference_sha256", "settings", "renderer", "heldout", "source_manifest_sha256"):
                assert same.setdefault(key, m[key]) == m[key], (name, key)
            for arm in arms:
                for file, digest in m["input_hashes"][arm].items():
                    assert sha256(Path(m["inputs"][arm])/file) == digest
                    if file.startswith("sparse/"):
                        assert sparse_hashes.setdefault(file, digest) == digest
                for seed in m["seeds"]:
                    run = folder / f"seed_{seed}" / arm
                    dest = run / "evaluation_6000"
                    result = read(dest / "metrics.json")
                    train = read(run / "training.json")
                    chk = sha256(run / "model/point_cloud/iteration_6000/point_cloud.ply")
                    assert chk == result["checkpoint_sha256"] == train["checkpoints"]["6000"]
                    assert (scene, seed, arm, 6000) == tuple(result[k] for k in ("scene", "seed", "arm", "step"))
                    assert set(result["views"]) == {"12", "19", "28"}
                    maps = []
                    for view, ref_z in scans.items():
                        v = result["views"][str(view)]
                        path = dest / f"geometry_{view:03d}.npz"
                        with np.load(path) as arrays:
                            np.testing.assert_equal(arrays["scan"], ref_z)
                            valid = np.isfinite(ref_z) & (ref_z > 0)
                            mask = valid & np.isfinite(arrays["depth"]) & (arrays["depth"] > 0)
                            actual = np.abs(arrays["depth"][mask]-ref_z[mask]).mean()
                            assert abs(actual-v["scan_depth"]["mae_m"]) < 1e-6
                            assert abs(mask.sum()/valid.sum()-v["scan_depth"]["coverage"]) < 1e-9
                            for tol in (.01, .02, .04):
                                alpha = arrays[f"premature_{tol}"]
                                np.testing.assert_array_equal(np.isfinite(alpha), valid)
                                assert abs(np.nanmean(alpha)-v["free_space"][str(tol)]["mean"]) < 2e-7
                        maps.append(sha256(path))
                        camera_rows.append(dict(scene=scene, seed=seed, arm=arm, step=6000, view=view,
                            mae_mm=v["scan_depth"]["mae_m"]*1000, bias_mm=v["scan_depth"]["signed_bias_m"]*1000,
                            opacity10=v["free_space"]["0.01"]["mean"], opacity20=v["free_space"]["0.02"]["mean"],
                            opacity40=v["free_space"]["0.04"]["mean"], coverage=v["scan_depth"]["coverage"],
                            psnr_db=v["heldout_rgb"]["psnr_db"], pseudo_mae_mm=v["pseudo_depth"]["mae_m"]*1000,
                            reference_rays=v["scan_depth"]["reference_n"], gaussians=result["gaussians"],
                            training_seconds=train["seconds"], checkpoint_sha256=chk))
                    audit[f"{scene}/{seed}/{arm}"] = dict(checkpoint=chk, view_map_sha256=maps)
    seeds = reduce_rows(camera_rows, ("scene", "step", "arm", "seed"), METRICS)
    with (root/"outputs/network_decision/by_seed.csv").open() as f:
        for row in csv.DictReader(f):
            if row["step"] == "6000" and row["arm"] in BASE:
                seeds.append(dict(scene=int(row["scene"]), seed=int(row["seed"]), arm=row["arm"],
                                  step=6000, **{k: float(row[k]) for k in METRICS}))
    means = reduce_rows(seeds, ("scene", "step", "arm"), METRICS)
    comparisons = []
    for scene in (1, 6, 63, 83):
        available = {r["arm"] for r in seeds if r["scene"] == scene}
        for a in sorted(available):
            for b in sorted(available - {a}):
                comparisons.append(compare(seeds, a, b, scene))
    table(out/"heldout_views.csv", camera_rows)
    table(out/"by_seed.csv", seeds)
    table(out/"by_scene.csv", means)
    table(out/"paired_comparisons.csv", comparisons)
    table(out/"baseline_photometry.csv", baseline_photometry(work))
    (out/"geometry_audit.json").write_text(json.dumps(audit, indent=2))
    (out/"reference_support.json").write_text(json.dumps(support, indent=2))
    primary = [r for r in comparisons if r["reference"] == "local_weak_prior"
               and r["candidate"] in ("canonical", "oracle_grid", "learned_field")]
    (out/"decision.json").write_text(json.dumps(dict(new_checkpoints=len(audit), new_maps=len(camera_rows),
        decisions=primary), indent=2))
    for row in primary:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--network", action="store_true")
    args = p.parse_args()
    assess(args.root, args.network)
