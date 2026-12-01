"""Check whether the curved-model comparison repeats and quantify same-input variability."""

import argparse
import hashlib
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

from cap_score import ARCHIVE_SHA, GROUPS, PRIOR, TRIAL, files_for, verify_run
from replicate_training_seeds import read_json, sha256, write_json
from rescore_teammate import support
from shadow_geometry import SCENES
from shadow_score import check
from summarize_gate import compare
from target_grid_score import audit_models


REGIONS = ("full scan", "object")
METRICS = ["mae_mm", "bias_mm", "coverage", "opacity20"]
KEYS = ["scene", "region", "seed"]


def archived(root):
    prior = root / PRIOR
    zip_path = prior / "shadow_evidence.zip"
    check(sha256(zip_path) == ARCHIVE_SHA, "Earlier evidence release changed")
    with zipfile.ZipFile(zip_path) as archive:
        for filename in ("geometry_by_seed.csv", "geometry_audit.json"):
            with archive.open(f"{PRIOR}/{filename}") as file:
                check(
                    hashlib.file_digest(file, "sha256").hexdigest() == sha256(prior / filename),
                    f"Archive mismatch for {filename}",
                )
    df = pd.read_csv(prior / "geometry_by_seed.csv")
    df = df[df.region.isin(REGIONS) & df.arm.isin(["current", "direct_two"])].copy()
    df["arm"] = df.arm.replace({"direct_two": "full"})
    check(len(df) == 72 and not df.duplicated(KEYS + ["arm"]).any(), "Archived seed table incomplete")
    return df, read_json(prior / "geometry_audit.json")


def score_controls(root, scene, prior):
    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    reference = sha256(src / "references/fixed_reference.npz")
    old_dir = root / f"work/shadow-runs/scan{scene}"
    historical = read_json(old_dir / "direct_two/manifest.json")
    old_current_path = old_dir / "current/manifest.json"
    check(
        sha256(old_current_path) == prior["runs"]["current"]["manifest_sha256"],
        "Prior curved inputs changed",
    )
    curved = read_json(old_current_path)["input_hashes"]["current"]
    _, masks, registration = support(root, scene)
    check(
        registration["scan_reference_sha256"] == reference == prior["reference_sha256"],
        "Reference drift",
    )
    for v, meta in registration["views"].items():
        check(meta["mask_sha256"] == prior["registration"]["views"][str(v)]["mask_sha256"], "Mask drift")
    rows, proof = [], {}
    for arm in ["full", "current", "repeat"] if scene in (105, 122) else ["full", "current"]:
        run, label = files_for(root, scene, arm, "fresh")
        m = verify_run(root, scene, arm, "fresh", historical, cfg, src, reference, prior)
        expected = curved if arm == "current" else historical["input_hashes"]["direct_two"]
        check(m["input_hashes"][label] == expected, "Different trainer inputs")
        views, _, hashes = audit_models(run, scene, label, GROUPS["fresh"], masks)
        rows.extend(row for row in views if row["region"] in REGIONS)
        proof[arm] = dict(
            manifest_sha256=sha256(run / "manifest.json"), trainer_inputs=expected, models=hashes
        )
    return rows, proof


def control_report(dest, paired, variability, fresh):
    primary = pd.read_csv(dest / "geometry_by_seed.csv").query("group == 'fresh'")
    primary = primary[primary.region.isin(REGIONS)].set_index(KEYS + ["arm"]).sort_index()
    full = fresh[fresh.arm == "full"].set_index(KEYS + ["arm"]).sort_index()
    np.testing.assert_allclose(primary.loc[full.index, METRICS], full[METRICS], atol=1e-10, rtol=1e-12)
    # Join depth and held-out RGB after reducing cameras and seeds in the same order for every method.
    depth = pd.concat(
        [primary[METRICS].reset_index(), fresh[fresh.arm == "current"][KEYS + ["arm"] + METRICS]]
    )
    scene = depth.groupby(["scene", "arm", "region"])[METRICS].mean().reset_index()
    rgb = pd.read_csv(dest / "rgb_by_scene.csv").query("group == 'fresh'")[
        ["scene", "arm", "ssim", "psnr_db"]
    ]
    curve_rgb = (
        fresh[(fresh.arm == "current") & (fresh.region == "object")]
        .groupby(["scene", "arm"], as_index=False)[["ssim", "psnr_db"]]
        .mean()
    )
    overview = scene.merge(pd.concat([rgb, curve_rgb]), on=["scene", "arm"], validate="many_to_one")
    check(len(overview) == 36, "Missing fresh method overview")
    overview.groupby(["arm", "region"])[METRICS + ["ssim", "psnr_db"]].mean().to_csv(
        dest / "fresh_method_overview.csv"
    )
    cap_gain = primary.xs("capped", level="arm").mae_mm - primary.xs("full", level="arm").mae_mm
    repeat = variability.set_index(KEYS).join(
        cap_gain.rename("capped_minus_full_mm"), validate="one_to_one"
    )
    check(repeat.capped_minus_full_mm.notna().all(), "Missing cap comparison on same-input control")
    repeat.reset_index().to_csv(dest / "same_input_trained_again_vs_cap.csv", index=False)
    lines = [
        "# Curved baseline replication and reconstruction repeatability",
        "",
        "Positive depth gain means the two-stop model reconstructed surfaces with lower mean absolute depth error "
        "than the existing curved model. Opacity change is full range minus the curved model. "
        "A positive opacity change means more opacity 20 mm or further in front of a measured surface.",
        "",
        "| Scan | Full scan gain, original → fresh (mm) | Foreground gain, original → fresh (mm) | "
        "Fresh foreground seeds favoring full | Fresh foreground opacity change |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in SCENES:
        block = paired[paired.scene == s].set_index(["region", "cohort"])
        gains = []
        for region in REGIONS:
            a, b = (block.loc[(region, cohort)] for cohort in ("original", "fresh"))
            gains.append(f"{a.depth_gain_mm:+.2f} → {b.depth_gain_mm:+.2f}")
        lines.append(
            f"| {s} | {gains[0]} | {gains[1]} | {b.positive_depth_seeds}/3 | {b.opacity20_delta:+.4f} |"
        )
    lines += [
        "",
        "## Identical-input repeats",
        "",
        "Each cell compares two independent 3DGS training launches with the same numbered seed, "
        "trainer-consumed RGB bytes, poses, initialization, software and flags. Differences are in "
        "per-seed, camera-averaged depth MAE. The last column measures the actual cap intervention on "
        "the same object, region and numbered seeds against the first full-range launch.",
        "",
        "| Scan | Support | Second − first, seeds 3 / 4 / 5 (mm) | Mean absolute repeat difference (mm) | "
        "Mean absolute cap difference (mm) |",
        "|---:|---|---:|---:|---:|",
    ]
    for (scene, region), frame in repeat.sort_index().groupby(level=["scene", "region"]):
        values = " / ".join(f"{v:+.2f}" for v in frame.mae_mm)
        lines.append(
            f"| {scene} | {region} | {values} | {frame.mae_mm.abs().mean():.2f} | "
            f"{frame.capped_minus_full_mm.abs().mean():.2f} |"
        )
    lines += [
        "",
        "These two objects were selected before the new runs because they influenced earlier findings. "
        "Three repeat pairs per object give a scale for variation under this GPU backend. They cannot "
        "estimate repeatability across the full population of DTU objects.",
        "",
    ]
    (dest / "control_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    dest = root / TRIAL
    old, previous = archived(root)
    all_rows, audit = [], {}
    for scene in SCENES:
        rows, evidence = score_controls(root, scene, previous[str(scene)])
        all_rows.extend(rows)
        audit[str(scene)] = evidence
    cameras = pd.DataFrame(all_rows)
    check(len(cameras) == (18 + 18 + 6) * 3 * 2, "Missing fresh control camera")
    fresh = cameras.groupby(KEYS + ["arm"], as_index=False)[METRICS + ["ssim", "psnr_db"]].mean()
    fresh["step"] = 6000
    cameras.to_csv(dest / "control_geometry_by_camera.csv", index=False)
    paired = []
    for cohort, frame in (("original", old), ("fresh", fresh)):
        for region in REGIONS:
            records = frame[frame.region == region].to_dict(orient="records")
            for scene in SCENES:
                row = compare(records, "full", "current", scene)
                check(row and row["n_seed"] == 3, "Missing curved-model pair")
                paired.append(dict(cohort=cohort, region=region, **row))
    paired = pd.DataFrame(paired)
    paired.to_csv(dest / "curve_replication_by_scene.csv", index=False)
    # Descriptive follow-up for choosing a candidate to carry forward. Never used by the primary verdict.
    cap = pd.read_csv(dest / "geometry_by_seed.csv")
    cap = cap[(cap.arm == "capped") & cap.region.isin(REGIONS)].rename(columns={"group": "cohort"})
    current = pd.concat([old.assign(cohort="original"), fresh.assign(cohort="fresh")])
    index = ["cohort"] + KEYS
    delta = current[current.arm == "current"].set_index(index)[METRICS] - cap.set_index(index)[METRICS]
    check(
        len(delta) == 72 and np.isfinite(delta).all().all(),
        "Incomplete descriptive capped/curve pairing",
    )
    delta = delta.rename(columns={field: "curve_minus_capped_" + field for field in METRICS})
    delta.groupby(level=["cohort", "scene", "region"]).mean().to_csv(
        dest / "exploratory_cap_vs_curve.csv"
    )
    seed_results = pd.concat(
        [old.assign(cohort="original"), fresh.assign(cohort="fresh")], ignore_index=True
    )
    seed_results.to_csv(dest / "control_geometry_by_seed.csv", index=False)
    fresh_full = fresh[fresh.arm == "full"].set_index(KEYS)
    second = fresh[fresh.arm == "repeat"].set_index(KEYS)
    variability = (second[METRICS] - fresh_full.loc[second.index, METRICS]).reset_index()
    check(
        len(variability) == 12 and np.isfinite(variability[METRICS]).all().all(),
        "Missing same-input repeat",
    )
    variability.to_csv(dest / "same_input_repeat_minus_first.csv", index=False)
    control_report(dest, paired, variability, fresh)
    curve = {}
    for (cohort, region), frame in paired.groupby(["cohort", "region"]):
        curve[f"{cohort}_{region}"] = dict(
            positive=int((frame.depth_gain_mm > 0).sum()),
            passes=int(frame.meets_rule.sum()),
            mean_gain_mm=frame.depth_gain_mm.mean(),
            median_gain_mm=frame.depth_gain_mm.median(),
            mean_opacity_delta=frame.opacity20_delta.mean(),
            mean_coverage_delta_pp=frame.coverage_delta_pp.mean(),
        )
    repeat = {}
    for (scene, region), frame in variability.groupby(["scene", "region"]):
        d = frame.mae_mm
        repeat[f"{scene}_{region}"] = dict(
            mean_signed_mm=d.mean(),
            mean_absolute_mm=d.abs().mean(),
            minimum_mm=d.min(),
            maximum_mm=d.max(),
        )
    write_json(
        dest / "replication_audit.json", dict(fresh_controls=audit, archived_release_sha256=ARCHIVE_SHA)
    )
    write_json(
        dest / "replication_summary.json",
        dict(
            curve=curve,
            repeat=repeat,
            repeat_definition="Second full export reconstruction minus first full export reconstruction, same seed and trainer input",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
