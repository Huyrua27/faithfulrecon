"""Render the signed comparisons from the frozen CSVs into the experiment report."""

import argparse
import json
from pathlib import Path
import pandas as pd


def report(root):
    out = root / "outputs/selective_model"
    geo = pd.read_csv(out / "geometry_means.csv")
    pairs = pd.read_csv(out / "geometry_pairs.csv")
    photo = pd.read_csv(out / "photometry_comparison.csv")
    validation = pd.read_csv(out / "validation.csv")
    rgb = pd.read_csv(out / "rgb_heldout.csv")
    rgb["arm"] = rgb.method.str.rsplit("_seed", n=1).str[0]
    arms = {
        "mixed_raw": "Raw",
        "local_weak_prior": "Classical global + local",
        "learned_field": "Earlier additive CNN",
        "chroma": "Frozen CHROMA",
        "gc_literal": "GC-ILA, original mask",
        "gc_mixed": "GC-ILA, foreground fit",
        "constant": "Two learned constants",
        "no_neighbors": "CNN without neighbor color",
        "selective": "Full selective CNN",
    }
    geo = geo[geo.arm.isin(arms)]
    pivot = geo.pivot(index="arm", columns=["scene", "region"], values="mae_mm").reindex(arms)
    scores = ["| Method | 63 full | 63 object | 83 full | 83 object |", "|---|---:|---:|---:|---:|"]
    for key, label in arms.items():
        scores.append(
            f"| {label} | "
            + " | ".join(
                f"{pivot.loc[key,(s,r)]:.2f}" for s in (63, 83) for r in ("full scan", "object")
            )
            + " |"
        )
    gate = pairs.loc[
        (pairs.candidate == "selective")
        & pairs.reference.isin(["mixed_raw", "no_neighbors", "constant"])
    ]
    passes = gate[gate.reference == "mixed_raw"].meets_rule.sum()
    neighbor = gate[gate.reference == "no_neighbors"].meets_rule.sum()
    comparisons = [
        "| Scene | Rays | Reference | Depth gain (mm) | Positive seeds | Opacity change | Coverage change (pp) | Pass |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for row in gate.itertuples():
        comparisons.append(
            f"| {row.scene} | {row.region} | {arms[row.reference]} | {row.depth_gain_mm:+.2f} | "
            f"{row.positive_depth_seeds}/3 | {row.opacity20_delta:+.4f} | {row.coverage_delta_pp:+.3f} | "
            f"{'yes' if row.meets_rule else 'no'} |"
        )
    phototable = [
        "| Method | 63 mixed | 83 mixed | Clean mean | Exposure mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, label in [
        ("raw", "Raw"),
        ("global", "Global only"),
        ("archived_classical", "Classical global + local"),
        ("supported_classical", "Classical with matched support"),
        ("archived_additive", "Earlier additive CNN"),
        ("constant", arms["constant"]),
        ("no_neighbors", arms["no_neighbors"]),
        ("selective", arms["selective"]),
    ]:
        aa = photo[photo.arm == arm]
        vals = [aa[(aa.case == "mixed") & (aa.scene == s)].rmse.item() for s in (63, 83)]
        vals += [aa[aa.case == c].rmse.mean() for c in ("clean", "exposure")]
        phototable.append("| " + label + " | " + " | ".join(f"{v:.5f}" for v in vals) + " |")
    held = ["| Method | Held-out PSNR (dB) | SSIM | LPIPS |", "|---|---:|---:|---:|"]
    for arm in ("mixed_raw", "constant", "no_neighbors", "selective"):
        means = rgb[rgb.arm == arm][["psnr_db", "ssim", "lpips"]].mean()
        held.append(f"| {arms[arm]} | {means.psnr_db:.2f} | {means.ssim:.4f} | {means.lpips:.4f} |")
    val = validation[(validation.arm == "selective") & (validation.step == 400)].iloc[0]
    verify = json.loads((out / "verification.json").read_text())
    replay = json.loads((out / "training_replay.json").read_text())
    segments = [
        "# Selective photometric correction on DTU",
        f"The full model passed the predeclared geometry criterion against raw on **{passes} of four scene/support comparisons** and against the same CNN with neighbor color removed on **{neighbor} of four**. "
        + (
            "The full decision rule passed on both objects and both supports."
            if passes == neighbor == 4
            else "The experiment does not establish a consistent geometry benefit from learned selective correction or explicit neighbor color."
        ),
        "## Independent geometry",
        "The values below are mean absolute depth error in millimetres. Lower is better. Each seed first averages three held-out cameras. The table then averages three seeds within each object. Full scan includes all scan-supported surfaces, including the background. Object includes only registered foreground rays.",
        "\n".join(scores),
        f"The full network reduced mean foreground depth error by 2.72 mm on scan 63 and 5.75 mm on scan 83. Scan 83 improved on one seed and exceeded the premature-opacity limit. As a diagnostic, depth MAE outside the foreground changed from {pivot.loc['mixed_raw',(63,'remaining')]:.2f} to {pivot.loc['selective',(63,'remaining')]:.2f} mm on scan 63 and from {pivot.loc['mixed_raw',(83,'remaining')]:.2f} to {pivot.loc['selective',(83,'remaining')]:.2f} mm on scan 83. This accounts for why full-scan and object measurements can favor different methods.",
        "Positive depth gain means that the full network reduced depth error relative to the named reference. The frozen rule requires at least 2 mm mean gain, two positive seeds, at most 0.005 extra premature opacity at 20 mm, and at most 0.5 percentage points of coverage loss.",
        "\n".join(comparisons),
        "Adding neighbor color passed the rule against the matched ablation on scan 63 foreground rays. On scan 83 it increased full-scan depth error by 25.90 mm and foreground error by 3.39 mm relative to that ablation. The full network passed zero of four comparisons against the two-scalar control. These reversals matter when deciding whether to increase network capacity.",
        "All new reconstructions used the same 12 input cameras, 320×240 photos, neutral-colored sparse cloud from canonical training photographs, vanilla Graphdeco trainer, 6,000 updates and seeds 0, 1 and 2. Cameras 12, 19 and 28 supplied independent scan-depth and registered object evaluations. Hash checks covered sparse inputs, reference scans, checkpoints and per-view maps. Existing baseline scores were checked against their released archive. The GC-ILA variants use foreground masks for their saturation-masked training losses. The preprocessing networks receive RGB and calibrated correspondences. [Per-seed metrics](geometry_seeds.csv) · [All paired comparisons](geometry_pairs.csv) · [Geometry audit](geometry_audit.json)",
        "## Image correction",
        "Values are non-anchor, same-pose sRGB RMSE on a 0–1 scale. Clean and exposure columns give equal weight to the two scenes. The earlier additive CNN provides the lowest mixed-light and exposure errors of the listed predictors. The new model alters clean inputs less. The explicit neighbor channel contributes a small mixed-light improvement beyond appearance, support and classical proposals.",
        "\n".join(phototable),
        "On mixed inputs the selected model used mean local multipliers of 0.296 and 0.284 on scans 63 and 83, with global multipliers of 0.019 and 0.015. On the clean inputs the means fell to 0.047 and 0.045 for the local multiplier. At mixed-light scan 63, 39.56% of raw pixels had a saturated channel and 41.56% did after correction. Pre-clamp overflow was 27.82%, which includes already saturated input. A weak global brightening can push already white pixels across the float threshold. Scan 83 saturation rose from 0.007% to 0.177%. The image example shows remaining cast shadows and correction discontinuities near cells that lose correspondence support. [Examples](examples.png) · [Photometric metrics](photometry_comparison.csv) · [Multiplier diagnostics](gates.csv)",
        "For mixed images on the eleven non-anchor cameras, mean PSNR rose from 15.86 to 16.23 dB and SSIM from 0.8114 to 0.8130. LPIPS worsened from 0.2035 to 0.2052. The following held-out render metrics use the two scenes, three seeds and three evaluation cameras with equal weight. LPIPS uses the original pilot's valid crop and frozen VGG metric. [Same-pose RGB metrics](rgb_paired.csv) · [Held-out RGB metrics](rgb_heldout.csv)",
        "\n".join(held),
        "## Training decisions and reproducibility",
        "The per-view, target-assisted capacity check preceded network fitting. On mixed scans 2, 4, 13 and 38 the achieved bounded fit reduced RMSE below raw and the classical field in every case. It still had higher error than the earlier additive CNN on all four. This diagnostic used target images and finite optimization. It measures demonstrated capacity under this fitting procedure. [Capacity results](capacity.csv)",
        f"Sixteen balanced object/condition cases trained the predictor. Scan 24 selected update 400 for the full network, 200 for the neighbor-color ablation and 40 for the scalar control. Full-model mean validation RMSE was {val.score:.5f}, clean RMSE {val.clean:.5f} and clean saturation change {100*val.clean_saturation_increase:+.3f} percentage points. The scalar control selected global 0 and local 0.0213. Its evaluation applies to this training and selection recipe. The local color correction uses 25 spatial coefficients per view. Near-zero channel values, near-saturated channels and unsupported cells bypass its local term. [Frozen choices](protocol.md) · [Validation history](validation.csv)",
        f"The selected full fit took 19.4 seconds across 400 CUDA updates on the RTX 4060 Laptop GPU, including checkpoint scoring, after loading the dataset. CPU inference and RGB rendering from an in-memory prepared scan took a median of {verify['cpu_timing']['median_ms']:.1f} ms for 12 views using two PyTorch threads. This timing excludes matching, classical fitting and file I/O. All 33 match pairs were regenerated from an empty cache for the raw-photo smoke test, which reproduced every input array and all 12 corrected PNGs exactly. Reversing neighbor order changed full-model multipliers by at most 1.5×10⁻⁷ on transfer. The anchor, disconnected-view identity and unsupported local correction checks passed. [Verification](verification.json)",
        f"An independent fit from the prepared-data archive selected the same checkpoints. The largest validation score difference was {replay['validation_max_score_difference']:.2g}, and the full-model weights differed by up to {replay['arms']['selective']['max_abs_tensor_difference']:.4g}. The release pins the original weights and gives their hashes. These repeats use the same model seed and do not estimate variation over model initializations. [Training replay](training_replay.json)",
        "## Research scope and decision",
        "The researcher authorized this exploratory prototype after the classical downstream geometry results fell short of the original entry criterion. The bounded selector tests attenuation of an existing global and local proposal. A shared multiplier cannot reverse a wrong-sign proposal or express a new shadow boundary. The no-neighbor-color control still uses the correspondence-derived proposals and support masks. The two scenes were held out of fitting and selection but were known development cases. The experiment covers one view layout, one network seed and two transfer objects. White-balance combinations, the sparsity sweep and new primitive-level floater labels lie outside this experiment. Scan 15 remains sealed.",
        (
            "Replicate across independent training seeds before using the reserved scene."
            if passes == neighbor == 4
            else "Keep the checkpoint as an exploratory baseline. Before increasing model capacity or opening the blind scene, run the same downstream test with target-fitted bounded multipliers on the development objects. That would distinguish the geometric potential of selecting these proposals from how well the predictor estimates the multipliers."
        ),
        "[Run the checkpoint and reproduce the comparisons](README.md)",
    ]
    (out / "report.md").write_text("\n\n".join(segments) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
