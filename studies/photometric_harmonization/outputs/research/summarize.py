"""Build result tables and a diagnostic figure from completed development runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def available_mean(values):
    available = [v for v in values if v is not None]
    return mean(available) if available else None


def tables(runs):
    reconstruction, photometric = [], []
    for run in runs:
        config = read(run / "run.json")["config"]
        view_count = len(config["training_views"])
        exposure_mode = config.get("exposure_mode", "symmetric")
        for path in sorted(run.glob("scan*/*/*/evaluation/metrics.json")):
            scene, case, method = path.parts[-5:-2]
            record = read(path)
            views = list(record["views"].values())
            ident = {"scene": scene, "training_views": view_count, "case": case, "method": method,
                     "exposure_mode": exposure_mode}
            row = dict(ident, gaussians=record["gaussians"], train_seconds=record["training_seconds"])
            for key in ("mae_m", "rmse_m", "signed_bias_m", "coverage"):
                for reference in ("scan", "pseudo"):
                    row[f"{reference}_{key}"] = available_mean(v[f"{reference}_depth"][key] for v in views)
            for tolerance in ("0.01", "0.02", "0.04"):
                row[f"premature_opacity_mean_{tolerance}m"] = available_mean(
                    v["free_space"][tolerance]["mean"] for v in views)
            row["heldout_psnr_db"] = available_mean(v["heldout_rgb"]["psnr_db"] for v in views)
            row["heldout_ssim"] = available_mean(v["heldout_rgb"]["ssim"] for v in views)
            for matcher, pairs in record["reprojection"].items():
                requested = sum(x["requested_n"] for x in pairs.values())
                valid = sum(x["n"] for x in pairs.values())
                row[f"{matcher}_reprojection_coverage"] = valid / requested if requested else None
                row[f"{matcher}_reprojection_mean_px"] = (
                    sum(x["mean"]*x["n"] for x in pairs.values() if x["n"]) / valid if valid else None)
            reconstruction.append(row)
        for path in sorted(run.glob("scan*/*/photometry.json")):
            scene, case = path.parts[-3:-1]
            anchor = str(config["anchor"])
            record = read(path)
            for method, r in record.items():
                values = [x for i, x in r["paired_canonical"].items() if i != anchor]
                finite_psnr = [x["psnr_db"] for x in values if x["psnr_db"] is not None]
                photometric.append({"scene": scene, "training_views": view_count, "case": case, "method": method,
                    "exposure_mode": exposure_mode,
                    "mean_finite_psnr_db": available_mean(finite_psnr), "finite_psnr_views": len(finite_psnr),
                    "exact_views": sum(x["exact"] for x in values), "nonanchor_views": len(values),
                    "ssim": available_mean(x["ssim"] for x in values),
                    "gradient_mae": available_mean(x["gradient_mae"] for x in values),
                    "linear_match_mae": r["fixed_within_case_match_residual"].get("rgb_linear_mae"),
                    "match_samples": r["fixed_within_case_match_residual"]["n"]})
    return reconstruction, photometric


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(run, output):
    fig, axes = plt.subplots(4, 5, figsize=(15, 10.8))
    fig.set_facecolor("#f5f5f4")
    fig.subplots_adjust(left=.075, right=.975, top=.895, bottom=.08, hspace=.25, wspace=.09)
    fig.text(.075, .963, "Photometric correction and reconstruction geometry", fontsize=23,
             fontweight="bold", color="#1d2432")
    fig.text(.075, .930, "DTU mixed physical lighting · six training views · fixed held-out references",
             fontsize=12, color="#495160")
    shades = {"depth": plt.get_cmap("RdBu_r").with_extremes(bad="#dadce1"),
              "opacity": plt.get_cmap("magma").with_extremes(bad="#dadce1")}
    norm_depth = TwoSlopeNorm(vmin=-55, vcenter=0, vmax=55)
    norm_opacity = Normalize(0, 0.65)
    titles_p = ["Captured canonical", "Raw mixed lighting", "Global correction", "Global + local", "Local residual (anchor view)"]
    titles_g = ["Held-out photograph", "Raw depth error", "Global depth error", "Local depth error", "Local premature opacity"]
    for index, scene in enumerate((1, 6)):
        base = run / f"scan{scene}"
        e3 = base / "E3"
        photo = [base / "clean/raw/008.png", e3 / "raw/008.png", e3 / "global/008.png",
                 e3 / "local/008.png", e3 / "residual_corrected.png"]
        hold = 19
        for col, path in enumerate(photo):
            axes[index*2, col].imshow(Image.open(path))
            axes[index*2, col].set_title(titles_p[col], loc="left", fontsize=10)
        axes[index*2, 0].text(-.14, .5, f"Scan {scene}", va="center", ha="right", rotation=90,
                              transform=axes[index*2, 0].transAxes, fontsize=11, fontweight="bold")
        g = axes[index*2+1]
        g[0].imshow(Image.open(base / f"references/heldout_{hold:03d}.png"))
        for col, method in enumerate(("raw", "global", "local"), start=1):
            with np.load(e3 / method / f"evaluation/geometry_{hold:03d}.npz") as fields:
                im_depth = g[col].imshow(1000*(fields["depth"]-fields["scan"]), cmap=shades["depth"], norm=norm_depth)
                if method == "local":
                    im_opacity = g[4].imshow(fields["premature_0.02"], cmap=shades["opacity"], norm=norm_opacity)
        for col, title in enumerate(titles_g):
            g[col].set_title(title, loc="left", fontsize=10)
    for axis in axes.ravel():
        axis.set_axis_off()
    depth_bar = fig.colorbar(im_depth, cax=fig.add_axes([.32, .045, .32, .013]), orientation="horizontal", extend="both")
    depth_bar.set_label("Signed camera-Z error (mm)", labelpad=0, fontsize=9)
    opacity_bar = fig.colorbar(im_opacity, cax=fig.add_axes([.81, .045, .14, .013]), orientation="horizontal", extend="max")
    opacity_bar.set_label("Premature opacity", labelpad=0, fontsize=9)
    fig.text(.075, .038, "Gray = unassessed geometry", fontsize=9, color="#495160")
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reconstruction, photometric = tables(args.runs)
    save_csv(args.output / "reconstruction_by_scene.csv", reconstruction)
    save_csv(args.output / "photometry_by_scene.csv", photometric)
    figure(args.runs[0], args.output / "dtu_diagnostics.png")
