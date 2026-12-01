"""Measure frozen held-out depth triangulation against the six independent DTU scans, on CPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


SCENES = (37, 40, 55, 65, 69, 97)


def error_stats(error, sigma):
    if not len(error):
        return {}
    absolute = np.abs(error)
    return {
        "mae_mm": float(absolute.mean()), "rmse_mm": float(np.sqrt(np.mean(error ** 2))),
        "signed_bias_mm": float(error.mean()), "median_abs_mm": float(np.median(absolute)),
        "p90_abs_mm": float(np.quantile(absolute, .9)), "p95_abs_mm": float(np.quantile(absolute, .95)),
        "within_2mm_fraction": float(np.mean(absolute <= 2)), "sigma_median_mm": float(np.median(sigma)),
        "sigma_p90_mm": float(np.quantile(sigma, .9)), "within_2sigma_fraction": float(np.mean(absolute <= 2 * sigma)),
    }


def measure(root, scene):
    from data import digest, sample
    from rescore_teammate import support

    folder = root / f"work/extension-input-{scene}/scan{scene}/references"
    meta = json.loads((folder / "reference_metrics.json").read_text())
    _, supports, _ = support(root, scene)
    result = {
        "track_method": meta["track_method"], "accepted_triplets": meta["track_accepted"],
        "candidate_triplets": meta["track_candidates"], "sift_accepted_triplets": meta["sift_track_accepted"],
        "parallax_deg": meta["track_max_parallax_deg"], "reprojection_px": meta["track_max_reprojection_px"],
        "fixed_reference_sha256": digest(folder / "fixed_reference.npz"), "supports": {},
    }
    with np.load(folder / "fixed_reference.npz") as fixed:
        result["verified_dense_pairs"] = {key.removeprefix("dense_secondary_").removesuffix("_uv").replace("_", "-"): len(fixed[key])
                                          for key in fixed.files if key.startswith("dense_secondary_") and key.endswith("_uv")}
        for label in ("full_scan", "object"):
            errors, sigmas, views = [], [], {}
            for view,(cam,scan,obj) in supports.items():
                mask = np.isfinite(scan) if label == "full_scan" else obj
                uv = fixed[f"pseudo_uv_{view}"]
                predicted = fixed[f"pseudo_depth_{view}"]
                measured = sample(scan, uv, order=0)
                valid = (sample(mask, uv, order=0) == 1) & np.isfinite(measured)
                error = (predicted[valid] - measured[valid]) * 1000
                sigma = fixed[f"pseudo_sigma_{view}"][valid] * 1000
                assert (sigma >= 0).all() and (sigma <= 20).all()
                unique = len(np.unique(np.floor(uv[valid] + .5).astype(int), axis=0))
                views[view] = {
                    "accepted_pseudo_rays": len(uv), "paired_rays": len(error), "unique_reference_pixels": unique,
                    "eligible_scan_pixels": int(mask.sum()), "raster_pixels": cam.width * cam.height,
                    **error_stats(error, sigma),
                }
                if label == "full_scan":
                    archived = meta["pseudo_scan_agreement"][str(view)]
                    expected = round(archived["reference_n"] * archived["coverage"]) if archived["reference_n"] else 0
                    assert len(error) == expected
                    if len(error):
                        np.testing.assert_allclose(views[view]["mae_mm"], archived["mae_m"] * 1000)
                errors.append(error)
                sigmas.append(sigma)
            summary = error_stats(np.concatenate(errors), np.concatenate(sigmas))
            summary["views_with_pairs"] = sum(v["paired_rays"] > 0 for v in views.values())
            for name in ("accepted_pseudo_rays", "paired_rays", "unique_reference_pixels", "eligible_scan_pixels", "raster_pixels"):
                summary[name] = sum(v[name] for v in views.values())
            summary["sampled_support_fraction"] = summary["unique_reference_pixels"] / summary["eligible_scan_pixels"]
            summary["eligible_raster_fraction"] = summary["eligible_scan_pixels"] / summary["raster_pixels"]
            valid_views = [v for v in views.values() if v["paired_rays"]]
            summary["equal_view_mae_mm"] = float(np.mean([v["mae_mm"] for v in valid_views])) if valid_views else None
            result["supports"][label] = dict(summary=summary, views=views)
    return result


def report(results):
    lines = [
        "# Calibration of held-out triangulated depth against the DTU scan", "",
        "The calibration uses the three frozen held-out real photographs per object and the independent structured-light scan. "
        "It uses no reconstructed model or correction output. Each measured ray is a nearest-pixel scan-depth lookup at the observed feature coordinate. "
        "Depth errors measure camera-axis Z in millimetres. Lower absolute error indicates closer agreement.", "",
        "## Per-scene agreement", "",
        "Each MAE gives equal weight to the three cameras. P90, the fraction within 2 mm and the median sensitivity pool the paired observations within a scene. "
        "Coverage divides the number of distinct sampled pixels by eligible scan pixels on the same support. "
        "The same physical track may occur in all three cameras. The JSON retains per-camera counts and distributions.", "",
        "| Scan | Support | Accepted triplets | Paired rays | Eligible pixels | Coverage | MAE (mm) | P90 abs. (mm) | Within 2 mm | Median sensitivity (mm) |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene,r in results.items():
        for key,support_result in r["supports"].items():
            a = support_result["summary"]
            def fmt(k, pattern):
                return format(a[k], pattern) if a.get(k) is not None else "n/a"
            lines.append(f"| {scene} | {key.replace('_',' ')} | {r['accepted_triplets']} | {a['paired_rays']:,} | "
                         f"{a['eligible_scan_pixels']:,} | {a['sampled_support_fraction']:.2%} | {fmt('equal_view_mae_mm','.2f')} | "
                         f"{fmt('p90_abs_mm','.2f')} | {fmt('within_2mm_fraction','.1%')} | {fmt('sigma_median_mm','.2f')} |")
    lines += ["", "## Interpretation", ""]
    fallback = [str(s) for s,r in results.items() if r["track_method"] == "dense_3cycle_fallback"]
    if fallback:
        lines.extend(["Insufficient accepted SIFT triplets triggered the frozen three-view dense-match fallback on scans "
                      + ", ".join(fallback) + ". Triangulation requires positive camera depth in every view, at least "
                      "2 degrees of maximum inter-ray parallax and at most 1.5 pixels of reprojection error in each image.", ""])
    for s,r in results.items():
        if r["accepted_triplets"] == 0:
            counts = ", ".join(f"{edge} ({n:,})" for edge,n in r["verified_dense_pairs"].items())
            lines.extend([f"Scan {s} produced {r['candidate_triplets']} candidate dense triplets and zero accepted triplets. "
                          f"The verified pair counts were {counts}. It still provides "
                          f"{r['supports']['object']['summary']['eligible_scan_pixels']:,} measured object pixels across the three views.", ""])
    for label in ("full_scan","object"):
        rows = [r["supports"][label]["summary"] for r in results.values() if r["supports"][label]["summary"]["views_with_pairs"]]
        maes = [a["equal_view_mae_mm"] for a in rows]
        cover = [a["sampled_support_fraction"] for a in rows]
        lines.append(f"On {label.replace('_',' ')} support, {len(rows)} of {len(results)} scenes have paired measurements. "
                     f"Their equal-scene mean MAE is {np.mean(maes):.2f} mm. "
                     f"The scene MAEs range from {min(maes):.2f} to {max(maes):.2f} mm, "
                     f"and distinct triangulated observations cover {min(cover):.2%} to {max(cover):.2%} of eligible pixels.")
        lines.append("")
    lines += [
        "The sensitivity estimate propagates independent 0.5-pixel coordinate noise in the six observed coordinates of a three-view track through triangulation. "
        "It assumes fixed camera calibration. Views retain depths with estimated sensitivity at most 20 mm. Pixel quantization, surface depth variation, incorrect correspondence, correlated matching errors and scan calibration can also affect the empirical residuals.", "",
        "The 2 mm reconstruction rule is a predeclared minimum improvement in mean error between two models scored on identical scan-supported rays. "
        "This table measures individual triangulated-ray error and its limited spatial coverage. "
        "It supports interpreting the pseudo-reference as a secondary check and cannot establish the measurement noise or statistical uncertainty of a paired model difference. "
        "The primary comparison uses measured scan depths. Object-level paired results and seed variation determine the downstream verdict.", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scenes",nargs="+",type=int,default=SCENES)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / "outputs/research"), str(args.root / "work/vendor")]
    results = {scene: measure(args.root,scene) for scene in args.scenes}
    out = args.report or args.root / "outputs/scene_expansion"
    (out / "reference_calibration.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (out / "REFERENCE_CALIBRATION.md").write_text(report(results),encoding="utf-8")
