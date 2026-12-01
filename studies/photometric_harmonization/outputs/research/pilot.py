"""Two-scene development pilot. Preserve each run directory and write fixed references."""

import argparse
import csv
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from backend import Renderer, center_image, export_colmap, renderer_version, train
from data import DTU, digest, fingerprint, inside, perturb, perturbation, sample, select_light, srgb_to_linear
from geometry import (depth_metrics, depth_sensitivity, injection_fixture, reprojection, scan_depth,
                      summary, triangulate, triplet_tracks)
from matching import FrozenMatcher, sift_edges, verify
from photometry import apply, fit, histogram_match, luminance


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def save_image(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def linear(images):
    return {i: srgb_to_linear(image.astype(np.float64) / 255) for i, image in images.items()}


def graph(cameras, images, matcher, cache, cfg, pair_ids=None, scan=None):
    edges, checks, keys = [], [], []
    start = perf_counter()
    for i, j in sorted(combinations(sorted(images), 2) if pair_ids is None else pair_ids):
        a, b = cameras[i], cameras[j]
        fields, key = matcher.pair(images[i], images[j], cache)
        matches, diagnostic = verify(i, j, a, b, fields, cfg["stride"], cfg["confidence_min"],
                                     cfg["fb_limit_px"], cfg["epipolar_limit_px"])
        keys.append({"i": i, "j": j, "cache_key": key})
        edges.append(matches)
        checks.append({"i": i, "j": j, "coverage": float(diagnostic["accepted"].mean()),
                       "forward_backward_px": summary(diagnostic["fb"][diagnostic["accepted"]]),
                       "epipolar_px": summary(diagnostic["epi"][diagnostic["accepted"]])})
        if scan is not None and i in scan and j in scan:
            p = diagnostic["uv"]
            z = sample(scan[i], p, order=0)
            expected, expected_z = b.project(a.backproject(p, z))
            target_z = sample(scan[j], expected, order=0)
            support = (np.isfinite(z) & np.isfinite(target_z) & inside(expected, b.width, b.height)
                       & (np.abs(target_z - expected_z) < 0.012))
            error = np.linalg.norm(expected - diagnostic["target"], axis=1)
            checks[-1]["scan_visible_samples"] = int(support.sum())
            checks[-1]["scan_endpoint_curve"] = []
            for threshold in cfg["matcher_curves"]:
                kept = support & diagnostic["valid"] & (diagnostic["conf"] >= threshold)
                checks[-1]["scan_endpoint_curve"].append(
                    {"threshold": threshold, "coverage": float(kept.sum()/max(support.sum(), 1)),
                     "epe_px": summary(error[kept])})
    return edges, {"pairs": checks, "cache": keys, "seconds_including_cache_io": perf_counter() - start}


def nearby_pairs(cameras, count):
    if count is None:
        return None
    result = set()
    for i, a in cameras.items():
        others = sorted((np.linalg.norm(a.center-b.center), j) for j, b in cameras.items() if j != i)
        result.update(tuple(sorted((i, j))) for _, j in others[:count])
    return result


def photo_metrics(predicted, canonical):
    x, y = predicted.astype(float) / 255, canonical.astype(float) / 255
    mse = np.mean((x-y)**2)
    gx = np.gradient(luminance(x))
    gy = np.gradient(luminance(y))
    return {"psnr_db": float(-10*np.log10(mse)) if mse > 0 else None, "exact": bool(mse == 0),
            "ssim": float(structural_similarity(x, y, data_range=1, channel_axis=-1)),
            "gradient_mae": float(np.mean(np.abs(np.subtract(gx, gy))))}


def residual(images, edges):
    values, weights = [], []
    for edge in edges:
        split = (np.floor(edge.uv[:, 0]/24) + 2*np.floor(edge.uv[:, 1]/24)) % 5 == 0
        a, b = sample(images[edge.i], edge.uv[split]), sample(images[edge.j], edge.target[split])
        rgb = a-b
        lum = luminance(rgb)
        values.append(np.column_stack((np.abs(rgb).mean(1), np.abs(lum), np.abs(rgb-lum[:, None]).mean(1))))
        weights.append(edge.weight[split])
    if not weights or not np.concatenate(weights).sum():
        return {"n": 0}
    arr = np.vstack(values)
    averages = np.average(arr, weights=np.concatenate(weights), axis=0)
    return dict(zip(("rgb_linear_mae", "luminance_mae", "chromatic_mae"), averages.tolist()), n=len(arr))


def diagnostic_maps(path, inputs, output, edges, camera, anchor):
    image = inputs[anchor]
    before, after = linear(inputs), linear(output)
    maps = [np.zeros(image.shape[:2]) for _ in range(3)]
    for edge in edges:
        if edge.i != anchor:
            continue
        x, y = edge.uv.astype(int).T
        for values, arr in [(before, maps[1]), (after, maps[2])]:
            err = np.abs(sample(values[edge.i], edge.uv) - sample(values[edge.j], edge.target)).mean(1)
            arr[y, x] += edge.weight * err
        maps[0][y, x] += edge.weight
    valid = maps[0] > 0
    before_map = np.divide(maps[1], maps[0], out=np.full_like(maps[0], np.nan), where=valid)
    after_map = np.divide(maps[2], maps[0], out=np.full_like(maps[0], np.nan), where=valid)
    np.savez_compressed(path / "discrepancy_maps.npz", confidence_weight_sum=maps[0],
                        residual_raw_linear=before_map, residual_corrected_linear=after_map, valid=valid)
    for tag, arr, vmax in [("confidence", maps[0], 2.0), ("residual_raw", before_map, 0.20),
                           ("residual_corrected", after_map, 0.20)]:
        # Only actually sampled pixels carry a color. Enlarge for readability.
        colormap = cv2.applyColorMap(np.rint(np.clip(np.nan_to_num(arr) / vmax, 0, 1)*255).astype("uint8"),
                                    cv2.COLORMAP_INFERNO)[..., ::-1]
        colormap[~valid] = [28, 28, 28]
        save_image(path / f"{tag}.png", cv2.resize(colormap, (camera.width*2, camera.height*2),
                                                  interpolation=cv2.INTER_NEAREST))


def create_reference(cameras, images, dataset, path, cfg, matcher, cache):
    points, obs = dataset.points(), dataset.observation_mask()
    held = sorted(images)
    separate = sift_edges(images, cameras)
    sift, links, keypoints = separate
    exact_original = {i: scan_depth(cameras[i], points, obs) for i in held}
    frames = {i: center_image(images[i], cameras[i]) for i in held}
    centered = {i: frames[i][1] for i in held}
    exact = {i: scan_depth(centered[i], points, obs) for i in held}
    dense, diagnostics = graph(cameras, images, matcher, cache, cfg, scan=exact_original)
    uv = triplet_tracks(links, keypoints, held)
    _, sift_valid, _ = triangulate([cameras[i] for i in held], uv)
    track_method = "sift"
    if sift_valid.sum() < 12:
        # Independently cache these fixed held-out photographs and require three-way closure.
        i, j, k = held
        ij, ik, _ = dense
        _, a, b = np.intersect1d(ij.uv[:, 1] * cameras[i].width + ij.uv[:, 0],
                                  ik.uv[:, 1] * cameras[i].width + ik.uv[:, 0], return_indices=True)
        fields, _ = matcher.pair(images[j], images[k], cache)
        _, third = verify(j, k, cameras[j], cameras[k], fields, cfg["stride"],
                          cfg["confidence_min"], cfg["fb_limit_px"], cfg["epipolar_limit_px"],
                          source_points=ij.target[a])
        close = third["accepted"] & (np.linalg.norm(third["target"]-ik.target[b], axis=1) <= 1.5)
        uv = np.stack((ij.uv[a[close]], ij.target[a[close]], ik.target[b[close]]), axis=1)
        track_method = "dense_3cycle_fallback"
    xyz, valid, quality = triangulate([cameras[i] for i in held], uv)
    uv, xyz = uv[valid], xyz[valid]
    sigma = depth_sensitivity([cameras[i] for i in held], uv)
    pseudo, scan_agreement, arrays = {}, {}, {}
    for index, i in enumerate(held):
        _, z = centered[i].project(xyz)
        # Convert the original observed keypoint to the centered image, rather than using its triangulated projection.
        transform = centered[i].K @ np.linalg.inv(cameras[i].K)
        observed = uv[:, index] @ transform[:2, :2].T + transform[:2, 2]
        scan_values = sample(exact[i], observed, order=0)
        acceptable = sigma[:, index] <= 0.02
        pseudo[i] = (observed[acceptable], z[acceptable], sigma[acceptable, index])
        scan_agreement[i] = depth_metrics(np.where(acceptable, z, np.nan), scan_values)
        arrays.update({f"scan_{i}": exact[i], f"pseudo_uv_{i}": pseudo[i][0],
                       f"pseudo_depth_{i}": pseudo[i][1], f"pseudo_sigma_{i}": pseudo[i][2]})
        save_image(path / f"heldout_{i:03d}.png", frames[i][0])
    match_sets = {"sift": sift, "dense_secondary": dense}
    for name, edges in match_sets.items():
        for e in edges:
            arrays.update({f"{name}_{e.i}_{e.j}_uv": e.uv, f"{name}_{e.i}_{e.j}_target": e.target})
    np.savez_compressed(path / "fixed_reference.npz", **arrays)
    stats = {"heldout_views": held, "scan_reference_pixels": {i: int(np.isfinite(x).sum()) for i, x in exact.items()},
             "sift_pair_counts": {f"{e.i}-{e.j}": len(e.uv) for e in sift},
             "sift_track_candidates": int(len(sift_valid)), "sift_track_accepted": int(sift_valid.sum()),
             "track_method": track_method, "track_candidates": int(len(valid)), "track_accepted": int(valid.sum()),
             "track_max_parallax_deg": summary(quality["max_ray_angle_deg"][valid]),
             "track_max_reprojection_px": summary(quality["max_reprojection_px"][valid]),
             "pseudo_sigma_m": summary(sigma.ravel()), "pseudo_scan_agreement": scan_agreement,
             "dense_secondary": diagnostics}
    write_json(path / "reference_metrics.json", stats)
    return frames, exact, pseudo, match_sets


def evaluate(renderer, checkpoint, cameras, references, config, destination):
    frames, exact, pseudo, match_sets = references
    model = renderer.model(checkpoint)
    result = {"gaussians": int(len(model.get_xyz)), "views": {}, "reprojection": {}}
    rendered = {}
    for i, (target, camera, valid_rgb) in frames.items():
        frame = renderer.frame(model, camera, exact[i], config["free_space_tolerances_m"],
                               config["free_space_bin_m"])
        rendered[i] = frame["depth"]
        prediction = np.rint(frame["rgb"]*255).astype(np.uint8)
        save_image(destination / f"render_{i:03d}.png", prediction)
        safe_prediction = np.where(valid_rgb[..., None], prediction, target)
        color = photo_metrics(safe_prediction, target)
        difference = ((prediction.astype(float)-target.astype(float))/255)[valid_rgb]
        mse = np.mean(difference**2)
        color.update(psnr_db=float(-10*np.log10(mse)) if mse > 0 else None, exact=bool(mse == 0),
                     valid_fraction=float(valid_rgb.mean()))
        p, z, _ = pseudo[i]
        opacity = {}
        arrays = {"depth": frame["depth"], "opacity": frame["opacity"], "scan": exact[i]}
        for epsilon, field in frame["free_space"].items():
            info = summary(field)
            valid = np.isfinite(field)
            info["fraction_gt_0p1"] = float((field[valid] > 0.1).mean()) if valid.any() else None
            opacity[str(epsilon)] = info
            arrays[f"premature_{epsilon}"] = field
        np.savez_compressed(destination / f"geometry_{i:03d}.npz", **arrays)
        result["views"][i] = {"heldout_rgb": color, "scan_depth": depth_metrics(frame["depth"], exact[i]),
                              "pseudo_depth": depth_metrics(sample(frame["depth"], p), z),
                              "free_space": opacity}
    for name, edges in match_sets.items():
        result["reprojection"][name] = {}
        for edge in edges:
            i, j = edge.i, edge.j
            a, b = frames[i][1], frames[j][1]
            k_a, k_b = a.K @ np.linalg.inv(cameras[i].K), b.K @ np.linalg.inv(cameras[j].K)
            errors = []
            for source, target, left, right, ka, kb, dep in [
                (edge.uv, edge.target, a, b, k_a, k_b, rendered[i]),
                (edge.target, edge.uv, b, a, k_b, k_a, rendered[j]),
            ]:
                p = source @ ka[:2, :2].T + ka[:2, 2]
                q = target @ kb[:2, :2].T + kb[:2, 2]
                errors.append(reprojection(left, right, p, q, dep))
            all_errors = np.concatenate(errors)
            result["reprojection"][name][f"{i}-{j}"] = dict(summary(all_errors),
                requested_n=len(all_errors), coverage=float(np.isfinite(all_errors).mean()) if len(all_errors) else None)
    return result


def baselines(inputs, canonical, clipping, edges, cameras, anchor, cfg, case_dir):
    observations = linear(inputs)
    corrected = {"raw": inputs, "histogram": {
        i: (histogram_match(image, inputs[anchor]) if i != anchor else image.copy())
        for i, image in inputs.items()}}
    stats, transforms = {}, {}
    settings = {"exposure": ("exposure", 1), "global": ("rgb", 1),
                "local": ("rgb", cfg["local_grid"])}
    for method, (mode, grid) in settings.items():
        start = perf_counter()
        base = observations
        base_clipping = clipping
        if grid > 1:
            base = {i: a * np.exp(transforms["global"][i][0]) for i, a in observations.items()}
            base_clipping = {i: clipping[i] | np.any(a > 1, axis=2) for i, a in base.items()}
        coefficients, fit_stats = fit(base, base_clipping, edges, anchor, mode=mode, grid=grid,
                                      penalty=cfg["local_penalty"] if grid > 1 else 0.004,
                                      smooth=cfg["local_smooth"])
        transforms[method] = coefficients
        corrected[method], output_clipping, fields = apply(base, coefficients, grid)
        stats[method] = {"fit": fit_stats, "seconds": perf_counter() - start,
                         "log_gain_coefficients": {i: a.tolist() for i, a in coefficients.items()},
                         "output_clip_fraction": {i: float(a.mean()) for i, a in output_clipping.items()}}
        map_dir = case_dir / method
        map_dir.mkdir()
        np.savez_compressed(map_dir / "correction_fields.npz",
                            **{f"view_{i}": a.astype(np.float32) for i, a in fields.items()})
    for method, images in corrected.items():
        m = stats.setdefault(method, {})
        m["paired_canonical"] = {i: photo_metrics(im, canonical[i]) for i, im in images.items()}
        m["fixed_within_case_match_residual"] = residual(linear(images), edges)
        for i, image in images.items():
            save_image(case_dir / method / f"{i:03d}.png", image)
    diagnostic_maps(case_dir, inputs, corrected["local"], edges, cameras[anchor], anchor)
    return corrected, stats


def run_scene(scene, cfg, args, renderer, matcher, repo_info, root):
    scene_dir = root / f"scan{scene}"
    references_dir = scene_dir / "references"
    references_dir.mkdir(parents=True)
    dataset = DTU(args.data, scene, cfg["width"])
    train_ids, heldout_ids = cfg["training_views"], cfg["heldout_views"]
    anchor, light = cfg["anchor"], cfg["canonical_light"]
    canonical, cameras = {}, {}
    for i in train_ids + heldout_ids:
        canonical[i], cameras[i] = dataset.image(i, light)
    train_targets = {i: canonical[i] for i in train_ids}
    train_cameras = {i: cameras[i] for i in train_ids}
    init_ids = cfg.get("initialization_views", train_ids)
    sift, _, _ = sift_edges({i: train_targets[i] for i in init_ids}, {i: train_cameras[i] for i in init_ids})
    initial = []
    for edge in sift:
        xyz, keep, _ = triangulate([cameras[edge.i], cameras[edge.j]], np.stack((edge.uv, edge.target), axis=1))
        initial.append(xyz[keep])
    xyz = np.vstack(initial)
    xyz = xyz[np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1) < 0.40]
    xyz = np.unique(np.rint(xyz/0.0015), axis=0) * 0.0015
    if len(xyz) < 30:
        raise RuntimeError(f"Only {len(xyz)} verified training-only initialization points in scan {scene}")
    np.save(scene_dir / "shared_initialization_xyz_m.npy", xyz)
    references = create_reference(cameras, {i: canonical[i] for i in heldout_ids}, dataset,
                                  references_dir, cfg, matcher, args.cache)
    cameras_hash = fingerprint(*[cameras[i].P for i in train_ids + heldout_ids])
    references_hash = digest(references_dir / "fixed_reference.npz")
    train_only_scan = None
    if args.matcher_check:
        pts, obs = dataset.points(), dataset.observation_mask()
        sample_ids = sorted(train_ids, key=lambda i: (np.linalg.norm(cameras[i].center - cameras[anchor].center), i))
        nearest = sample_ids[1:3]
        train_only_scan = {i: scan_depth(cameras[i], pts, obs) for i in [anchor, *nearest]}
    cases = args.cases or list(cfg["schedule"])
    rows = []
    for case in cases:
        print(f"scan{scene} {case}: preparing fixed inputs and dense matches", flush=True)
        case_dir = scene_dir / case
        case_dir.mkdir()
        inputs, clipping, degradation = {}, {}, {}
        for i in train_ids:
            chosen_light = select_light(i, anchor, light, case, cfg["mixed_lighting"])
            source = train_targets[i] if chosen_light == light else dataset.image(i, chosen_light)[0]
            ev, wb = perturbation(cfg["seed"], scene, i, anchor, case, cfg["max_exposure_stops"],
                                  cfg["max_white_balance_log"], cfg.get("exposure_mode", "symmetric"))
            inputs[i], clipping[i] = perturb(source, ev, wb)
            degradation[i] = {"light": chosen_light, "ev": ev, "white_balance": wb.tolist(),
                              "clipping_fraction": float(clipping[i].mean())}
        np.savez_compressed(case_dir / "clipping_masks.npz", **{f"view_{i}": a for i, a in clipping.items()})
        edges, checks = graph(train_cameras, inputs, matcher, args.cache, cfg, scan=train_only_scan,
                             pair_ids=nearby_pairs(train_cameras, cfg.get("training_neighbor_count")))
        if train_only_scan is not None:
            # Different illumination at the same pose supplies a known identity correspondence.
            target_id = next(i for i in train_ids if i != anchor)
            # Use the same calibrated camera twice. Zero baseline skips epipolar gating.
            fields, key = matcher.pair(train_targets[target_id], inputs[target_id], args.cache)
            cam = cameras[target_id]
            _, diag = verify(target_id, target_id, cam, cam, fields, cfg["stride"],
                             cfg["confidence_min"], cfg["fb_limit_px"], cfg["epipolar_limit_px"])
            err = np.linalg.norm(diag["target"]-diag["uv"], axis=1)
            checks["same_pose"] = {"view": target_id, "cache_key": key, "accuracy_coverage": [
                {"confidence_threshold": threshold, "coverage": float(keep.mean()),
                 "epe_px": summary(err[keep])} for threshold in cfg["matcher_curves"]
                for keep in [diag["valid"] & (diag["conf"] >= threshold)]]}
        write_json(case_dir / "matches.json", checks)
        corrected, photo = baselines(inputs, train_targets, clipping, edges, train_cameras, anchor, cfg, case_dir)
        write_json(case_dir / "photometry.json", photo)
        manifest = {"dataset": f"DTU official SampleSet scan{scene}", "case": case, "config": cfg,
                    "sources_sha256": dataset.sources, "training_views": train_ids, "heldout_views": heldout_ids,
                    "canonical_light": light, "canonical_anchor": anchor, "corruption_seed": cfg["seed"],
                    "training_seed_upstream": 0, "degradation": degradation, "matcher": matcher.metadata,
                    "initialization_views": init_ids,
                    "match_cache_keys": checks["cache"], "renderer": repo_info,
                    "camera_hash": cameras_hash, "initialization_xyz_sha256": digest(scene_dir / "shared_initialization_xyz_m.npy"),
                    "initialization_points": len(xyz), "fixed_reference_sha256": references_hash,
                    "training_schedule": [] if args.photos_only else cfg["schedule"][case]}
        write_json(case_dir / "manifest.json", manifest)
        if args.photos_only:
            continue
        for method in cfg["schedule"][case]:
            print(f"scan{scene} {case} {method}: training vanilla 3DGS", flush=True)
            work_dir = args.jobs / root.name / f"scan{scene}" / case
            ply = export_colmap(work_dir / f"{method}_input", corrected[method], train_cameras, xyz)
            checkpoint, seconds, command = train(args.repo, work_dir / f"{method}_input", work_dir / f"{method}_model",
                                                 cfg["training"])
            evaluation_dir = case_dir / method / "evaluation"
            evaluation_dir.mkdir()
            print(f"scan{scene} {case} {method}: evaluating held-out views", flush=True)
            start = perf_counter()
            metrics = evaluate(renderer, checkpoint, cameras, references, cfg, evaluation_dir)
            metrics.update(training_seconds=seconds, evaluation_seconds=perf_counter()-start,
                           checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint),
                           exported_initialization_sha256=digest(ply), command=command)
            write_json(evaluation_dir / "metrics.json", metrics)
            for i, view in metrics["views"].items():
                rows.append({"scene": scene, "case": case, "method": method, "heldout_view": i,
                             "scan_mae_m": view["scan_depth"]["mae_m"],
                             "scan_coverage": view["scan_depth"]["coverage"],
                             "pseudo_mae_m": view["pseudo_depth"]["mae_m"],
                             "premature_20mm": view["free_space"]["0.02"]["mean"],
                             "psnr_db": view["heldout_rgb"]["psnr_db"], "ssim": view["heldout_rgb"]["ssim"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pilot.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--matcher", choices=["romav2", "romatch"], default="romav2")
    parser.add_argument("--matcher-check", action="store_true")
    parser.add_argument("--photos-only", action="store_true")
    parser.add_argument("--scenes", nargs="+", type=int)
    parser.add_argument("--cases", nargs="+", choices=["clean", "E1", "E2", "E3", "E4"])
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    training, heldout = cfg["training_views"], cfg["heldout_views"]
    if (len(set(training + heldout)) != len(training + heldout) or cfg["anchor"] not in training
            or len(heldout) != 3 or not set(cfg.get("initialization_views", training)) <= set(training)):
        parser.error("provide disjoint view lists, a training anchor, and three held-out cameras")
    if args.matcher == "romatch" and not args.weights:
        parser.error("provide --weights containing both official RoMa v1 checkpoints")
    if cfg.get("exposure_mode", "symmetric") not in {"symmetric", "attenuation_only"}:
        parser.error("exposure_mode must be symmetric or attenuation_only")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True)
    import torch
    torch.manual_seed(cfg["seed"])
    matcher = FrozenMatcher(args.matcher, args.weights)
    repo_info = renderer_version(args.repo)
    renderer = None if args.photos_only else Renderer(args.repo)
    write_json(args.output / "run.json", {"config": cfg, "renderer": repo_info, "matcher": matcher.metadata,
        "python": platform.python_version(), "platform": platform.platform(), "opencv": cv2.__version__,
        "versions": {x: version(x) for x in ["numpy", "scipy", "pillow", "scikit-image", "scikit-learn", "plyfile"]},
        "code_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    if renderer:
        write_json(args.output / "renderer_smoke.json", renderer.depth_smoke())
    injection, heat = injection_fixture()
    write_json(args.output / "injection.json", injection)
    np.save(args.output / "injection_maps.npy", heat)
    table = []
    for scene in args.scenes or cfg["scenes"]:
        table.extend(run_scene(scene, cfg, args, renderer, matcher, repo_info, args.output))
        if table:
            with (args.output / "reconstruction.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()
