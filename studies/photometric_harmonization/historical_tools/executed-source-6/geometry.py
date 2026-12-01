"""Independent camera geometry, scan-depth masks, and reference ray compositing."""

from itertools import combinations

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from sklearn.metrics import average_precision_score

from data import inside, sample


def summary(arr):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if not arr.size:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": int(arr.size), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95))}


def triangulate(cameras, uv, min_angle=2.0, max_reprojection=1.5):
    uv = np.asarray(uv, dtype=np.float64)
    matrices = []
    for index, camera in enumerate(cameras):
        p = camera.P
        equations = uv[:, index, :, None] * p[2] - p[:2]
        matrices.append(equations)
    system = np.concatenate(matrices, axis=1)
    _, _, right = np.linalg.svd(system)
    homogeneous = right[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
    finite = np.all(np.isfinite(xyz), axis=1)
    xyz = np.where(finite[:, None], xyz, 0.0)
    projected = [cam.project(xyz) for cam in cameras]
    error = np.linalg.norm(np.stack([pair[0] for pair in projected], axis=1) - uv, axis=-1)
    z = np.stack([pair[1] for pair in projected], axis=1)
    directions = xyz[:, None, :] - np.array([c.center for c in cameras])
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-12)
    angles = [np.degrees(np.arccos(np.clip(np.sum(directions[:, i] * directions[:, j], axis=1), -1, 1)))
              for i, j in combinations(range(len(cameras)), 2)]
    maximum_angle = np.max(angles, axis=0)
    keep = finite & (z > 0).all(axis=1) & (error <= max_reprojection).all(axis=1) & (maximum_angle >= min_angle)
    return xyz, keep, {"min_angle_gate_deg": min_angle, "max_ray_angle_deg": maximum_angle,
                       "max_reprojection_px": np.max(error, axis=1)}


def triplet_tracks(links, keypoints, ids):
    i, j, k = ids
    ij, ik, jk = (links.get(pair, {}) for pair in ((i, j), (i, k), (j, k)))
    tracks = np.array([(a, b, ik[a]) for a, b in ij.items() if a in ik and jk.get(b) == ik[a]],
                      dtype=int).reshape(-1, 3)
    return np.stack([keypoints[view][tracks[:, index]] for index, view in enumerate(ids)], axis=1)


def depth_sensitivity(cameras, uv, pixel_sigma=0.5):
    # First-order independent isotropic observation noise, with fixed calibration.
    columns = []
    for i in range(uv.shape[1]):
        for axis in range(2):
            delta = np.zeros_like(uv)
            delta[:, i, axis] = pixel_sigma
            plus, _, _ = triangulate(cameras, uv + delta)
            minus, _, _ = triangulate(cameras, uv - delta)
            columns.append((plus - minus) / 2)
    shifts = np.stack(columns, axis=0)
    return np.sqrt(np.sum(np.stack([shifts @ cam.R[2] for cam in cameras], axis=-1)**2, axis=0))


def scan_depth(camera, points, observation, max_range=0.018):
    """Project observed surface samples and retain locally supported interior depth."""
    box = observation["BB"][0]
    resolution = float(observation["Res"].item())
    volume = observation["ObsMask"]
    voxels = np.rint((1000 * points - box) / resolution).astype(int)
    selected = ((voxels >= 0) & (voxels < volume.shape)).all(axis=1)
    visible = np.zeros(len(points), dtype=bool)
    visible[selected] = volume[tuple(voxels[selected].T)] > 0
    # All scan points may occlude. Only nearest samples inside the observation mask supply reference.
    uv, z = camera.project(points)
    ok = inside(uv, camera.width, camera.height) & (z > 0)
    uv = np.rint(uv[ok]).astype(int)
    x, y = uv.T
    shape = (camera.height, camera.width)
    depth, observed = np.full(shape, np.inf), np.full(shape, np.inf)
    np.minimum.at(depth, (y, x), z[ok])
    hit = visible[ok]
    np.minimum.at(observed, (y[hit], x[hit]), z[ok][hit])
    full = minimum_filter(np.isfinite(observed), size=3, mode="constant", cval=0)
    low = minimum_filter(depth, size=3, mode="constant", cval=np.inf)
    high = maximum_filter(depth, size=3, mode="constant", cval=np.inf)
    valid = full & np.isfinite(high)
    valid[valid] &= ((high[valid] - low[valid] <= max_range)
                     & (observed[valid] - depth[valid] < 0.003))
    return np.where(valid, depth, np.nan)


def depth_metrics(prediction, reference):
    valid = np.isfinite(reference) & (reference > 0)
    present = valid & np.isfinite(prediction) & (prediction > 0)
    error = prediction[present] - reference[present]
    return {"reference_n": int(valid.sum()), "coverage": float(present.sum() / valid.sum()) if valid.any() else None,
            "mae_m": float(np.mean(np.abs(error))) if len(error) else None,
            "rmse_m": float(np.sqrt(np.mean(error**2))) if len(error) else None,
            "signed_bias_m": float(error.mean()) if len(error) else None}


def reprojection(a, b, source, target, depth):
    z = sample(depth, source)
    if np.linalg.norm(a.center - b.center) < 1e-5:
        return np.full(len(source), np.nan)
    projected, other_z = b.project(a.backproject(source, z))
    valid = np.isfinite(z) & (z > 0) & (other_z > 0) & inside(projected, b.width, b.height)
    return np.where(valid, np.linalg.norm(projected - target, axis=1), np.nan)


def composite(z, alpha, reference_z, tolerance, cutoff=1 / 255, terminate=1e-4):
    """Center-Z front-to-back compositing. NaN reference rays are unassessed."""
    order = np.argsort(z, kind="stable")
    z, alpha = np.asarray(z)[order], np.asarray(alpha)[:, order]
    alpha = np.where(alpha >= cutoff, np.minimum(alpha, 0.99), 0)
    transmission = np.cumprod(np.column_stack((np.ones(len(alpha)), 1 - alpha)), axis=1)[:, :-1]
    end = transmission * (1 - alpha) < terminate
    visible = transmission * alpha * (np.cumsum(end, axis=1) == 0)
    valid = np.isfinite(reference_z) & (reference_z > 0)
    early = visible * (z[None] < (reference_z - tolerance)[:, None])
    opacity = np.where(valid, early.sum(axis=1), np.nan)
    inverse_order = np.argsort(order)
    return opacity, early[:, inverse_order], np.where(valid[:, None], visible[:, inverse_order], 0)


def injection_fixture():
    """Exact opaque plane at 2 m, two view-dependent sample grids, known primitive IDs."""
    coords = np.linspace(-0.65, 0.65, 45)
    plane = np.stack(np.meshgrid(coords, coords), axis=-1).reshape(-1, 2)
    centers = np.array([[-0.3, 0, 2], [-0.1, 0.1, 2], [0.2, -0.25, 2],
                        [-0.24, 0.2, 1.55], [0.31, 0.15, 1.8], [0.08, 0, 1.995],
                        [0.6, -0.2, 1.7], [9, 9, 1.6]])
    strengths = np.array([0.96, 0.95, 0.95, 0.59, 0.11, 0.32, 0.006, 0.4])
    sigma = np.array([0.12, 0.16, 0.12, 0.065, 0.05, 0.11, 0.022, 0.07])
    threshold, min_support, tolerance = 0.5, 0.02, 0.018
    reference_arrays, additions, true_early, pseudo_early, totals, pseudo_totals = [], [], [], [], [], []
    for shift in (-0.19, 0.2):
        origin = np.array([shift, 0])
        ray_xy = origin + (plane[:, None, :] - origin) * (centers[:, 2, None] / 2)
        alpha = strengths * np.exp(-np.sum((ray_xy - centers[:, :2])**2, axis=-1) / (2*sigma**2))
        physical = np.full(len(plane), 2.0)
        pseudo = physical + 0.009 * np.sin(9 * plane[:, 0])
        base, _, _ = composite(centers[:3, 2], alpha[:, :3], physical, tolerance)
        observed, early, visible = composite(centers[:, 2], alpha, physical, tolerance)
        _, pe, pv = composite(centers[:, 2], alpha, pseudo, tolerance)
        reference_arrays.append(base)
        additions.append(observed)
        true_early.append(early.sum(axis=0))
        pseudo_early.append(pe.sum(axis=0))
        totals.append(visible.sum(axis=0))
        pseudo_totals.append(pv.sum(axis=0))
    assessed = (np.asarray(totals) >= min_support).sum(axis=0) >= 2
    scores = np.sum(true_early, axis=0) / np.maximum(np.sum(totals, axis=0), 1e-12)
    pseudo_scores = np.sum(pseudo_early, axis=0) / np.maximum(np.sum(pseudo_totals, axis=0), 1e-12)
    label = np.arange(len(centers)) >= 3
    pred = scores >= threshold
    tp = int(np.sum(assessed & label & pred))
    fp = int(np.sum(assessed & ~label & pred))
    fn = int(np.sum(assessed & label & ~pred))
    metrics = {"tolerance_m": tolerance, "score_threshold": threshold, "minimum_weight_per_view": min_support,
               "minimum_views": 2, "clean_opacity": summary(np.concatenate(reference_arrays)),
               "injected_opacity": summary(np.concatenate(additions)),
               "true_positive": tp, "false_positive": fp, "false_negative": fn,
               "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2*tp / (2*tp + fp + fn),
               "auprc": float(average_precision_score(label[assessed], scores[assessed])),
               "pseudo_score_mae": float(np.mean(np.abs(scores[assessed] - pseudo_scores[assessed]))),
               "primitive_ids": list(range(len(centers))),
               "injected_ids": np.flatnonzero(label).tolist(), "assessed": assessed.tolist(),
               "scores": scores.tolist(), "pseudo_scores": pseudo_scores.tolist(),
               "visible_weight_by_view": np.asarray(totals).tolist()}
    return metrics, np.asarray(additions).reshape(2, 45, 45)
