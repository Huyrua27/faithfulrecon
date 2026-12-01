"""Anchored classical corrections with no reconstruction or learned component."""

from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import lsqr

from data import linear_to_u8, pixels
from matching import fit_samples


def histogram_match(rgb, reference):
    result = rgb.copy()
    for channel in range(3):
        cdf = np.bincount(rgb[..., channel].ravel(), minlength=256).cumsum() / rgb[..., channel].size
        target = np.bincount(reference[..., channel].ravel(), minlength=256).cumsum() / reference[..., channel].size
        result[..., channel] = np.minimum(np.searchsorted(target, cdf), 255)[rgb[..., channel]]
    return result


def grids(uv, shape, n):
    h, w = shape[:2]
    xy = np.clip(uv / [w - 1, h - 1] * (n - 1), 0, n - 1)
    lower = np.minimum(np.floor(xy).astype(int), n - 2)
    x, y = np.moveaxis(lower, -1, 0)
    dx, dy = np.moveaxis(xy - lower, -1, 0)
    ids = np.stack((y*n + x, y*n + x + 1, (y+1)*n + x, (y+1)*n + x + 1), axis=-1)
    weights = np.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), axis=-1)
    return ids, weights


def luminance(x):
    return x @ [0.2126, 0.7152, 0.0722]


def fit(images, clipping, edges, anchor, *, mode="rgb", grid=1, min_edge=24, penalty=0.04,
        smooth=0.15, gain_bound=2.0, holdout_phase=0):
    """Joint Huber IRLS in log-linear RGB/luminance. Anchor and unsupported views are fixed."""
    records, adjacent = [], defaultdict(set)
    for edge in edges:
        a, b, weight, usable = fit_samples(edge, images, clipping)
        uv, target = edge.uv[usable], edge.target[usable]
        # Spatial blocks are withheld from fitting for the residual diagnostic.
        fit_mask = (np.floor(uv[:, 0]/24) + 2*np.floor(uv[:, 1]/24)) % 5 != holdout_phase
        if fit_mask.sum() >= min_edge:
            adjacent[edge.i].add(edge.j)
            adjacent[edge.j].add(edge.i)
            records.append((edge, uv[fit_mask], target[fit_mask], a[fit_mask], b[fit_mask], weight[fit_mask]))
    reached = {anchor}
    frontier = [anchor]
    while frontier:
        new = adjacent[frontier.pop()] - reached
        reached.update(new)
        frontier.extend(new)
    active = sorted(reached - {anchor})
    channels = 1 if mode == "exposure" else 3
    p = grid ** 2
    result = {i: np.zeros((p, channels)) for i in images}
    state = {"connected": sorted(reached), "disconnected": sorted(set(images) - reached),
             "degree": {i: len(adjacent[i]) for i in sorted(images)}, "fit_rows": 0,
             "objective_by_iteration": [], "bounded_coefficients": 0}
    if not active:
        return result, state
    offsets = {view: ix*p for ix, view in enumerate(active)}
    rows, cols, vals, all_y, all_w = [], [], [], [], []
    row = 0
    for edge, uv, target, a, b, weight in records:
        if edge.i not in reached or edge.j not in reached:
            continue
        for view, coordinates, sign in [(edge.i, uv, 1), (edge.j, target, -1)]:
            if view == anchor:
                continue
            if grid == 1:
                ids, values = np.zeros((len(weight), 1), dtype=int), np.ones((len(weight), 1))
            else:
                ids, values = grids(coordinates, images[view].shape, grid)
            rows.extend(np.repeat(np.arange(row, row + len(weight)), ids.shape[1]))
            cols.extend((ids + offsets[view]).ravel())
            vals.extend((values * sign).ravel())
        if channels == 1:
            a, b = luminance(a)[:, None], luminance(b)[:, None]
        all_y.append(np.log(b) - np.log(a))
        all_w.append(weight)
        row += len(weight)
    state["fit_rows"] = row
    columns = len(active) * p
    design = sparse.csr_matrix((vals, (rows, cols)), shape=(row, columns))
    y, weight = np.vstack(all_y), np.concatenate(all_w)
    weight /= weight.sum()
    # Fixed identity and smoothness penalties for unsupported areas.
    prior = sparse.eye(columns, format="csr") * np.sqrt(penalty / columns)
    if grid > 1:
        ids = np.arange(columns).reshape(len(active), grid, grid)
        a = np.r_[ids[:, :, :-1].ravel(), ids[:, :-1, :].ravel()]
        b = np.r_[ids[:, :, 1:].ravel(), ids[:, 1:, :].ravel()]
        diff = sparse.csr_matrix((np.tile([1, -1], len(a)),
                                 (np.repeat(np.arange(len(a)), 2), np.column_stack((a, b)).ravel())),
                                shape=(len(a), columns))
        prior = sparse.vstack((prior, diff * np.sqrt(smooth / len(a))), format="csr")
    solution = np.zeros((columns, channels))
    huber = 0.12
    bound = np.log(gain_bound)
    for _ in range(8):
        residual = design @ solution - y
        magnitude = np.abs(residual)
        robust = np.minimum(1, huber / np.maximum(magnitude, 1e-12))
        for c in range(channels):
            multiplier = np.sqrt(weight * robust[:, c])
            lhs = sparse.vstack((design.multiply(multiplier[:, None]), prior), format="csr")
            rhs = np.r_[y[:, c] * multiplier, np.zeros(prior.shape[0])]
            estimate = lsqr(lhs, rhs, atol=1e-8, btol=1e-8)[0]
            if np.max(np.abs(estimate)) > bound:
                solved = lsq_linear(lhs, rhs, bounds=(-bound, bound), tol=1e-7, max_iter=150)
                if not solved.success:
                    raise RuntimeError(f"Bounded photometric fit did not converge: {solved.message}")
                estimate = solved.x
            solution[:, c] = estimate
        magnitude = np.abs(design @ solution - y)
        huber_loss = np.where(magnitude <= huber, magnitude**2 / 2, huber*(magnitude - huber/2))
        state["objective_by_iteration"].append(float(np.mean(np.sum(weight[:, None] * huber_loss, axis=0)
                                                            + 0.5*np.sum((prior @ solution)**2, axis=0))))
    for ix, view in enumerate(active):
        result[view] = solution[ix*p:(ix+1)*p]
    state["bounded_coefficients"] = int(np.sum(np.isclose(np.abs(solution), bound, atol=1e-5)))
    return result, state


def apply(images, transforms, grid=1):
    output, clipping, field_maps = {}, {}, {}
    for i, image in images.items():
        if grid == 1:
            field = np.broadcast_to(transforms[i][0], (*image.shape[:2], transforms[i].shape[1]))
        else:
            coords = pixels(*image.shape[:2])
            ids, w = grids(coords, image.shape, grid)
            field = np.sum(transforms[i][ids] * w[..., None], axis=-2)
        result = image * np.exp(field)
        clipping[i] = np.any(result > 1, axis=2)
        field_maps[i] = field
        output[i] = linear_to_u8(result)
    return output, clipping, field_maps
