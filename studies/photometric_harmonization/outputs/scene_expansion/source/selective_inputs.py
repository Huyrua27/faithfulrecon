"""Build one feature map per verified neighboring view from frozen matcher outputs."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np


def prepare(root, scene, case, data_root=None):
    from data import DTU, digest

    work = root / "work"
    src = work / f"field-observations/scan{scene}/{case}"
    out = work / f"selective-inputs/scan{scene}/{case}"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "manifest.json").read_text())
    assert digest(src / "inputs.npz") == meta["input_sha256"]
    cfg = json.loads((root / "outputs/research/pilot_12_views.json").read_text())
    ds = DTU(data_root or work / ("data" if scene in (63, 83) else "prototype-data"), scene, 320)
    with np.load(src / "inputs.npz") as old:
        data = {
            k: old[k] for k in ("raw", "prior", "global_gain", "view_ids", "anchor_index", "supported")
        }
    ids = data["view_ids"].tolist()
    cams = {v: ds.image(v, meta["lights"][str(v)])[1] for v in ids}
    data.update(neighbor_maps(data, cams, meta["keys"], cfg, work / "matches"))
    np.savez_compressed(out / "inputs.npz", **data)
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                source_manifest=digest(src / "manifest.json"),
                keys=meta["keys"],
                input_sha256=digest(out / "inputs.npz"),
                builder=digest(__file__),
            ),
            indent=2,
        )
    )
    print(scene, case, flush=True)


def neighbor_maps(data, cams, keys, cfg, cache):
    from data import srgb_to_linear
    from matching import verify, fit_samples

    ids = data["view_ids"].tolist()
    base = {
        v: srgb_to_linear(im.astype(float) / 255) * np.exp(g.astype(float))
        for v, im, g in zip(ids, data["raw"], data["global_gain"])
    }
    clips = {v: (im > 1).any(2) for v, im in base.items()}
    edges = np.zeros((len(ids), len(ids), 8, 15, 20), np.float32)
    pairs = [[], []]
    for key in keys:
        i, j = key["i"], key["j"]
        with np.load(cache / (key["cache_key"] + ".npz")) as f:
            arrays = {k: f[k] for k in ("ab_warp", "ba_warp", "ab_overlap", "ba_overlap")}
            edge, _ = verify(
                i,
                j,
                cams[i],
                cams[j],
                arrays,
                cfg["stride"],
                cfg["confidence_min"],
                cfg["fb_limit_px"],
                cfg["epipolar_limit_px"],
            )
        a, b, wt, valid = fit_samples(edge, base, clips)
        uv, xy = edge.uv[valid], edge.target[valid]
        kept = (np.floor(uv[:, 0] / 24) + 2 * np.floor(uv[:, 1] / 24)) % 5 != 0
        res = np.clip(np.log(b / a), -2, 2)
        for v, n, coord, sign in ((i, j, uv, 1), (j, i, xy, -1)):
            grid = (coord[kept] // 16).astype(int)
            cell = grid[:, 1] * 20 + grid[:, 0]
            weight = wt[kept]
            mass = np.bincount(cell, weights=weight, minlength=300)
            features = []
            for chan in [*(sign * res[kept]).T, *np.abs(res[kept]).T]:
                features.append(
                    np.bincount(cell, weights=weight * chan, minlength=300) / np.maximum(mass, 1e-8)
                )
            # Distinct occupied 4px sample sites (inbound samples can collide).
            sites = np.unique((coord[kept] // 4).astype(int), axis=0)
            density = np.bincount((sites[:, 1] // 4) * 20 + sites[:, 0] // 4, minlength=300) / 16
            edges[ids.index(v), ids.index(n)] = np.stack([*features, mass, density]).reshape(8, 15, 20)
        for bucket, mask in zip(pairs, (kept, ~kept)):
            idx = np.flatnonzero(mask)
            if len(idx):
                ix = idx[np.linspace(0, len(idx) - 1, min(48, len(idx)), dtype=int)]
                bucket.extend(
                    np.column_stack(
                        (
                            np.full(len(ix), ids.index(i)),
                            np.full(len(ix), ids.index(j)),
                            uv[ix] / [319, 239],
                            xy[ix] / [319, 239],
                            wt[ix],
                        )
                    )
                )
    return dict(
        edges=edges,
        fit_pairs=np.asarray(pairs[0], np.float32).reshape(-1, 7),
        diagnostic_pairs=np.asarray(pairs[1], np.float32).reshape(-1, 7),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scenes", type=int, nargs="+")
    args = p.parse_args()
    sys.path[:0] = [str(args.root / "outputs/research"), str(args.root / "work/vendor")]
    for s in args.scenes:
        for c in (
            ("mixed", "clean", "exposure")
            if s in (63, 83)
            else ("mixed", "swapped", "clean", "exposure")
        ):
            prepare(args.root, s, c)
