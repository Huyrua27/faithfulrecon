"""Replay a frozen mixed-light export, and test the network and renderer contracts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from field_predictor import digest
from selective_data import Case
from selective_model import load, predict


def verify(inputs, weights, dest, reference=None):
    model, fallback = load(weights, "cpu")
    assert not fallback
    d = Case(inputs)
    assert d.target is None
    with torch.inference_mode():
        global_scale, local_scale = model(d)
        assert list(local_scale.shape) == [len(d.ids), 1, 5, 5]
        assert list(global_scale.shape) == [len(d.ids), 1, 1, 1]
        assert all(
            torch.isfinite(t).all() and t.min() >= 0 and t.max() <= 1
            for t in (global_scale, local_scale)
        )
        g, l = d.ones()
        raw, _ = d.render(0 * g, 0 * l)
        assert torch.equal((raw * 255).round().byte(), d.raw)
        _, global_only = d.render(g, 0 * l)
        _, both = d.render(g, l)
        assert torch.equal(both[d.mask == 0], global_only[d.mask == 0])
        g2, l2 = model(d, list(reversed(range(len(d.ids)))))
        order_error = max((g2 - global_scale).abs().max().item(), (l2 - local_scale).abs().max().item())
        assert order_error < 1e-5
        order = np.arange(len(d.ids))[::-1]
        with np.load(inputs) as z, TemporaryDirectory() as temporary:
            reordered = {
                k: z[k][order] for k in ("raw", "view_ids", "supported", "prior", "global_gain")
            }
            reordered["edges"] = z["edges"][order][:, order]
            reordered["anchor_index"] = np.flatnonzero(order == d.anchor)[0]
            path = Path(temporary) / "query.npz"
            np.savez(path, **reordered)
            ordered_g, ordered_l = model(Case(path))
            camera_order_error = max(
                (ordered_g.flip([0]) - global_scale).abs().max().item(),
                (ordered_l.flip([0]) - local_scale).abs().max().item(),
            )
            assert camera_order_error < 1e-5
        predict(inputs, weights, dest)
        hashes = {p.name: digest(p) for p in sorted(dest.glob("*.png"))}
        assert len(hashes) == len(d.ids)
        if reference:
            assert hashes == {p.name: digest(p) for p in reference.glob("*.png")}
        anchor = d.ids[d.anchor]
        np.testing.assert_array_equal(
            np.asarray(Image.open(dest / f"{anchor:03}.png")), d.raw[d.anchor].permute(1, 2, 0).numpy()
        )
        # Simulate missing all verified neighbors in this scene.
        d.edges.zero_()
        d.enabled.zero_()
        gg, ll = model(d)
        assert torch.isfinite(gg).all() and torch.isfinite(ll).all()
        out, _ = d.render(gg, ll)
        assert torch.equal((out * 255).round().byte(), d.raw)
    result = dict(
        permutation_error=order_error,
        reindexed_cameras_error=camera_order_error,
        anchor_id=anchor,
        identity_exact=True,
        disconnected_identity_exact=True,
        unsupported_local_gain_zero=True,
        target_free=True,
        weights_sha256=digest(weights),
        images=hashes,
    )
    (dest / "checks.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "weights", "destination"):
        p.add_argument(arg, type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    verify(a.inputs, a.weights, a.destination, a.reference)
