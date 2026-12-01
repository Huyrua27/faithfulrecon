"""Score the locked recoverably dark subset and cap only the fitted two-stop model's realized gain."""

import argparse
from hashlib import sha256 as hash_bytes
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F

from field_predictor import linear, srgb
from replicate_training_seeds import read_json, sha256, write_json
from selective_data import Case
from shadow_geometry import SCENES, ARMS
from tone_residual import base_for, support


def decode(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)


@torch.inference_mode()
def scene_scores(root, scene, model):
    from shadow_model import corrected, scalar_gains
    from data import DTU

    folder = root / f"work/shadow-exports/scan{scene}"
    case = Case(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz")
    manifest = read_json(folder / "manifest.json")
    g, l = model(case)
    base = case.render(g, l)[1].clamp(0, 1)
    gate = support(case)
    with np.load(folder / "nodes.npz") as fields:
        np.testing.assert_array_equal(fields["ids"], case.ids)
        maps = {}
        for arm in ("current", "direct_one", "direct_two"):
            assert fields[arm].shape == (len(case.ids), 1, 5, 5)
            maps[arm] = F.interpolate(
                torch.from_numpy(fields[arm]), size=base.shape[-2:], mode="bilinear", align_corners=True
            )
    gain, _ = scalar_gains(base, maps["direct_two"], gate, "direct_two")
    direct = (srgb(base * gain) * 255).round().byte()
    capped = (srgb(base * gain.clamp(max=2.0)) * 255).round().byte()
    rgb = {}
    for arm in ARMS:
        images = []
        for v in case.ids:
            name = f"{v:03}.png"
            path = folder / arm / "predicted" / name
            assert sha256(path) == manifest["images"][arm][name]
            images.append(decode(path))
        rgb[arm] = torch.stack(images)
    assert torch.equal(rgb["raw"], case.raw)
    for arm, z in maps.items():
        replay = (srgb(corrected(base, z, gate, arm)) * 255).round().byte()
        assert torch.equal(replay, rgb[arm]), (scene, arm)
    torch.testing.assert_close(direct, rgb["direct_two"], rtol=0, atol=0)
    assert not ((direct != capped) & (gain <= 2.0)).any()
    rgb["direct_two_capped"] = capped
    study = read_json(root / f"work/extension-input-{scene}/scan{scene}/E3/manifest.json")["config"]
    dtu = DTU(root / "work/data", scene, study["width"])
    target = torch.stack(
        [torch.from_numpy(dtu.image(v, study["canonical_light"])[0]).permute(2, 0, 1) for v in case.ids]
    )
    weights = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    canon = linear(target.float() / 255)
    yr = (weights * case.rgb).sum(1)
    yc = (weights * canon).sum(1)
    shadow = (yr >= 0.005) & (yc >= 0.02) & (yc >= 2 * yr) & (canon.amax(1) < 0.99)
    bright = case.rgb.amax(1) >= 0.95
    any_pixel = torch.ones_like(shadow)
    rows = []
    for arm, pred in rgb.items():
        err = ((pred.to(torch.float64) - target) / 255.0).square().mean(1)
        clips = (pred == 255).any(1)
        changed = capped != direct
        for name, mask in (
            ("whole", any_pixel),
            ("darkened", shadow),
            ("darkened_supported", shadow & (gate[:, 0] > 0)),
            ("raw_highlight", bright),
        ):
            mask = mask & case.use[:, None, None]
            n = int(mask.sum())
            rows.append(
                dict(
                    scene=scene,
                    arm=arm,
                    subset=name,
                    pixels=n,
                    fraction=n / int(any_pixel[case.use].numel()),
                    rmse=float(err[mask].mean().sqrt()) if n else np.nan,
                    clipped_fraction=float(clips[mask].double().mean()) if n else np.nan,
                    changed_rgb_values_at_cap=int((changed & mask[:, None]).sum()),
                    changed_pixels_at_cap=int((changed.any(1) & mask).sum()),
                )
            )
    mask_audit = dict(
        scene=scene,
        ids=case.ids,
        shape=list(gate.shape),
        shared_support_sha256=hash_bytes(gate.contiguous().numpy().tobytes()).hexdigest(),
        grid_shape=[5, 5],
        nodes_sha256=sha256(folder / "nodes.npz"),
        input_sha256=manifest["input_sha256"],
        zero_support_fraction=float((gate[case.use] == 0).double().mean()),
        all_three_arm_exports_reproduced=True,
    )
    return rows, mask_audit


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base, _ = base_for(root)
    out = root / "outputs/shadow_brightening"
    groups = [scene_scores(root, s, base) for s in SCENES]
    measurements = pd.DataFrame([row for rows, _ in groups for row in rows])
    assert len(measurements) == 6 * 5 * 4
    measurements.to_csv(out / "shadows_by_scene.csv", index=False)
    totals = measurements.groupby(["arm", "subset"])[["rmse", "clipped_fraction", "fraction"]].mean()
    totals.to_csv(out / "shadow_region_summary.csv")
    write_json(out / "fixed_support_audit.json", {str(a["scene"]): a for _, a in groups})
    print(totals.round(6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root.resolve())
