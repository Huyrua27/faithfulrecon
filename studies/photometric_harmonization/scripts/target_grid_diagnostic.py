"""Image-only inversion with multiplication fixed at pixels across grid resolutions."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from field_predictor import srgb
from selective_data import get_case
from target_grid import GridRenderer


def final_image(case, g, field, small):
    rgb, mask = (case.small_rgb, case.small_mask) if small else (case.rgb, case.mask)
    return srgb(rgb * ((g * case.gain + field * mask) * case.enabled[:, None, None, None]).exp())


def scaled_image(case, prior, g, gate, small):
    if small:
        sampled = F.grid_sample(gate, case.small_grid, align_corners=True)
    else:
        sampled = F.interpolate(gate, size=case.raw.shape[-2:], mode="bilinear", align_corners=True)
    return final_image(case, g, sampled * prior, small)


def metrics(case, image):
    im = (image * 255).round().byte()
    assert torch.equal(im[~case.enabled], case.raw[~case.enabled])
    err = (im[case.use].float() - case.target[case.use]) / 255
    return err.square().mean().sqrt().item()


def run(root):
    out = root / "outputs/target_grid"
    scores, transfers = [], []
    for scene in (63, 83):
        case = get_case(root, scene, "mixed", "cpu")
        full = F.interpolate(case.prior, size=case.raw.shape[-2:], mode="bilinear", align_corners=True)
        small = F.grid_sample(case.prior, case.small_grid, align_corners=True)
        path = root / f"work/target-grid-exports/scan{scene}/oracle_5/predicted/multipliers.npz"
        with np.load(path) as z:
            original_g, original_l = [torch.from_numpy(z[k]) for k in ("global_scale", "local_scale")]
        original_image = case.render(original_g, original_l)[0]
        for size in (7, 10):
            relocated = F.interpolate(
                original_l, size=(size, size), mode="bilinear", align_corners=True
            )
            image = GridRenderer(case, size).render(original_g, relocated)[0]
            transfers.append(
                dict(
                    scene=scene,
                    mode="primary knot product",
                    size=size,
                    target_rmse=metrics(case, image),
                    max_image_delta=(image - original_image).abs().max().item(),
                    mean_image_delta=(image - original_image).abs().mean().item(),
                )
            )
        for size in (5, 7, 9, 10):
            g = torch.full_like(original_g, 0.5, requires_grad=True)
            gate = torch.full((len(case.ids), 1, size, size), 0.5, requires_grad=True)
            optimizer = torch.optim.Adam([g, gate], lr=0.04)
            for _ in range(220):
                image = scaled_image(case, small, g, gate, True)
                loss = (image[case.use] - case.small_target[case.use]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    g.clamp_(0, 1)
                    gate.clamp_(0, 1)
            with torch.no_grad():
                final = scaled_image(case, full, g, gate, False)
                scores.append(dict(scene=scene, size=size, rmse=metrics(case, final)))
                if size == 5:
                    nested = F.interpolate(gate, size=(9, 9), mode="bilinear", align_corners=True)
                    duplicate = scaled_image(case, full, g, nested, False)
                    delta = (duplicate - final).abs()
                    assert delta.max().item() < 1e-5
                    transfers.append(
                        dict(
                            scene=scene,
                            mode="pixel product",
                            size=9,
                            target_rmse=metrics(case, duplicate),
                            max_image_delta=delta.max().item(),
                            mean_image_delta=delta.mean().item(),
                        )
                    )
    pd.DataFrame(scores).to_csv(out / "pixel_product.csv", index=False)
    pd.DataFrame(transfers).to_csv(out / "grid_transfer.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args().root)
