"""Score frozen photometric controls with the same cameras and pixel reduction as the new arms."""

import csv
from pathlib import Path
import sys

import torch

from field_predictor import Observation, load_model
from selective_data import get_case


def run(root):
    out = root / "outputs/selective_model"
    previous = load_model(root / "outputs/teammate_extension/prototype/checkpoint.pt")
    with (out / "transfer.csv").open() as f:
        rows = list(csv.DictReader(f))
    with torch.inference_mode():
        for scene in (63, 83):
            for case in ("clean", "exposure", "mixed"):
                d = get_case(root, scene, case, "cpu")
                g, l = d.ones()
                for name, gs, ls in (("raw", 0, 0), ("global", 1, 0), ("supported_classical", 1, 1)):
                    rows.append(dict(scene=scene, case=case, arm=name, **d.metrics(gs * g, ls * l)))
                obs = Observation(root / f"work/field-observations/scan{scene}/{case}/inputs.npz")
                for name, field in (
                    ("archived_classical", obs.prior),
                    ("archived_additive", obs.field(previous)),
                ):
                    im = obs.render(field)[0][d.use].float() / 255
                    error = (im - d.target[d.use].float() / 255).square()
                    rows.append(
                        dict(
                            scene=scene,
                            case=case,
                            arm=name,
                            rmse=error.mean().sqrt().item(),
                            supported_rmse=error[d.mask[d.use] > 0].mean().sqrt().item(),
                            extreme_channel_rmse=error[~d.valid[d.use]].mean().sqrt().item(),
                            saturation=(im == 1).any(1).float().mean().item(),
                            contrast=im.std(dim=(-1, -2)).mean().item(),
                        )
                    )
    with (out / "photometry_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
