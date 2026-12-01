"""Optimize the proposed bounded multipliers directly on paired training photographs."""

import csv
from pathlib import Path
import sys
import torch
from selective_data import get_case, srgb
from field_predictor import Observation, load_model


def main(root):
    out = root / "outputs/selective_model"
    out.mkdir(exist_ok=True)
    rows = []
    earlier = load_model(root / "outputs/teammate_extension/prototype/checkpoint.pt")
    for s in (2, 4, 13, 38):
        for c in ("mixed", "swapped", "clean", "exposure"):
            d = get_case(root, s, c, "cuda")
            g, l = d.ones()
            for name, gs, ls in (("raw", 0, 0), ("global", 1, 0), ("supported_classical", 1, 1)):
                rows.append(dict(scene=s, case=c, arm=name, **d.metrics(g * gs, l * ls)))
            obs = Observation(root / f"work/field-observations/scan{s}/{c}/inputs.npz")
            with torch.no_grad():
                for name, field in (
                    ("archived_classical", obs.prior),
                    ("archived_additive", obs.field(earlier)),
                ):
                    im = obs.render(field)[0].cuda()
                    err = (im[d.use].float() - d.target[d.use].float()) / 255
                    rows.append(dict(scene=s, case=c, arm=name, rmse=err.square().mean().sqrt().item()))
            g = (g * 0.5).requires_grad_()
            l = (l * 0.5).requires_grad_()
            opt = torch.optim.Adam([g, l], lr=0.04)
            for _ in range(220):
                im, _ = d.render(g, l, small=True)
                loss = (im[d.use] - d.small_target[d.use]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    g.clamp_(0, 1)
                    l.clamp_(0, 1)
            rows.append(dict(scene=s, case=c, arm="paired_attenuation", **d.metrics(g, l)))
        print("capacity", s, flush=True)
    with (out / "capacity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main(Path(sys.argv[1]))
