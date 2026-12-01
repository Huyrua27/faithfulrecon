"""Cross-check GPU center-depth free-space scoring against labeled color contributions."""

import argparse
from math import log
from pathlib import Path

import numpy as np

from backend import Renderer, renderer_version
from data import Camera
from geometry import summary
from pilot import write_json


def validate(renderer):
    torch = renderer.torch
    base = renderer.model_class(3)
    base._xyz = torch.tensor([[0., 0., 2.]], device="cuda")
    base._scaling = torch.full((1, 3), log(.23), device="cuda")
    base._rotation = torch.tensor([[1., 0., 0., 0.]], device="cuda")
    base._opacity = torch.tensor([[2.2]], device="cuda")
    base._features_dc = torch.zeros((1, 1, 3), device="cuda")
    base._features_rest = torch.zeros((1, 15, 3), device="cuda")
    injected = renderer.model_class(3)
    injected._xyz = torch.cat((base._xyz, torch.tensor([[-.20, .12, 1.65], [.22, -.04, 1.993]],
                                                       device="cuda")))
    injected._scaling = torch.cat((base._scaling, torch.tensor([[log(.075)]*3,
                                                              [log(.085)]*3], device="cuda")))
    injected._rotation = base._rotation.repeat(3, 1)
    injected._opacity = torch.cat((base._opacity, torch.tensor([[0.45], [-1.1]], device="cuda")))
    injected._features_dc = base._features_dc.repeat(3, 1, 1)
    injected._features_rest = base._features_rest.repeat(3, 1, 1)
    channels = torch.eye(3, device="cuda")
    reference = np.full((96, 96), 2.0)
    tolerance = 0.02
    views, heatmaps = [], []
    for shift in (-.17, .15):
        K = np.array([[105., 0., 47.5], [0., 105., 47.5], [0., 0., 1.]])
        camera = Camera(K, np.eye(3), np.array([-shift, 0., 0.]), 96, 96)
        frame = renderer.frame(injected, camera, reference, (tolerance,))
        clean = renderer.frame(base, camera, reference, (tolerance,))
        with torch.no_grad():
            attribution = renderer.render(renderer.camera(camera), injected, renderer.pipe, renderer.black,
                                          override_color=channels)["render"].cpu().numpy()
        premature = frame["free_space"][tolerance]
        error = np.max(np.abs(premature - attribution[1]))
        decomposition = np.max(np.abs(attribution.sum(axis=0) - frame["opacity"]))
        clean_max = clean["free_space"][tolerance].max()
        if error > 2e-6 or decomposition > 2e-6 or clean_max != 0 or premature.max() < .1:
            raise AssertionError(f"GPU attribution validation failed at shift {shift}")
        views.append({"camera_x_m": shift, "primitive_visible_weights": attribution.sum(axis=(1, 2)).tolist(),
                      "binning_attribution_max_abs_error": float(error),
                      "opacity_decomposition_max_abs_error": float(decomposition),
                      "zero_injection_premature_opacity_max": float(clean_max),
                      "injected_premature_opacity": summary(premature)})
        heatmaps.append(premature)
    return {"tolerance_m": tolerance, "reference_plane_z_m": 2.0, "independent_reference": "analytic plane",
            "primitive_ids": [0, 1, 2], "injected_ids": [1, 2], "flagged_ids": [1],
            "views": views}, np.asarray(heatmaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    settings = renderer_version(args.repo)
    metrics, heatmaps = validate(Renderer(args.repo))
    write_json(args.output / "gpu_injection.json", dict(metrics, renderer=settings))
    np.save(args.output / "gpu_injection_maps.npy", heatmaps)
