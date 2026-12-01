"""Fit bounded target-assisted multipliers and reconstruct each fixed resolution."""
import argparse
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from field_predictor import digest, srgb
from replicate_training_seeds import read_json, write_json
from selective_data import get_case
from selective_geometry import run

SIZES = (5, 7, 10)


def sampling_grid(x, y, n_views):
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((2*xx-1, 2*yy-1), -1).expand(n_views, -1, -1, -1)


class GridRenderer:
    """Piecewise bilinear interpolation that preserves the frozen classical knots."""
    def __init__(self, case, size):
        self.case = case
        self.size = size
        knots = sorted({Fraction(i, side-1) for side in (5, size) for i in range(side)})
        self.knots = [float(x) for x in knots]
        positions = torch.tensor(self.knots)
        self.nodes = sampling_grid(positions, positions, len(case.ids))
        self.prior = F.grid_sample(case.prior, self.nodes, align_corners=True)

        def indices(axis):
            # Continuous index into the nonuniform union of the two grids.
            physical = np.arange(axis)/(axis-1)
            return torch.tensor(np.interp(physical, self.knots, np.linspace(0,1,len(knots))), dtype=torch.float32)
        y, x = map(indices, case.raw.shape[-2:])
        self.full = sampling_grid(x, y, len(case.ids))
        sy, sx = case.indices
        self.small = sampling_grid(x[sx], y[sy], len(case.ids))

    def render(self, global_scale, local_scale, small=False):
        if self.size == 5:
            return self.case.render(global_scale, local_scale, small)
        local = F.grid_sample(local_scale, self.nodes, align_corners=True)
        field = F.grid_sample(self.prior*local, self.small if small else self.full, align_corners=True)
        case = self.case
        mask, source = (case.small_mask, case.small_rgb) if small else (case.mask, case.rgb)
        value = source * ((global_scale*case.gain + field*mask)*case.enabled[:,None,None,None]).exp()
        return srgb(value), value


def fit_one(root, scene, size):
    case = get_case(root, scene, "mixed", "cpu")
    dest = root/f"work/target-grid-exports/scan{scene}/oracle_{size}/predicted"
    dest.mkdir(parents=True, exist_ok=True)
    out = root/"outputs/target_grid"
    sources = {name:digest(path) for name,path in {
        "inputs":root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz",
        "targets":root/f"work/field-observations/scan{scene}/mixed/targets.npz",
        "protocol":out/"protocol.md", "fit":Path(__file__),
        "data":Path(__file__).with_name("selective_data.py"),
        "transfer_functions":Path(__file__).with_name("field_predictor.py")}.items()}
    marker = dest/"fit.json"
    if marker.exists():
        saved = read_json(marker)
        assert saved["sources"] == sources
        assert all(digest(dest/name)==h for name,h in saved["files"].items())
        return
    renderer = GridRenderer(case, size)
    g5, l5 = case.ones()
    g = torch.full_like(g5, .5, requires_grad=True)
    local = torch.full((len(case.ids),1,size,size), .5, requires_grad=True)
    with torch.no_grad():
        full_reference = case.render(g5,l5)[1]
        unit_error = (renderer.render(g5, torch.ones_like(local))[1]-full_reference).abs().max().item()
        assert unit_error < 2e-5
        identity = renderer.render(0*g,0*local)[0]
        assert torch.equal((identity*255).round().byte(),case.raw)
        # Nonconstant gates test the sampled training lattice against full rendering.
        probe = torch.linspace(0,1,size**2).reshape(1,1,size,size).expand_as(local)
        y,x = case.indices
        small = renderer.render(g,probe,True)[0]
        check = renderer.render(g,probe)[0][:,:,y,:][:,:,:,x]
        lattice_error = (small-check).abs().max().item()
        assert lattice_error < 1e-5
    optimizer = torch.optim.Adam([g,local],lr=.04)
    history = {}
    start = perf_counter()
    for step in range(221):
        image,_ = renderer.render(g,local,True)
        loss = (image[case.use]-case.small_target[case.use]).square().mean()
        if step%20 == 0:
            history[step] = loss.item()
        if step == 220:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            g.clamp_(0,1)
            local.clamp_(0,1)
    with torch.no_grad():
        image,pre = renderer.render(g,local)
        u8 = (image*255).round().byte()
        assert torch.equal(u8[~case.enabled],case.raw[~case.enabled])
        assert torch.isfinite(pre).all() and max(g.max(),local.max()) <= 1 and min(g.min(),local.min()) >= 0
        sq = ((u8[case.use].float()-case.target[case.use])/255).square()
        outside = torch.ones(case.raw.shape[-2:],dtype=torch.bool)
        outside[y[:,None],x[None,:]] = False
        metrics = dict(rmse=sq.mean().sqrt().item(), off_lattice_rmse=sq[:,:,outside].mean().sqrt().item(),
                       on_lattice_rmse=sq[:,:,~outside].mean().sqrt().item(),
                       saturation=(u8[case.use]==255).any(1).float().mean().item(),
                       overflow=(pre[case.use]>1+1e-6).any(1).float().mean().item(),
                       supported_rmse=sq[case.mask[case.use]>0].mean().sqrt().item())
        for i, frame in zip(case.ids,u8.permute(0,2,3,1).numpy()):
            Image.fromarray(frame).save(dest/f"{i:03d}.png")
        np.savez_compressed(dest/"multipliers.npz", ids=case.ids, global_scale=g.detach().numpy(),
                            local_scale=local.detach().numpy(), enabled=case.enabled.numpy(), knots=renderer.knots)
    files = {f.name:digest(f) for f in [dest/"multipliers.npz",*(dest/f"{i:03d}.png" for i in case.ids)]}
    write_json(marker,dict(scene=scene,size=size,anchor=case.ids[case.anchor],views=case.ids,
               active_views=int(case.enabled.sum()),seconds=perf_counter()-start,sources=sources,files=files,
               metrics=metrics,history=history,unit_gain_max_difference=unit_error,lattice_max_difference=lattice_error,
               torch=str(torch.__version__),device="cpu",threads=torch.get_num_threads()))
    print(scene,size,metrics,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("scene",type=int,choices=(63,83))
    parser.add_argument("--fit-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for size in SIZES:
        fit_one(args.root,args.scene,size)
    if not args.fit_only:
        run(args.root,args.scene,[f"oracle_{s}" for s in SIZES],"target-grid")
