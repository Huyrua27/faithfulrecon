"""Fit and export signed, support-weighted tone fields on a frozen selective predictor."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from field_predictor import CASES, SEED, digest, srgb
from selective_data import Case, bilinear, get_case
from selective_model import load, table


ARMS = ("tone_residual", "tone_no_color")
TRAIN = (2, 4, 13, 38)
TEST = (37, 40, 55, 65, 69, 97)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def base_for(root):
    weights = root / "outputs/selective_model/selective.pt"
    model, fallback = load(weights, "cpu")
    if fallback:
        raise ValueError("This experiment requires a fitted selective base")
    return model.requires_grad_(False), weights


def tone(source, log_gain, channel_dim=1):
    """Input is the displayable frozen linear image; zero gain is an exact identity."""
    peak = source.amax(dim=channel_dim, keepdim=True)
    delta = log_gain.expm1()
    return source * (1 + delta * (1 - peak) / (1 + peak * delta))


def feature_maps(d, global_scale, local_scale, order=None):
    edges = d.edges if order is None else d.edges[:, order]
    anchor_edge = d.edges[:, d.anchor]
    mass = edges[:, :, 6:7]
    total = mass.sum(1)
    weights = mass / total[:, None].clamp_min(1e-8)
    mean = (edges[:, :, :6] * weights).sum(1)
    var = ((edges[:, :, :3] - mean[:, None, :3]).square() * weights).sum(1)
    static = torch.cat((
        d.appearance, d.gain.expand(-1, -1, 15, 20), global_scale.expand(-1, -1, 15, 20),
        F.interpolate(local_scale, (15, 20), mode="bilinear", align_corners=True),
        (mass > 0).sum(1).float().log1p(), total.log1p() / 6, (anchor_edge[:, 6:7] > 0).float(),
    ), dim=1)
    colors = torch.cat((mean, var, anchor_edge[:, :3]), dim=1)
    return static, colors


class ToneHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.encoder = nn.Sequential(
            nn.Conv2d(27, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(5),
        )
        self.head = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, static, colors):
        if self.arm == "tone_no_color":
            colors = torch.zeros_like(colors)
        return math.log(2) * self.head(self.encoder(torch.cat((static, colors), dim=1))).tanh()


def support(d):
    return d.enabled[:, None, None, None] * d.support * (d.rgb.amax(1, keepdim=True) > 0.005)


class TrainingCase:
    """Cache fixed base values at exactly the original sampled pixels and matched coordinates."""
    @torch.no_grad()
    def __init__(self, d, base, full=False):
        g, l = base(d)
        self.features = feature_maps(d, g, l)
        sp = support(d)
        y, x = d.indices
        self.use, self.grid, self.target = d.use, d.small_grid, d.small_target
        self.base = d.render(g, l, small=True)[1].clamp(0, 1)
        self.support = sp[:, :, y, :][:, :, :, x]
        index = torch.linspace(0, max(0, len(d.fit)-1), min(512, len(d.fit))).round().long()
        pairs = d.fit[index]
        self.weight = pairs[:, 6]
        self.sides = []
        for side in (0, 1):
            i = pairs[:, side].long()
            uv = pairs[:, 2 + side * 2 : 4 + side * 2]
            local = bilinear(d.prior * l, i, uv) * bilinear(d.mask, i, uv)
            coeff = (local + (d.gain * g)[i, :, 0, 0]) * d.enabled[i, None]
            color = (bilinear(d.rgb, i, uv) * coeff.exp()).clamp(0, 1)
            self.sides.append((i, uv, color, bilinear(sp, i, uv)))
        if full:
            self.full_base = d.render(g, l)[1].clamp(0, 1)
            self.full_support, self.full_target = sp, d.target
            self.raw_sat = (d.raw[d.use] == 255).any(1).float().mean().item()

    def loss(self, model, clean):
        nodes = model(*self.features)
        s = F.grid_sample(nodes, self.grid, align_corners=True) * self.support
        err = (srgb(tone(self.base, s)) - self.target)[self.use]
        weights = err.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
        luma = (err * weights).sum(1)
        grad = (luma.diff(dim=1).abs().mean() + luma.diff(dim=2).abs().mean()) / 2
        colors = [srgb(tone(src, bilinear(nodes, i, uv) * sup))
                  for i, uv, src, sup in self.sides]
        rho = ((colors[0] - colors[1]).square() + 1e-6).sqrt() - 0.001
        pair = (rho.mean(1) * self.weight).sum() / self.weight.sum().clamp_min(1e-8)
        return (1 + 0.25 * clean) * err.abs().mean() + 0.10 * grad + 0.02 * pair

    @torch.no_grad()
    def validate(self, model):
        nodes = model(*self.features)
        im = render(self.full_base, self.full_support, nodes)[self.use]
        err = (im.float() - self.full_target[self.use].float()) / 255
        return err.square().mean().sqrt().item(), (im == 255).any(1).float().mean().item()


def render(base, gate, nodes):
    field = F.interpolate(nodes, size=base.shape[-2:], mode="bilinear", align_corners=True)
    return (255 * srgb(tone(base, gate * field))).round().byte()


def train(root, out):
    protocol = out / "protocol.md"
    if not protocol.exists() or any((out / f"{arm}.pt").exists() for arm in ARMS):
        raise ValueError("Expected a frozen protocol and a fresh output directory")
    base, weights = base_for(root)
    cases, val, sources = [], {}, {}
    for scene in (*TRAIN, 24):
        for case in CASES:
            print(f"loading {scene} {case}", flush=True)
            d = get_case(root, scene, case, "cpu")
            prepared = TrainingCase(d, base, full=(scene == 24))
            if scene == 24:
                val[case] = prepared
            else:
                cases.append((case, prepared))
            sources[f"scan{scene}/{case}"] = {
                "inputs": digest(root / f"work/selective-inputs/scan{scene}/{case}/inputs.npz"),
                "target": digest(root / f"work/field-observations/scan{scene}/{case}/targets.npz"),
            }
            del d
    rows, trained = [], []
    for arm in ARMS:
        start = perf_counter()
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = ToneHead(arm)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        best = math.inf
        selected = None
        for step in range(401):
            if step % 40 == 0:
                stats = {case: d.validate(model) for case, d in val.items()}
                score = np.mean([v[0] for v in stats.values()])
                sat = stats["clean"][1] - val["clean"].raw_sat
                ok = stats["clean"][0] <= 0.01 and sat <= 0.005
                rows.append(dict(arm=arm, step=step, score=score, eligible=ok,
                                 clean_saturation_increase=sat, **{k:v[0] for k,v in stats.items()}))
                if step == 0 or (ok and score < best):
                    if ok:
                        best, selected = score, step
                    torch.save(dict(arm=arm, step=step, eligible=ok, state=model.state_dict(),
                                    base_sha256=digest(weights)), out / f"{arm}.pt")
            if step == 400:
                break
            if step % len(cases) == 0:
                order = rng.permutation(len(cases))
            case, d = cases[order[step % len(cases)]]
            loss = d.loss(model, case == "clean")
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite preprocessing objective")
            opt.zero_grad()
            loss.backward()
            opt.step()
        trained.append(dict(arm=arm, selected=selected, best_score=best,
                            parameters=sum(p.numel() for p in model.parameters()),
                            seconds=perf_counter()-start, sha256=digest(out / f"{arm}.pt")))
        print(trained[-1], flush=True)
    table(out / "validation.csv", rows)
    write_json(out / "training.json", dict(seed=SEED, train=TRAIN, validation=24, updates=400,
               threads=torch.get_num_threads(), device="cpu", torch=str(torch.__version__), runs=trained,
               inputs=sources, selective_sha256=digest(weights), protocol_sha256=digest(protocol),
               source_hashes={name:digest(Path(__file__).with_name(name)) for name in (
                   "tone_residual.py", "selective_model.py", "selective_data.py", "field_predictor.py")}))
    shutil.copyfile(__file__, out / "training_source.py")


@torch.no_grad()
def export(root, out, scene):
    p = root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
    bundle_hash = digest(p)
    if bundle_hash != json.loads((p.parent / "provenance.json").read_text())["input_sha256"]:
        raise ValueError("Observation hash mismatch")
    base_model, weights = base_for(root)
    d = Case(p)
    g, l = base_model(d)
    rgb, unclamped = d.render(g, l)
    base = unclamped.clamp(0, 1)
    frozen = (rgb * 255).round().byte()
    if not torch.equal(frozen[~d.enabled], d.raw[~d.enabled]):
        raise ValueError("The fixed base changed a bypassed image")
    feat = feature_maps(d, g, l)
    reverse = feature_maps(d, g, l, list(reversed(range(len(d.ids)))))
    gate = support(d)
    results = {"raw":d.raw, "selective":frozen}
    nodes_out, checks = {}, {}
    for arm in ARMS:
        ck = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=True)
        if digest(weights) != ck["base_sha256"]:
            raise ValueError("The fitted correction head expects different base weights")
        head = ToneHead(arm).eval()
        head.load_state_dict(ck["state"])
        nodes = head(*feat)
        diff = (nodes - head(*reverse)).abs().max().item()
        corrected = render(base, gate, nodes)
        bypass = (gate == 0).expand_as(corrected)
        peak = (base.amax(1, keepdim=True) == 1).expand_as(corrected)
        if (not torch.equal(corrected[bypass], frozen[bypass])
                or not torch.equal(corrected[peak], frozen[peak]) or diff > 1e-5):
            raise ValueError("Failed unsupported/endpoint preservation or neighbor permutation")
        if not torch.equal(render(base, gate, torch.zeros_like(nodes)), frozen):
            raise ValueError("A zero residual must exactly reproduce all frozen uint8 pixels")
        results[arm], nodes_out[arm] = corrected, nodes.numpy()
        checks[arm] = dict(permutation_max_abs=diff, node_min=nodes.min().item(),
                           node_max=nodes.max().item(), bypass_exact=True, saturated_exact=True,
                           zero_is_frozen=True, step=ck["step"], weights_sha256=digest(out / f"{arm}.pt"))
    export_dir = root / f"work/tone-exports/scan{scene}"
    spec = {}
    for arm, images in results.items():
        dest = export_dir / arm / "predicted"
        dest.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for cam, rgb in zip(d.ids, images.permute(0, 2, 3, 1).numpy()):
            path = dest / f"{cam:03}.png"
            Image.fromarray(rgb).save(path)
            if not np.array_equal(np.asarray(Image.open(path)), rgb):
                raise IOError(f"PNG mismatch: {path}")
            hashes[path.name] = digest(path)
        spec[arm] = hashes
    np.savez_compressed(export_dir / "tone_nodes.npz", ids=d.ids, **nodes_out)
    audit = dict(scene=scene, cameras=d.ids, anchor=d.ids[d.anchor], input_sha256=bundle_hash,
                 base_sha256=digest(weights), checks=checks, images=spec)
    write_json(export_dir / "manifest.json", audit)
    print(f"scan{scene}: exported {len(spec)} × {len(d.ids)} RGB views", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["train", "export"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--scene", type=int, choices=TEST)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result_dir = args.root / "outputs/tone_residual"
    if args.cmd == "train":
        train(args.root, result_dir)
    elif args.scene is None:
        parser.error("--scene is required for export")
    else:
        export(args.root, result_dir, args.scene)
