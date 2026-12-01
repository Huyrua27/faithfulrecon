"""Train or run bounded global and local gain selection from neighbor observations."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from selective_data import Case, get_case
from field_predictor import CASES, SEED, digest


ARMS = ("selective", "no_neighbors", "constant")


class GainSelector(nn.Module):
    """Shared per-view network. Return one global multiplier and 25 spatial multipliers."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        if arm == "constant":
            self.fractions = nn.Parameter(torch.full((2,), float(torch.sigmoid(torch.tensor(-4.0)))))
            return
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(8, 16, 1), nn.ReLU(), nn.Conv2d(16, 16, 1), nn.ReLU()
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(45, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 24, 3, padding=1), nn.ReLU()
        )
        self.global_head = nn.Conv2d(24, 1, 1)
        self.local_head = nn.Conv2d(24, 1, 1)
        for layer in (self.global_head, self.local_head):
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, -4.0)

    def forward(self, case, order=None):
        """Pool verified neighbors symmetrically and keep the designated anchor identifiable."""
        view_count = len(case.ids)
        if self.arm == "constant":
            global_scale, local_scale = self.fractions.clamp(0, 1)
            return global_scale.expand(view_count, 1, 1, 1), local_scale.expand(view_count, 1, 5, 5)
        # Pair dimension is indexed by neighbor camera. Remove residual channels for the matched ablation.
        edges = case.edges
        residual = edges[:, :, :6]
        if self.arm == "no_neighbors":
            residual = torch.zeros_like(residual)
        mass = edges[:, :, 6:7]
        direct = residual[:, case.anchor, :3]
        direct_support = (mass[:, case.anchor] > 0).float()
        features = torch.cat((residual, mass.log1p() / 6, edges[:, :, 7:8]), 2)
        if order is not None:
            features = features[:, order]
            mass = mass[:, order]
        embedded = self.edge_encoder(features.flatten(0, 1)).reshape(view_count, -1, 16, 15, 20)
        total = mass.sum(1)
        weights = mass / total.clamp_min(1e-7)[:, None]
        mean = (embedded * weights).sum(1)
        variance = ((embedded - mean[:, None]).square() * weights).sum(1)
        count = (mass > 0).sum(1).float().log1p()
        hidden = self.encoder(
            torch.cat(
                (mean, variance, count, total.log1p() / 6, case.appearance, direct, direct_support), 1
            )
        )
        return (
            self.global_head(hidden.mean((2, 3), keepdim=True)).sigmoid(),
            self.local_head(F.adaptive_avg_pool2d(hidden, 5)).sigmoid(),
        )


def objective(d, g, l, clean):
    rgb, _ = d.render(g, l, small=True)
    err = (rgb - d.small_target)[d.use]
    luma = (err * err.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1)
    grad = (luma.diff(dim=1).abs().mean() + luma.diff(dim=2).abs().mean()) / 2
    ix = torch.linspace(0, len(d.fit) - 1, min(512, len(d.fit)), device=rgb.device).round().long()
    return (1 + 0.25 * clean) * err.abs().mean() + 0.10 * grad + 0.02 * d.pair_loss(g, l, d.fit[ix])


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(root, out=None):
    protocol = root / "outputs/selective_model/protocol.md"
    out = out or protocol.parent
    if any((out / f"{a}.pt").exists() for a in ARMS):
        raise FileExistsError("Choose a new --output directory to preserve the existing trained weights")
    out.mkdir(parents=True, exist_ok=True)
    if protocol.resolve() != (out / "protocol.md").resolve():
        shutil.copy2(protocol, out / "protocol.md")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainset = [(s, c, get_case(root, s, c, device)) for s in (2, 4, 13, 38) for c in CASES]
    val = {c: get_case(root, 24, c, device) for c in CASES}
    history = []
    runs = []
    for arm in ARMS:
        start = perf_counter()
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = GainSelector(arm).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        best = float("inf")
        selected = None
        for step in range(401):
            if step % 40 == 0:
                with torch.no_grad():
                    stats = {c: d.metrics(*model(d)) for c, d in val.items()}
                score = np.mean([x["rmse"] for x in stats.values()])
                clean = val["clean"]
                raw_sat = (clean.raw[clean.use] == 255).any(1).float().mean().item()
                ok = stats["clean"]["rmse"] <= 0.01 and stats["clean"]["saturation"] <= raw_sat + 0.005
                history.append(
                    dict(
                        arm=arm,
                        step=step,
                        score=score,
                        eligible=ok,
                        clean_saturation_increase=stats["clean"]["saturation"] - raw_sat,
                        **{c: x["rmse"] for c, x in stats.items()},
                    )
                )
                if ok and score < best:
                    best, selected = score, step
                    torch.save(
                        dict(arm=arm, step=step, state=model.state_dict(), raw_fallback=False),
                        out / f"{arm}.pt",
                    )
            if step == 400:
                break
            if step % len(trainset) == 0:
                order = rng.permutation(len(trainset))
            _, case, d = trainset[order[step % len(trainset)]]
            loss = objective(d, *model(d), case == "clean")
            if not loss.isfinite():
                raise ValueError("nonfinite objective")
            opt.zero_grad()
            loss.backward()
            opt.step()
            if arm == "constant":
                with torch.no_grad():
                    model.fractions.clamp_(0, 1)
        if selected is None:
            torch.save(
                dict(arm=arm, step=-1, state=model.state_dict(), raw_fallback=True), out / f"{arm}.pt"
            )
        runs.append(
            dict(
                arm=arm,
                selected=selected,
                parameters=sum(p.numel() for p in model.parameters()),
                seconds=perf_counter() - start,
                weights_sha256=digest(out / f"{arm}.pt"),
            )
        )
        print(runs[-1], flush=True)
    table(out / "validation.csv", history)
    (out / "training.json").write_text(
        json.dumps(
            dict(
                runs=runs,
                torch=str(torch.__version__),
                device=device,
                seed=SEED,
                updates=400,
                train=[2, 4, 13, 38],
                validation=24,
                sources={
                    n: digest(Path(__file__).with_name(n))
                    for n in ("selective_model.py", "selective_data.py", "selective_inputs.py")
                },
                protocol_sha256=digest(out / "protocol.md"),
            ),
            indent=2,
        )
    )


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = GainSelector(ck["arm"]).to(device)
    model.load_state_dict(ck["state"], strict=True)
    return model.eval(), ck["raw_fallback"]


@torch.no_grad()
def predict(path, weights, dest, device="cpu"):
    d = Case(path, device)
    model, fallback = load(weights, device)
    g, l = model(d)
    if fallback:
        g.zero_()
        l.zero_()
    output, value = d.render(g, l)
    im = (output * 255).round().byte()
    im[~d.enabled] = d.raw[~d.enabled]
    dest.mkdir(parents=True, exist_ok=True)
    for i, image in zip(d.ids, im.permute(0, 2, 3, 1).cpu().numpy()):
        Image.fromarray(image).save(dest / f"{i:03}.png")
    m = d.edges[:, :, 6:7]
    w = m / m.sum(1, keepdim=True).clamp_min(1e-7)
    residual = d.edges[:, :, :3]
    mu = (w * residual).sum(1, keepdim=True)
    np.savez_compressed(
        dest / "gates.npz",
        ids=d.ids,
        global_multiplier=g.cpu().numpy(),
        local_multiplier=l.cpu().numpy(),
        distinct_neighbors=(m > 0).sum(1).cpu().numpy(),
        residual_variance=(w * (residual - mu).square()).sum(1).cpu().numpy(),
        preclamp_overflow=(value > 1 + 1e-6).any(1).cpu().numpy(),
        saturation=(im == 255).any(1).cpu().numpy(),
    )
    (dest / "prediction.json").write_text(
        json.dumps(
            dict(
                inputs_sha256=digest(path),
                weights_sha256=digest(weights),
                anchor=d.ids[d.anchor],
                raw_fallback=fallback,
            ),
            indent=2,
        )
    )


@torch.no_grad()
def transfer(root):
    out = root / "outputs/selective_model"
    rows = []
    checks = []
    for arm in ARMS:
        model, fallback = load(out / f"{arm}.pt", "cpu")
        for s in (63, 83):
            for c in ("mixed", "clean", "exposure"):
                d = get_case(root, s, c, "cpu")
                g, l = model(d)
                reversed_order = list(reversed(range(len(d.ids))))
                a, b = model(d, reversed_order)
                diff = max((g - a).abs().max().item(), (l - b).abs().max().item())
                assert diff < 1e-5
                if fallback:
                    g.zero_()
                    l.zero_()
                rows.append(dict(arm=arm, scene=s, case=c, **d.metrics(g, l)))
                checks.append(
                    dict(
                        arm=arm,
                        scene=s,
                        case=c,
                        permutation_max_abs=diff,
                        global_mean=g[d.use].mean().item(),
                        local_mean=l[d.use].mean().item(),
                    )
                )
                if c == "mixed":
                    predict(
                        root / f"work/selective-inputs/scan{s}/mixed/inputs.npz",
                        out / f"{arm}.pt",
                        root / f"work/selective-exports/scan{s}/{arm}/predicted",
                    )
    table(out / "transfer.csv", rows)
    table(out / "gates.csv", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    training = sub.add_parser("train")
    training.add_argument("root", type=Path)
    training.add_argument("--output", type=Path, help="Directory for a fresh run")
    sub.add_parser("transfer").add_argument("root", type=Path)
    inf = sub.add_parser("predict")
    for key in ("inputs", "weights", "dest"):
        inf.add_argument(key, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.cmd == "train":
        train(args.root, args.output)
    elif args.cmd == "transfer":
        transfer(args.root)
    else:
        predict(args.inputs, args.weights, args.dest)
