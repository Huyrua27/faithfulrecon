"""Secondary image-only comparison of aligned and shuffled two-plane luminance guides."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

from tone_residual import (
    ARMS as PRIMARY, CASES, SEED, TRAIN, TEST, Case, TrainingCase, ToneHead,
    base_for, bilinear, digest, feature_maps, get_case, np, srgb, support, table,
    tone, torch, F, nn, Image, write_json,
)

ARMS = ("guide_aligned", "guide_shuffled")


def guides(raw):
    colors = raw.float() / 255
    coeff = colors.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
    aligned = (colors * coeff).sum(1, keepdim=True)
    shuffled = torch.empty_like(aligned)
    for i, source in enumerate(raw.permute(0, 2, 3, 1).numpy()):
        seed = int.from_bytes(hashlib.sha256(source.tobytes(order="C")).digest()[:8], "little")
        permutation = np.random.Generator(np.random.PCG64(seed)).permutation(source.shape[0]*source.shape[1])
        shuffled[i] = aligned[i].reshape(-1)[permutation].reshape_as(aligned[i])
    return dict(guide_aligned=aligned, guide_shuffled=shuffled)


class TwoPlanes(ToneHead):
    def __init__(self):
        super().__init__(PRIMARY[0])
        self.head = nn.Conv2d(24, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)


def blend(planes, guide):
    first, second = planes.split(1, dim=1)
    return torch.lerp(first, second, guide)


def corrected(base, gate, nodes, guide):
    planes = F.interpolate(nodes, size=base.shape[-2:], mode="bilinear", align_corners=True)
    return (255 * srgb(tone(base, gate * blend(planes, guide)))).round().byte()


class GuidedCase(TrainingCase):
    @torch.no_grad()
    def __init__(self, d, base, full=False):
        super().__init__(d, base, full)
        self.guides = {}
        y, x = d.indices
        for arm, guide in guides(d.raw).items():
            self.guides[arm] = (
                guide[:, :, y, :][:, :, :, x],
                [bilinear(guide, i, uv) for i, uv, _, _ in self.sides],
                guide if full else None,
            )

    def loss(self, model, arm, clean):
        nodes = model(*self.features)
        guide, pair_guides, _ = self.guides[arm]
        planes = F.grid_sample(nodes, self.grid, align_corners=True)
        e = (srgb(tone(self.base, self.support * blend(planes, guide))) - self.target)[self.use]
        luma = (e * e.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]).sum(1)
        grad = (luma.diff(dim=1).abs().mean() + luma.diff(dim=2).abs().mean()) / 2
        colors = [
            srgb(tone(src, sup * blend(bilinear(nodes, i, uv), t)))
            for (i, uv, src, sup), t in zip(self.sides, pair_guides, strict=True)
        ]
        rho = ((colors[0]-colors[1]).square() + 1e-6).sqrt() - 0.001
        pair = (rho.mean(1) * self.weight).sum() / self.weight.sum().clamp_min(1e-8)
        return (1 + 0.25 * clean) * e.abs().mean() + 0.1 * grad + 0.02 * pair

    @torch.no_grad()
    def validate(self, model, arm):
        im = corrected(self.full_base, self.full_support, model(*self.features), self.guides[arm][2])[self.use]
        err = (im.float()-self.full_target[self.use].float())/255
        return err.square().mean().sqrt().item(), (im==255).any(1).float().mean().item()


def train(root, out):
    if not (out/"protocol.md").is_file() or any((out/f"{arm}.pt").exists() for arm in ARMS):
        raise ValueError("Expected frozen protocol in a fresh result directory")
    base, weights = base_for(root)
    cases, val = [], {}
    for scene in (*TRAIN, 24):
        for case in CASES:
            d = GuidedCase(get_case(root, scene, case, "cpu"), base, full=scene==24)
            if scene == 24:
                val[case] = d
            else:
                cases.append((case, d))
    rows, runs = [], []
    for arm in ARMS:
        start = perf_counter()
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        model = TwoPlanes()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        selected, best = None, math.inf
        for step in range(401):
            if step%40 == 0:
                stats = {k:d.validate(model, arm) for k,d in val.items()}
                score = np.mean([v[0] for v in stats.values()])
                sat = stats["clean"][1] - val["clean"].raw_sat
                ok = stats["clean"][0] <= 0.01 and sat <= 0.005
                rows.append(dict(arm=arm, step=step, score=score, eligible=ok,
                                 clean_saturation_increase=sat, **{k:v[0] for k,v in stats.items()}))
                if step == 0 or (ok and score < best):
                    if ok:
                        selected, best = step, score
                    torch.save(dict(arm=arm, step=step, eligible=ok, state=model.state_dict(),
                                    base_sha256=digest(weights)), out/f"{arm}.pt")
            if step == 400:
                break
            if step % len(cases)==0:
                order = rng.permutation(len(cases))
            case, d = cases[order[step%len(cases)]]
            loss = d.loss(model, arm, case=="clean")
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite preprocessing objective")
            opt.zero_grad()
            loss.backward()
            opt.step()
        runs.append(dict(arm=arm, selected=selected, best_score=best,
                         parameters=sum(p.numel() for p in model.parameters()),
                         seconds=perf_counter()-start, sha256=digest(out/f"{arm}.pt")))
        print(runs[-1], flush=True)
    table(out/"validation.csv", rows)
    write_json(out/"training.json", dict(seed=SEED, train=TRAIN, validation=24, updates=400,
               device="cpu", threads=torch.get_num_threads(), torch=str(torch.__version__), runs=runs,
               base_sha256=digest(weights), protocol_sha256=digest(out/"protocol.md"),
               primary_training_manifest_sha256=digest(root/"outputs/tone_residual/training.json"),
               sources={p:digest(Path(__file__).with_name(p)) for p in (
                   "tone_guides.py", "tone_residual.py", "selective_model.py", "selective_data.py", "field_predictor.py")}))
    shutil.copy2(__file__, out/"training_source.py")


@torch.no_grad()
def export(root, out, scene):
    p = root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
    bundle_hash = digest(p)
    if bundle_hash != json.loads((p.parent/"provenance.json").read_text())["input_sha256"]:
        raise ValueError("Observation hash mismatch")
    base_model, weights = base_for(root)
    d = Case(p)
    g,l = base_model(d)
    rgb, source = d.render(g,l)
    base, frozen, gate = source.clamp(0,1), (rgb*255).round().byte(), support(d)
    ft = feature_maps(d,g,l)
    values = guides(d.raw)
    if not torch.equal(values[ARMS[0]].flatten(1).sort().values, values[ARMS[1]].flatten(1).sort().values):
        raise ValueError("Shuffled guide must preserve each view's complete luma histogram")
    target = root/f"work/tone-guide-exports/scan{scene}"
    images, checks, fields = {}, {}, {}
    for arm in ARMS:
        ck = torch.load(out/f"{arm}.pt", map_location="cpu", weights_only=True)
        if ck["base_sha256"] != digest(weights):
            raise ValueError("Unexpected selective checkpoint")
        head = TwoPlanes().eval()
        head.load_state_dict(ck["state"])
        nodes = head(*ft)
        guide = values[arm]
        result = corrected(base,gate,nodes,guide)
        noop = ((gate==0) | (base.amax(1,keepdim=True)==1)).expand_as(result)
        if not torch.equal(result[noop], frozen[noop]) or not torch.equal(
                corrected(base,gate,torch.zeros_like(nodes),guide),frozen):
            raise ValueError("Failed endpoint, support or zero-head preservation")
        checks[arm] = dict(step=ck["step"], weights_sha256=digest(out/f"{arm}.pt"),
                           guide_sha256=hashlib.sha256(guide.numpy().tobytes()).hexdigest(),
                           mean_abs_node_plane_difference=(nodes[:,0]-nodes[:,1]).abs().mean().item(),
                           support_and_endpoints_exact=True, zero_is_frozen=True)
        fields[arm] = nodes.numpy()
        dest = target/arm/"predicted"
        dest.mkdir(parents=True, exist_ok=True)
        images[arm] = {}
        for cam, array in zip(d.ids, result.permute(0,2,3,1).numpy()):
            path = dest/f"{cam:03}.png"
            Image.fromarray(array).save(path)
            with Image.open(path) as saved:
                if not np.array_equal(array, np.asarray(saved)):
                    raise IOError(f"PNG mismatch at {path}")
            images[arm][path.name] = digest(path)
    np.savez_compressed(target/"nodes.npz", ids=d.ids, **fields)
    write_json(target/"manifest.json", dict(scene=scene, cameras=d.ids, anchor=d.ids[d.anchor],
               input_sha256=bundle_hash, base_sha256=digest(weights), images=images, checks=checks))
    print(f"scan{scene}: both guided branches exported", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["train", "export"])
    p.add_argument("root", type=Path)
    p.add_argument("--scenes", type=int, nargs="+", choices=TEST)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result = a.root/"outputs/tone_guides"
    if a.cmd == "train":
        train(a.root,result)
    elif not a.scenes:
        p.error("--scenes required for export")
    else:
        for scene in a.scenes:
            export(a.root,result,scene)
