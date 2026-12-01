"""Train and run a scene-shared predictor for bounded local photometric correction."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


BOUND = math.log(2)
CASES = ("mixed", "swapped", "clean", "exposure")
SEED = 131


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def channels_first(x):
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def srgb(linear):
    x = linear.clamp(0, 1)
    return torch.where(x <= .0031308, 12.92*x, 1.055*x.clamp_min(.0031308).pow(1/2.4)-.055)


def linear(rgb):
    return torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))


class FieldPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(19, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((5, 5)))
        self.head = nn.Conv2d(24, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, prior, enabled):
        adjustment = BOUND * self.head(self.encoder(features)).tanh()
        return (prior + adjustment).clamp(-BOUND, BOUND) * enabled[:, None, None, None]


class Observation:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.features = channels_first(z["features"])
            self.prior = channels_first(z["prior"])
            self.gain = torch.from_numpy(z["global_gain"])
            self.raw = channels_first(z["raw"])
            self.ids = z["view_ids"].tolist()
            self.anchor = int(z["anchor_index"])
            self.enabled = torch.from_numpy(z["supported"]).clone()
            self.enabled[self.anchor] = False
            self.gain = self.gain * self.enabled[:, None]
            self.pair_ids = torch.from_numpy(z["pair_ids"].astype(np.int64))
            self.pair_uv = torch.from_numpy(z["pair_uv"])
        n=len(self.ids)
        if self.features.shape != (n,19,15,20) or self.prior.shape != (n,3,5,5):
            raise ValueError("Unexpected observation dimensions")
        if self.raw.dtype != torch.uint8 or not all(t.isfinite().all() for t in
                (self.features, self.prior, self.gain, self.pair_uv)):
            raise ValueError("Invalid observation values")

    def field(self, model):
        return model(self.features, self.prior, self.enabled)

    def render(self, field):
        dense = F.interpolate(field, size=self.raw.shape[-2:], mode="bilinear", align_corners=True)
        corrected = linear(self.raw.float()/255) * (self.gain[:,:,None,None] + dense).exp()
        return (srgb(corrected)*255).round().byte(), (corrected > 1+1e-6).any(1)


def bilinear(values, view, uv):
    # All points have their own view index. Coordinates span first to last pixel center.
    h,w = values.shape[-2:]
    xy = uv.clamp(0,1)*torch.tensor([w-1,h-1])
    x,y = xy.floor().long().T
    dx,dy = (xy-xy.floor()).T[:,:,None]
    ix,iy = (x+1).clamp_max(w-1),(y+1).clamp_max(h-1)
    return ((1-dy)*((1-dx)*values[view,:,y,x]+dx*values[view,:,y,ix])
            +dy*((1-dx)*values[view,:,iy,x]+dx*values[view,:,iy,ix]))


class TrainingCase:
    def __init__(self, directory):
        manifest = json.loads((directory/"manifest.json").read_text())
        for stem, key in (("inputs","input_sha256"),("targets","target_sha256")):
            assert digest(directory/(stem+".npz")) == manifest[key]
        self.obs = Observation(directory/"inputs.npz")
        with np.load(directory/"targets.npz") as z:
            self.target = channels_first(z["canonical"])
        assert self.target.shape == self.obs.raw.shape
        self.use = torch.arange(len(self.obs.ids)) != self.obs.anchor
        full = linear(self.obs.raw.float()/255)
        h,w = full.shape[-2:]
        yy = torch.linspace(0,h-1,h//4).round().long()
        xx = torch.linspace(0,w-1,w//4).round().long()
        self.raw_small = full[:,:,yy,:][:,:,:,xx].contiguous()
        self.target_small = self.target[:,:,yy,:][:,:,:,xx].float()/255
        gy,gx = torch.meshgrid(2*yy.float()/(h-1)-1,2*xx.float()/(w-1)-1,indexing="ij")
        self.grid = torch.stack((gx,gy),-1).expand(len(self.obs.ids),-1,-1,-1)
        count = len(self.obs.pair_ids)
        idx = torch.linspace(0,count-1,min(512,count)).round().long() if count else torch.empty(0,dtype=torch.long)
        self.views = self.obs.pair_ids[idx]
        self.coords = self.obs.pair_uv[idx]
        self.pair_color = [bilinear(full,self.views[:,side],self.coords[:,2*side:2*side+2]) for side in (0,1)]

    def loss(self, model):
        obs = self.obs
        field = obs.field(model)
        sampled = F.grid_sample(field,self.grid,mode="bilinear",align_corners=True)
        pred = srgb(self.raw_small*(sampled+obs.gain[:,:,None,None]).exp())
        err = (pred-self.target_small)[self.use]
        objective = err.abs().mean()
        luma = (err*err.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1)
        detail = (luma.diff(dim=1).abs().mean()+luma.diff(dim=2).abs().mean())/2
        objective = objective+.10*detail+.002*(field-obs.prior).square().mean()
        if len(self.coords):
            adjusted=[]
            for side in (0,1):
                v = self.views[:,side]
                g = obs.gain[v]+bilinear(field,v,self.coords[:,2*side:2*side+2])
                adjusted.append(srgb(self.pair_color[side]*g.exp()))
            weight=self.coords[:,4]
            difference=(adjusted[0]-adjusted[1]).abs().mean(1)
            objective = objective+.02*(weight*difference).sum()/weight.sum().clamp_min(1e-8)
        return objective

    @torch.no_grad()
    def rmse(self, model):
        pred,_=self.obs.render(self.obs.field(model))
        return ((pred[self.use].float()-self.target[self.use].float()).square().mean().sqrt()/255).item()


def train(root):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SEED)
    data = root/"work/field-observations"
    out = root/"outputs/teammate_extension/prototype"
    out.mkdir(exist_ok=True,parents=True)
    start = perf_counter()
    train_ids = [2,4,13,38]
    training = [TrainingCase(data/f"scan{s}"/c) for s in train_ids for c in CASES]
    validation = [TrainingCase(data/"scan24"/c) for c in CASES]
    network = FieldPredictor()
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    best, history, last_loss = float("inf"), [], None
    for step in range(401):
        if step % 40 == 0:
            network.eval()
            scores = [x.rmse(network) for x in validation]
            score = float(np.mean(scores))
            history.append(dict(step=step, mean_rmse=score, last_loss=last_loss, **dict(zip(CASES,scores))))
            if score < best:
                best = score
                torch.save(dict(state_dict=network.state_dict(),step=step,validation_rmse=score,
                                architecture="shared_cnn_19_24_24_3_grid5", seed=SEED),out/"checkpoint.pt")
            print(f"Validation at {step}: {score:.6f}",flush=True)
        if step==400:
            break
        if step % len(training)==0:
            order=rng.permutation(len(training))
        network.train()
        optimizer.zero_grad(set_to_none=True)
        loss=training[order[step%len(training)]].loss(network)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        last_loss=loss.item()
    with (out/"validation.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=history[0]);writer.writeheader();writer.writerows(history)
    best_model=torch.load(out/"checkpoint.pt",map_location="cpu",weights_only=True)
    description=dict(training=train_ids,validation=24,cases=CASES,selection="equal-case non-anchor full-resolution uint8 sRGB RMSE",
        seed=SEED,updates=400,optimizer="Adam, lr .001, default betas and eps",model_parameters=sum(p.numel() for p in network.parameters()),
        training_objective="mean non-anchor sRGB L1 + .10 luma gradient L1 + .02 confidence-weighted correspondence L1 + .002 residual-field mean square",
        training_raster="endpoint-aligned nearest integer 60 by 80 subsample; up to 512 verified correspondences per case",
        selected_step=best_model["step"],best_validation_rmse=best,elapsed_seconds=perf_counter()-start,
        clock_scope="load, fit and validation, excluding frozen matching",torch_version=str(torch.__version__),
        execution_device="cpu",threads=torch.get_num_threads(),source_sha256=digest(__file__),checkpoint_sha256=digest(out/"checkpoint.pt"),
        data_manifests={f"scan{s}/{c}":digest(data/f"scan{s}"/c/"manifest.json") for s in train_ids+[24] for c in CASES})
    (out/"training.json").write_text(json.dumps(description,indent=2))


def load_model(weights):
    model=FieldPredictor()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["state_dict"],strict=True)
    return model.eval()


@torch.no_grad()
def predict(inputs, weights, out):
    obs=Observation(inputs)
    field=obs.field(load_model(weights))
    rgb,clipped=obs.render(field)
    assert torch.equal(rgb[obs.anchor],obs.raw[obs.anchor])
    out.mkdir(parents=True,exist_ok=True)
    for i,im in zip(obs.ids,rgb.permute(0,2,3,1).numpy(),strict=True):
        Image.fromarray(im).save(out/f"{i:03}.png")
    np.savez_compressed(out/"fields.npz",view_ids=obs.ids,global_gain=obs.gain.numpy(),
                        local_log_gain=field.permute(0,2,3,1).numpy(),clipped=clipped.numpy())
    (out/"prediction.json").write_text(json.dumps(dict(input_sha256=digest(inputs),weights_sha256=digest(weights),
                    views=obs.ids,anchor=obs.ids[obs.anchor],anchor_exact=True),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("train").add_argument("root",type=Path)
    infer=sub.add_parser("predict")
    for key in ("inputs","weights","out"):
        infer.add_argument(key,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.command=="train":
        train(args.root)
    else:
        predict(args.inputs,args.weights,args.out)
