"""Training-only GC-ILA adaptation for the physical-lighting comparison."""
import json
from pathlib import Path

import numpy as np
import torch
from fused_ssim import FusedSSIMMap


def weighted_loss(pred, gt, weight, denominator):
    l1 = ((pred - gt).abs().mean(0) * weight).sum() / denominator
    ss = FusedSSIMMap.apply(.01**2, .03**2, pred[None].contiguous(), gt[None].contiguous(), "same", True)
    return l1, (ss[0].mean(0) * weight).sum() / denominator


class Alignment:
    def __init__(self, masks, mode):
        if mode not in ("gc_mixed", "gc_clean", "gc_literal", "sat_only"):
            raise ValueError(mode)
        self.mode = mode
        self.masks = masks
        self.targets = {}
        self.index = {}
        self.history = {}
        self.count = {}
        self.slopes = self.biases = None

    def add_camera(self, name, gt):
        mask = torch.as_tensor(self.masks[name], device=gt.device, dtype=torch.bool)
        if mask.shape != gt.shape[1:]:
            raise ValueError("Training object mask shape differs from camera raster")
        proxy = (gt < .99).any(0)
        support = proxy if self.mode == "gc_literal" else (proxy & mask)
        w = (support & (gt > .02) & (gt < .98)).float()
        n = w.sum((1,2))
        y = gt.clamp_min(.001).log()
        ym = (w*y).sum((1,2)) / n.clamp_min(1)
        loss_weight = (~((gt >= .98).any(0) & mask)).float()
        self.targets[name] = (support, w, n.clamp_min(1), bool((n>64).all()), ym,
                              y-ym[:,None,None], loss_weight, loss_weight.sum().clamp_min(1))
        self.index[name] = len(self.index)
        self.count[name] = 0
        if self.slopes is None:
            self.slopes = torch.ones((len(self.masks),3),device=gt.device)
            self.biases = torch.zeros_like(self.slopes)

    def transform(self, name, image, gt):
        if name not in self.index:
            self.add_camera(name, gt)
        self.count[name] += 1
        if self.mode == "sat_only":
            return image
        support,w,n,eligible,ym,yc,_,_ = self.targets[name]
        x = image.clamp_min(.001).log()
        i = self.index[name]
        with torch.no_grad():
            if eligible:
                xm = (w*x).sum((1,2))/n
                xc = x-xm[:,None,None]
                cov = (w*xc*yc).sum((1,2))/n
                var = (w*xc.square()).sum((1,2))/n
                a = ((cov+.001)/(var+.001)).clamp(.5,2.)
                b = ym-a*xm
                self.slopes[i] = .8*self.slopes[i]+.2*a
                self.biases[i] = .8*self.biases[i]+.2*b
            seen = len(self.index)
            if seen>1:
                slopes, biases = self.slopes[:seen], self.biases[:seen]
                slopes.div_(slopes.log().mean(0).exp())
                biases.sub_(biases.mean(0))
        return torch.where(support, (self.slopes[i,:,None,None]*x + self.biases[i,:,None,None]).exp(), image)

    def losses(self, camera, image, gt, iteration):
        name = int(Path(camera.image_name).stem)
        pred = self.transform(name,image,gt)
        if iteration in (12,500,1500,6000):
            self.history[iteration] = {
                str(v): dict(a=self.slopes[i].tolist(), b=self.biases[i].tolist()) for v,i in self.index.items()}
        return weighted_loss(pred,gt,*self.targets[name][-2:])

    def save(self, destination):
        coverage = {str(v): dict(steps=self.count[v],eligible=self.targets[v][3],
                         fit_pixels=self.targets[v][2].tolist(),loss_pixels=int(self.targets[v][-1].item()),
                         object_pixels=int(np.count_nonzero(self.masks[v]))) for v in self.index}
        record = dict(mode=self.mode,views=coverage,coefficients=self.history)
        (Path(destination)/"alignment.json").write_text(json.dumps(record,indent=2,allow_nan=False))


def from_archive(path, mode):
    with np.load(path, allow_pickle=False) as f:
        masks = {int(k):f[k] for k in f.files}
    return Alignment(masks, mode)
