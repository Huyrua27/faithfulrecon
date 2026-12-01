"""Frozen matcher adapters and correspondence verification in integer-center pixels."""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from data import digest, fingerprint, inside, pixels, sample


@dataclass(frozen=True)
class Matches:
    i: int
    j: int
    uv: np.ndarray
    target: np.ndarray
    weight: np.ndarray


def normalized_to_pixels(uv, width, height):
    return (np.asarray(uv, dtype=np.float64) + 1) * [width / 2, height / 2] - 0.5


def grid_at(uv, field, image_shape):
    h, w = image_shape
    mh, mw = field.shape[:2]
    native = (uv + 0.5) * [mw / w, mh / h] - 0.5
    native = np.clip(native, [0, 0], [mw - 1, mh - 1])
    return sample(field, native)


class FrozenMatcher:
    def __init__(self, name, weights=None):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("The pilot's RoMa adapters require CUDA.")
        self.torch = torch
        self.name = name
        if name == "romav2":
            from romav2 import RoMaV2
            self.model = RoMaV2(RoMaV2.Cfg(setting="turbo", compile=False)).eval()
            checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "romav2.0.1.pt"
            self.metadata = {"package": version(name), "setting": "turbo",
                             "checkpoint_sha256": digest(checkpoint),
                             "dinov3_revision": "adc254450203739c8149213a7a69d8d905b4fcfa"}
        elif name == "romatch":
            from romatch import roma_outdoor
            paths = [Path(weights) / x for x in ("roma_outdoor.pth", "dinov2_vitl14_pretrain.pth")]
            model, descriptor = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
            self.model = roma_outdoor("cuda", weights=model, dinov2_weights=descriptor, coarse_res=336,
                                      symmetric=False, upsample_preds=False, use_custom_corr=False).eval()
            self.metadata = {"package": version(name), "coarse_resolution": 336, "upsample": False,
                             "checkpoint_sha256": {p.name: digest(p) for p in paths}}
        else:
            raise ValueError(f"Unknown matcher {name}")
        self.model.requires_grad_(False)
        self.metadata.update(name=name, torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name())

    def direction(self, source, target):
        a, b = Image.fromarray(source), Image.fromarray(target)
        with self.torch.inference_mode():
            if self.name == "romav2":
                predictions = self.model.match(a, b)
                return {key.removesuffix("_AB"): predictions[key][0].detach().cpu().numpy()
                        for key in ("warp_AB", "overlap_AB", "confidence_AB", "precision_AB")}
            warp, certainty = self.model.match(a, b, device="cuda")
            return {"warp": warp[0, ..., 2:].cpu().numpy(), "overlap": certainty[0].cpu().numpy()}

    def pair(self, source, target, cache):
        import json
        metadata = json.dumps(self.metadata, sort_keys=True)
        key = fingerprint(source, target, np.frombuffer(metadata.encode(), dtype=np.uint8))
        path = Path(cache) / f"{key}.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fields = {}
            for direction, (a, b) in {"ab": (source, target), "ba": (target, source)}.items():
                fields.update({f"{direction}_{k}": v for k, v in self.direction(a, b).items()})
            partial = path.with_suffix(".part")
            with partial.open("wb") as stream:
                np.savez_compressed(stream, metadata=metadata, **fields)
            partial.replace(path)
        with np.load(path) as archive:
            return {k: archive[k] for k in archive.files if k != "metadata"}, key


def epipolar_error(a, b, uv, target):
    r = b.R @ a.R.T
    t = b.t - r @ a.t
    if np.linalg.norm(t) < 1e-9:
        return np.zeros(len(uv))
    x, y, z = t
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    f = np.linalg.inv(b.K).T @ skew @ r @ np.linalg.inv(a.K)
    p = np.column_stack((uv, np.ones(len(uv))))
    q = np.column_stack((target, np.ones(len(uv))))
    lp, lq = q @ f, p @ f.T
    scale = np.sqrt(np.sum(lp[:, :2] ** 2 + lq[:, :2] ** 2, axis=1))
    return np.abs(np.sum(q * lq, axis=1)) / np.maximum(scale, 1e-12)


def verify(i, j, a, b, fields, stride, confidence_min, fb_limit, epipolar_limit, source_points=None):
    uv = (pixels(a.height, a.width)[::stride, ::stride].reshape(-1, 2)
          if source_points is None else source_points)
    target = normalized_to_pixels(grid_at(uv, fields["ab_warp"], (a.height, a.width)),
                                  b.width, b.height)
    round_trip = normalized_to_pixels(grid_at(target, fields["ba_warp"], (b.height, b.width)),
                                      a.width, a.height)
    c1 = grid_at(uv, fields["ab_overlap"].squeeze(-1) if fields["ab_overlap"].ndim == 3
                 else fields["ab_overlap"], (a.height, a.width))
    c2 = grid_at(target, fields["ba_overlap"].squeeze(-1) if fields["ba_overlap"].ndim == 3
                 else fields["ba_overlap"], (b.height, b.width))
    conf = np.sqrt(np.maximum(c1 * c2, 0))
    fb = np.linalg.norm(round_trip - uv, axis=1)
    epi = epipolar_error(a, b, uv, target)
    valid = inside(target, b.width, b.height) & (fb <= fb_limit) & (epi <= epipolar_limit)
    accepted = valid & (conf >= confidence_min)
    score = conf * np.exp(-0.5 * ((fb / fb_limit) ** 2 + (epi / epipolar_limit) ** 2))
    return (Matches(i, j, uv[accepted], target[accepted], score[accepted]),
            {"uv": uv, "target": target, "conf": conf, "fb": fb, "epi": epi,
             "valid": valid, "accepted": accepted})


def fit_samples(edge, images, clipping):
    a = sample(images[edge.i], edge.uv)
    b = sample(images[edge.j], edge.target)
    a_clipped = sample(clipping[edge.i], edge.uv, outside=1) > 1e-6
    b_clipped = sample(clipping[edge.j], edge.target, outside=1) > 1e-6
    gradients = np.linalg.norm(np.gradient(gaussian_filter(images[edge.i].mean(axis=2), 1)), axis=0)
    texture = np.clip(sample(gradients, edge.uv) / 0.015, 0.2, 1)
    usable = (~a_clipped & ~b_clipped & (np.min(np.minimum(a, b), axis=1) > 0.005)
              & (np.max(np.maximum(a, b), axis=1) < 0.955) & (edge.weight > 0))
    return a[usable], b[usable], (edge.weight * texture)[usable], usable


def sift_edges(images, cameras, epipolar_limit=1.5):
    detector = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features = {}
    for i, image in images.items():
        keypoints, descriptors = detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        features[i] = (np.array([p.pt for p in keypoints], dtype=float).reshape(-1, 2), descriptors)
    from itertools import combinations
    result, links = [], {}
    for i, j in combinations(sorted(images), 2):
        a, da = features[i]
        b, db = features[j]
        if da is None or db is None or min(len(da), len(db)) < 2:
            continue
        reverse = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(db, da, k=2)
                   if m.distance < 0.78 * n.distance}
        ij = np.array([(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(da, db, k=2)
                       if m.distance < 0.78 * n.distance and reverse.get(m.trainIdx) == m.queryIdx],
                      dtype=int).reshape(-1, 2)
        uv, target = a[ij[:, 0]], b[ij[:, 1]]
        keep = epipolar_error(cameras[i], cameras[j], uv, target) <= epipolar_limit
        links[i, j] = dict(ij[keep])
        result.append(Matches(i, j, uv[keep], target[keep], np.ones(keep.sum())))
    return result, links, {i: v[0] for i, v in features.items()}
