"""Rectified DTU data, calibrated camera conventions, and deterministic perturbations."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import rq
from scipy.ndimage import map_coordinates


def digest(path):
    with Path(path).open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    @property
    def P(self):
        return self.K @ np.column_stack((self.R, self.t))

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, xyz):
        camera_xyz = xyz @ self.R.T + self.t
        uvw = camera_xyz @ self.K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return uvw[..., :2] / uvw[..., 2:], camera_xyz[..., 2]

    def backproject(self, uv, z):
        homogeneous = np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1)
        return ((homogeneous @ np.linalg.inv(self.K).T) * np.asarray(z)[..., None] - self.t) @ self.R

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        return Camera(transform @ self.K, self.R, self.t, width, height)


def camera_from_projection(projection, width, height, units_per_meter=1000):
    P = np.array(projection, dtype=np.float64, copy=True)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    K, R = rq(P[:, :3])
    signs = np.diag(np.where(np.diag(K) < 0, -1.0, 1.0))
    K, R = K @ signs, signs @ R
    t = np.linalg.solve(K, P[:, 3]) / units_per_meter
    return Camera(K / K[2, 2], R, t, width, height)


def sample(array, uv, order=1, outside=np.nan):
    coords = np.moveaxis(np.asarray(uv, dtype=np.float64), -1, 0)[::-1]
    coords = np.where(np.isfinite(coords), coords, -2)
    array = np.asarray(array, dtype=np.float64)
    if array.ndim == 2:
        return map_coordinates(array, coords, order=order, mode="constant", cval=outside)
    return np.stack([map_coordinates(x, coords, order=order, mode="constant", cval=outside)
                     for x in np.moveaxis(array, -1, 0)], axis=-1)


def pixels(height, width):
    y, x = np.indices((height, width), dtype=np.float64)
    return np.stack((x, y), axis=-1)


def inside(uv, width, height):
    return ((uv >= 0) & (uv <= [width - 1, height - 1])).all(axis=-1)


def srgb_to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def linear_to_u8(linear):
    rgb = np.clip(linear, 0, 1)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype(np.uint8)


def perturb(rgb, ev, wb):
    gain = (2.0 ** ev) * np.asarray(wb)
    linear = srgb_to_linear(rgb.astype(np.float64) / 255) * gain
    mask = (linear > 1).any(axis=-1)
    return (rgb.copy() if np.all(gain == 1) else linear_to_u8(linear)), mask


def perturbation(seed, scene, view, anchor, case, ev_limit, wb_limit, exposure_mode="symmetric"):
    rng = np.random.default_rng(np.random.SeedSequence([seed, scene, view]))
    upper = 0.0 if exposure_mode == "attenuation_only" else ev_limit
    ev = float(rng.uniform(-ev_limit, upper)) if case in {"E1", "E4"} else 0.0
    white = rng.uniform(-wb_limit, wb_limit, 3) if case in {"E2", "E4"} else np.zeros(3)
    white -= white.mean()
    return (0.0, np.ones(3)) if view == anchor else (ev, np.exp(white))


def select_light(view, anchor, canonical, case, assignments):
    if view == anchor or case not in {"E3", "E4"}:
        return canonical
    return assignments[str(view)]


class DTU:
    def __init__(self, root, scene, width):
        self.root = Path(root)
        self.scene = scene
        self.width = width
        self.sources = {}

    def source(self, relative):
        path = self.root / relative
        if relative not in self.sources:
            self.sources[relative] = digest(path)
        return path

    def image(self, view, light):
        image_path = self.source(f"Rectified/scan{self.scene}/rect_{view:03d}_{light}_r5000.png")
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
            height = round(self.width * rgb.height / rgb.width)
            stem = f"Calibration/cal18/pos_{view:03d}.txt"
            camera = camera_from_projection(np.loadtxt(self.source(stem)), *rgb.size)
            resized = rgb.resize((self.width, height), Image.Resampling.LANCZOS)
            return np.array(resized), camera.resized(self.width, height)

    def points(self):
        from plyfile import PlyData
        table = PlyData.read(self.source(f"Points/stl/stl{self.scene:03d}_total.ply"))["vertex"]
        return np.column_stack([table[axis] for axis in "xyz"]).astype(np.float64) / 1000

    def observation_mask(self):
        from scipy.io import loadmat
        return loadmat(self.source(f"ObsMask/ObsMask{self.scene}_10.mat"))


def fingerprint(*arrays):
    hasher = sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        hasher.update(str((a.dtype.str, a.shape)).encode())
        hasher.update(a.tobytes())
    return hasher.hexdigest()
