"""Adapter for pinned Graphdeco upstream 3DGS, with separate evaluation renders."""

import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from data import Camera, inside, pixels, sample


REVISION = "54c035f7834b564019656c3e3fcc3646292f727d"
SUBMODULES = {
    "submodules/diff-gaussian-rasterization": "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0",
    "submodules/diff-gaussian-rasterization/third_party/glm": "5c46b9c07008ae65cb81ab79cd677ecc1934b903",
    "submodules/simple-knn": "86710c2d4b46680c02301765dd79e465819c8f19",
    "submodules/fused-ssim": "1272e21a282342e89537159e4bad508b19b34157",
}


def renderer_version(repo):
    actual = {}
    for sub, expected in {".": REVISION, **SUBMODULES}.items():
        path = Path(repo) / sub
        revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                           text=True).strip()
        if revision != expected:
            raise ValueError(f"{sub} is at {revision}, expected {expected}")
        diff = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain",
                                        "--untracked-files=no", "--ignore-submodules=all"], text=True)
        if diff:
            raise ValueError(f"{sub} has tracked source changes")
        actual[sub] = revision
    return actual


def center_image(image, camera):
    """Resample to the centered, zero-skew pinhole model used by upstream 3DGS."""
    K = camera.K.copy()
    K[0, 2], K[1, 2] = (camera.width - 1) / 2, (camera.height - 1) / 2
    K[0, 1] = 0.0
    grid = pixels(camera.height, camera.width)
    transform = camera.K @ np.linalg.inv(K)
    source = grid @ transform[:2, :2].T + transform[:2, 2]
    valid = inside(source, camera.width, camera.height) | (
        (source >= -1e-9) & (source <= [camera.width-1+1e-9, camera.height-1+1e-9])).all(axis=-1)
    source = np.clip(source, [0, 0], [camera.width-1, camera.height-1])
    result = np.rint(sample(image, source)).astype(np.uint8)
    return result, Camera(K, camera.R, camera.t, camera.width, camera.height), valid


def export_colmap(directory, images, cameras, xyz):
    """Export training cameras and shared, fixed-color sparse point cloud; omit held-out photos."""
    from plyfile import PlyData, PlyElement
    directory = Path(directory)
    images_dir, sparse_dir = directory / "images", directory / "sparse" / "0"
    images_dir.mkdir(parents=True)
    sparse_dir.mkdir(parents=True)
    lines, poses = [], []
    for i in sorted(images):
        path = f"{i:03d}.png"
        image, cam, _ = center_image(images[i], cameras[i])
        Image.fromarray(image).save(images_dir / path)
        fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
        lines.append(f"{i} PINHOLE {cam.width} {cam.height} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}")
        x, y, z, w = Rotation.from_matrix(cam.R).as_quat()
        extrinsic = " ".join(f"{v:.16g}" for v in [w, x, y, z, *cam.t])
        poses.append(f"{i} {extrinsic} {i} {path}\n\n")
    (sparse_dir / "cameras.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    (sparse_dir / "images.txt").write_text("".join(poses), encoding="ascii")
    table = np.zeros(len(xyz), dtype=[(c, "f4") for c in ("x", "y", "z", "nx", "ny", "nz")]
                     + [(c, "u1") for c in ("red", "green", "blue")])
    for j, axis in enumerate("xyz"):
        table[axis] = xyz[:, j]
    for color in ("red", "green", "blue"):
        table[color] = 128
    PlyData([PlyElement.describe(table, "vertex")], text=False).write(sparse_dir / "points3D.ply")
    return sparse_dir / "points3D.ply"


def train(repo, source, destination, settings):
    command = [sys.executable, str((Path(repo) / "train.py").resolve()), "-s", str(source.resolve()),
               "-m", str(destination.resolve()), "--disable_viewer", "--quiet",
               "--resolution", "1", "--test_iterations", str(settings["iterations"] + 1),
               "--save_iterations", str(settings["iterations"]),
               "--depth_l1_weight_init", "0", "--depth_l1_weight_final", "0"]
    for name, value in settings.items():
        command.extend([f"--{name}", str(value)])
    destination.mkdir()
    start = perf_counter()
    with (destination / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    checkpoint = destination / "point_cloud" / f"iteration_{settings['iterations']}" / "point_cloud.ply"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint, perf_counter() - start, command


class Renderer:
    def __init__(self, repo):
        import torch
        sys.path.insert(0, str(Path(repo).resolve()))
        from gaussian_renderer import render
        from scene.gaussian_model import GaussianModel
        self.torch = torch
        self.render = render
        self.model_class = GaussianModel
        self.pipe = SimpleNamespace(debug=False, antialiasing=False,
                                    compute_cov3D_python=False, convert_SHs_python=False)
        self.black = torch.zeros(3, device="cuda")

    def model(self, checkpoint):
        model = self.model_class(3)
        model.load_ply(str(checkpoint))
        return model

    def camera(self, cam):
        from scene.cameras import MiniCam
        from utils.graphics_utils import getProjectionMatrix, getWorld2View2
        fov_x = 2*math.atan(cam.width / (2*cam.K[0, 0]))
        fov_y = 2*math.atan(cam.height / (2*cam.K[1, 1]))
        world = self.torch.tensor(getWorld2View2(cam.R.T, cam.t), dtype=self.torch.float32,
                                  device="cuda").T
        projection = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov_x, fovY=fov_y).T.cuda()
        return MiniCam(cam.width, cam.height, fov_y, fov_x, 0.01, 100.0, world, world @ projection)

    def frame(self, model, cam, reference=None, tolerances=(), bin_width=0.01):
        torch = self.torch
        viewer = self.camera(cam)
        with torch.no_grad():
            rgb = self.render(viewer, model, self.pipe, self.black)["render"].permute(1, 2, 0)
            # A white foreground on black returns composited alpha without a kernel change.
            white = torch.ones_like(model.get_xyz)
            opacity_pass = self.render(viewer, model, self.pipe, self.black, override_color=white)
            alpha = opacity_pass["render"][0]
            inverse = opacity_pass["depth"][0]
            z = torch.where((alpha >= 0.05) & (inverse > 0), alpha / inverse, torch.nan)
            result = {"rgb": rgb.cpu().numpy(), "opacity": alpha.cpu().numpy(),
                      "depth": z.cpu().numpy(), "inverse_depth_raw": inverse.cpu().numpy()}
            if reference is None or not tolerances:
                return result
            r = torch.as_tensor(cam.R[2], dtype=torch.float32, device="cuda")
            center_z = model.get_xyz @ r + float(cam.t[2])
            base_opacity = model._opacity
            masks, result_maps = {}, {}
            valid = np.isfinite(reference)
            for epsilon in tolerances:
                cutoff = np.where(valid, np.floor((reference - epsilon) / bin_width), -1).astype(int)
                result_maps[epsilon] = np.full(reference.shape, np.nan)
                for index in np.unique(cutoff[valid]):
                    masks.setdefault(int(index), []).append((epsilon, cutoff == index))
            try:
                for index, destinations in masks.items():
                    # A logit of -inf disables a primitive. Retained primitive order is identical.
                    model._opacity = torch.where((center_z < index * bin_width)[:, None],
                                                  base_opacity, -torch.inf)
                    buffer = self.render(viewer, model, self.pipe, self.black, override_color=white)
                    early = buffer["render"][0].cpu().numpy()
                    for epsilon, mask in destinations:
                        result_maps[epsilon][mask] = early[mask]
            finally:
                model._opacity = base_opacity
            result["free_space"] = result_maps
        return result

    def depth_smoke(self):
        torch = self.torch
        model = self.model_class(3)
        model._xyz = torch.tensor([[0., 0., 2.]], device="cuda")
        model._scaling = torch.full((1, 3), math.log(0.08), device="cuda")
        model._rotation = torch.tensor([[1., 0., 0., 0.]], device="cuda")
        model._opacity = torch.tensor([[1.5]], device="cuda")
        model._features_dc = torch.zeros((1, 1, 3), device="cuda")
        model._features_rest = torch.zeros((1, 15, 3), device="cuda")
        K = np.array([[64., 0., 31.5], [0., 64., 31.5], [0., 0., 1.]])
        camera = Camera(K, np.eye(3), np.zeros(3), 64, 64)
        frame = self.frame(model, camera, np.full((64, 64), 2.0), (0.018,))
        rgb_after = self.frame(model, camera)["rgb"]
        valid = np.isfinite(frame["depth"])
        result = {"depth_expected_m": 2.0, "maximum_error_m": float(np.max(np.abs(frame["depth"][valid] - 2))),
                  "valid_pixels": int(valid.sum()), "clean_early_opacity_max": float(frame["free_space"][0.018].max()),
                  "post_diagnostic_rgb_max_delta": float(np.max(np.abs(rgb_after - frame["rgb"])))}
        if (result["maximum_error_m"] > 1e-5 or result["clean_early_opacity_max"] > 1e-7
                or result["post_diagnostic_rgb_max_delta"] > 0):
            raise RuntimeError(f"Renderer validation failed: {result}")
        return result
