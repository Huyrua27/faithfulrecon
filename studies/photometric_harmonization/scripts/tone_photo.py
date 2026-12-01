"""Score archived PNGs after frozen inference; all metrics here use same-pose pairs."""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from time import sleep

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

from field_predictor import digest, linear
from selective_data import bilinear
from selective_model import table
from tone_residual import ARMS, TEST, write_json


def read(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


@torch.inference_mode()
def measure(root, scene, model, model_info, guided=False):
    from pilot import photo_metrics

    family = "tone_guides" if guided else "tone_residual"
    prefix = "tone-guide-exports" if guided else "tone-exports"
    out = root / "outputs" / family
    folder = root / f"work/{prefix}/scan{scene}"
    record = json.loads((folder / "manifest.json").read_text())
    ids, anchor = record["cameras"], record["anchor"]
    src = root / f"work/field-observations/scan{scene}/mixed"
    if digest(src / "targets.npz") != json.loads((src / "manifest.json").read_text())["target_sha256"]:
        raise ValueError("Target fingerprint changed")
    with np.load(src / "targets.npz", allow_pickle=False) as f:
        target = f["canonical"]
    bundle = root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
    if digest(bundle) != record["input_sha256"]:
        raise ValueError("Export provenance differs from scored observations")
    with np.load(bundle, allow_pickle=False) as f:
        if not np.array_equal(f["view_ids"], ids):
            raise ValueError("Camera order mismatch")
        pairs = torch.from_numpy(f["diagnostic_pairs"])
        edge_support = (f["edges"][:, :, 6].sum(1) > 0)
    weights = pairs[:, 6]
    rows, by_scene = [], []
    from tone_guides import ARMS as guide_arms
    for arm in (guide_arms if guided else ("raw", "selective", *ARMS)):
        originals, scene_rows = [], []
        for i, (cam, canonical) in enumerate(zip(ids, target, strict=True)):
            path = folder / arm / "predicted" / f"{cam:03}.png"
            if digest(path) != record["images"][arm][path.name]:
                raise ValueError(f"Exported PNG changed: {path}")
            im = read(path)
            originals.append(im)
            values = photo_metrics(im, canonical)
            a = torch.from_numpy(im.copy()).float().permute(2, 0, 1)[None] / 127.5 - 1
            b = torch.from_numpy(canonical.copy()).float().permute(2, 0, 1)[None] / 127.5 - 1
            perceptual = 0.0 if values["exact"] else model(a,b).item()
            err = (im.astype(np.float64) - canonical.astype(np.float64)) / 255
            row = dict(scene=scene, arm=arm, camera=cam, anchor=cam == anchor, mse=np.mean(err**2),
                       lpips_vgg=perceptual, saturation_fraction=np.any(im==255, axis=2).mean(),
                       support_fraction=edge_support[i].mean(), **values)
            rows.append(row)
            if cam != anchor:
                scene_rows.append(row)
        images = linear(torch.from_numpy(np.stack(originals)).permute(0,3,1,2).float()/255)
        a = bilinear(images, pairs[:,0].long(), pairs[:,2:4])
        b = bilinear(images, pairs[:,1].long(), pairs[:,4:6])
        mad = (weights * (a-b).abs().mean(1)).sum() / weights.sum()
        rmse = math.sqrt(np.mean([row["mse"] for row in scene_rows]))
        by_scene.append(dict(scene=scene, arm=arm, cameras=len(scene_rows), pooled_rmse=rmse,
            pooled_psnr_db=-20*math.log10(rmse) if rmse>0 else None,
            mean_view_psnr_db=np.mean([row["psnr_db"] for row in scene_rows])
                if all(row["psnr_db"] is not None for row in scene_rows) else None,
            mean_ssim=np.mean([row["ssim"] for row in scene_rows]),
            mean_lpips_vgg=np.mean([row["lpips_vgg"] for row in scene_rows]),
            mean_gradient_mae=np.mean([row["gradient_mae"] for row in scene_rows]),
            mean_saturation=np.mean([row["saturation_fraction"] for row in scene_rows]),
            match_support_fraction=np.mean([row["support_fraction"] for row in scene_rows]),
            diagnostic_pair_count=len(weights), diagnostic_linear_rgb_mae=mad.item()))
    table(out / f"photo_views_scan{scene}.csv", rows)
    table(out / f"photo_scan{scene}.csv", by_scene)
    write_json(out / f"photo_scan{scene}.json", dict(scene=scene, target_sha256=digest(src/"targets.npz"),
        exports_manifest_sha256=digest(folder/"manifest.json"), code_sha256=digest(__file__),
        metrics_code_sha256=digest(root/"outputs/research/pilot.py"), **model_info))
    print(scene, [(r["arm"], round(r["pooled_rmse"], 5)) for r in by_scene], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scenes", type=int, nargs="+", choices=TEST)
    p.add_argument("--guided", action="store_true")
    p.add_argument("--with-guides", action="store_true",
                   help="Wait for each primary export, export both frozen guide arms, then score both families")
    args = p.parse_args()
    sys.path[:0] = [str(args.root/"outputs/research"), str(args.root/"work/vendor")]
    import lpips
    torch.set_num_threads(2)
    model = lpips.LPIPS(net="vgg", version="0.1", verbose=False).eval()
    info = dict(torch=str(torch.__version__), device="cpu", lpips_version=version("lpips"),
                calibration="v0.1", net="vgg",
                backbone_sha256=digest(Path(torch.hub.get_dir())/"checkpoints/vgg16-397923af.pth"),
                calibration_sha256=digest(Path(lpips.__file__).parent/"weights/v0.1/vgg.pth"))
    for scene in args.scenes:
        if args.with_guides:
            from tone_guides import export
            record = args.root / f"work/tone-exports/scan{scene}/manifest.json"
            while not record.is_file():
                sleep(3)
            export(args.root, args.root/"outputs/tone_guides", scene)
            measure(args.root, scene, model, info)
            measure(args.root, scene, model, info, guided=True)
        else:
            measure(args.root, scene, model, info, args.guided)
