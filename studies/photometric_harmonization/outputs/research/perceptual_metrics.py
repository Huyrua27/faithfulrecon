"""Compute post-hoc LPIPS VGG on canonical training pairs and held-out renders."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from backend import center_image
from data import DTU, digest
from pilot import write_json


def read(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def evaluate(runs, data, device):
    import lpips
    import torch
    torch.set_num_threads(1)
    model = lpips.LPIPS(net="vgg", version="0.1", verbose=False).eval().to(device)
    backbone = Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth"
    calibration = Path(lpips.__file__).parent / "weights" / "v0.1" / "vgg.pth"
    metadata = {"lpips_version": version("lpips"), "net": "vgg", "version": "0.1",
                "torch": torch.__version__, "device": device,
                "backbone_sha256": digest(backbone), "calibration_sha256": digest(calibration)}

    def score(x, y, mask=None):
        if mask is not None:
            # DTU's centered remapping creates only a narrow image boundary. Crop its common
            # valid rectangle so invalid values cannot enter the LPIPS receptive fields.
            ys, xs = np.where(mask)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max())+1, int(xs.min()), int(xs.max())+1
            while not mask[y0:y1, x0:x1].all():
                y0, y1, x0, x1 = y0+1, y1-1, x0+1, x1-1
                if min(y1-y0, x1-x0) < 32:
                    raise ValueError("insufficient contiguous RGB coverage for LPIPS")
            x, y = x[y0:y1, x0:x1], y[y0:y1, x0:x1]
        if np.array_equal(x, y):
            return 0.0
        tensors = [torch.from_numpy(np.array(a, dtype=np.float32)).permute(2, 0, 1)[None] / 127.5 - 1
                   for a in (x, y)]
        with torch.inference_mode():
            return float(model(*(tensor.to(device) for tensor in tensors)).item())

    result = []
    for run in runs:
        cfg = json.loads((run / "run.json").read_text(encoding="utf-8"))["config"]
        for scene_dir in sorted(run.glob("scan*")):
            scene = int(scene_dir.name.removeprefix("scan"))
            dtu = DTU(data, scene, cfg["width"])
            train, heldout = {}, {}
            for i in cfg["training_views"]:
                train[i], _ = dtu.image(i, cfg["canonical_light"])
            for i in cfg["heldout_views"]:
                im, cam = dtu.image(i, cfg["canonical_light"])
                target, _, mask = center_image(im, cam)
                heldout[i] = (target, mask)
            for case, methods in cfg["schedule"].items():
                case_dir = scene_dir / case
                if not case_dir.exists():
                    continue
                key = {"run": run.name, "scene": scene, "training_views": len(train), "case": case,
                       "exposure_mode": cfg.get("exposure_mode", "symmetric")}
                for method_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
                    method = method_dir.name
                    for i, target in train.items():
                        candidate = method_dir / f"{i:03d}.png"
                        if candidate.exists():
                            result.append(dict(key, method=method, image_kind="same_pose_nonanchor"
                                               if i != cfg["anchor"] else "same_pose_anchor",
                                               view=i, lpips=score(read(candidate), target)))
                    for i, (target, mask) in heldout.items():
                        rendered = method_dir / "evaluation" / f"render_{i:03d}.png"
                        if rendered.exists():
                            result.append(dict(key, method=method, image_kind="heldout", view=i,
                                               lpips=score(read(rendered), target, mask)))
                print(f"{run.name} scan{scene} {case}", flush=True)
    return result, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows, meta = evaluate(args.runs, args.data, args.device)
    with (args.output / "lpips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "lpips_metadata.json", meta)
