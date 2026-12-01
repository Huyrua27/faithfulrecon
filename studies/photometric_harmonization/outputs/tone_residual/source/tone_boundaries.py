"""Score luminance-change and texture boundary proxies with held-back canonical photographs."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from tone_report import SCENES, dump, sha


def luma(im):
    rgb = im.astype(np.float64) / 255
    lin = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return lin @ np.array([.2126, .7152, .0722])


def strata(source, target):
    x, y = luma(source), luma(target)
    valid = binary_erosion((x>.01) & (y>.01) & (x<.95) & (y<.95), np.ones((3,3), bool))
    a, b = np.log(np.maximum(x, 1e-8)), np.log(np.maximum(y, 1e-8))
    detail = np.hypot(*np.gradient(b))
    change = np.hypot(*np.gradient(a-b))
    if not valid.any():
        return {"illumination_proxy":valid.copy(), "texture_proxy":valid.copy()}
    d50,d90 = np.percentile(detail[valid], [50,90])
    c50,c90 = np.percentile(change[valid], [50,90])
    return {
        "illumination_proxy":valid & (change>=c90) & (change>0) & (detail<=d50),
        "texture_proxy":valid & (detail>=d90) & (detail>0) & (change<=c50),
    }


def score(root, scene):
    family_dirs = [root/f"work/{f}/scan{scene}" for f in ("tone-exports", "tone-guide-exports")]
    manifests = [json.loads((d/"manifest.json").read_text()) for d in family_dirs]
    ids = manifests[0]["cameras"]
    if any(m["cameras"] != ids or m["input_sha256"]!=manifests[0]["input_sha256"] for m in manifests):
        raise ValueError("Arm inputs differ")
    target_dir = root/f"work/field-observations/scan{scene}/mixed"
    target_file = target_dir/"targets.npz"
    if sha(target_file) != json.loads((target_dir/"manifest.json").read_text())["target_sha256"]:
        raise ValueError("Target hash mismatch")
    with np.load(target_file) as targets:
        canonical = targets["canonical"]
    rows = []
    for i, cam in enumerate(ids):
        if cam == manifests[0]["anchor"]:
            continue
        file = f"{cam:03}.png"
        with Image.open(family_dirs[0]/"raw/predicted"/file) as image:
            masks = strata(np.asarray(image), canonical[i])
        for directory, meta in zip(family_dirs, manifests):
            for arm, hashes in meta["images"].items():
                path = directory/arm/"predicted"/file
                if sha(path) != hashes[file]:
                    raise ValueError(f"Changed image {path}")
                with Image.open(path) as im:
                    err = np.mean(((np.array(im, float)-canonical[i])/255)**2, axis=2)
                for name, mask in masks.items():
                    rows.append(dict(scene=scene, camera=cam, arm=arm, stratum=name, pixels=int(mask.sum()),
                                     summed_pixel_mse=err[mask].sum()))
    dump(root/f"outputs/tone_guides/boundaries_scan{scene}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scenes", nargs="+", type=int, choices=SCENES)
    a = p.parse_args()
    for s in a.scenes:
        score(a.root,s)
