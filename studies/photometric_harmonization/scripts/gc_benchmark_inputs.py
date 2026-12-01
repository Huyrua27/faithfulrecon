"""Stage and verify the original mixed photographs and calibrated training masks for GC-ILA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from stage_survey_masks import REPO, REVISION


SCENES = (105, 106, 110, 114, 118, 122)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def http_get(url):
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=.7,
                      status_forcelist=(429, 500, 502, 503, 504))))
        response = session.get(url, timeout=45)
        response.raise_for_status()
        return response.content


def acquire(root, scene, views, dest):
    tag = f"scan{scene}"
    archive = root / "work/object-masks" / tag
    calibration = archive / "cameras.npz"
    prior = read(archive / "provenance.json")
    source = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{tag}"
    if prior["source_url"] != source or sha(calibration) != prior["sha256"]["cameras.npz"]:
        raise ValueError(f"Mask calibration identity changed for {tag}")
    source_dir = dest / "source_masks"
    source_dir.mkdir(exist_ok=True)
    ledger = source_dir / "provenance.json"
    if ledger.exists():
        names = read(ledger)
        if names["revision"] != REVISION or names["url"] != source or names["physical_views"] != views:
            raise ValueError("Cached mask source differs")
    else:
        tree = json.loads(http_get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{tag}/mask"))
        lookup = {entry["path"]: entry for entry in tree}
        names = {"revision": REVISION, "url": source, "physical_views": views, "masks": {}}
        for view in views:
            name = f"{view-1:03}.png"
            entry = lookup[f"{tag}/mask/{name}"]
            names["masks"][name] = dict(size=entry["size"], sha256=entry["lfs"]["oid"])

    def fetch(view):
        name = f"{view-1:03}.png"
        mask = source_dir / name
        identity = names["masks"][name]
        data = mask.read_bytes() if mask.exists() else http_get(f"{source}/mask/{name}")
        if len(data) != identity["size"] or hashlib.sha256(data).hexdigest() != identity["sha256"]:
            raise ValueError(f"Source mask differs from pinned LFS object for {tag}/{name}")
        with Image.open(io.BytesIO(data)) as im:
            fg = np.asarray(im.convert("L")) > 127
            if im.size != (1600, 1200) or not (fg.any() and (~fg).any()):
                raise ValueError(f"Invalid source mask for {tag}/{name}")
        if not mask.exists():
            tmp = mask.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(mask)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, views))
    save(ledger, names)
    return source_dir, calibration


def registered(camera, projection, path):
    from data import pixels

    p = projection[:3].astype(float)
    center = -np.linalg.solve(p[:, :3], p[:, 3]) / 1000
    center_error = float(np.linalg.norm(camera.center - center) * 1000)
    xy = pixels(camera.height, camera.width)

    def project(z):
        xyz = camera.backproject(xy, np.full(xy.shape[:2], z))
        uv = xyz * 1000 @ p[:, :3].T + p[:, 3]
        return uv[:, :, :2] / uv[:, :, 2:]

    uv = project(.6)
    drift = float(abs(uv - project(1.)).max())
    if center_error > .01 or drift > .02:
        raise ValueError(f"Mask camera registration failed for {path}: {center_error} mm, {drift} px")
    with Image.open(path) as image:
        source = np.asarray(image.convert("L")) > 127
    x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
    valid = (x >= 0) & (x < source.shape[1]) & (y >= 0) & (y < source.shape[0])
    mask = np.zeros_like(valid)
    mask[valid] = source[y[valid], x[valid]]
    if mask.sum() < 500:
        raise ValueError(f"Insufficient training foreground for {path}")
    return mask, dict(camera_center_difference_mm=center_error, ray_drift_px=drift,
                      object_pixels=int(mask.sum()), sha256=sha(path))


def prepare(root, scene):
    from backend import center_image
    from data import DTU

    tag = f"scan{scene}"
    dest = root / "work/gc-benchmark-inputs" / tag
    dest.mkdir(parents=True, exist_ok=True)
    dataset = DTU(root / "work/data", scene, 320)
    e3 = root / f"work/extension-input-{scene}" / tag / "E3"
    trainer = root / "work/extension-base" / tag / "mixed_raw"
    cap = root / "work/shadow-cap-runs" / tag / "capped/fresh/input"
    cfg = read(e3 / "manifest.json")["config"]
    views, heldout = cfg["training_views"], cfg["heldout_views"]
    paths = {p.relative_to(trainer).as_posix(): sha(p) for p in sorted(trainer.rglob("*")) if p.is_file()}
    image_names = {f"images/{v:03}.png" for v in views}
    sparse_names = {f"sparse/0/{f}" for f in ("images.txt", "cameras.txt", "points3D.ply")}
    if set(views) & set(heldout) or set(paths) != image_names | sparse_names:
        raise ValueError(f"Unexpected training inputs for {tag}")
    if any(sha(cap / name) != paths[name] for name in sparse_names):
        raise ValueError(f"Raw and capped training geometry differ for {tag}")
    source, calibration = acquire(root, scene, views, dest)
    masks, diagnostics = {}, {}
    with np.load(calibration, allow_pickle=False) as cams:
        for v in views:
            light = cfg["mixed_lighting"][str(v)]
            raw, cam = dataset.image(v, light)
            with Image.open(e3 / f"raw/{v:03}.png") as exported:
                np.testing.assert_array_equal(raw, np.asarray(exported.convert("RGB")))
            centered, cam, _ = center_image(raw, cam)
            with Image.open(trainer / f"images/{v:03}.png") as exported:
                np.testing.assert_array_equal(centered, np.asarray(exported.convert("RGB")))
            source_mask = source / f"{v-1:03}.png"
            mask, row = registered(cam, cams[f"world_mat_{v-1}"], source_mask)
            masks[str(v)] = mask
            gt = centered.astype(np.float32) / 255
            proxy = (gt < .99).any(-1)
            loss = ~((gt >= .98).any(-1) & mask)
            row.update(file=source_mask.relative_to(root).as_posix(), light=light,
                       raw_sha256=sha(e3 / f"raw/{v:03}.png"),
                       centered_sha256=paths[f"images/{v:03}.png"],
                       loss_pixels=int(loss.sum()))
            for arm, support in (("gc_mixed", proxy & mask), ("gc_literal", proxy)):
                counts = ((gt > .02) & (gt < .98) & support[:, :, None]).sum((0, 1))
                row[arm] = dict(fit_pixels=counts.tolist(), support_pixels=int(support.sum()),
                                fit_eligible=bool((counts > 64).all()))
            diagnostics[str(v)] = row
    mask_file = dest / "masks.npz"
    with (dest / "masks.tmp").open("wb") as fh:
        np.savez_compressed(fh, **masks)
    (dest / "masks.tmp").replace(mask_file)
    with np.load(mask_file, allow_pickle=False) as stored:
        assert {int(k) for k in stored.files} == set(views)
        for key, value in masks.items():
            np.testing.assert_array_equal(stored[key], value)
    registration = dest / "registration.json"
    save(registration, dict(scene=scene, calibration_sha256=sha(calibration), calibration=calibration.relative_to(root).as_posix(),
                            source_manifest_sha256=sha(source / "provenance.json"), views=diagnostics))
    save(dest / "manifest.json", dict(scene=scene, input=str(trainer.resolve()), input_hashes=paths,
         training_views=views, heldout=heldout, masks_sha256=sha(mask_file),
         registration_sha256=sha(registration), anchor=cfg["anchor"], config_sha256=sha(e3 / "manifest.json"),
         original_alignment_sha256=sha(Path(__file__).with_name("gc_ila.py")), source_sha256=sha(Path(__file__))))
    print(f"{tag} ready: {mask_file}, {len(views)} training cameras", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenes", type=int, nargs="+", choices=SCENES)
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / "outputs/research"), str(args.root / "work/vendor")]
    for scene_id in args.scenes:
        prepare(args.root.resolve(), scene_id)
