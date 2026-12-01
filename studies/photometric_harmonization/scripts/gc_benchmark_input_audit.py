"""Verify training masks and support against GC-ILA and package the observed input evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
import torch

from gc_benchmark_inputs import SCENES, read, registered, save, sha
from gc_ila import Alignment


def legacy_parity(root):
    from backend import center_image
    from data import camera_from_projection

    count = 0
    for scene in (63, 83):
        src = root / f"work/teammate-scout/data/dtu/scan{scene}"
        old = root / f"work/gc-ila-scan{scene}"
        assert sha(old / "masks.npz") == read(old / "manifest.json")["masks_sha256"]
        with np.load(src / "cameras_sphere.npz") as cameras, np.load(old / "masks.npz") as masks:
            for view in masks:
                v = int(view)
                calibration = np.loadtxt(root / f"work/data/Calibration/cal18/pos_{v:03}.txt")
                cam = camera_from_projection(calibration, 1600, 1200).resized(320, 240)
                _, cam, _ = center_image(np.zeros((240, 320, 3), np.uint8), cam)
                m, _ = registered(cam, cameras[f"world_mat_{v-1}"], src / f"mask/{v-1:03}.png")
                np.testing.assert_array_equal(m, masks[view])
                count += 1
    return count


def verify(root, scene):
    tag = f"scan{scene}"
    stage = root / "work/gc-benchmark-inputs" / tag
    raw = root / "work/extension-base" / tag / "mixed_raw"
    cap = root / "work/shadow-cap-runs" / tag / "capped/fresh"
    manifest = read(stage / "manifest.json")
    cap_hashes = read(cap / "manifest.json")["input_hashes"]["capped"]
    assert set(manifest["input_hashes"]) == set(cap_hashes)
    for name, checksum in manifest["input_hashes"].items():
        assert sha(raw / name) == checksum
        assert sha(cap / "input" / name) == cap_hashes[name]
        if name.startswith("sparse/") or name == f"images/{manifest['anchor']:03}.png":
            assert cap_hashes[name] == checksum
    assert sha(stage / "masks.npz") == manifest["masks_sha256"]
    assert sha(stage / "registration.json") == manifest["registration_sha256"]
    assert sha(Path(__file__).with_name("gc_ila.py")) == manifest["original_alignment_sha256"]
    reg = read(stage / "registration.json")
    assert sha(root / reg["calibration"]) == reg["calibration_sha256"]
    assert sha(stage / "source_masks/provenance.json") == reg["source_manifest_sha256"]
    with np.load(stage / "masks.npz") as data:
        masks = {int(k): data[k] for k in data}
    assert set(masks) == set(manifest["training_views"])
    assert set(masks).isdisjoint(manifest["heldout"])
    totals = dict(scene=scene, cameras=len(masks), frame_pixels=sum(m.size for m in masks.values()),
                  object_pixels=sum(int(m.sum()) for m in masks.values()))
    modes = {a: Alignment(masks, a) for a in ("gc_mixed", "gc_literal")}
    for mode in modes:
        totals[mode+"_eligible"] = 0
        totals[mode+"_support_pixels"] = 0
        totals[mode+"_min_per_channel_samples"] = 240 * 320
    excluded = 0
    for v, mask in masks.items():
        row = reg["views"][str(v)]
        assert int(mask.sum()) == row["object_pixels"] and sha(root / row["file"]) == row["sha256"]
        with Image.open(raw / f"images/{v:03}.png") as im:
            rgb = np.array(im.convert("RGB"))
        target = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        nonwhite = (rgb < .99 * 255).any(2)
        good_channels = (rgb > .02 * 255) & (rgb < .98 * 255)
        keep_loss = ~(mask & (rgb >= .98 * 255).any(2))
        for mode, align in modes.items():
            align.add_camera(v, target)
            support, channel_weights, n, eligible, _, _, weights, denominator = align.targets[v]
            expected_support = nonwhite & mask if mode == "gc_mixed" else nonwhite
            np.testing.assert_array_equal(support.numpy(), expected_support)
            np.testing.assert_array_equal(channel_weights.numpy(), (expected_support[:, :, None] & good_channels).transpose(2, 0, 1))
            np.testing.assert_array_equal(weights.numpy(), keep_loss)
            expected = row[mode]
            assert int(support.sum()) == expected["support_pixels"] and bool(eligible) == expected["fit_eligible"]
            assert n.tolist() == expected["fit_pixels"]
            assert int(weights.sum()) == int(denominator) == row["loss_pixels"]
            totals[mode+"_eligible"] += int(eligible)
            totals[mode+"_support_pixels"] += int(support.sum())
            totals[mode+"_min_per_channel_samples"] = min(totals[mode+"_min_per_channel_samples"], int(n.min()))
        assert torch.equal(modes["gc_mixed"].targets[v][-2], modes["gc_literal"].targets[v][-2])
        excluded += mask.size - row["loss_pixels"]
    for mode in modes:
        totals[mode+"_support_pct_frame"] = 100 * totals[mode+"_support_pixels"] / totals["frame_pixels"]
    totals.update(saturation_excluded_pixels=excluded, excluded_pct_frame=100*excluded/totals["frame_pixels"],
                  excluded_pct_object=100*excluded/totals["object_pixels"],
                  max_center_difference_mm=max(r["camera_center_difference_mm"] for r in reg["views"].values()),
                  max_ray_drift_px=max(r["ray_drift_px"] for r in reg["views"].values()))
    return totals


def audit(root):
    out = root / "outputs/gc_benchmark"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    count = legacy_parity(root)
    assert count == 24
    rows = [verify(root, scene) for scene in SCENES]
    with (out / "input_coverage.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / "input_checks.json", dict(historical_masks_recreated_exactly=count,
         historical_mask_pixel_comparisons=count*240*320,
         new_registered_masks=sum(r["cameras"] for r in rows), tested_arm_camera_pairs=2*sum(r["cameras"] for r in rows),
         original_implementation_simulated="gc_ila.Alignment.add_camera with exact archived centered RGB, CPU",
         checked=["eligibility", "three fit counts", "transform support", "saturation weight and denominator",
                  "centered RGB and sparse hashes", "source mask and camera fingerprints"],
         scenes={str(s): sha(root / f"work/gc-benchmark-inputs/scan{s}/manifest.json") for s in SCENES}))
    return rows


def members(root):
    paths = {}
    def add(file, name=None):
        paths[name or file.relative_to(root).as_posix()] = file
    for name in ("gc_benchmark_input_audit.py", "gc_benchmark_inputs.py", "gc_ila.py",
                 "stage_survey_masks.py", "run_gc_ila.py"):
        add(Path(__file__).with_name(name), "scripts/" + name)
    for name in ("backend.py", "data.py"):
        add(root / "outputs/research" / name)
    for name in ("protocol.md", "reproduce.md", "implementation_checks.json"):
        add(root / "outputs/gc_ila" / name)
    for name in ("protocol.md", "input_methods.md", "input_checks.json", "input_coverage.csv"):
        add(root / "outputs/gc_benchmark" / name)
    for scene in SCENES:
        tag = f"scan{scene}"
        case = root / f"work/extension-input-{scene}" / tag / "E3"
        stage = root / "work/gc-benchmark-inputs" / tag
        cap = root / "work/shadow-cap-runs" / tag / "capped/fresh"
        add(cap / "manifest.json")
        add(case / "manifest.json")
        for folder in (stage, root / "work/extension-base" / tag / "mixed_raw", cap / "input"):
            for path in folder.rglob("*"):
                if path.is_file():
                    add(path)
        for name in ("provenance.json", "cameras.npz"):
            add(root / "work/object-masks" / tag / name)
        config = read(case / "manifest.json")["config"]
        for v in config["training_views"]:
            add(case / f"raw/{v:03}.png")
            add(root / f"work/data/Calibration/cal18/pos_{v:03}.txt")
            light = config["mixed_lighting"][str(v)]
            add(root / f"work/data/Rectified/{tag}/rect_{v:03d}_{light}_r5000.png")
    for scene in (63, 83):
        old = root / f"work/gc-ila-scan{scene}"
        add(old / "masks.npz")
        add(old / "manifest.json")
        src = root / f"work/teammate-scout/data/dtu/scan{scene}"
        add(src / "cameras_sphere.npz")
        with np.load(old / "masks.npz") as masks:
            for v in masks.files:
                add(src / f"mask/{int(v)-1:03}.png")
    return paths


def package(root):
    out = root / "outputs/gc_benchmark"
    target = out / "input_evidence.zip"
    files = members(root)
    hashes = {n: sha(p) for n, p in files.items()}
    with ZipFile(target.with_suffix(".tmp"), "w") as archive:
        for n, p in sorted(files.items()):
            compress = ZIP_STORED if p.suffix in {".png", ".npz"} else ZIP_DEFLATED
            archive.write(p, arcname=n, compress_type=compress, compresslevel=1)
        archive.writestr("input_sha256.json", json.dumps(hashes, sort_keys=True, indent=2), compress_type=ZIP_DEFLATED)
    with ZipFile(target.with_suffix(".tmp")) as archive:
        assert set(archive.namelist()) == set(hashes) | {"input_sha256.json"}
        for n, checksum in json.loads(archive.read("input_sha256.json")).items():
            assert hashlib.sha256(archive.read(n)).hexdigest() == checksum
    target.with_suffix(".tmp").replace(target)
    save(out / "input_release.json", dict(file=target.name, bytes=target.stat().st_size,
         sha256=sha(target), verified_payload_members=len(hashes)))


def replay_archive(root):
    out = root / "outputs/gc_benchmark"
    target = out / "input_evidence.zip"
    assert sha(target) == read(out / "input_release.json")["sha256"]
    with TemporaryDirectory(prefix="gc-input-replay-") as tmp:
        dest = Path(tmp)
        with ZipFile(target) as archive:
            archive.extractall(dest)
            inventory = json.loads(archive.read("input_sha256.json"))
        assert all(sha(dest / name) == checksum for name, checksum in inventory.items())
        subprocess.run([sys.executable, "scripts/gc_benchmark_input_audit.py", "."], cwd=dest, check=True)
        for name in ("input_coverage.csv", "input_checks.json"):
            assert sha(dest / "outputs/gc_benchmark" / name) == sha(out / name)
        subprocess.run([sys.executable, "scripts/gc_benchmark_inputs.py", ".", *map(str,SCENES)], cwd=dest, check=True)
        for scene in SCENES:
            for file in ("registration.json", "masks.npz"):
                name = f"work/gc-benchmark-inputs/scan{scene}/{file}"
                assert sha(dest / name) == inventory[name]
    save(out / "input_extracted_replay.json", dict(replayed_from_independent_extracted_root=True,
         verified_inventory_members=len(inventory), verified_same_support_tables=2,
         matched_original_masks_and_registration=2*len(SCENES), rebuilt_photo_input_cameras=12*len(SCENES),
         network_fetches_required=False, archive_sha256=sha(target)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Extract the sealed archive and replay its audit and image registration.")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    for row in audit(root):
        print(row, flush=True)
    if args.package:
        package(root)
    if args.replay:
        replay_archive(root)
