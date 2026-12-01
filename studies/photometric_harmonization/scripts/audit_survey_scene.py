"""Check mask registration, camera split, initialization and image identity on the survey inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def audit(root, scene, report=None):
    work = root / "work"
    sys.path[:0] = [str(root / "outputs/research"), str(work / "vendor")]
    from data import camera_from_projection, digest, pixels
    from rescore_teammate import support

    tag = f"scan{scene}"
    inputs = work / f"extension-input-{scene}" / tag
    base = work / "extension-base" / tag
    selected = work / "selective-inputs" / tag / "mixed"
    field = work / "field-observations" / tag / "mixed"
    _, supports, physical = support(root, scene)
    with np.load(work / "object-masks" / tag / "cameras.npz") as target_cameras:
        for view, (camera, depth, mask) in supports.items():
            registered = target_cameras[f"world_mat_{view - 1}"][:3]
            calibration = np.loadtxt(work / f"data/Calibration/cal18/pos_{view:03}.txt")
            xyz = camera.backproject(pixels(camera.height, camera.width)[mask], depth[mask])
            source_uv = camera_from_projection(calibration,1600,1200).project(xyz)[0]
            mask_uv = camera_from_projection(registered,1600,1200).project(xyz)[0]
            difference = float(np.linalg.norm(source_uv - mask_uv,axis=-1).max())
            assert difference < .05, (view, difference)
            physical["views"][view]["source_projection_max_difference_px"] = difference
    manifest = json.loads((inputs / "E3/manifest.json").read_text())
    field_manifest = json.loads((field / "manifest.json").read_text())
    selected_manifest = json.loads((selected / "provenance.json").read_text())
    assert digest(selected / "inputs.npz") == selected_manifest["input_sha256"]
    assert digest(field / "manifest.json") == selected_manifest["source_manifest"]
    assert field_manifest["keys"] == manifest["match_cache_keys"]
    cfg = manifest["config"]
    reference = json.loads((inputs / "references/reference_metrics.json").read_text())
    physical_ids = cfg["training_views"]
    assert set(physical_ids).isdisjoint(cfg["heldout_views"])
    assert all(k["i"] in physical_ids and k["j"] in physical_ids for k in field_manifest["keys"])
    with np.load(selected / "inputs.npz") as a:
        assert a["view_ids"].tolist() == physical_ids
        for idx, view in enumerate(physical_ids):
            np.testing.assert_array_equal(a["raw"][idx], np.asarray(Image.open(inputs / f"E3/raw/{view:03}.png")))
        assert all(np.isfinite(a[k]).all() for k in a.files)
        edges = len(field_manifest["keys"])
        supported = int(a["supported"].sum())
    sparse = {}
    for name in ("cameras.txt", "images.txt", "points3D.ply"):
        v = digest(base / "mixed_raw/sparse/0" / name)
        assert digest(base / "canonical/sparse/0" / name) == v
        sparse[name] = v
    anchor = f"images/{cfg['anchor']:03}.png"
    anchor_sha = digest(base / "mixed_raw" / anchor)
    assert anchor_sha == digest(base / "canonical" / anchor)
    stat = dict(scene=scene, training_physical_views=physical_ids, heldout_physical_views=cfg["heldout_views"],
                canonical_initialization_physical_views=cfg["initialization_views"], frozen_support=physical,
                initialization_points=len(np.load(inputs / "shared_initialization_xyz_m.npy")),
                heldout_track_method=reference["track_method"], heldout_tracks=reference["track_accepted"],
                heldout_pseudo_scan_agreement=reference["pseudo_scan_agreement"],
                correction_graph_edges=edges, supported_training_views=supported, anchor_sha256=anchor_sha,
                fixed_sparse_sha256=sparse, selective_input_sha256=selected_manifest["input_sha256"],
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    directory=report or root / "outputs/scene_expansion"
    (directory / f"audit_{scene}.json").write_text(json.dumps(stat, indent=2))
    print(scene, {i: row["object_scan_rays"] for i, row in physical["views"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenes", type=int, nargs="+")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    for scene in args.scenes:
        audit(args.root, scene,args.report)
