"""Prepare selective harmonization inputs from calibrated 320 x 240 RGB views."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from field_observations import observation
from selective_inputs import neighbor_maps


class CachedMatcher:
    def __init__(self, metadata_path):
        record = json.loads(metadata_path.read_text())
        self.metadata = record.get("matcher", record)
        if self.metadata["name"] != "romav2":
            raise ValueError("Expected RoMa v2 cache metadata")

    def pair(self, source, target, cache):
        from data import fingerprint

        metadata = json.dumps(self.metadata, sort_keys=True)
        key = fingerprint(source, target, np.frombuffer(metadata.encode(), dtype=np.uint8))
        with np.load(cache / (key + ".npz"), allow_pickle=False) as z:
            if str(z["metadata"]) != metadata:
                raise ValueError(f"Matcher metadata mismatch for {key}")
            fields = {k: z[k] for k in ("ab_warp", "ba_warp", "ab_overlap", "ba_overlap")}
        return fields, key


def prepare(manifest, destination, research, cache, cache_metadata=None):
    sys.path.insert(0, str(research))
    from data import Camera, digest
    from matching import FrozenMatcher

    spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
    cfg = json.loads((research / "pilot_12_views.json").read_text())
    raw, cameras, clipping = {}, {}, {}
    for view in spec["views"]:
        i = view["id"]
        if not isinstance(i, int) or i < 0 or i in cameras:
            raise ValueError(f"Expected a unique nonnegative integer view ID, got {i}")
        with Image.open(manifest.parent / view["file"]) as image:
            if image.mode != "RGB" or image.size != (320, 240):
                raise ValueError(f"View {i} must be an undistorted 320 x 240 RGB image")
            raw[i] = np.array(image)
        K, R, t = [np.asarray(view[key], dtype=np.float64) for key in ("K", "R", "t")]
        if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
            raise ValueError(f"Invalid camera dimensions in view {i}")
        if (
            not all(np.isfinite(x).all() for x in (K, R, t))
            or np.linalg.det(K) <= 0
            or not np.allclose(R @ R.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(R), 1)
        ):
            raise ValueError(f"Invalid calibration in view {i}")
        cameras[i] = Camera(K, R, t, 320, 240)
        clipping[i] = np.zeros((240, 320), dtype=bool)
    if len(cameras) < 2 or spec["anchor"] not in cameras:
        raise ValueError("Include two or more views and a valid anchor ID")
    cfg.update(training_views=list(cameras), anchor=spec["anchor"])
    matcher = CachedMatcher(cache_metadata) if cache_metadata else FrozenMatcher("romav2")
    arrays, keys = observation(raw, cameras, clipping, matcher, cfg, cache)
    inputs = {
        k: arrays[k] for k in ("raw", "prior", "global_gain", "view_ids", "anchor_index", "supported")
    }
    inputs.update(neighbor_maps(inputs, cameras, keys, cfg, cache))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        np.savez_compressed(stream, **inputs)
    destination.with_suffix(".json").write_text(
        json.dumps(
            dict(
                calibration_sha256=digest(manifest),
                input_sha256=digest(destination),
                matcher=matcher.metadata,
                input_images={v["id"]: digest(manifest.parent / v["file"]) for v in spec["views"]},
                keys=keys,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--research", type=Path, required=True, help="Pilot source and configuration directory"
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--cache-metadata", type=Path, help="Read existing image-keyed pairs with this matcher identity"
    )
    args = p.parse_args()
    prepare(args.calibration, args.destination, args.research, args.cache, args.cache_metadata)
