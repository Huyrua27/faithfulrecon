"""Re-score the six-object CHROMA comparison from verified public evidence on CPU."""
import argparse
from hashlib import file_digest
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tempfile
from zipfile import ZipFile

from fetch_evidence import DEFAULT_CACHE, comparison_assets, load_assets
from verify_study import COMPARISON, STUDY, read_json, sha256, verify_file, verify_study


# These are the exact members read from the two historical releases. Source
# archives contain additional text files with local paths and team locators.
GC = "outputs/gc_benchmark/"
SHADOW = "outputs/shadow_brightening/"
PRIOR_ROWS = {
    GC + "geometry_by_camera.csv": "50838cd0f3c01eecadf1296c8959d93bc7ebb88a9b1852ae748f01690199362d",
    GC + "rgb_by_camera.csv": "dba42db311ae2cd4a6d8af28da2919474f7d19da7db204dab7720334c6ee7476",
    SHADOW + "geometry_by_scene.csv": "9c8d18d556e0a998d04b0a6b2976b57bb2cd15bf410b8c6b43cfeb4778b72f6c",
    SHADOW + "rgb_by_scene.csv": "dbe7a8f4e55b2deaec299129d9fedb443881fbe653cf092b0ae77ec09e6171c9",
}


def required_member(name):
    if name in PRIOR_ROWS or name.startswith("outputs/fresh_scene_staging/audit_"):
        return True
    parts = PurePosixPath(name).parts
    if len(parts) < 3 or parts[0] != "work":
        return False
    dataset = parts[1]
    if dataset == "shadow-cap-runs":
        return len(parts) > 3 and parts[3] == "capped"
    return dataset in {"data", "object-masks", "published-chroma-runs", "chroma-exports", "extension-base"} or dataset.startswith("extension-input-")


def extract_inputs(assets, cache, target):
    for asset in assets:
        archive = cache / asset["name"]
        print(f"Reading {archive.name}", flush=True)
        verify_file(archive, asset["sha256"], asset["size"])
        with ZipFile(archive) as source:
            for info in source.infolist():
                name = info.filename
                if info.is_dir() or not required_member(name):
                    continue
                path = target / name
                if "\\" in name or ":" in name or ".." in PurePosixPath(name).parts or not path.resolve().is_relative_to(target):
                    raise ValueError(f"Unexpected archive path: {name}")
                with source.open(info) as incoming:
                    if path.exists():
                        if sha256(path) != file_digest(incoming, "sha256").hexdigest():
                            raise ValueError(f"Conflicting inputs in public archives: {name}")
                    else:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open("xb") as output:
                            shutil.copyfileobj(incoming, output)
    for path, digest in PRIOR_ROWS.items():
        verify_file(target / path, digest)


def historical_gc_rows(root):
    """Same input tables as the historical loader, verified by their member SHA-256."""
    import pandas as pd
    return tuple(pd.read_csv(root / (GC + name)) for name in ("geometry_by_camera.csv", "rgb_by_camera.csv"))


def historical_shadow_rows(root, means):
    """Apply the historical scorer's seed-0–2 context join to its authenticated CSVs."""
    import pandas as pd
    geom = pd.read_csv(root / (SHADOW + "geometry_by_scene.csv"))
    rgb = pd.read_csv(root / (SHADOW + "rgb_by_scene.csv"))
    raw = geom[(geom.arm == "raw") & geom.region.isin(("full scan", "object"))].merge(
        rgb[rgb.arm == "raw"], on=["scene", "arm"], validate="many_to_one"
    )
    original = means[means.group == "original"]
    if len(raw) != 12 or set(raw.scene) != set(original.scene):
        raise ValueError("Historical raw baseline does not cover the six comparison scenes")
    return pd.concat([original, raw.assign(group="original")], ignore_index=True)[original.columns]


def portable_path(value):
    # The frozen scorer uses Path(cmd[4]).name on a Windows-format training
    # command, and Path(__file__) for hashing its actual, local Python source.
    return PureWindowsPath(value) if "\\" in str(value) and os.name != "nt" else Path(value)


def assert_close_tree(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Audit fields changed")
        for key in expected:
            assert_close_tree(actual[key], expected[key])
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
            raise ValueError(f"Audit value differs: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Audit evidence differs: {actual!r} vs {expected!r}")


def compare_geometry(out, reference, changes):
    actual = read_json(out / "geometry_audit.json")
    historical = read_json(reference / "geometry_audit.json")
    for scene, arms in actual.items():
        for label, evidence in arms.items():
            arm, group = label.split("/")
            if arm == "chroma":
                run = f"work/published-chroma-runs/scan{scene}/manifest.json"
            else:
                cohort = {"0-2": "original", "3-5": "fresh"}[group]
                run = f"work/shadow-cap-runs/scan{scene}/capped/{cohort}/manifest.json"
            current = evidence["manifest_sha256"]
            old = historical[scene][label]["manifest_sha256"]
            if current != old:
                edit = changes.get(run, {})
                if (edit.get("original_sha256"), edit.get("sha256")) != (old, current):
                    raise ValueError(f"Unauthenticated change to run metadata: {run}")
                evidence["manifest_sha256"] = old
    assert_close_tree(actual, historical)


def compare_outputs(out, reference, assets):
    import numpy as np
    import pandas as pd
    from PIL import Image

    measured = read_json(out / "result_hashes.json")
    expected = read_json(reference / "result_hashes.json")
    for key in ("scorer_sha256", "prior_release_sha256"):
        if measured[key] != expected[key]:
            raise ValueError(f"Scorer provenance mismatch: {key}")
    if measured["files"].keys() != expected["files"].keys():
        raise ValueError("Unexpected output tables")
    exact = []
    for name, digest in measured["files"].items():
        verify_file(out / name, digest)
        pd.testing.assert_frame_equal(
            pd.read_csv(out / name), pd.read_csv(reference / name),
            check_exact=False, rtol=1e-10, atol=1e-8,
        )
        if digest == expected["files"][name]:
            exact.append(name)
    changes = {r["path"]: r for a in assets for r in a["modifications"]}
    compare_geometry(out, reference, changes)
    audit = read_json(out / "independent_check.json")
    baseline = read_json(reference / "independent_check.json")
    for record, table_hashes in ((audit, measured["files"]), (baseline, expected["files"])):
        if any(table_hashes[name] != h for name, h in record.pop("sha256").items()):
            raise ValueError("Independent check refers to different tables")
    assert_close_tree(audit, baseline)
    figures = {}
    for name in ("paired_chroma.png", "input_example.png"):
        with Image.open(out / name) as new, Image.open(reference / name) as old:
            a, b = (np.asarray(img.convert("RGB"), dtype=np.int16) for img in (new, old))
        if a.shape != b.shape:
            raise ValueError(f"Figure dimensions changed: {name}")
        delta = np.abs(a - b)
        mae = float(delta.mean())
        if mae > 5.0 or (delta > 32).mean() > 0.05:
            raise ValueError(f"Figure differs visually from archived report: {name}")
        figures[name] = {"pixel_mae_0_255": mae, "byte_exact": sha256(out / name) == sha256(reference / name)}
    return {"tables_checked": len(expected["files"]), "byte_exact_tables": exact,
            "physical_camera_rows": audit["camera_rows"], "reconstructed_models": 72,
            "figures": figures, "public_assets": {a["name"]: a["sha256"] for a in assets}}


def replay(args):
    if not __debug__:
        raise RuntimeError("The original measurement code requires Python assertions")
    verify_study(STUDY)
    assets = comparison_assets(load_assets(args.manifest))
    historical_gc = read_json(STUDY / COMPARISON / "result_hashes.json")["prior_release_sha256"]
    if assets[1]["original_sha256"] != historical_gc:
        raise ValueError("The public GC evidence does not descend from the historical release")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_THREADING_LAYER="SEQUENTIAL")
    sys.path[:0] = [str(STUDY / "scripts"), str(STUDY / "outputs/research")]
    import published_chroma_score as scorer
    import published_chroma_check as checker
    import published_comparison_layout as layout
    if args.output and args.output.exists():
        raise FileExistsError(f"Choose a new replay output directory: {args.output}")
    with tempfile.TemporaryDirectory(prefix="photometric-replay-", dir=args.temp_dir) as name:
        target = Path(name).resolve()
        extract_inputs(assets, args.cache, target)
        out = target / COMPARISON
        out.mkdir(parents=True)
        scorer.load_prior = historical_gc_rows
        scorer.raw_context = historical_shadow_rows
        scorer.Path = portable_path
        scorer.main(target)
        cams, overlap = checker.measure(target)
        objects, report = checker.summarize(cams, overlap)
        checker.compare(out, cams, objects, report)
        layout.chart(out)
        layout.input_example(out)
        receipt = compare_outputs(out, STUDY / COMPARISON, assets)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
                ready = Path(staging) / "results"
                shutil.copytree(out, ready)
                (ready / "public_replay.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                ready.rename(args.output)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=STUDY / "assets-manifest.json")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--temp-dir", type=Path, help="Existing parent directory for temporary decoded evidence")
    parser.add_argument("--output", type=Path, help="New directory to retain recomputed tables, figures and receipt")
    replay(parser.parse_args())
