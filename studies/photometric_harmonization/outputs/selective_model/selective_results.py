"""Verify frozen exports and compare held-out geometry on the original two supports."""

from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd
from replicate_training_seeds import read_json, sha256, write_json
from summarize_gate import compare
from selective_model import ARMS


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    from rescore_teammate import support

    w = root / "work"
    out = root / "outputs/selective_model"
    rows = []
    audit = {}
    for s in (63, 83):
        run = w / f"selective-runs-{s}"
        new = read_json(run / "manifest.json")
        old = read_json(w / f"extension-runs-{s}/manifest.json")
        complete = read_json(run / "complete.json")
        assert (
            complete["evaluations"] == complete["runs"] == 9
            and complete["inputs_and_reference_verified"]
        )
        for k in (
            "settings",
            "renderer",
            "heldout",
            "fixed_reference_sha256",
            "seeds",
            "steps",
            "source_sha256",
            "source_manifest_sha256",
        ):
            assert new[k] == old[k], k
        _, masks, reg = support(root, s)
        assert reg["scan_reference_sha256"] == new["fixed_reference_sha256"]
        audit[f"scan{s}_registration"] = reg
        for a in ARMS:
            for f, h in new["input_hashes"][a].items():
                assert sha256(Path(new["inputs"][a]) / f) == h
                if f.startswith("sparse/"):
                    assert h == old["input_hashes"]["mixed_raw"][f]
            pred = read_json(w / f"selective-exports/scan{s}/{a}/predicted/prediction.json")
            assert sha256(out / f"{a}.pt") == pred["weights_sha256"]
            assert sha256(w / f"selective-inputs/scan{s}/mixed/inputs.npz") == pred["inputs_sha256"]
            for k in (0, 1, 2):
                dest = run / f"seed_{k}" / a
                ev = dest / "evaluation_6000"
                result = read_json(ev / "metrics.json")
                h = sha256(dest / "model/point_cloud/iteration_6000/point_cloud.ply")
                assert (
                    h
                    == result["checkpoint_sha256"]
                    == read_json(dest / "training.json")["checkpoints"]["6000"]
                )
                evidence = dict(checkpoint=h, maps={})
                for v, (_, ref, obj) in masks.items():
                    path = ev / f"geometry_{v:03}.npz"
                    evidence["maps"][v] = sha256(path)
                    with np.load(path) as f:
                        np.testing.assert_equal(f["scan"], ref)
                        full = np.isfinite(ref) & (ref > 0)
                        for region, mask in (("full scan", full), ("object", obj), ("remaining", full & ~obj)):
                            valid = mask & np.isfinite(f["depth"]) & (f["depth"] > 0)
                            err = f["depth"][valid].astype(float) - ref[valid]
                            opacity = f["premature_0.02"][mask]
                            assert np.isfinite(opacity).all()
                            row = dict(
                                scene=s,
                                arm=a,
                                seed=k,
                                view=v,
                                region=region,
                                mae_mm=1000 * abs(err).mean(),
                                bias_mm=1000 * err.mean(),
                                rmse_mm=1000 * np.sqrt((err**2).mean()),
                                opacity20=opacity.mean(),
                                coverage=valid.sum() / mask.sum(),
                                rays=mask.sum(),
                                heldout_psnr_db=result["views"][str(v)]["heldout_rgb"]["psnr_db"],
                            )
                            if region == "full scan":
                                check = result["views"][str(v)]
                                assert abs(row["mae_mm"] - 1000 * check["scan_depth"]["mae_m"]) < 0.001
                                assert abs(row["opacity20"] - check["free_space"]["0.02"]["mean"]) < 2e-7
                            rows.append(row)
                audit[f"{s}/{a}/{k}"] = evidence
    df = pd.DataFrame(rows)
    df.to_csv(out / "geometry_views.csv", index=False)
    keys = ["scene", "region", "arm", "seed"]
    metrics = ["mae_mm", "opacity20", "coverage", "bias_mm", "rmse_mm"]
    seeds = df.groupby(keys)[metrics].mean().reset_index()
    archive = root / "outputs/gc_ila/reproduction.zip"
    assert sha256(archive) == read_json(archive.parent / "release.json")[archive.name]["sha256"]
    with zipfile.ZipFile(archive) as z:
        assert z.read("outputs/gc_ila/by_seed.csv") == (archive.parent / "by_seed.csv").read_bytes()
    previous = pd.read_csv(archive.parent / "by_seed.csv")
    seeds = pd.concat([seeds, previous[keys + metrics]], ignore_index=True)
    assert not seeds.duplicated(keys).any()
    seeds.to_csv(out / "geometry_seeds.csv", index=False)
    seeds.groupby(keys[:-1])[metrics].mean().to_csv(out / "geometry_means.csv")
    pairs = []
    for region in ("full scan", "object"):
        d = seeds[seeds.region == region].assign(step=6000).to_dict("records")
        for s in (63, 83):
            for a in ARMS:
                for b in (
                    "mixed_raw",
                    "local_weak_prior",
                    "constant",
                    "no_neighbors",
                    "learned_field",
                    "chroma",
                    "gc_literal",
                    "gc_mixed",
                ):
                    if a != b:
                        pairs.append(dict(region=region, **compare(d, a, b, s)))
    p = pd.DataFrame(pairs)
    p.to_csv(out / "geometry_pairs.csv", index=False)
    write_json(out / "geometry_audit.json", audit)
    print(
        p.query("candidate=='selective' and reference in ['mixed_raw','no_neighbors','constant']")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
