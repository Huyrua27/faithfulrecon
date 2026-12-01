"""Audit fitted exports and score paired camera-depth and opacity measurements."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
import torch
from replicate_training_seeds import read_json, sha256, write_json
from rescore_teammate import scores, support
from selective_data import get_case
from summarize_gate import compare
from target_grid import GridRenderer, SIZES


def previous(root):
    path = root / "outputs/selective_model/model.zip"
    assert sha256(path) == read_json(path.with_name("release.json"))[path.name]["sha256"]
    with zipfile.ZipFile(path) as z:
        return {
            name: pd.read_csv(BytesIO(z.read(name + ".csv")))
            for name in ("geometry_seeds", "photometry_comparison", "rgb_heldout")
        }


def verify_fit(root, scene, size, case):
    directory = root / f"work/target-grid-exports/scan{scene}/oracle_{size}/predicted"
    info = read_json(directory / "fit.json")
    for path, h in info["files"].items():
        assert sha256(directory / path) == h
    assert sha256(root / "outputs/target_grid/protocol.md") == info["sources"]["protocol"]
    assert sha256(Path(__file__).with_name("target_grid.py")) == info["sources"]["fit"]
    assert (
        sha256(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz")
        == info["sources"]["inputs"]
    )
    assert (
        sha256(root / f"work/field-observations/scan{scene}/mixed/targets.npz")
        == info["sources"]["targets"]
    )
    with np.load(directory / "multipliers.npz") as z:
        assert z["ids"].tolist() == case.ids and np.array_equal(z["enabled"], case.enabled)
        local = torch.from_numpy(z["local_scale"])
        g = torch.from_numpy(z["global_scale"])
        assert local.shape == (len(case.ids), 1, size, size)
        im = (GridRenderer(case, size).render(g, local)[0] * 255).round().byte()
        images = np.stack([np.asarray(Image.open(directory / f"{v:03}.png")) for v in case.ids])
        np.testing.assert_array_equal(images, im.permute(0, 2, 3, 1))
        sq = ((im[case.use].float() - case.target[case.use]) / 255).square()
        assert abs(sq.mean().sqrt().item() - info["metrics"]["rmse"]) < 1e-7
        assert torch.equal(im[~case.enabled], case.raw[~case.enabled])
        gates = local[case.enabled]
        return dict(
            scene=scene,
            arm=f"oracle_{size}",
            size=size,
            **info["metrics"],
            active_views=info["active_views"],
            global_mean=g[case.enabled].mean().item(),
            local_mean=gates.mean().item(),
            local_at_zero=(gates == 0).float().mean().item(),
            local_at_one=(gates == 1).float().mean().item(),
            loss_200=info["history"]["200"],
            loss_220=info["history"]["220"],
            fit_seconds=info["seconds"],
        )


def audit_models(run, scene, arm, seeds, masks):
    """Recompute metrics from each seed checkpoint and its fixed held-out maps."""
    views, models, hashes = [], [], {}
    for seed in seeds:
        dest = run / f"seed_{seed}" / arm
        ev = dest / "evaluation_6000"
        train = read_json(dest / "training.json")
        result = read_json(ev / "metrics.json")
        checkpoint = sha256(dest / "model/point_cloud/iteration_6000/point_cloud.ply")
        assert checkpoint == result["checkpoint_sha256"] == train["checkpoints"]["6000"]
        assert [result[k] for k in ("scene", "arm", "seed", "step")] == [scene, arm, seed, 6000]
        assert set(result["views"]) == set(map(str, masks))
        files = {}
        models.append(
            dict(
                scene=scene,
                arm=arm,
                seed=seed,
                checkpoint=checkpoint,
                seconds=train["seconds"],
                gaussians=result["gaussians"],
            )
        )
        for v, (_, z, obj) in masks.items():
            path = ev / f"geometry_{v:03}.npz"
            files[v] = sha256(path)
            with np.load(path) as data:
                np.testing.assert_equal(data["scan"], z)
                measured = np.isfinite(z) & (z > 0)
                depth = data["depth"].astype(float)
                opacity = data["premature_0.02"]
                stored = result["views"][str(v)]
                assert np.array_equal(np.isfinite(opacity), measured)
                assert not np.any(obj & ~measured)
                for region, mask in (
                    ("full scan", measured),
                    ("object", obj),
                    ("remaining", measured & ~obj),
                ):
                    row = scores(depth, opacity, z, mask)
                    if region == "full scan":
                        assert abs(row["mae_mm"] - 1000 * stored["scan_depth"]["mae_m"]) < 0.001
                        assert abs(row["opacity20"] - stored["free_space"]["0.02"]["mean"]) < 2e-7
                        assert abs(row["depth_coverage"] - stored["scan_depth"]["coverage"]) < 1e-8
                    views.append(
                        dict(
                            scene=scene,
                            arm=arm,
                            seed=seed,
                            view=v,
                            region=region,
                            mae_mm=row["mae_mm"],
                            coverage=row["depth_coverage"],
                            opacity20=row["opacity20"],
                            bias_mm=row["signed_bias_mm"],
                            rays=row["rays"],
                            psnr_db=stored["heldout_rgb"]["psnr_db"],
                            ssim=stored["heldout_rgb"]["ssim"],
                        )
                    )
        hashes[f"{arm}/{seed}"] = dict(checkpoint_sha256=checkpoint, map_hashes=files)
    return views, models, hashes


def audit_scene(root, scene):
    w = root / "work"
    run = w / f"target-grid-runs-{scene}"
    manifest = read_json(run / "manifest.json")
    raw = read_json(w / f"extension-runs-{scene}/manifest.json")
    complete = read_json(run / "complete.json")
    assert complete == dict(runs=9, evaluations=9, inputs_and_reference_verified=True)
    for key in (
        "fixed_reference_sha256",
        "settings",
        "seeds",
        "heldout",
        "steps",
        "renderer",
        "source_sha256",
        "source_manifest_sha256",
    ):
        assert manifest[key] == raw[key], key
    _, masks, registration = support(root, scene)
    assert registration["scan_reference_sha256"] == manifest["fixed_reference_sha256"]
    old_masks = read_json(root / "outputs/selective_model/geometry_audit.json")[
        f"scan{scene}_registration"
    ]
    for v in masks:
        assert registration["views"][v]["mask_sha256"] == old_masks["views"][str(v)]["mask_sha256"]
    audit = dict(
        reference_sha256=manifest["fixed_reference_sha256"],
        manifest_sha256=sha256(run / "manifest.json"),
        registration=registration,
        models={},
    )
    views, models, photos = [], [], []
    case = get_case(root, scene, "mixed", "cpu")
    for size in SIZES:
        arm = f"oracle_{size}"
        photos.append(verify_fit(root, scene, size, case))
        for name, h in manifest["input_hashes"][arm].items():
            assert sha256(w / f"target-grid-exports/scan{scene}/{arm}/input" / name) == h
            if name.startswith("sparse/") or name == f"images/{case.ids[case.anchor]:03}.png":
                assert h == raw["input_hashes"]["mixed_raw"][name]
        arm_views, arm_models, arm_hashes = audit_models(run, scene, arm, manifest["seeds"], masks)
        views.extend(arm_views)
        models.extend(arm_models)
        audit["models"].update(arm_hashes)
    return photos, views, models, audit


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    out = root / "outputs/target_grid"
    prior = previous(root)
    photos, views, models, audit = [], [], [], {}
    for scene in (63, 83):
        p, v, m, a = audit_scene(root, scene)
        photos.extend(p)
        views.extend(v)
        models.extend(m)
        audit[str(scene)] = a
    write_json(out / "geometry_audit.json", audit)
    original = prior["photometry_comparison"].query(
        "case=='mixed' and arm in ['raw','selective','constant','archived_classical','archived_additive']"
    )
    phot = pd.concat(
        [
            pd.DataFrame(photos),
            original[["arm", "scene", "rmse", "saturation", "overflow", "supported_rmse"]],
        ],
        ignore_index=True,
    )
    phot.to_csv(out / "photometry.csv", index=False)
    pd.DataFrame(models).to_csv(out / "reconstructions.csv", index=False)
    views = pd.DataFrame(views)
    assert len(views) == 162
    views.to_csv(out / "by_camera.csv", index=False)
    metrics = ["mae_mm", "coverage", "opacity20", "bias_mm"]
    keys = ["scene", "region", "arm", "seed"]
    seeds = views.groupby(keys)[metrics].mean().reset_index()
    seeds = pd.concat([seeds, prior["geometry_seeds"][keys + metrics]], ignore_index=True)
    assert not seeds.duplicated(keys).any()
    seeds.to_csv(out / "by_seed.csv", index=False)
    seeds.groupby(keys[:-1])[metrics].mean().to_csv(out / "by_scene.csv")
    tests = []
    differences = []
    for (scene, region), group in seeds.groupby(["scene", "region"]):
        data = group.assign(step=6000).to_dict("records")
        for size in SIZES:
            arm = f"oracle_{size}"
            for ref in ("mixed_raw", "selective", "constant", "oracle_5", "oracle_7"):
                if arm == ref or (ref == "oracle_7" and size != 10):
                    continue
                comp = compare(data, arm, ref, scene)
                assert comp["n_seed"] == 3
                tests.append(dict(region=region, **comp))
                a, b = [group[group.arm == key].set_index("seed").sort_index() for key in (arm, ref)]
                for k in (0, 1, 2):
                    differences.append(
                        dict(
                            scene=scene,
                            region=region,
                            candidate=arm,
                            reference=ref,
                            seed=k,
                            depth_gain_mm=b.loc[k, "mae_mm"] - a.loc[k, "mae_mm"],
                            opacity20_delta=a.loc[k, "opacity20"] - b.loc[k, "opacity20"],
                            coverage_delta_pp=100 * (a.loc[k, "coverage"] - b.loc[k, "coverage"]),
                        )
                    )
    pd.DataFrame(tests).to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame(differences).to_csv(out / "paired_seed_differences.csv", index=False)
    print(
        pd.DataFrame(tests)
        .query("reference=='mixed_raw' and region!='remaining'")
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    torch.set_num_threads(2)
    main(parser.parse_args().root)
