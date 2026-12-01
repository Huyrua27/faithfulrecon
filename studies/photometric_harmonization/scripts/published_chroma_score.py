"""Measure the matched CHROMA and capped-model fits and reproduce the archived capped rows."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from cap_paths import artifact_path
from replicate_training_seeds import load_reference, read_json, sha256, write_json
from rescore_teammate import support
from shadow_score import check, paired_rays, rgb_check, sign_result
from target_grid_score import audit_models


SCENES = (105, 106, 110, 114, 118, 122)
ARMS = ("capped", "chroma")
REGIONS = ("full scan", "object")
SEEDS = tuple(range(6))
METRICS = ["mae_mm", "opacity20", "coverage", "bias_mm", "psnr_db", "ssim"]
KEY = ["scene", "seed", "view", "region"]
PRIOR_SHA = "84f4c832d769ffac489e4da131d13978c0e17a36065689119233350098e1cd7c"


def runs(root, scene, arm):
    if arm == "chroma":
        return [(root / f"work/published-chroma-runs/scan{scene}", SEEDS)]
    base = root / f"work/shadow-cap-runs/scan{scene}/capped"
    return [(base / "original", SEEDS[:3]), (base / "fresh", SEEDS[3:])]


def load_prior(root):
    folder = root / "outputs/gc_benchmark"
    archive = folder / "gc_benchmark_delta.zip"
    check(sha256(archive) == PRIOR_SHA, "GC benchmark release differs")
    with zipfile.ZipFile(archive) as z:
        for name in ("geometry_by_camera.csv", "rgb_by_camera.csv"):
            check(
                z.read("outputs/gc_benchmark/" + name) == (folder / name).read_bytes(),
                "Prior evidence changed",
            )
    return pd.read_csv(folder / "geometry_by_camera.csv"), pd.read_csv(folder / "rgb_by_camera.csv")


def raw_context(root, means):
    """Read the already released raw baseline on its actual seed cohort."""
    release = root / "outputs/shadow_brightening/shadow_evidence.zip"
    check(
        sha256(release) == "d14f253dfcc4f3a073b5813001126845899c8a9f95aad9d4067fc0f89013d483",
        "Earlier raw baseline release changed",
    )
    with zipfile.ZipFile(release) as z:
        data = [
            pd.read_csv(BytesIO(z.read(f"outputs/shadow_brightening/{kind}_by_scene.csv")))
            for kind in ("geometry", "rgb")
        ]
    physical, rgb = data
    raw = physical[(physical.arm == "raw") & physical.region.isin(REGIONS)].merge(
        rgb[rgb.arm == "raw"], on=["scene", "arm"], validate="many_to_one"
    )
    check(len(raw) == 12 and set(raw.scene) == set(SCENES), "Unmatched raw baseline on archived seeds")
    direct = means[means.group == "original"]
    return pd.concat([direct, raw.assign(group="original")], ignore_index=True)[direct.columns]


def command_flags(cmd):
    # Only scene-source and output paths differ; verify every downstream option in order.
    return cmd[cmd.index("-m") + 2 :]


def scene_measurements(root, scene):
    from backend import center_image
    from data import DTU

    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    _, (frames, _, _, _), ref_sha = load_reference(root, src, cfg, scene)
    _, masks, registration = support(root, scene)
    check(registration["scan_reference_sha256"] == ref_sha, "Physical reference mismatch")
    views, rgb, inputs, shared, records, models, destinations, flags = [], [], [], [], {}, [], {}, {}
    reference = read_json(runs(root, scene, "capped")[0][0] / "manifest.json")
    cfg_sha = sha256(src / "E3/manifest.json")
    datasets = {}
    for arm in ARMS:
        for run, seeds in runs(root, scene, arm):
            manifest_path = run / "manifest.json"
            m = read_json(manifest_path)
            common = (
                "settings",
                "scene",
                "renderer",
                "source_sha256",
                "python",
                "torch",
                "gpu",
                "cuda",
                "heldout",
                "steps",
            )
            check(all(m[k] == reference[k] for k in common), f"Unmatched settings on {arm}/{scene}")
            check(
                m["seeds"] == list(seeds)
                and m["fixed_reference_sha256"] == ref_sha
                and m["source_manifest_sha256"] == cfg_sha
                and m["settings"] == dict(cfg["training"], iterations=6000),
                "Different seeds, dataset, reference or optimizer",
            )
            check(
                m["heldout"] == [12, 19, 28]
                and not set(cfg["training_views"]).intersection(m["heldout"]),
                "Camera split changed",
            )
            complete = read_json(run / "complete.json")
            check(
                complete
                == dict(runs=len(seeds), evaluations=len(seeds), inputs_and_reference_verified=True),
                f"Incomplete group {run}",
            )
            source = artifact_path(root, m["inputs"][arm])
            hashes = m["input_hashes"][arm]
            check(
                set(hashes) == set(reference["input_hashes"]["capped"])
                and all(sha256(source / name) == digest for name, digest in hashes.items()),
                "Input inventory/hash differs",
            )
            for name, digest in hashes.items():
                if name.startswith("sparse/") or name == f"images/{cfg['anchor']:03}.png":
                    check(
                        digest == reference["input_hashes"]["capped"][name],
                        "Sparse data or anchor differs",
                    )
            if arm in datasets:
                check(
                    all(sha256(datasets[arm] / n) == h for n, h in hashes.items()),
                    "Image bytes differ across cohorts",
                )
            datasets[arm] = source
            measured, fits, audit = audit_models(run, scene, arm, seeds, masks)
            views.extend(x for x in measured if x["region"] in REGIONS)
            models.extend(fits)
            records[f"{arm}/{seeds[0]}-{seeds[-1]}"] = dict(
                manifest_sha256=sha256(manifest_path), evidence=audit
            )
            for seed in seeds:
                model = run / f"seed_{seed}/{arm}"
                cmd = read_json(model / "training.json")["command"]
                check(
                    cmd[2:4] == ["_train", str(seed)]
                    and Path(cmd[4]).name == "train.py"
                    and artifact_path(root, cmd[cmd.index("-s") + 1]) == source
                    and artifact_path(root, cmd[cmd.index("-m") + 1]) == model / "model",
                    "Wrong fit command",
                )
                check(
                    f"Applied training RNG seed {seed} "
                    in (model / "train.log").read_text(errors="replace"),
                    "Missing seed",
                )
                flags[arm, seed] = command_flags(cmd)
                ev = model / "evaluation_6000"
                destinations[arm, seed] = ev
                mm = read_json(ev / "metrics.json")
                for v, (target, _, valid) in frames.items():
                    verified = rgb_check(
                        ev / f"render_{v:03}.png", target, valid, mm["views"][str(v)]["heldout_rgb"]
                    )
                    rgb.append(dict(scene=scene, arm=arm, seed=seed, view=v, **verified))
    for seed in SEEDS:
        check(flags["capped", seed] == flags["chroma", seed], "Different 3DGS flags")
        for v, (_, z, fg) in masks.items():
            maps = {}
            for arm in ARMS:
                with np.load(destinations[arm, seed] / f"geometry_{v:03d}.npz") as arrays:
                    maps[arm] = arrays["depth"]
            for name, region in zip(REGIONS, (np.isfinite(z) & (z > 0), fg)):
                row = paired_rays(maps["capped"], maps["chroma"], z, region)
                shared.append(dict(scene=scene, seed=seed, view=v, region=name, **row))
    data = DTU(root / "work/data", scene, cfg["width"])
    for v in cfg["training_views"]:
        if v == cfg["anchor"]:
            continue
        target, camera = data.image(v, cfg["canonical_light"])
        target, _, valid = center_image(target, camera)
        for arm in ARMS:
            with Image.open(datasets[arm] / f"images/{v:03}.png") as img:
                diff = (np.asarray(img.convert("RGB"), dtype=float)[valid] - target[valid]) / 255
            inputs.append(
                dict(
                    scene=scene,
                    arm=arm,
                    view=v,
                    channels=diff.size,
                    squared_error=np.square(diff).sum(),
                    psnr_db=-10 * np.log10(np.square(diff).mean()),
                )
            )
    return views, rgb, shared, inputs, models, records


def summarize(rows, common):
    seeds = rows.groupby(["scene", "seed", "region", "arm"])[METRICS].mean()
    shared = common.groupby(["scene", "seed", "region"])[
        ["common_fraction", "common_depth_gain_mm"]
    ].mean()
    delta = seeds.xs("chroma", level="arm") - seeds.xs("capped", level="arm")
    pairs = (
        pd.DataFrame(
            dict(
                depth_gain_mm=delta.mae_mm,
                opacity20_delta=-delta.opacity20,
                coverage_delta_pp=-100 * delta.coverage,
                psnr_db_gain=-delta.psnr_db,
            )
        )
        .join(shared)
        .reset_index()
    )
    summary, means, tests = [], [], []
    for name, values in (("original", SEEDS[:3]), ("fresh", SEEDS[3:]), ("combined", SEEDS)):
        ss = seeds.reset_index()
        means.append(
            ss[ss.seed.isin(values)]
            .groupby(["scene", "region", "arm"])[METRICS]
            .mean()
            .reset_index()
            .assign(group=name)
        )
        for (scene, region), block in pairs[pairs.seed.isin(values)].groupby(["scene", "region"]):
            avg = block.drop(columns=["scene", "seed", "region"]).mean().to_dict()
            wins = int((block.depth_gain_mm > 0).sum())
            gate = (
                (
                    avg["depth_gain_mm"] >= 2
                    and wins >= 2
                    and avg["opacity20_delta"] <= 0.005
                    and avg["coverage_delta_pp"] >= -0.5
                )
                if len(values) == 3
                else None
            )
            summary.append(
                dict(group=name, scene=scene, region=region, positive_seeds=wins, meets_rule=gate, **avg)
            )
    summary = pd.DataFrame(summary)
    for (group, region), block in summary.groupby(["group", "region"]):
        tests.append(
            dict(
                group=group,
                region=region,
                mean_gain_mm=block.depth_gain_mm.mean(),
                median_gain_mm=block.depth_gain_mm.median(),
                opacity20_delta=block.opacity20_delta.mean(),
                coverage_delta_pp=block.coverage_delta_pp.mean(),
                shared_gain_mm=block.common_depth_gain_mm.mean(),
                **sign_result(block.depth_gain_mm),
            )
        )
    means = pd.concat(means, ignore_index=True)
    return seeds.reset_index(), pairs, summary, means, pd.DataFrame(tests)


def main(root):
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    out = root / "outputs/published_comparison"
    old, oldrgb = load_prior(root)
    rows, rgb, common, photos, models, audit = [], [], [], [], [], {}
    for scene in SCENES:
        a, b, c, d, e, f = scene_measurements(root, scene)
        rows.extend(a)
        rgb.extend(b)
        common.extend(c)
        photos.extend(d)
        models.extend(e)
        audit[str(scene)] = f
        print("Verified", scene, flush=True)
    rows, rgb, common, photos = map(pd.DataFrame, (rows, rgb, common, photos))
    check(
        len(rows) == 432
        and len(rgb) == 216
        and len(common) == 216
        and len(photos) == 132
        and len(models) == 72,
        "Incomplete evidence",
    )
    base = old[(old.arm == "capped") & old.region.isin(REGIONS)].set_index(KEY).sort_index()
    recomputed = rows[rows.arm == "capped"].set_index(KEY).sort_index()
    check(base.index.equals(recomputed.index), "Archived rows do not align")
    cols = ["mae_mm", "opacity20", "coverage", "bias_mm", "rays"]
    np.testing.assert_allclose(base[cols], recomputed[cols], rtol=1e-12, atol=1e-10)
    rgb_keys = ["scene", "seed", "view"]
    a = oldrgb[oldrgb.arm == "capped"].set_index(rgb_keys).sort_index()
    b = rgb[rgb.arm == "capped"].set_index(rgb_keys).sort_index()
    check(
        a.index.equals(b.index) and a.render_sha256.equals(b.render_sha256),
        "Archived RGB renders differ",
    )
    seeds, pairs, contrasts, means, tests = summarize(rows, common)
    overall = means.groupby(["group", "arm", "region"], as_index=False)[METRICS].mean()
    image_scores = (
        photos.groupby(["scene", "arm"])
        .agg(
            channels=("channels", "sum"),
            squared_error=("squared_error", "sum"),
            psnr_db=("psnr_db", "mean"),
        )
        .reset_index()
    )
    image_scores["rmse"] = np.sqrt(image_scores.squared_error / image_scores.channels)
    tables = dict(
        by_camera=rows,
        rgb_by_camera=rgb,
        common_by_camera=common,
        by_seed=seeds,
        paired_seeds=pairs,
        contrasts=contrasts,
        by_scene=means,
        overall=overall,
        sign_tests=tests,
        input_by_camera=photos,
        input_by_scene=image_scores,
        reconstructions=pd.DataFrame(models),
        raw_context_seeds_0_2=raw_context(root, means),
    )
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "geometry_audit.json", audit)
    write_json(
        out / "result_hashes.json",
        dict(
            prior_release_sha256=PRIOR_SHA,
            scorer_sha256=sha256(Path(__file__)),
            files={n + ".csv": sha256(out / f"{n}.csv") for n in tables},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
