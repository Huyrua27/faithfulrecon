"""Audit and score the frozen six-object shadow correction experiment on CPU."""
import argparse
from hashlib import sha256 as hash_bytes
from itertools import combinations
from math import comb
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

from replicate_training_seeds import load_reference, read_json, sha256, write_json
from rescore_teammate import support
from shadow_geometry import ARMS, SCENES, location
from summarize_gate import compare
from target_grid_score import audit_models


SEEDS = (0, 1, 2)
HELDOUT = (12, 19, 28)
REGIONS = ("full scan", "object")
CONTRASTS = (
    ("direct_one", "current"),
    ("direct_two", "direct_one"),
    ("direct_two", "raw"),
    ("direct_two", "current"),
)
SPARSE = ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.ply")
MATCHED = (
    "scene", "heldout", "seeds", "steps", "settings", "renderer", "python", "gpu", "cuda",
    "torch", "fixed_reference_sha256", "source_manifest_sha256", "source_sha256",
)


def check(condition, description):
    if not condition:
        raise ValueError(description)


def paired_rays(candidate, reference, scan_depth, region):
    """Measure both reconstructions on the identical positive, finite depth pixels."""
    check(region.shape == candidate.shape == reference.shape == scan_depth.shape, "Map shapes differ")
    c = region & np.isfinite(candidate) & (candidate > 0)
    r = region & np.isfinite(reference) & (reference > 0)
    shared = c & r
    n = int(shared.sum())
    total = int(region.sum())
    check(total > 0 and n > 0, "Common-ray MAE undefined for empty support")
    target = scan_depth[shared].astype(np.float64)
    c_mae = float(np.abs(candidate[shared].astype(np.float64) - target).mean() * 1000)
    r_mae = float(np.abs(reference[shared].astype(np.float64) - target).mean() * 1000)
    return dict(reference_rays=total, candidate_valid=int(c.sum()), reference_valid=int(r.sum()),
                common_rays=n, common_fraction=n / total, candidate_mm=c_mae, reference_mm=r_mae,
                common_depth_gain_mm=r_mae - c_mae)


def sign_result(gains):
    x = np.asarray(gains, dtype=float)
    check(x.shape == (len(SCENES),) and np.isfinite(x).all(), "Expected six finite scene gains")
    wins = int((x > 0).sum())
    n = int((x != 0).sum())
    return dict(wins=wins, non_tied=n, ties=len(x)-n,
                one_sided_sign_p=sum(comb(n, k) for k in range(wins, n + 1)) / 2**n)


def manifest_check(root, run, src, scene, arm, cfg, raw, ref_hash):
    manifest = read_json(run / "manifest.json")
    check(all(manifest[k] == raw[k] for k in MATCHED), f"Unmatched manifest {scene}/{arm}")
    check(manifest["scene"] == scene and manifest["heldout"] == list(HELDOUT)
          and manifest["seeds"] == list(SEEDS) and manifest["steps"] == [6000], "Unexpected run recipe")
    check(manifest["settings"] == dict(cfg["training"], iterations=6000), "Optimizer settings differ")
    check(manifest["fixed_reference_sha256"] == ref_hash and
          manifest["source_manifest_sha256"] == sha256(src / "E3/manifest.json"), "Changed input reference")
    check(read_json(run / "complete.json") == {
        "runs": 3, "evaluations": 3, "inputs_and_reference_verified": True
    }, f"Incomplete {scene}/{arm}")
    check(set(manifest["inputs"]) == set(manifest["input_hashes"]) == {arm}, "Arm mismatch")
    source = Path(manifest["inputs"][arm])
    files = manifest["input_hashes"][arm]
    names = {f"images/{v:03}.png" for v in cfg["training_views"]}
    check(set(files) == names | set(SPARSE), "Training view or sparse file missing")
    check({p.name for p in (source / "images").iterdir()} ==
          {Path(n).name for n in names}, "Unexpected image in 3DGS inputs")
    for name, fingerprint in files.items():
        check(sha256(source / name) == fingerprint, f"Modified {scene}/{arm}/{name}")
    anchor = f"images/{cfg['anchor']:03}.png"
    for name in (*SPARSE, anchor):
        check(files[name] == raw["input_hashes"]["raw"][name], "Sparse model or anchor mismatch")
    for name, expected in manifest["source_sha256"].items():
        script = Path(__file__).with_name(name) if name in (
            "geometry_trajectories.py", "replicate_training_seeds.py"
        ) else root / "outputs/research" / name
        check(sha256(script) == expected, f"Evaluator or launcher differs: {name}")
    for seed in SEEDS:
        model = run / f"seed_{seed}" / arm
        cmd = read_json(model / "training.json")["command"]
        check(cmd[2:4] == ["_train", str(seed)], "Wrong actual training seed")
        check(Path(cmd[cmd.index("-s")+1]).resolve() == source.resolve(), "Wrong input in training command")
        check(Path(cmd[cmd.index("-m")+1]).resolve() == (model/"model").resolve(), "Wrong model path")
        for name, value in {**manifest["settings"], "depth_l1_weight_init": 0,
                            "depth_l1_weight_final": 0, "resolution": 1}.items():
            check(float(cmd[cmd.index("--" + name) + 1]) == value, f"Training flag differs: {name}")
    return manifest


def rgb_check(path, target, valid, stored):
    from pilot import photo_metrics

    with Image.open(path) as image:
        prediction = np.asarray(image.convert("RGB"))
    check(prediction.shape == target.shape and valid.any(), "Held-out RGB shape or validity")
    delta = (prediction[valid].astype(float) - target[valid].astype(float)) / 255
    mse = float(np.square(delta).mean())
    psnr = float(-10 * np.log10(mse)) if mse else float("inf")
    check((stored["psnr_db"] is None and mse == 0) or (
          stored["psnr_db"] is not None and abs(psnr - stored["psnr_db"]) < 1e-8), "RGB PSNR mismatch")
    score = photo_metrics(np.where(valid[..., None], prediction, target), target)["ssim"]
    check(abs(score - stored["ssim"]) < 1e-8, "RGB SSIM mismatch")
    return dict(psnr_db=psnr, ssim=score, valid_rgb_pixels=int(valid.sum()), render_sha256=sha256(path),
                decoded_rgb_sha256=hash_bytes(prediction.tobytes()).hexdigest())


def scene_rows(root, scene):
    from backend import center_image
    from data import DTU

    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    fixed = read_json(root / "outputs/research/pilot_12_views.json")
    for key in ("training_views", "initialization_views", "heldout_views", "width", "canonical_light",
                "mixed_lighting", "anchor", "training", "free_space_tolerances_m", "free_space_bin_m"):
        check(cfg[key] == fixed[key], f"Mismatch in fixed {scene} {key}")
    check(len(set(cfg["training_views"])) == 12 and cfg["anchor"] == 18 and
          len(set(cfg["training_views"]) & set(HELDOUT)) == 0, "Unexpected camera split")
    _, (frames, _, _, _), ref_hash = load_reference(root, src, cfg, scene)
    _, masks, registration = support(root, scene)
    check(set(masks) == set(HELDOUT) and registration["scan_reference_sha256"] == ref_hash,
          "Registration uses another reference")
    mask_dir = root / f"work/object-masks/scan{scene}"
    provenance = read_json(mask_dir / "provenance.json")
    check(provenance["scene"] == scene and provenance["heldout_physical_views"] == list(HELDOUT)
          and registration["mask_source"] == provenance["source_url"], "Unexpected mask source")
    for name, fingerprint in provenance["sha256"].items():
        check(sha256(mask_dir/name) == fingerprint, f"Mask release mismatch on {scene}/{name}")
    check(registration["camera_sha256"] == provenance["sha256"]["cameras.npz"], "Camera release mismatch")
    for view in HELDOUT:
        check(registration["views"][view]["mask_sha256"] == provenance["sha256"][f"mask/{view-1:03}.png"],
              f"Registered mask mismatch on {scene}/{view}")
    raw = read_json(location(root, scene, "raw") / "manifest.json")
    dataset = DTU(root / "work/data", scene, cfg["width"])
    originals = {
        v: dataset.image(v, cfg["mixed_lighting"][str(v)]) for v in cfg["training_views"]
    }
    exports = root / f"work/shadow-exports/scan{scene}"
    freeze = read_json(exports / "manifest.json")
    model_dir = root / "outputs/shadow_brightening/model"
    training = read_json(model_dir / "training.json")
    check(freeze["source_sha256"] == training["source_sha256"] == sha256(model_dir / "training_source.py")
          and freeze["protocol_sha256"] == training["protocol_sha256"] == sha256(model_dir / "protocol.md"),
          "Preprocessing code or selection protocol differs")
    check(freeze["base_sha256"] == training["base_sha256"] == sha256(root / "outputs/selective_model/selective.pt")
          and freeze["input_sha256"] == sha256(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz"),
          "Base predictor or inference observations differ")
    check(freeze["scene"] == scene and freeze["cameras"] == cfg["training_views"] and freeze["anchor"] == 18,
          "Frozen export camera assignment differs")
    for fitted in training["runs"]:
        name = fitted["arm"]
        validation = freeze["checks"][name]
        check(validation["weights_sha256"] == fitted["sha256"] == sha256(model_dir / f"{name}.pt")
              and validation["step"] == fitted["selected"], "Frozen weights or validation step differs")
    by_camera, rgb, common, models = [], [], [], []
    audit = dict(registration=registration, reference_sha256=ref_hash,
                 mask_provenance_sha256=sha256(mask_dir / "provenance.json"),
                 export_manifest_sha256=sha256(exports / "manifest.json"), runs={})
    decoded = {}
    depths = {}
    for arm in ARMS:
        run = location(root, scene, arm)
        manifest = manifest_check(root, run, src, scene, arm, cfg, raw, ref_hash)
        input_folder = Path(manifest["inputs"][arm])
        files = freeze["images"][arm]
        decoded[arm] = {}
        check(set(files) == {f"{v:03}.png" for v in originals}, "Wrong set of frozen exports")
        for view, (original, camera) in originals.items():
            file = f"{view:03}.png"
            path = exports / arm / "predicted" / file
            check(sha256(path) == files[file], "Frozen export changed")
            with Image.open(path) as image:
                frame = np.asarray(image.convert("RGB"))
            if arm == "raw" or view == cfg["anchor"]:
                np.testing.assert_array_equal(frame, original)
            with Image.open(input_folder / "images" / file) as image:
                centered = np.asarray(image.convert("RGB"))
                np.testing.assert_array_equal(center_image(frame, camera)[0], centered)
            decoded[arm][view] = (
                hash_bytes(frame.tobytes()).hexdigest(), hash_bytes(centered.tobytes()).hexdigest()
            )
        rows, records, evidence = audit_models(run, scene, arm, SEEDS, masks)
        for row in rows:
            if row["region"] in REGIONS:
                for key in ("psnr_db", "ssim"):
                    row.pop(key)
                by_camera.append(row)
        models.extend(records)
        audit["runs"][arm] = dict(manifest_sha256=sha256(run / "manifest.json"), models=evidence,
                                  input_decoded_sha256=decoded[arm])
        for seed in SEEDS:
            ev = run / f"seed_{seed}" / arm / "evaluation_6000"
            reported = read_json(ev / "metrics.json")
            for view, (_, scan, _) in masks.items():
                target, _, valid = frames[view]
                values = rgb_check(ev / f"render_{view:03}.png", target, valid,
                                   reported["views"][str(view)]["heldout_rgb"])
                rgb.append(dict(scene=scene, arm=arm, seed=seed, view=view, **values))
                with np.load(ev / f"geometry_{view:03}.npz", allow_pickle=False) as data:
                    check(data["depth"].shape == data["premature_0.02"].shape == scan.shape,
                          "Geometry shape mismatch")
                    opacity = data["premature_0.02"][np.isfinite(scan) & (scan > 0)]
                    check(((opacity >= -1e-6) & (opacity <= 1 + 1e-6)).all(), "Invalid opacity")
                    depths[arm, seed, view] = data["depth"]
    for candidate, reference in CONTRASTS:
        for seed in SEEDS:
            for view, (_, scan, obj) in masks.items():
                for region, mask in (("full scan", np.isfinite(scan) & (scan > 0)), ("object", obj)):
                    scores = paired_rays(depths[candidate, seed, view], depths[reference, seed, view], scan, mask)
                    common.append(dict(scene=scene, candidate=candidate, reference=reference, seed=seed,
                                       view=view, region=region, **scores))
    identity = []
    for a, b in combinations(ARMS, 2):
        original = sum(decoded[a][v][0] == decoded[b][v][0] for v in originals)
        centered = sum(decoded[a][v][1] == decoded[b][v][1] for v in originals)
        identity.append(dict(scene=scene, arm_a=a, arm_b=b, identical_export_views=original,
                             identical_training_views=centered, same_3dgs_inputs=centered == len(originals)))
    return by_camera, rgb, common, models, audit, identity


def summarize(geometry, common):
    metrics = ["mae_mm", "bias_mm", "coverage", "opacity20"]
    keys = ["scene", "region", "arm", "seed"]
    check(not geometry.duplicated(keys + ["view"]).any() and
          (geometry.groupby(keys).size() == len(HELDOUT)).all(), "Incomplete camera block")
    values = geometry.groupby(keys, as_index=False)[metrics].mean().assign(step=6000)
    common_keys = ["scene", "region", "candidate", "reference", "seed"]
    sensitivity = common.groupby(common_keys, as_index=False)[["common_depth_gain_mm", "common_fraction"]].mean()
    paired, comparisons = [], []
    for (scene, region), group in values.groupby(["scene", "region"]):
        for a, b in CONTRASTS:
            quality = compare(group.to_dict("records"), a, b, scene)
            check(quality["n_seed"] == len(SEEDS), "Incomplete seed pairing")
            by_arm = group.set_index(["arm", "seed"])
            for seed in SEEDS:
                c, r = by_arm.loc[(a, seed)], by_arm.loc[(b, seed)]
                paired.append(dict(scene=scene, region=region, candidate=a, reference=b, seed=seed,
                                   depth_gain_mm=r.mae_mm-c.mae_mm, opacity20_delta=c.opacity20-r.opacity20,
                                   coverage_delta_pp=100*(c.coverage-r.coverage)))
            comparisons.append(dict(region=region, **quality))
    paired = pd.DataFrame(paired).merge(sensitivity, on=common_keys, validate="one_to_one")
    keys = common_keys[:-1]
    delta = paired.groupby(keys, as_index=False)[["common_depth_gain_mm", "common_fraction"]].mean()
    table = pd.DataFrame(comparisons).merge(delta, on=keys, validate="one_to_one")
    check(len(paired) == len(SCENES)*len(REGIONS)*len(CONTRASTS)*len(SEEDS), "Missing seed comparison")
    tests = []
    for (region, a, b), group in table.groupby(["region", "candidate", "reference"]):
        check(set(group.scene) == set(SCENES), "Unexpected sign-test objects")
        tests.append(dict(region=region, candidate=a, reference=b, mean_depth_gain_mm=group.depth_gain_mm.mean(),
                          mean_common_gain_mm=group.common_depth_gain_mm.mean(),
                          engineering_passes=int(group.meets_rule.sum()), **sign_result(group.depth_gain_mm)))
    primary = table[table.candidate == "direct_two"]
    check((primary.groupby("scene").size() == 6).all(), "Six locked primary comparisons required per object")
    jointly = primary.groupby("scene").meets_rule.all()
    pass_ids = [int(n) for n in jointly[jointly].index]
    test = [t for t in tests if t["candidate"] == "direct_two"]
    check(len(test) == 6, "Missing primary endpoint")
    verdict = dict(scenes=list(SCENES), seeds=list(SEEDS), contrasts=tests, jointly_passing_scenes=pass_ids,
                   meets_general_benefit=len(pass_ids)>=4 and all(t["one_sided_sign_p"] < .05 for t in test))
    return values, paired, table, verdict


def repeatability(identity, seeds, models, rgb):
    """Treat identical decoded 3DGS training images and sparse inputs as repeats."""
    baseline = seeds.set_index(["scene", "arm", "seed", "region"])
    checkpoints = models.set_index(["scene", "arm", "seed"])["checkpoint"]
    view_hash = rgb.set_index(["scene", "arm", "seed", "view"])["decoded_rgb_sha256"]
    rows = []
    for row in identity.itertuples(index=False):
        if not row.same_3dgs_inputs:
            continue
        for seed in SEEDS:
            a = row.scene, row.arm_a, seed
            b = row.scene, row.arm_b, seed
            same_views = sum(view_hash[(*a, v)] == view_hash[(*b, v)] for v in HELDOUT)
            for region in REGIONS:
                x = baseline.loc[(*a, region)]
                y = baseline.loc[(*b, region)]
                rows.append((row.scene, row.arm_a, row.arm_b, seed, region, checkpoints[a] == checkpoints[b],
                             same_views, y.mae_mm-x.mae_mm, y.opacity20-x.opacity20, 100*(y.coverage-x.coverage)))
    return pd.DataFrame(rows, columns=["scene", "arm_a", "arm_b", "seed", "region", "same_checkpoint",
                                       "identical_rgb_renders", "mae_b_minus_a_mm", "opacity_b_minus_a",
                                       "coverage_b_minus_a_pp"])


def report(dest, verdict, comparisons, repeats, shared):
    passes = verdict["jointly_passing_scenes"]
    result = "met" if verdict["meets_general_benefit"] else "did not meet"
    text = ["# Independent geometry assessment of shadow brightening", "",
            f"The two-stop correction {result} the prespecified six-object criterion. "
            f"{len(passes)} of six objects passed the depth, opacity and coverage requirements on both "
            "supports against all three references. The criterion requires four such objects and "
            "six one-sided scene sign tests with p < 0.05.", ""]
    if passes:
        text += ["Objects passing every comparison were " + ", ".join(map(str, passes)) + ".", ""]
    text += ["Each reconstruction used the same 12 training cameras and 6,000 iterations. "
             "Measurements come from three separate held-out cameras with structured-light depth and "
             "registered foreground masks. Positive depth gains mean lower error for the candidate. "
             "Each scene has equal weight, and each seed weights its three cameras equally.", "",
             "| Candidate | Reference | Support | Mean depth gain (mm) | Same-ray gain (mm) | "
             "Engineering passes | Positive directions / non-ties | One-sided p |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for item in verdict["contrasts"]:
        text.append("| {candidate} | {reference} | {region} | {mean_depth_gain_mm:+.2f} | "
                    "{mean_common_gain_mm:+.2f} | {engineering_passes}/6 | {wins}/{non_tied} | "
                    "{one_sided_sign_p:.4f} |".format(**item))
    diff = np.abs(comparisons.depth_gain_mm - comparisons.common_depth_gain_mm).max()
    text += ["", "## Shared-ray sensitivity and rendering", "",
             f"Across all 48 object, support and method comparisons, the largest change in depth gain "
             f"after restricting both methods to shared valid depth rays was {diff:.4f} mm. The minimum "
             f"common valid fraction for any camera, seed, support and comparison was {shared.common_fraction.min():.6f}. "
             "Foreground and full-scan geometry use their own measured supports. RGB PSNR is scored on "
             "valid centered image pixels. SSIM uses the original evaluator's target-filled image borders. "
             "Both RGB measures cover the full camera image. [Held-out RGB](rgb_by_scene.csv) · "
             "[Shared counts and errors](common_rays_by_camera.csv)", "", "## Identical-input repeats", ""]
    if repeats.empty:
        text.append("None of the six arm pairs had identical centered input RGB across all 12 views of an object. "
                    "This trial therefore provides no identical-input estimate of backend repeatability.")
    else:
        pairs = repeats[["scene", "arm_a", "arm_b"]].drop_duplicates()
        text.append(f"{len(pairs)} object–arm pairs supplied identical decoded image sets and the same sparse "
                    "initialization. For these pairs the following differences arise between independent "
                    "reconstructions with the same requested seed.")
        text += ["", "| Support | Paired runs | Mean absolute depth difference (mm) | Maximum (mm) |",
                 "|---|---:|---:|---:|"]
        for region, rows in repeats.groupby("region"):
            d = rows.mae_b_minus_a_mm.abs()
            text.append(f"| {region} | {len(d)} | {d.mean():.2f} | {d.max():.2f} |")
    text += ["", "[Input identity](input_identity.csv) · [Identical-input repeats](identical_input_repeatability.csv) · "
             "[Per-object gates and guardrail changes](comparisons.csv) · [Paired seed effects](paired_seeds.csv) · "
             "[Audit of fixed inputs and references](geometry_audit.json)", ""]
    (dest / "geometry_report.md").write_text("\n".join(text), encoding="utf-8")


def main(root):
    import torch
    check(__debug__, "Run the shared geometry verifier with Python assertions enabled")
    torch.set_num_threads(2)
    sys.path[:0] = [str(root / "outputs/research"), str(root / "work/vendor")]
    out = root / "outputs/shadow_brightening"
    geometry, renders, rays, models, identity, audit = [], [], [], [], [], {}
    for scene in SCENES:
        view, rgb, shared, model, evidence, same = scene_rows(root, scene)
        geometry.extend(view)
        renders.extend(rgb)
        rays.extend(shared)
        models.extend(model)
        identity.extend(same)
        audit[str(scene)] = evidence
        print(f"Verified scan {scene}", flush=True)
    check(len(models)==72 and len(geometry)==432 and len(renders)==216 and len(rays)==432, "Incomplete trial")
    geometry, rgb, shared = map(pd.DataFrame, (geometry, renders, rays))
    seeds, pairs, comparisons, verdict = summarize(geometry, shared)
    numeric = ["mae_mm", "bias_mm", "coverage", "opacity20"]
    scenes = seeds.groupby(["scene","region","arm"], as_index=False)[numeric].mean()
    rgb_scene = rgb.groupby(["scene","arm"], as_index=False)[["psnr_db","ssim"]].mean()
    models = pd.DataFrame(models)
    identity = pd.DataFrame(identity)
    repeats = repeatability(identity, seeds, models, rgb)
    outputs = {
        "geometry_by_camera": geometry, "rgb_by_camera": rgb, "common_rays_by_camera": shared,
        "reconstructions": models, "geometry_by_seed": seeds, "geometry_by_scene": scenes,
        "rgb_by_scene": rgb_scene, "paired_seeds": pairs, "comparisons": comparisons,
        "scene_sign_tests": pd.DataFrame(verdict["contrasts"]), "input_identity": identity,
        "identical_input_repeatability": repeats,
    }
    verdict.update(reconstructions=len(models), scorer_sha256=sha256(Path(__file__)),
                   protocol_sha256=sha256(out / "protocol.md"), model_protocol_sha256=sha256(out / "model/protocol.md"))
    with TemporaryDirectory(dir=out, prefix="scoring-") as tmp:
        stage = Path(tmp)
        for name, frame in outputs.items():
            frame.to_csv(stage / (name + ".csv"), index=False)
        write_json(stage / "geometry_audit.json", audit)
        report(stage, verdict, comparisons, repeats, shared)
        files = sorted(stage.iterdir())
        verdict["evidence_sha256"] = sha256(stage / "geometry_audit.json")
        verdict["file_sha256"] = {p.name: sha256(p) for p in files}
        write_json(stage / "geometry_verdict.json", verdict)
        # Publish the checksummed verdict last. Readers can detect any incomplete update.
        for p in [*files, stage / "geometry_verdict.json"]:
            p.replace(out / p.name)
    print(verdict, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
