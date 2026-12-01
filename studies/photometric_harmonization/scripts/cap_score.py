"""Recompute paired depth and premature opacity for the same-weight gain-cap intervention."""
import argparse
import hashlib
from math import comb
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from cap_geometry import GROUPS, location
from cap_paths import artifact_path
from replicate_training_seeds import load_reference, read_json, sha256, write_json
from rescore_teammate import scores, support
from shadow_geometry import SCENES
from shadow_score import HELDOUT, MATCHED, SPARSE, check, paired_rays, rgb_check
from summarize_gate import compare
from target_grid_score import audit_models


REGIONS = ("full scan", "object", "shadow surface")
WEIGHTS = "06deea5877887dbc9366fb7089d3b1712903ce6018dd74d091447f462f6ee229"
TRIAL = "outputs/shadow_cap"
PRIOR = "outputs/shadow_brightening"
ARCHIVE_SHA = "d14f253dfcc4f3a073b5813001126845899c8a9f95aad9d4067fc0f89013d483"


def files_for(root, scene, arm, group):
    if arm == "full" and group == "original":
        return root / f"work/shadow-runs/scan{scene}/direct_two", "direct_two"
    return location(root,scene,arm,group), arm


def archived_reference(root):
    folder = root / PRIOR
    release = folder / "shadow_evidence.zip"
    check(sha256(release) == ARCHIVE_SHA, "Different prior experiment release")
    names = ("geometry_audit.json", "shadow_surface_manifest.json", "shadow_surface_masks.npz",
             "shadow_surface_protocol.md", "shadow_surface_coverage.csv", "geometry_by_camera.csv",
             "shadow_surface_by_camera.csv")
    with zipfile.ZipFile(release) as archive:
        for name in names:
            with archive.open(f"{PRIOR}/{name}") as member:
                check(hashlib.file_digest(member, "sha256").hexdigest() == sha256(folder / name),
                      f"Prior evidence changed: {name}")
    shadow = read_json(folder / "shadow_surface_manifest.json")
    check(shadow["masks_sha256"] == sha256(folder / "shadow_surface_masks.npz") and
          shadow["protocol_sha256"] == sha256(folder / "shadow_surface_protocol.md"), "Shadow mask changed")
    check(sha256(folder / "model/direct_two.pt") == WEIGHTS, "Frozen correction checkpoint changed")
    return read_json(folder / "geometry_audit.json"), shadow


def verify_run(root, scene, arm, group, historical, cfg, data_source, reference_sha, old_audit):
    run, label = files_for(root, scene, arm, group)
    record = read_json(run / "manifest.json")
    check(all(record[k] == historical[k] for k in MATCHED if k != "seeds"),
          f"Trajectory settings differ on {scene}/{arm}/{group}")
    check(record["seeds"] == list(GROUPS[group]) and record["scene"] == scene and record["steps"] == [6000]
          and record["heldout"] == list(HELDOUT) and record["settings"] == dict(cfg["training"], iterations=6000),
          "Unexpected scene, camera, seed, or optimizer settings")
    check(record["source_manifest_sha256"] == sha256(data_source / "E3/manifest.json") and
          record["fixed_reference_sha256"] == reference_sha, "Reference or source manifest changed")
    check(read_json(run / "complete.json") == dict(runs=3, evaluations=3, inputs_and_reference_verified=True),
          f"Incomplete trajectory {run}")
    check(set(record["inputs"]) == set(record["input_hashes"]) == {label}, "Unexpected trajectory arm")
    files = record["input_hashes"][label]
    expected = {f"images/{v:03}.png" for v in cfg["training_views"]}
    check(set(files) == set(SPARSE) | expected, "Different input camera set")
    path = artifact_path(root, record["inputs"][label])
    check({f.name for f in (path / "images").iterdir()} == {Path(f).name for f in expected},
          "Untracked or missing training image")
    for name, digest in files.items():
        check(sha256(path / name) == digest, f"Training input changed: {path/name}")
    for name in (*SPARSE, f"images/{cfg['anchor']:03}.png"):
        check(files[name] == historical["input_hashes"]["direct_two"][name], "Changed sparse model or anchor")
    for name, digest in record["source_sha256"].items():
        script = Path(__file__).with_name(name) if name in ("geometry_trajectories.py", "replicate_training_seeds.py") else root / "outputs/research" / name
        check(sha256(script) == digest, f"Launcher or evaluator changed: {name}")
    for seed in GROUPS[group]:
        model = run / f"seed_{seed}/{label}"
        cmd = read_json(model/"training.json")["command"]
        check(cmd[2:4] == ["_train", str(seed)] and artifact_path(root, cmd[cmd.index("-s")+1]) == path
              and artifact_path(root, cmd[cmd.index("-m")+1]) == (model/"model").resolve(), "Training command mismatch")
        for key, value in {**record["settings"], "depth_l1_weight_init": 0,
                           "depth_l1_weight_final": 0, "resolution": 1}.items():
            check(float(cmd[cmd.index("--"+key)+1]) == value, f"Actual optimizer flag differs: {key}")
    if arm == "full":
        check(files == historical["input_hashes"]["direct_two"], "Full arm inputs differ from earlier direct-two")
    if arm == "full" and group == "original":
        check(sha256(run/"manifest.json") == old_audit["runs"]["direct_two"]["manifest_sha256"], "Archived run mismatch")
    return record


def verify_image_source(folder, files, source, originals, anchor):
    from backend import center_image

    check(set(files) == {f"{v:03}.png" for v in originals}, "Wrong frozen photo set")
    for v, (raw, camera) in originals.items():
        name = f"{v:03}.png"
        p = folder / name
        check(sha256(p) == files[name], f"Frozen export changed: {p}")
        with Image.open(p) as image:
            frame = np.asarray(image.convert("RGB"))
        if v == anchor:
            np.testing.assert_array_equal(frame, raw)
        with Image.open(source / "images" / name) as image:
            np.testing.assert_array_equal(center_image(frame, camera)[0], np.asarray(image.convert("RGB")))


def score_object(root, scene, old_proof, shadow_meta, frozen_masks):
    from data import DTU

    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    _, (frames, _, _, _), ref_hash = load_reference(root, src, cfg, scene)
    _, masks, reg = support(root, scene)
    archived = old_proof[str(scene)]
    check(ref_hash == reg["scan_reference_sha256"] == archived["reference_sha256"] ==
          shadow_meta["scenes"][str(scene)]["registered_reference"] and set(masks) == set(HELDOUT),
          "Changed physical reference")
    check(reg["camera_sha256"] == archived["registration"]["camera_sha256"], "Foreground camera file changed")
    for view in HELDOUT:
        check(reg["views"][view]["mask_sha256"] == archived["registration"]["views"][str(view)]["mask_sha256"],
              "Foreground mask changed")
    check(set(cfg["heldout_views"]) == set(HELDOUT) and len(cfg["training_views"]) == 12 and
          not set(cfg["training_views"]).intersection(HELDOUT) and cfg["anchor"] == 18, "Camera split mismatch")
    dataset = DTU(root/"work/data", scene, cfg["width"])
    originals = {v: dataset.image(v, cfg["mixed_lighting"][str(v)]) for v in cfg["training_views"]}
    historical = read_json(files_for(root, scene, "full", "original")[0]/"manifest.json")
    export = root / f"work/shadow-cap-exports/scan{scene}"
    manifest = read_json(export / "manifest.json")
    old_export = root / f"work/shadow-exports/scan{scene}"
    prior_export = read_json(old_export / "manifest.json")
    check(manifest["weights_sha256"] == WEIGHTS == prior_export["checks"]["direct_two"]["weights_sha256"] and
          manifest["images"]["full"] == prior_export["images"]["direct_two"] and
          manifest["previous_export_sha256"] == sha256(old_export / "manifest.json") == archived["export_manifest_sha256"],
          "Full-range inference differs from archived checkpoint or predictions")
    check(manifest["input_sha256"] == prior_export["input_sha256"] == sha256(root / f"work/selective-inputs/scan{scene}/mixed/inputs.npz")
          and manifest["base_sha256"] == prior_export["base_sha256"] == sha256(root / "outputs/selective_model/selective.pt")
          and manifest["nodes_sha256"] == sha256(old_export/"nodes.npz")
          and manifest["masks_sha256"] == sha256(export/"regions.npz")
          and manifest["support_sha256"] == shadow_meta["scenes"][str(scene)]["support_sha256"]
          and manifest["source_sha256"] == sha256(Path(__file__).with_name("shadow_cap_inputs.py")),
          "Gains, observations, support, frozen base or exporter changed")
    check(manifest["anchor"] == cfg["anchor"] and manifest["cameras"] == cfg["training_views"] and
          all(manifest[k] for k in ("source_nodes_exact","previous_full_png_hashes_exact","same_support",
                                    "unchanged_outside_overcap_linear_and_u8","anchor_exact")), "Cap invariants failed")
    rows, camera_rgb, model_rows, common, audit = [], [], [], [], {}
    expected_inputs = {}
    for group in ("original", "fresh"):
        seeds = GROUPS[group]
        depths = {}
        for arm in ("full", "capped"):
            run, label = files_for(root, scene, arm, group)
            run_meta = verify_run(root, scene, arm, group, historical, cfg, src, ref_hash, archived)
            inputs = run_meta["input_hashes"][label]
            check(inputs == expected_inputs.setdefault(arm, inputs), "Arm inputs differ between seed groups")
            if group == "original":
                verify_image_source(export/arm/"predicted", manifest["images"][arm], artifact_path(root,run_meta["inputs"][label]),
                                    originals, cfg["anchor"])
            records, models, proof = audit_models(run, scene, label, seeds, masks)
            if label == "direct_two":
                for seed in seeds:
                    key = f"{label}/{seed}"
                    archived_model = archived["runs"]["direct_two"]["models"][key]
                    check(proof[key]["checkpoint_sha256"] == archived_model["checkpoint_sha256"] and
                          {str(k): v for k, v in proof[key]["map_hashes"].items()} == archived_model["map_hashes"],
                          "Original checkpoint or geometry maps differ from released evidence")
            for item in records:
                if item["region"] in REGIONS[:2]:
                    rows.append({**{k:v for k,v in item.items() if k not in ("ssim","psnr_db")},
                                 "group":group, "arm":arm})
            model_rows.extend([{**m, "group":group, "arm":arm, "source_label":label} for m in models])
            audit[f"{arm}/{group}"] = dict(manifest_sha256=sha256(run/"manifest.json"), source_label=label, models=proof)
            for seed in seeds:
                ev = run / f"seed_{seed}/{label}/evaluation_6000"
                saved = read_json(ev / "metrics.json")
                for view, (_, z, obj) in masks.items():
                    target, _, valid = frames[view]
                    rgb = rgb_check(ev / f"render_{view:03}.png", target, valid, saved["views"][str(view)]["heldout_rgb"])
                    keys = dict(group=group, arm=arm, scene=scene, seed=seed, view=view)
                    camera_rgb.append(dict(**keys, **rgb))
                    with np.load(ev / f"geometry_{view:03}.npz") as datum:
                        depth = datum["depth"].astype(float)
                        op = datum["premature_0.02"]
                    depths[arm, seed, view] = depth
                    mask = frozen_masks[f"scan{scene}_view{view}"]
                    check(mask.dtype == bool and mask.shape == obj.shape and not np.any(mask & ~obj),
                          "Shadow mask no longer a foreground subset")
                    measured = np.isfinite(z) & (z > 0)
                    check(((op[measured] >= -1e-6) & (op[measured] <= 1+1e-6)).all(), "Invalid opacity")
                    keep = mask & np.isfinite(depth) & (depth > 0)
                    if keep.any():
                        m = scores(depth, op, z, mask)
                        rows.append(dict(**keys, region=REGIONS[2], mae_mm=m["mae_mm"], bias_mm=m["signed_bias_mm"],
                                         opacity20=m["opacity20"], coverage=m["depth_coverage"], rays=m["rays"]))
                    else:
                        rows.append(dict(**keys, region=REGIONS[2], mae_mm=np.nan, bias_mm=np.nan,
                                         opacity20=float(op[mask].mean()) if mask.any() else np.nan,
                                         coverage=0. if mask.any() else np.nan, rays=int(mask.sum())))
        for seed in seeds:
            for view, (_, z, obj) in masks.items():
                for region, mask in zip(REGIONS, (np.isfinite(z)&(z>0), obj, frozen_masks[f"scan{scene}_view{view}"])):
                    a, b = depths["full",seed,view], depths["capped",seed,view]
                    shared = mask & np.isfinite(a) & (a>0) & np.isfinite(b) & (b>0)
                    if shared.any():
                        m = paired_rays(a, b, z, mask)
                    else:
                        check(region == REGIONS[2], "Primary support has no shared rays")
                        m = dict(common_depth_gain_mm=np.nan, common_fraction=0. if mask.any() else np.nan,
                                 common_rays=0, reference_rays=int(mask.sum()))
                    common.append(dict(group=group, scene=scene, seed=seed, view=view, region=region, **m))
    audit["masks_and_inputs"] = dict(reference_sha256=ref_hash, export_sha256=sha256(export/"manifest.json"),
                                     foreground=reg, shadow_masks_sha256=shadow_meta["masks_sha256"])
    return rows, camera_rgb, model_rows, common, audit


def aggregate(rows, common):
    cols = ["mae_mm","opacity20","coverage","bias_mm"]
    ids = ["group","scene","region","arm","seed"]
    check(not rows.duplicated(ids+["view"]).any() and (rows.groupby(ids).size()==len(HELDOUT)).all(),
          "Incomplete or duplicated camera block")
    # Preserve an undefined camera rather than silently changing its object's weighting.
    strict_mean = lambda values: values.mean(skipna=False)
    seeds = rows.groupby(ids, as_index=False)[cols].agg(strict_mean).assign(step=6000)
    shared = common.groupby(["group","scene","region","seed"], as_index=False)[
        ["common_depth_gain_mm","common_fraction"]].agg(strict_mean)
    wide = seeds.pivot(index=["group","scene","region","seed"], columns="arm", values=cols)
    pairs = pd.DataFrame(dict(depth_gain_mm=wide["mae_mm","capped"]-wide["mae_mm","full"],
                              opacity20_delta=wide["opacity20","full"]-wide["opacity20","capped"],
                              coverage_delta_pp=100*(wide["coverage","full"]-wide["coverage","capped"]))).reset_index()
    pairs = pairs.merge(shared, validate="one_to_one")
    mean_cols = ["depth_gain_mm","opacity20_delta","coverage_delta_pp","common_depth_gain_mm","common_fraction"]
    detail = []
    for group in ("original","fresh","combined"):
        selection = seeds if group == "combined" else seeds[seeds.group == group]
        deltas = pairs if group == "combined" else pairs[pairs.group == group]
        for (scene, region), block in deltas.groupby(["scene","region"]):
            d = block.depth_gain_mm
            record = dict(group=group, scene=scene, region=region, n_seeds=len(block),
                          positive_depth_seeds=int((d>0).sum()), **{k:strict_mean(block[k]) for k in mean_cols})
            gate = None
            if group != "combined" and region in REGIONS[:2]:
                relevant = selection[(selection.scene==scene) & (selection.region==region)]
                old = compare(relevant.to_dict("records"), "full", "capped", scene)
                check(old["n_seed"] == 3 and abs(old["depth_gain_mm"]-record["depth_gain_mm"]) < 1e-8,
                      "Seed pairing inconsistency")
                gate = bool(old["meets_rule"])
            detail.append(dict(**record, meets_rule=gate))
    comparisons = pd.DataFrame(detail)
    tests = []
    for (group, region), block in comparisons.groupby(["group","region"]):
        check(set(block.scene) == set(SCENES), "Unexpected inference objects")
        d = block.depth_gain_mm.dropna()
        w, n = int((d>0).sum()), int((d!=0).sum())
        if region in REGIONS[:2]:
            check(len(d) == len(SCENES), "Undefined primary depth score")
        tests.append(dict(group=group, region=region, scorable_scenes=len(d), positive_scenes=w, non_tied=n,
                          mean_depth_gain_mm=d.mean(), mean_common_depth_gain_mm=block.common_depth_gain_mm.mean(),
                          mean_opacity20_delta=block.opacity20_delta.mean(), mean_coverage_delta_pp=block.coverage_delta_pp.mean(),
                          engineering_passes=int(block.meets_rule.sum()) if block.meets_rule.notna().all() else None,
                          one_sided_sign_p=sum(comb(n,k) for k in range(w,n+1))/2**n if n else 1.))
    primary = comparisons[(comparisons.group=="fresh") & comparisons.region.isin(REGIONS[:2])]
    passing = primary.groupby("scene").meets_rule.all()
    passed = [int(scene) for scene in passing[passing].index]
    primary_tests = [item for item in tests if item["group"]=="fresh" and item["region"] in REGIONS[:2]]
    check(len(primary_tests)==2, "Missing fresh endpoint")
    verdict = dict(candidate="full", reference="capped", primary_seeds=list(GROUPS["fresh"]),
                   scenes=list(SCENES), jointly_passing_scenes=passed, primary_tests=primary_tests,
                   meets_general_benefit=len(passed)>=4 and all(t["one_sided_sign_p"]<.05 for t in primary_tests))
    return seeds, pairs, comparisons, pd.DataFrame(tests), verdict


def main(root):
    import torch
    check(__debug__, "Shared audits require enabled Python assertions")
    torch.set_num_threads(2)
    sys.path[:0] = [str(root/"outputs/research"),str(root/"work/vendor")]
    prior, dark = archived_reference(root)
    data, rgb, points, shared, audit = [], [], [], [], {}
    with np.load(root / PRIOR / "shadow_surface_masks.npz", allow_pickle=False) as masks:
        check(set(masks.files) == {f"scan{s}_view{v}" for s in SCENES for v in HELDOUT}, "Shadow mask inventory")
        for scene in SCENES:
            a,b,c,d,proof = score_object(root,scene,prior,dark,masks)
            data.extend(a)
            rgb.extend(b)
            points.extend(c)
            shared.extend(d)
            audit[str(scene)] = proof
            print(f"Verified archived and fresh trajectories on {scene}",flush=True)
    check(len(data)==648 and len(rgb)==216 and len(points)==72 and len(shared)==324, "Incomplete trial")
    rows, rgb, shared = pd.DataFrame(data), pd.DataFrame(rgb), pd.DataFrame(shared)
    seeds, pairs, differences, tests, verdict = aggregate(rows,shared)
    # Recompute the historical full arm from the physical maps and check all historical reference rows.
    prior_rows = pd.read_csv(root/PRIOR/"geometry_by_camera.csv").query("arm=='direct_two'")
    prior_dark = pd.read_csv(root/PRIOR/"shadow_surface_by_camera.csv").query("arm=='direct_two'")
    prior_dark = prior_dark.rename(columns={"depth_coverage":"coverage","qualifying_rays":"rays"}).assign(region=REGIONS[2])
    keys = ["scene","seed","view","region"]
    metric = ["mae_mm","opacity20","coverage","rays"]
    expected = pd.concat([prior_rows[keys+metric], prior_dark[keys+metric]]).set_index(keys).sort_index()
    actual = rows.query("group=='original' and arm=='full'").set_index(keys).sort_index()
    check(actual.index.equals(expected.index), "Archived camera set mismatch")
    np.testing.assert_allclose(actual[metric],expected[metric],rtol=1e-12,atol=1e-10,equal_nan=True)
    group_seeds = pd.concat([seeds, seeds.assign(group="combined")], ignore_index=True)
    scene_metrics = group_seeds.groupby(["group","scene","region","arm"],as_index=False)[
        ["mae_mm","opacity20","coverage","bias_mm"]].agg(lambda col:col.mean(skipna=False))
    rgb_aggregate = pd.concat([rgb,rgb.assign(group="combined")],ignore_index=True).groupby(
        ["group","scene","arm"],as_index=False)[["psnr_db","ssim"]].mean()
    out = root / TRIAL
    with TemporaryDirectory(dir=out, prefix="scoring-") as temp:
        stage = Path(temp)
        tables = dict(geometry_by_camera=rows, common_rays_by_camera=shared, geometry_by_seed=seeds, paired_seeds=pairs,
                      geometry_by_scene=scene_metrics, scene_comparisons=differences, scene_sign_tests=tests,
                      rgb_by_camera=rgb,rgb_by_scene=rgb_aggregate,reconstructions=pd.DataFrame(points))
        for name, frame in tables.items():
            frame.to_csv(stage/(name+".csv"), index=False)
        write_json(stage/"geometry_audit.json",audit)
        tables_report(stage, tests, verdict)
        files = sorted(stage.iterdir())
        verdict.update(reconstructions=72, archived_full=18, newly_trained=54, preprocessing_checkpoint_sha256=WEIGHTS,
                       historical_release_sha256=ARCHIVE_SHA, protocol_sha256=sha256(out/"protocol.md"),
                       scorer_sha256=sha256(Path(__file__)), file_sha256={f.name:sha256(f) for f in files})
        write_json(stage/"geometry_verdict.json", verdict)
        for f in [*files, stage/"geometry_verdict.json"]:
            f.replace(out/f.name)
    print(verdict,flush=True)


def tables_report(stage, tests, verdict):
    passed = verdict["jointly_passing_scenes"]
    decision = "met" if verdict["meets_general_benefit"] else "did not meet"
    lines = ["# Same-weight gain-cap geometry", "",
             f"The full range {decision} the prespecified criterion on reconstruction seeds 3–5. "
             f"{len(passed)} of the six previously studied objects met both full-scan and object guards. "
             "The criterion requires at least four joint passes and both one-sided scene sign tests below 0.05.", "",
             "Positive depth gains are reductions in MAE for full range compared with capping the same weights' realized "
             "gain at 2×. Positive opacity changes mean more opacity ≥20 mm in front of the measured surface. "
             "Cameras and seeds have equal weights within each object. The six objects have equal weights in the summary.", "",
             "| Seed group | Support | Depth gain (mm) | Shared-ray gain (mm) | Opacity change | "
             "Coverage change (pp) | Improving / non-tied objects | Sign p |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in ("fresh","original","combined"):
        for region in REGIONS:
            row = tests[(tests.group==group)&(tests.region==region)].iloc[0]
            lines.append(f"| {group} | {region} | {row.mean_depth_gain_mm:+.2f} | {row.mean_common_depth_gain_mm:+.2f} | "
                         f"{row.mean_opacity20_delta:+.4f} | {row.mean_coverage_delta_pp:+.3f} | "
                         f"{row.positive_scenes}/{row.non_tied} | {row.one_sided_sign_p:.4f} |")
    lines += ["", "The original and combined seed groups and all frozen shadow-surface comparisons are descriptive. "
              "The original full-range arm reuses 18 verified reconstructions. All other primary-comparison models were rebuilt. "
              "The fixed shadow masks identify measured foreground observed as recoverably dark in at least two non-anchor input views. "
              "They were defined during the previous study. [Paired object effects and guards](scene_comparisons.csv) · "
              "[Per-camera support](geometry_by_camera.csv) · [Reused archive and file hashes](geometry_verdict.json)", ""]
    (stage/"geometry_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root.resolve())
