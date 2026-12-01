"""Audit end-to-end GC-ILA versus frozen capped input preprocessing, from saved model outputs."""
import argparse
import hashlib
import json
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
from cap_score import REGIONS, WEIGHTS, verify_image_source, verify_run
from replicate_training_seeds import load_reference, read_json, sha256, write_json
from rescore_teammate import scores, support
from shadow_geometry import SCENES
from shadow_score import HELDOUT, MATCHED, SPARSE, check, paired_rays, rgb_check
from summarize_gate import compare
from target_grid_score import audit_models


COMPARATORS = ("gc_mixed", "gc_literal")
CAP_ARCHIVE = "9aed1a2aa880a1cbd88d4df34d93ecbfc13098feaacc5a3b495441d29c2c3581"
ALIGNMENT = "c9585a7d67b39904c184907d92f878fab8ebdf0f2ab3ed9f559898b4b19e78d8"
ADAPTED = "5e6d47c7ba81ccfa45e8695fe9aa1454de77a9b7a4a153935bb9c3a2f686927b"
TRAINER = "078cb36bde69090fbd48936a7dfd0d204fe411498a8a4d1649f75b6d2260717c"
TRIAL = "outputs/gc_benchmark"
CAP = "outputs/shadow_cap"
SHADOW = "outputs/shadow_brightening"
METRICS = ["mae_mm", "opacity20", "coverage", "bias_mm"]
DELTAS = ["depth_gain_mm", "opacity20_delta", "coverage_delta_pp", "common_depth_gain_mm", "common_fraction"]
RGB = ["psnr_db", "ssim"]
GROUP_NAMES = ("original", "fresh", "combined")


def archived_candidate(root):
    folder = root / CAP
    path = folder / "shadow_cap_evidence.zip"
    check(sha256(path) == CAP_ARCHIVE, "Capped method's evidence archive changed")
    with zipfile.ZipFile(path) as release:
        for name in ("geometry_verdict.json", "geometry_audit.json", "geometry_by_camera.csv", "rgb_by_camera.csv"):
            with release.open(f"{CAP}/{name}") as member:
                check(hashlib.file_digest(member, "sha256").hexdigest() == sha256(folder / name),
                      f"Local capped evidence differs from its published copy: {name}")
    verdict = read_json(folder / "geometry_verdict.json")
    check(verdict["preprocessing_checkpoint_sha256"] == WEIGHTS == sha256(root / SHADOW / "model/direct_two.pt"),
          "Candidate network weights differ from the released model")
    check(sha256(Path(__file__).with_name("gc_ila.py")) == ALIGNMENT, "GC-ILA implementation changed")
    check(sha256(root/"work/gaussian-splatting/train.py") == TRAINER, "Vanilla trainer differs from the validated version")
    return read_json(folder / "geometry_audit.json")


def scene_inputs(root, scene, cap_proof, frozen_masks):
    from backend import center_image
    from data import DTU
    from gc_benchmark_inputs import registered

    src = root / f"work/extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    views = cfg["training_views"]
    fixed = read_json(root / "outputs/research/pilot_12_views.json")
    for key in ("training_views","initialization_views","heldout_views","width","canonical_light",
                "mixed_lighting","anchor","training","free_space_tolerances_m","free_space_bin_m"):
        check(cfg[key] == fixed[key], f"Frozen camera, light or evaluation choice changed: {key}")
    check(len(set(views)) == 12 and cfg["heldout_views"] == list(HELDOUT) and not set(HELDOUT).intersection(views),
          "Training and evaluation views differ from the trial")
    _, (frames, _, _, _), ref_sha = load_reference(root, src, cfg, scene)
    _, masks, registration = support(root, scene)
    previous = cap_proof["masks_and_inputs"]
    check(ref_sha == previous["reference_sha256"] and json.loads(json.dumps(registration)) == previous["foreground"],
          "Evaluation registration or fixed physical reference differs from the released cap trial")
    regions = {}
    for v, (_, z, fg) in masks.items():
        shadow = frozen_masks[f"scan{scene}_view{v}"]
        measured = np.isfinite(z) & (z>0)
        check(shadow.dtype == bool and shadow.shape == fg.shape and not (shadow & ~fg).any()
              and not (fg & ~measured).any(), "Invalid frozen shadow or foreground support")
        regions[v] = dict(zip(REGIONS, (measured, fg, shadow)))
    train = root / f"work/gc-benchmark-inputs/scan{scene}"
    preparation = read_json(train/"manifest.json")
    details = read_json(train/"registration.json")
    provenance = read_json(train/"source_masks/provenance.json")
    raw = read_json(root/f"work/shadow-runs/scan{scene}/raw/manifest.json")
    raw_dir = artifact_path(root, raw["inputs"]["raw"])
    check(preparation["input_hashes"] == raw["input_hashes"]["raw"] and artifact_path(root, preparation["input"]) == raw_dir
          and preparation["training_views"] == provenance["physical_views"] == views
          and preparation["heldout"] == list(HELDOUT) and preparation["anchor"] == cfg["anchor"]
          and preparation["config_sha256"] == sha256(src/"E3/manifest.json")
          and preparation["original_alignment_sha256"] == ALIGNMENT
          and preparation["registration_sha256"] == sha256(train/"registration.json")
          and preparation["source_sha256"] == sha256(Path(__file__).with_name("gc_benchmark_inputs.py"))
          and provenance["url"] == registration["mask_source"] and provenance["revision"] in provenance["url"]
          and details["source_manifest_sha256"] == sha256(train/"source_masks/provenance.json")
          and details["calibration_sha256"] == registration["camera_sha256"] == sha256(root/details["calibration"])
          and preparation["masks_sha256"] == sha256(train/"masks.npz"), "GC preparation differs from source data")
    files = raw["input_hashes"]["raw"]
    check(set(files) == {f"images/{v:03}.png" for v in views} | set(SPARSE)
          and set(files) == {p.relative_to(raw_dir).as_posix() for p in raw_dir.rglob("*") if p.is_file()}
          and all(sha256(raw_dir/n)==h for n,h in files.items()), "Invalid original raw training inputs")
    ds = DTU(root/"work/data", scene, cfg["width"])
    originals = {v:ds.image(v,cfg["mixed_lighting"][str(v)]) for v in views}
    counts = {arm:{} for arm in COMPARATORS}
    with np.load(root/details["calibration"],allow_pickle=False) as cams, np.load(train/"masks.npz",allow_pickle=False) as archive:
        check(set(archive.files) == set(details["views"]) == set(map(str,views)) and
              set(provenance["masks"]) == {f"{v-1:03}.png" for v in views}, "Mask contains an unexpected camera")
        for v, (raw_image, cam) in originals.items():
            name, source_name = f"{v:03}.png", f"{v-1:03}.png"
            centered, camera, _ = center_image(raw_image, cam)
            with Image.open(raw_dir/"images"/name) as im:
                np.testing.assert_array_equal(centered, np.asarray(im.convert("RGB")))
            entry = details["views"][str(v)]
            path = train/"source_masks"/source_name
            check(sha256(path) == entry["sha256"] == provenance["masks"][source_name]["sha256"] and
                  path.stat().st_size == provenance["masks"][source_name]["size"], "Original silhouette differs")
            mask, _ = registered(camera, cams[f"world_mat_{v-1}"], path)
            np.testing.assert_array_equal(archive[str(v)], mask)
            # Compute on source RGB bytes at the trainer's raster. uint8 cutoffs below
            # exactly represent strict normalized thresholds (0.02, 0.98, 0.99).
            proxy = (centered <= 252).any(-1)
            loss = ~((centered >= 250).any(-1) & mask)
            for arm in COMPARATORS:
                fit = proxy & mask if arm == "gc_mixed" else proxy
                fit_rgb = (fit[...,None] & (centered >= 6) & (centered <= 249)).sum((0,1))
                check(entry["object_pixels"] == mask.sum() and entry["loss_pixels"] == loss.sum()
                      and entry[arm]["fit_pixels"] == fit_rgb.tolist() and entry[arm]["support_pixels"] == fit.sum(),
                      "Training fit/loss counts differ from source pixels")
                counts[arm][str(v)] = dict(steps=500, eligible=bool((fit_rgb>64).all()),
                                          fit_pixels=np.maximum(1,fit_rgb).tolist(),
                                          loss_pixels=int(loss.sum()), object_pixels=int(mask.sum()))
    export = root/f"work/shadow-cap-exports/scan{scene}"
    manifest = read_json(export/"manifest.json")
    check(previous["export_sha256"] == sha256(export/"manifest.json") and manifest["weights_sha256"] == WEIGHTS,
          "Capped arm uses a different export or weight set")
    hist = read_json(root/f"work/shadow-runs/scan{scene}/direct_two/manifest.json")
    for group in GROUP_NAMES[:2]:
        run = location(root,scene,"capped",group)
        cap = verify_run(root,scene,"capped",group,hist,cfg,src,ref_sha,None)
        check(sha256(run/"manifest.json") == cap_proof[f"capped/{group}"]["manifest_sha256"], "Archived cap manifest changed")
        for key in (*SPARSE, f"images/{cfg['anchor']:03}.png"):
            check(cap["input_hashes"]["capped"][key] == files[key], "Sparse model, calibration or anchor differs")
        verify_image_source(export/"capped/predicted",manifest["images"]["capped"],artifact_path(root,cap["inputs"]["capped"]),
                            originals,cfg["anchor"])
    return cfg, frames, masks, regions, counts, preparation, raw_dir, raw


def score_object(root, scene, cap_proof, frozen_masks):
    cfg, frames, masks, regions, counts, pre, raw_dir, raw = scene_inputs(root,scene,cap_proof,frozen_masks)
    rows, rgb, models, shared, audit = [], [], [], [], {}
    prep = root/f"work/gc-benchmark-inputs/scan{scene}"
    for group in GROUP_NAMES[:2]:
        cap_dir = location(root, scene, "capped", group)
        cap = read_json(cap_dir/"manifest.json")
        depths = {}
        for arm in ("capped",*COMPARATORS):
            run = cap_dir if arm=="capped" else root/f"work/gc-benchmark-runs/scan{scene}/{arm}/{group}"
            meta = read_json(run/"manifest.json")
            check(all(meta[k] == cap[k] for k in MATCHED), "Unmatched camera, physical reference, renderer or training settings")
            alignments = {}
            if arm in COMPARATORS:
                check(read_json(run/"complete.json") == dict(runs=3,evaluations=3,inputs_and_reference_verified=True)
                      and meta["inputs"].keys() == meta["input_hashes"].keys() == {arm}
                      and meta["input_hashes"][arm] == raw["input_hashes"]["raw"]
                      and artifact_path(root,meta["inputs"][arm]) == raw_dir and meta["gc_mode"] == arm, "Invalid GC trajectory")
                checks = {"training_mask_sha256":pre["masks_sha256"], "alignment_source_sha256":ALIGNMENT,
                          "adapted_trainer_sha256":ADAPTED, "upstream_trainer_sha256":TRAINER,
                          "preparation_manifest_sha256":sha256(prep/"manifest.json"),
                          "protocol_sha256":sha256(root/TRIAL/"protocol.md"),
                          "launcher_sha256":sha256(Path(__file__).with_name("gc_benchmark_run.py"))}
                check(all(meta[k]==v for k,v in checks.items()) and
                      all(h==sha256(Path(__file__).with_name(n)) for n,h in meta["gc_source_sha256"].items()), "GC implementation fingerprints differ")
                for seed in GROUPS[group]:
                    key = f"seed_{seed}"
                    cmd = read_json(cap_dir/key/"capped/training.json")["command"]
                    views, digest = check_training_command(root,run/key/arm,arm,seed,raw_dir,cfg,cmd)
                    check(views == counts[arm], "Fit, saturation-loss, or schedule differs from the source training images")
                    alignments[f"{arm}/{seed}"] = digest
            records, group_models, proof = audit_models(run, scene, arm, GROUPS[group], masks)
            if arm == "capped":
                check(json.loads(json.dumps(proof)) == cap_proof[f"capped/{group}"]["models"],
                      "Reused capped checkpoint or physical maps differ from its release")
            for row in records:
                if row["region"] in REGIONS[:2]:
                    rows.append({k:v for k,v in row.items() if k not in RGB} | {"group":group})
            models.extend([dict(**model,group=group) for model in group_models])
            audit[f"{arm}/{group}"] = dict(manifest_sha256=sha256(run/"manifest.json"), models=proof,
                                           alignment_sha256=alignments)
            for seed in GROUPS[group]:
                ev = run / f"seed_{seed}/{arm}/evaluation_6000"
                saved = read_json(ev/"metrics.json")
                for view, (_, z, _) in masks.items():
                    keys = dict(scene=scene,seed=seed,arm=arm,view=view,group=group)
                    target, _, valid = frames[view]
                    rgb.append(keys | rgb_check(ev/f"render_{view:03}.png",target,valid,saved["views"][str(view)]["heldout_rgb"]))
                    with np.load(ev/f"geometry_{view:03}.npz",allow_pickle=False) as maps:
                        depth = maps["depth"].astype(float)
                        op = maps["premature_0.02"]
                    depths[arm,seed,view] = depth
                    alpha = op[regions[view][REGIONS[0]]]
                    check(((alpha>=-1e-6)&(alpha<=1+1e-6)).all(), "Opacity outside its physical range")
                    mask = regions[view][REGIONS[2]]
                    if (mask & np.isfinite(depth) & (depth>0)).any():
                        res = scores(depth,op,z,mask)
                        row = dict(mae_mm=res["mae_mm"],bias_mm=res["signed_bias_mm"],opacity20=res["opacity20"],
                                   coverage=res["depth_coverage"],rays=res["rays"])
                    else:
                        row = dict(mae_mm=np.nan,bias_mm=np.nan,opacity20=op[mask].mean() if mask.any() else np.nan,
                                   coverage=0. if mask.any() else np.nan,rays=int(mask.sum()))
                    rows.append(keys | {"region":REGIONS[2]} | row)
        for seed in GROUPS[group]:
            for view, (_,z,_) in masks.items():
                for region,mask in regions[view].items():
                    for arm in COMPARATORS:
                        a, b = depths["capped",seed,view], depths[arm,seed,view]
                        if (mask & np.isfinite(a) & (a>0) & np.isfinite(b) & (b>0)).any():
                            res = paired_rays(a,b,z,mask)
                        else:
                            check(region==REGIONS[2], "No shared primary rays")
                            res = dict(reference_rays=int(mask.sum()),common_rays=0,common_fraction=0. if mask.any() else np.nan,
                                       common_depth_gain_mm=np.nan)
                        shared.append(dict(group=group,scene=scene,seed=seed,view=view,region=region,comparator=arm,**res))
    audit["masks_and_inputs"] = dict(**cap_proof["masks_and_inputs"], training_mask_sha256=pre["masks_sha256"],
                                    preparation_sha256=sha256(prep/"manifest.json"), alignment_source_sha256=ALIGNMENT,
                                    registration_sha256=pre["registration_sha256"])
    return rows, rgb, models, shared, audit


def check_training_command(root, path, arm, seed, input_dir, cfg, archived_cmd):
    training = read_json(path / "training.json")
    cmd = training["command"]
    trainer = artifact_path(root, cmd[4])
    check(Path(cmd[1].replace("\\", "/")).name == "replicate_training_seeds.py" and cmd[2:4] == ["_train", str(seed)]
          and artifact_path(root, cmd[cmd.index("-s")+1]) == input_dir
          and artifact_path(root, cmd[cmd.index("-m")+1]) == (path/"model").resolve(), "Wrong actual training invocation")
    check(sha256(trainer) == ADAPTED, "GC trainer differs from the validated adapter")
    # Paths to inputs and per-arm outputs change. Every other flag, including the
    # default no-depth-supervision settings, must match the paired capped model.
    cmd_flags, prior_flags = cmd[5:].copy(), archived_cmd[5:].copy()
    for flags in (cmd_flags, prior_flags):
        for key in ("-s", "-m"):
            flags[flags.index(key)+1] = key
    check(cmd_flags == prior_flags and int(cmd[cmd.index("--iterations")+1]) == 6000, "3DGS flags differ across methods")
    check(f"Applied training RNG seed {seed} " in (path/"train.log").read_text(encoding="utf-8",errors="replace"),
          "Actual initialization seed was not logged")
    alignment = path / "model/alignment.json"
    check(training["alignment_sha256"] == sha256(alignment), "Fitted coefficients changed")
    record = read_json(alignment)
    check(record["mode"] == arm and set(map(int, record["views"])) == set(cfg["training_views"]),
          "Fitted coefficient state has the wrong camera set or mode")
    check(set(record["coefficients"]) == {"12","500","1500","6000"}, "Incomplete alignment checkpoints")
    for values in record["coefficients"].values():
        check(set(values) == set(record["views"]), "Alignment has missing camera coefficients")
        a = np.array([item["a"] for item in values.values()])
        b = np.array([item["b"] for item in values.values()])
        check(a.shape == b.shape == (len(cfg["training_views"]),3) and np.isfinite(a).all()
              and (a>0).all() and np.isfinite(b).all(), "Invalid GC-ILA coefficient snapshot")
        np.testing.assert_allclose(np.log(a).mean(0), np.zeros(3), atol=2e-6)
        np.testing.assert_allclose(b.mean(0), np.zeros(3), atol=2e-6)
    return record["views"], training["alignment_sha256"]


def group_and_mean(table, keys, metrics):
    # A missing camera must never silently give another camera more weight.
    return table.groupby(keys, as_index=False)[metrics].agg(lambda x: x.mean(skipna=False))


def seed_group_rows(table):
    return pd.concat([table, table.assign(group="combined")], ignore_index=True)


def check_cameras(table):
    for keys, rows in table.groupby(["group","scene","arm","seed"]):
        check(len(rows) == len(HELDOUT) and set(rows.view) == set(HELDOUT), f"Incomplete camera block {keys}")


def aggregate(rows, rgb, shared):
    for region in REGIONS:
        check_cameras(rows[rows.region == region])
    check_cameras(rgb)
    keys = ["group","scene","region","seed"]
    rgb_keys = ["group","scene","seed"]
    seeds = group_and_mean(rows, keys+["arm"], METRICS).assign(step=6000)
    seed_rgb = group_and_mean(rgb, rgb_keys+["arm"], RGB)
    geometry_scene = group_and_mean(seed_group_rows(seeds), ["group","scene","region","arm"], METRICS)
    rgb_scene = group_and_mean(seed_group_rows(seed_rgb), ["group","scene","arm"], RGB)
    common = group_and_mean(shared, keys+["comparator"], ["common_depth_gain_mm","common_fraction"])
    wide = seeds.pivot(index=keys, columns="arm", values=METRICS)
    wide_rgb = seed_rgb.pivot(index=rgb_keys, columns="arm", values=RGB)
    pairs, rgb_pairs = [], []
    for arm in COMPARATORS:
        pairs.append(pd.DataFrame(dict(
            depth_gain_mm=wide["mae_mm",arm]-wide["mae_mm","capped"],
            opacity20_delta=wide["opacity20","capped"]-wide["opacity20",arm],
            coverage_delta_pp=100*(wide["coverage","capped"]-wide["coverage",arm]),
        )).assign(comparator=arm).reset_index())
        rgb_pairs.append(pd.DataFrame({f"{key}_gain":wide_rgb[key,"capped"]-wide_rgb[key,arm] for key in RGB})
                         .assign(comparator=arm).reset_index())
    pairs = pd.concat(pairs, ignore_index=True).merge(common, on=keys+["comparator"], validate="one_to_one")
    rgb_pairs = pd.concat(rgb_pairs, ignore_index=True)
    check(len(pairs) == len(SCENES)*6*len(REGIONS)*len(COMPARATORS), "Missing depth pairing")
    rgb_delta = group_and_mean(seed_group_rows(rgb_pairs), ["group","scene","comparator"], ["psnr_db_gain","ssim_gain"])
    detail = []
    for (group,scene,region,arm), block in seed_group_rows(pairs).groupby(["group","scene","region","comparator"]):
        wanted = set(range(6)) if group=="combined" else set(GROUPS[group])
        check(set(block.seed) == wanted and len(block) == len(wanted), "Incorrect or unpaired seed set")
        summary = {k:block[k].mean(skipna=False) for k in DELTAS}
        wins = int((block.depth_gain_mm>0).sum())
        gate = None
        if group != "combined" and region in REGIONS[:2]:
            records = seeds[(seeds.scene == scene) & (seeds.region == region) & (seeds.group == group)].to_dict("records")
            historical = compare(records, "capped", arm, scene)
            check(historical["n_seed"] == 3 and historical["positive_depth_seeds"] == wins, "Gate pairing mismatch")
            np.testing.assert_allclose([historical[k] for k in DELTAS[:3]], [summary[k] for k in DELTAS[:3]],
                                       rtol=1e-12, atol=1e-12)
            gate = historical["meets_rule"]
        detail.append(dict(group=group,scene=scene,region=region,comparator=arm,n_seeds=len(block),
                           positive_seeds=wins,passes_triplet_gate=gate,**summary))
    comparisons = pd.DataFrame(detail)
    summaries = []
    for (arm,region,group), block in comparisons.groupby(["comparator","region","group"]):
        check(set(block.scene)==set(SCENES), "Scene inventory differs")
        d = block.depth_gain_mm.dropna()
        if region in REGIONS[:2]:
            check(len(d) == len(SCENES), "Missing primary object estimate")
        wins, losses = int((d>0).sum()), int((d<0).sum())
        n = wins + losses
        p = sum(comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
        summaries.append(dict(group=group,region=region,comparator=arm,scorable_scenes=len(d),win_scenes=wins,
                              loss_scenes=losses,tie_scenes=len(d)-n,p_one_sided=p,
                              passing_scenes=int(block.passes_triplet_gate.sum()) if block.passes_triplet_gate.notna().all() else None,
                              **{c:block[c].mean(skipna=False) for c in DELTAS}))
    summaries = pd.DataFrame(summaries)
    verdict = {}
    for arm in COMPARATORS:
        criteria = summaries[(summaries.comparator==arm) & (summaries.group=="combined") &
                             summaries.region.isin(REGIONS[:2])]
        cohorts = {}
        for group in GROUP_NAMES[:2]:
            sub = comparisons[(comparisons.comparator==arm)&(comparisons.group==group)&comparisons.region.isin(REGIONS[:2])]
            passing = sub.groupby("scene").passes_triplet_gate.all()
            cohorts[group] = [int(scene) for scene in passing[passing].index]
        cohorts["both"] = sorted(set(cohorts["original"]) & set(cohorts["fresh"]))
        verdict[arm] = dict(both_combined_sign_tests_below_005=bool((criteria.p_one_sided < .05).all()),
                            combined_tests=criteria.drop(columns="passing_scenes").to_dict("records"),
                            passing_both_supports_by_triplet=cohorts)
    return dict(geometry_by_camera=rows, geometry_by_seed=seeds, geometry_by_scene=geometry_scene,
                geometry_overall=group_and_mean(geometry_scene, ["group","arm","region"], METRICS),
                rgb_by_camera=rgb, rgb_by_seed=seed_rgb, rgb_by_scene=rgb_scene,
                rgb_overall=group_and_mean(rgb_scene, ["group","arm"],RGB),
                common_rays_by_camera=shared, paired_seeds=pairs, paired_scenes=comparisons, paired_summary=summaries,
                rgb_paired_seeds=rgb_pairs, rgb_paired_scenes=rgb_delta), verdict


def verify_prior_rows(root, name, frame, keys, numeric, hashes=()):
    old = pd.read_csv(root/CAP/(name+".csv")).query("arm=='capped'").set_index(keys).sort_index()
    new = frame.query("arm=='capped'").set_index(keys).sort_index()
    check(old.index.equals(new.index) and old.index.is_unique, "Archived camera/seed pairs changed")
    np.testing.assert_allclose(old[numeric],new[numeric],rtol=1e-12,atol=1e-10,equal_nan=True)
    for col in hashes:
        check(new[col].equals(old[col]), "Saved held-out image differs from the archived render")


def geometry_report(tables, results):
    summary = tables["paired_summary"]
    lines = ["# Matched reconstruction scores", "",
             "Each depth difference in millimetres equals the GC-ILA error minus the capped model's error. "
             "Each opacity and coverage difference equals the capped estimate minus GC-ILA. Premature opacity is "
             "measured at least 20 mm ahead of the physical surface. All three held-out cameras, all seeds in a "
             "group and all six objects receive equal weight at their respective levels.", "",
             "| GC comparator | Six-seed support | Depth gain (mm) | Shared-ray gain (mm) | Opacity change | "
             "Coverage change (pp) | Improving objects | Sign p |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm in COMPARATORS:
        for region in REGIONS:
            row = summary[(summary.comparator==arm)&(summary.group=="combined")&(summary.region==region)].iloc[0]
            lines.append(f"| {arm} | {region} | {row.depth_gain_mm:+.2f} | {row.common_depth_gain_mm:+.2f} | "
                         f"{row.opacity20_delta:+.4f} | {row.coverage_delta_pp:+.3f} | "
                         f"{row.win_scenes}/{row.scorable_scenes} | {row.p_one_sided:.5f} |")
    lines.extend(["","The directional exact sign tests use one mean difference per object and discard exact ties. "
                  "The primary decision requires both full-scan and foreground tests against foreground-restricted "
                  "GC-ILA to have p < 0.05. The broad-support variant and the frozen shadow surface are descriptive.",""])
    for arm in COMPARATORS:
        d = results[arm]
        status = "met" if d["both_combined_sign_tests_below_005"] else "did not meet"
        g = d["passing_both_supports_by_triplet"]
        lines.append(f"The capped method {status} the two directional thresholds against {arm}. "
                     f"The historical three-seed depth, direction, opacity and coverage rule passed on both supports "
                     f"for {len(g['original'])}/6 objects on seeds 0–2 and {len(g['fresh'])}/6 on seeds 3–5. "
                     f"{len(g['both'])}/6 passed in both triplets.")
        lines.append("")
    lines.append("The objects were previously used to study the capped candidate. GC-ILA uses raw images, "
                 "training-view silhouettes and a training-time appearance adjustment. The capped model corrects "
                 "the 12 input photos before vanilla 3DGS training. Held-out RGB is evaluated in both methods' "
                 "unadjusted outputs against the same canonical-light target.")
    return "\n".join(lines)+"\n"


def main(root):
    import torch

    check(__debug__, "Verification requires enabled Python assertions")
    torch.set_num_threads(2)
    sys.path[:0] = [str(root/"outputs/research"),str(root/"work/vendor")]
    old = archived_candidate(root)
    previous_masks = root/SHADOW/"shadow_surface_masks.npz"
    mask_hash = sha256(previous_masks)
    data, photos, models, overlaps, audit = [], [], [], [], {}
    with np.load(previous_masks,allow_pickle=False) as dark:
        check(set(dark.files) == {f"scan{s}_view{v}" for s in SCENES for v in HELDOUT}, "Frozen mask inventory differs")
        for scene in SCENES:
            prior = old[str(scene)]
            check(prior["masks_and_inputs"]["shadow_masks_sha256"] == mask_hash, "Earlier shadow mask changed")
            a,b,c,d,e = score_object(root,scene,prior,dark)
            data.extend(a)
            photos.extend(b)
            models.extend(c)
            overlaps.extend(d)
            audit[str(scene)] = e
            print(f"Verified {scene} across three arms and six seeds", flush=True)
    check([len(data),len(photos),len(models),len(overlaps)] == [972,324,108,648], "Benchmark has missing observations")
    rows, rgb, shared = map(pd.DataFrame,(data,photos,overlaps))
    index = ["scene","arm","seed","view","group"]
    verify_prior_rows(root,"geometry_by_camera",rows,index+["region"],[*METRICS,"rays"])
    verify_prior_rows(root,"rgb_by_camera",rgb,index,["psnr_db","ssim","valid_rgb_pixels"],["render_sha256","decoded_rgb_sha256"])
    tables, results = aggregate(rows,rgb,shared)
    tables["reconstructions"] = pd.DataFrame(models)
    out = root/TRIAL
    with TemporaryDirectory(dir=out,prefix="scoring-") as temp:
        stage = Path(temp)
        for name,table in tables.items():
            table.to_csv(stage/(name+".csv"),index=False)
        write_json(stage/"geometry_audit.json",audit)
        (stage/"geometry_report.md").write_text(geometry_report(tables,results),encoding="utf-8")
        files = sorted(stage.iterdir())
        verdict = dict(candidate="capped",primary_comparator=COMPARATORS[0],secondary_comparator=COMPARATORS[1],
                       primary_advantage=results[COMPARATORS[0]]["both_combined_sign_tests_below_005"],
                       combined_seeds=list(range(6)),scenes=list(SCENES),actual_models=len(models),new_gc_models=72,
                       reused_capped_models=36,method_contrasts=results,previous_release_sha256=CAP_ARCHIVE,
                       preprocessing_checkpoint_sha256=WEIGHTS,shadow_masks_sha256=mask_hash,
                       protocol_sha256=sha256(out/"protocol.md"),scorer_sha256=sha256(Path(__file__)),
                       file_sha256={p.name:sha256(p) for p in files})
        write_json(stage/"geometry_verdict.json",verdict)
        for p in [*files,stage/"geometry_verdict.json"]:
            p.replace(out/p.name)
    print(json.dumps(results,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root.resolve())
