"""Validate the frozen correction experiment and summarize its six-scene same-pose results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import numpy as np
from PIL import Image


SCENES = (37, 40, 55, 65, 69, 97)
NAMES = {"raw":"Raw","selective":"Frozen selective","tone_residual":"Signed tone",
         "tone_no_color":"Signed, added color channels removed",
         "guide_aligned":"Two planes, aligned luma","guide_shuffled":"Two planes, shuffled luma"}
METRICS = ("pooled_rmse","pooled_psnr_db","mean_view_psnr_db","mean_ssim","mean_lpips_vgg",
           "mean_gradient_mae","mean_saturation","diagnostic_linear_rgb_mae")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(root):
    primary, guides = (root/"outputs"/f for f in ("tone_residual", "tone_guides"))
    archive = primary/"source"
    archive.mkdir(exist_ok=True)
    source = Path(__file__).parent
    for name in ("tone_residual.py","tone_guides.py","tone_photo.py","tone_boundaries.py","tone_report.py",
                 "selective_model.py","selective_data.py","field_predictor.py"):
        shutil.copyfile(source/name, archive/name)
    manifest = {"checkpoints":{}, "scenes":{}, "training_replay":{}}
    val = {}
    rows, boundaries, intervention, classical = [], [], [], []
    for directory in (primary, guides):
        training = json.loads((directory/"training.json").read_text())
        for run in training["runs"]:
            assert sha(directory/(run["arm"]+".pt")) == run["sha256"]
            manifest["checkpoints"][run["arm"]] = run["sha256"]
        assert sha(directory/"protocol.md")==training["protocol_sha256"]
        for name, fingerprint in training.get("source_hashes",training.get("sources")).items():
            assert sha(archive/name)==fingerprint
        for row in read(directory/"validation.csv"):
            val[row["arm"],int(row["step"])] = row
    for file in ("validation.csv","tone_residual.pt","tone_no_color.pt"):
        assert sha(primary/file) == sha(root/"work/tone-replay"/file)
        manifest["training_replay"][file] = sha(primary/file)
    for scene in SCENES:
        records = []
        target = root/f"work/field-observations/scan{scene}/mixed/targets.npz"
        with np.load(target) as f:
            canonical = f["canonical"]
        for out, export_dir in ((primary,"tone-exports"),(guides,"tone-guide-exports")):
            folder = root/f"work/{export_dir}/scan{scene}"
            meta = json.loads((folder/"manifest.json").read_text())
            scores = read(out/f"photo_scan{scene}.csv")
            view_rows = read(out/f"photo_views_scan{scene}.csv")
            evidence = json.loads((out/f"photo_scan{scene}.json").read_text())
            assert sha(target) == evidence["target_sha256"]
            assert sha(folder/"manifest.json") == evidence["exports_manifest_sha256"]
            assert sha(archive/"tone_photo.py") == evidence["code_sha256"]
            assert len(view_rows) == len(scores)*12
            records.append(meta)
            for row in scores:
                arm = row["arm"]
                total_se, count = 0., 0
                for i, cam in enumerate(meta["cameras"]):
                    name = f"{cam:03}.png"
                    file = folder/arm/"predicted"/name
                    assert sha(file)==meta["images"][arm][name]
                    with Image.open(file) as im:
                        rgb = np.asarray(im, dtype=np.float64)
                    if cam==meta["anchor"]:
                        assert np.array_equal(rgb, canonical[i])
                    else:
                        total_se += np.square((rgb-canonical[i])/255).sum()
                        count += rgb.size
                assert abs(math.sqrt(total_se/count) - float(row["pooled_rmse"]))<1e-10
                rows.append(dict(scene=scene, arm=arm, **{k:float(row[k]) for k in METRICS}))
        assert records[0]["input_sha256"] == records[1]["input_sha256"]
        assert records[0]["images"]["selective"] == records[0]["images"]["tone_no_color"]
        for a,b in (("tone_residual","selective"),("guide_aligned","tone_residual"),
                    ("guide_shuffled","tone_residual"),("guide_aligned","guide_shuffled")):
            count, abs_sum, changed = 0, 0, 0
            for cam in records[0]["cameras"]:
                if cam == records[0]["anchor"]:
                    continue
                pair = []
                for arm in (a,b):
                    prefix = "tone-guide-exports" if arm.startswith("guide_") else "tone-exports"
                    path = root/f"work/{prefix}/scan{scene}/{arm}/predicted/{cam:03}.png"
                    with Image.open(path) as im:
                        pair.append(np.asarray(im, dtype=np.int16))
                diff = np.abs(pair[0]-pair[1])
                count += diff.size
                abs_sum += int(diff.sum())
                changed += int(np.count_nonzero(diff))
            intervention.append(dict(scene=scene, first=a, second=b, nonanchor_channels=count,
                                     mean_abs_8bit_codes=abs_sum/count,
                                     fraction_changed_channels=changed/count))
        manifest["scenes"][scene] = dict(inputs_sha256=records[0]["input_sha256"],
            exports=[sha(root/f"work/{d}/scan{scene}/manifest.json") for d in ("tone-exports","tone-guide-exports")],
            cameras=12, separately_verified_images=72, base_equals_no_color=True,
            anchor_is_canonical=True, recomputed_nonanchor_rmse=True)
        groups = {}
        for r in read(guides/f"boundaries_scan{scene}.csv"):
            values = groups.setdefault((r["arm"],r["stratum"]),[0,0.])
            values[0] += int(r["pixels"])
            values[1] += float(r["summed_pixel_mse"])
        for (arm,stratum),(n,sse) in groups.items():
            boundaries.append(dict(scene=scene,arm=arm,stratum=stratum,pixels=n,rmse=math.sqrt(sse/n)))
        baseline = root/f"work/extension-input-{scene}/scan{scene}/E3"
        classical_data = json.loads((baseline/"photometry.json").read_text())
        for arm in ("raw","histogram","exposure","global","local"):
            view_metrics = classical_data[arm]["paired_canonical"]
            mses, scores, gradient = [], [], []
            for i,cam in enumerate(records[0]["cameras"]):
                if cam == records[0]["anchor"]:
                    continue
                path = baseline/arm/f"{cam:03}.png"
                with Image.open(path) as im:
                    mse = np.mean(((np.array(im,float)-canonical[i])/255)**2)
                values = view_metrics[str(cam)]
                assert abs((-10*math.log10(mse)) - values["psnr_db"])<1e-7
                mses.append(mse)
                scores.append(values["ssim"])
                gradient.append(values["gradient_mae"])
            classical.append(dict(scene=scene, arm=arm, pooled_rmse=math.sqrt(mean(mses)),
                pooled_psnr_db=-10*math.log10(mean(mses)), mean_ssim=mean(scores),
                mean_gradient_mae=mean(gradient), archive_sha256=sha(baseline/"photometry.json")))
        assert abs(classical[-5]["pooled_rmse"]-next(r["pooled_rmse"] for r in rows
            if r["scene"]==scene and r["arm"]=="raw"))<1e-10
    dump(primary/"photo_six_scenes.csv",rows)
    dump(primary/"classical_six_scenes.csv",classical)
    dump(guides/"boundary_six_scenes.csv",boundaries)
    dump(guides/"intervention_size.csv",intervention)
    avg = {arm:{k:mean(r[k] for r in rows if r["arm"]==arm) for k in METRICS} for arm in NAMES}
    dump(primary/"photo_summary.csv", [dict(arm=arm, **v) for arm,v in avg.items()])
    lookup = {(r["scene"],r["arm"]):r for r in rows}
    rel = 100*(1-avg["tone_residual"]["pooled_rmse"]/avg["selective"]["pooled_rmse"])
    win = sum(lookup[s,"tone_residual"]["pooled_rmse"]<lookup[s,"selective"]["pooled_rmse"] for s in SCENES)
    alignwin = sum(lookup[s,"guide_aligned"]["pooled_rmse"]<lookup[s,"guide_shuffled"]["pooled_rmse"] for s in SCENES)
    delta = avg["guide_aligned"]["pooled_rmse"]-avg["guide_shuffled"]["pooled_rmse"]
    guide_difference = mean(r["mean_abs_8bit_codes"] for r in intervention
                            if r["first"]=="guide_aligned" and r["second"]=="guide_shuffled")
    sources = {f.name:sha(f) for f in archive.glob("*.py")}
    manifest["source_sha256"] = sources
    (primary/"method_audit.json").write_text(json.dumps(manifest,indent=2))
    text = [
        "# Frozen signed-tone network and luminance-guide experiment",
        "",
        f"Across six new DTU objects, the signed tone field changed mean non-anchor sRGB RMSE from {avg['selective']['pooled_rmse']:.5f} to {avg['tone_residual']['pooled_rmse']:.5f} against the frozen selective model ({rel:.2f}% lower, {win}/6 objects improved). These are same-pose physical-light image comparisons. Geometry uses separate held-out cameras and fixed measured depth.",
        "",
        "## What changed",
        "",
        "The frozen selective CNN attenuates a classical global and local RGB gain proposal. The added 11,089-parameter head reads the 15×20 appearance, prior, support and matched-color maps and outputs 25 signed scalar corrections. A headroom-preserving tone curve applies the supported 5×5 field in linear RGB. The transfer objects provide the input photos and an observed canonical-light anchor. A hidden same-pose canonical photo supplies only the score for each other camera. The frozen base, zero head, saturated endpoint and disconnected views are checked explicitly. The largest potential pre-clamp value of the frozen base can exceed one; this extension operates on its clamped output.",
        "",
        "The capacity-matched ablation removes the additional head’s explicit matched-color channels while preserving the full base network, support and classical proposal. Its only eligible validation checkpoint was update zero. Every one of its 72 exported PNGs is byte-identical to the corresponding selective PNG. Any reconstruction difference between those two inputs measures run variability. This ablation tests a checkpoint-selection outcome on a single validation object.",
        "",
        "The secondary 11,114-parameter heads each predict two scalar gains at each spatial node. One interpolates them with the source pixel's sRGB luma. The other uses the same within-view luma distribution in a deterministically shuffled arrangement. Both are frozen for transfer. The protocol, support, tone transform, training order, loss and selection criteria match the one-plane experiment.",
        "",
        "## Selection on scan 24",
        "",
        "| Export | Update | Four-condition mean RMSE | Mixed | Swapped | Clean | Exposure | Added clean saturated pixels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm,step in (("tone_residual",0),("tone_residual",320),("tone_no_color",0),
                     ("guide_aligned",320),("guide_shuffled",320)):
        r = val[arm,step]
        name = "Frozen selective" if (arm,step)==("tone_residual",0) else NAMES[arm]
        text.append(f"| {name} | {step} | "+" | ".join(f"{float(r[k]):.6f}" for k in
                    ("score","mixed","swapped","clean","exposure","clean_saturation_increase"))+" |")
    text += [
        "",
        "The clean guardrails were RMSE ≤0.010 and saturation increase ≤0.005 against the raw clean photos. Full one-plane checkpoints 0, 280, 320 and 360 passed. The ablated model's ten nonzero checkpoints all exceeded the RMSE limit. Its smallest nonzero clean RMSE was 0.011673. The original two heads reproduced identical checkpoint file hashes and per-checkpoint validation CSV on an independent deterministic CPU training replay. A single network initialization and one validation object limit architecture comparisons.",
        "",
        "## Mixed-light transfer",
        "",
        "Each object contributes one equally weighted row to the mean. Within objects, RMSE and PSNR use pooled non-anchor pixels, and SSIM, VGG LPIPS, gradient error and saturation are means across the eleven non-anchor cameras. Match error uses fixed spatially held-back correspondences in linear RGB. Saturation is the fraction of pixels with at least one channel encoded as 255. Full-frame measures include the DTU background.",
        "",
        "| Input method | RMSE ↓ | Pooled PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Gradient MAE ↓ | Saturated pixels | Match MAE ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm,v in avg.items():
        text.append(f"| {NAMES[arm]} | {v['pooled_rmse']:.5f} | {v['pooled_psnr_db']:.3f} | {v['mean_ssim']:.5f} | {v['mean_lpips_vgg']:.5f} | {v['mean_gradient_mae']:.6f} | {v['mean_saturation']:.5f} | {v['diagnostic_linear_rgb_mae']:.5f} |")
    text += ["","### Classical image controls","",
             "The staged E3 benchmark already exported four classical methods on the identical 12 camera inputs. Their archived per-view PSNRs were checked against saved PNGs and the same hidden canonical targets. The table uses the same equal-object reduction as above. These are matched input-photo measurements.",
             "","| Classical preprocessing | RMSE ↓ | Pooled PSNR (dB) ↑ | SSIM ↑ | Gradient MAE ↓ |",
             "|---|---:|---:|---:|---:|"]
    for arm,label in (("raw","Raw"),("histogram","Reference histogram"),("exposure","Exposure only"),
                      ("global","Global diagonal RGB"),("local","Global plus local RGB")):
        rr = [r for r in classical if r["arm"]==arm]
        text.append(f"| {label} | {mean(r['pooled_rmse'] for r in rr):.5f} | {mean(r['pooled_psnr_db'] for r in rr):.3f} | {mean(r['mean_ssim'] for r in rr):.5f} | {mean(r['mean_gradient_mae'] for r in rr):.6f} |")
    text += ["","### RMSE by object","","| DTU | Raw | Selective | Signed | Aligned two-plane | Shuffled two-plane |",
             "|---|---:|---:|---:|---:|---:|"]
    for s in SCENES:
        text.append(f"| {s} | "+" | ".join(f"{lookup[s,a]['pooled_rmse']:.5f}" for a in
                    ("raw","selective","tone_residual","guide_aligned","guide_shuffled"))+" |")
    text += ["",f"Aligned minus shuffled mean RMSE was {delta:+.6f}, with lower aligned RMSE in {alignwin}/6 objects. Their output RGB channels differed by {guide_difference:.3f} of 255 intensity codes on average. The one-plane mean RMSE was {avg['tone_residual']['pooled_rmse']:.6f}. These descriptive contrasts quantify the incremental value of luminance slicing on these six objects.","",
             "### Boundary diagnostic",
             "",
             "The scoring-only illumination proxy combines high change in source-to-canonical log shading with low canonical log-luminance gradient. The texture proxy reverses those criteria. Per-object thresholds and counts are described in the secondary protocol. Canonical luminance edges can include shadows as well as texture. These masks cannot establish the physical cause of any edge.",
             "", "| Method | Illumination-proxy RMSE ↓ | Texture-proxy RMSE ↓ |","|---|---:|---:|"]
    for arm in NAMES:
        text.append(f"| {NAMES[arm]} | "+" | ".join(f"{mean(r['rmse'] for r in boundaries if r['arm']==arm and r['stratum']==k):.6f}"
                    for k in ("illumination_proxy","texture_proxy"))+" |")
    text += ["","The signed correction improved over the frozen selective model in the illumination-change stratum. Texture-proxy error, mean VGG LPIPS, average reserved-pair color disagreement and clean validation drift all increased.",
             "","## Reproduction","",
             "The primary and secondary protocol files document the selected recipe and hypotheses. The archived source, checkpoint hashes, graph/target fingerprints, per-view scores, boundary pixel counts and export manifests accompany this report. Both inference commands use input archives containing raw images, training-view correspondences, the classical fit, support and camera IDs. Geometry reference data and hidden targets enter separate evaluation scripts.",
             "",
             "With scripts on the Python path, use a fresh results directory containing the applicable protocol for fitting. The train commands protect existing checkpoints. Use the current root for export and scoring.",
             "",
             "```powershell",
             "python scripts/tone_residual.py train $root",
             "python scripts/tone_guides.py train $root",
             "foreach ($scene in 37,40,55,65,69,97) { python scripts/tone_residual.py export $root --scene $scene }",
             "python scripts/tone_photo.py $root 37 40 55 65 69 97 --with-guides",
             "python scripts/tone_boundaries.py $root 37 40 55 65 69 97",
             "```", "",
             "The researcher explicitly authorized this exploratory network after the specification's classical geometry criterion failed. The separately paired 3DGS experiment measures free-space opacity, depth error and held-out rendering.",
             ""]
    (primary/"report.md").write_text("\n".join(text),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
