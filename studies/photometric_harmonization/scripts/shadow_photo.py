"""Score frozen shadow-brightening exports against hidden same-pose canonical photographs."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from field_predictor import digest
from selective_model import table
from shadow_model import ARMS, TEST
from tone_residual import write_json


METHODS=("raw","selective",*ARMS)


def read_png(path,sha):
    if digest(path)!=sha:
        raise ValueError(f"Changed exported input {path}")
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def score(root,out,s):
    target=root/f"work/field-observations/scan{s}/mixed/targets.npz"
    target_meta=json.loads((target.parent/"manifest.json").read_text())
    assert digest(target)==target_meta["target_sha256"]
    export=root/f"work/shadow-exports/scan{s}"
    manifest=json.loads((export/"manifest.json").read_text())
    fit=json.loads((out/"training.json").read_text())
    assert manifest["protocol_sha256"]==fit["protocol_sha256"]
    for r in fit["runs"]:
        assert manifest["checks"][r["arm"]]["weights_sha256"]==r["sha256"]
    obs=root/f"work/selective-inputs/scan{s}/mixed/inputs.npz"
    assert manifest["input_sha256"]==digest(obs)
    with np.load(obs,allow_pickle=False) as z:
        assert manifest["cameras"]==z["view_ids"].tolist()
        raw=z["raw"]
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU
    ds=DTU(root/"work/data",s,320)
    with np.load(target,allow_pickle=False) as z:
        truth=z["canonical"]
    allrows=[]
    for i,v in enumerate(manifest["cameras"]):
        name=f"{v:03}.png"
        same_pose,_=ds.image(v,3)
        np.testing.assert_array_equal(truth[i],same_pose)
        images={arm:read_png(export/arm/"predicted"/name,manifest["images"][arm][name]) for arm in METHODS}
        np.testing.assert_array_equal(images["raw"],raw[i])
        for arm in METHODS:
            a,b=images[arm].astype(np.float64)/255,truth[i].astype(np.float64)/255
            ma=(images[arm]==255).any(2)
            mr=(images["raw"]==255).any(2)
            mb=(images["selective"]==255).any(2)
            mse=np.square(a-b).mean()
            row=dict(scene=s,camera=v,anchor=v==manifest["anchor"],arm=arm,pixels=ma.size,
                mse=mse,rmse=math.sqrt(mse),ssim=structural_similarity(a,b,data_range=1,channel_axis=-1),
                saturated_fraction=ma.mean(),new_saturation_vs_raw=(ma & ~mr).mean(),
                new_saturation_vs_selective=(ma & ~mb).mean(),lost_saturation_vs_selective=(~ma & mb).mean())
            if row["anchor"]:
                assert row["mse"]==0
            allrows.append(row)
    table(out/f"photo_by_camera_scan{s}.csv",allrows)
    scenes=[]
    for arm in METHODS:
        rr=[r for r in allrows if r["arm"]==arm and not r["anchor"]]
        assert len(rr)==11
        mse=statistics.mean(float(r["mse"]) for r in rr)
        scenes.append(dict(scene=s,arm=arm,views=len(rr),pooled_rmse=math.sqrt(mse),
            pooled_psnr_db=-10*math.log10(mse),
            **{k:statistics.mean(float(r[k]) for r in rr) for k in
               ("ssim","saturated_fraction","new_saturation_vs_raw","new_saturation_vs_selective",
                "lost_saturation_vs_selective")}))
    table(out/f"photo_by_scene_{s}.csv",scenes)
    write_json(out/f"photo_audit_{s}.json",dict(scene=s,source_sha256=digest(__file__),
        exports_sha256=digest(export/"manifest.json"),target_sha256=digest(target),target_sources=ds.sources,
        verified_target_camera_order=True,canonical_light=3,raw_matches_observation=True))
    print(s,[(r["arm"],round(r["pooled_rmse"],6)) for r in scenes],flush=True)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(root,out):
    rows=[r for s in TEST for r in read(out/f"photo_by_scene_{s}.csv")]
    usage=[r for s in TEST for r in read(out/f"gain_usage_scan{s}.csv")]
    table(out/"photo_by_scene.csv",rows)
    table(out/"gain_usage.csv",usage)
    summary={arm:{k:statistics.mean(float(r[k]) for r in rows if r["arm"]==arm)
                 for k in ("pooled_rmse","pooled_psnr_db","ssim","saturated_fraction",
                           "new_saturation_vs_raw","new_saturation_vs_selective","lost_saturation_vs_selective")}
             for arm in METHODS}
    lpips=read(out/"lpips_by_scene.csv") if (out/"lpips_by_scene.csv").exists() else []
    for arm,values in summary.items():
        perceptual=[float(r["mean_lpips_vgg"]) for r in lpips if r["arm"]==arm]
        values["mean_lpips_vgg"]=statistics.mean(perceptual) if perceptual else None
    table(out/"photo_summary.csv",[dict(arm=arm,**v) for arm,v in summary.items()])
    val=read(out/"validation.csv")
    fit=json.loads((out/"training.json").read_text())
    names=dict(current="Published signed curve",direct_one="Direct −1/+1",direct_two="Direct −1/+2",
               raw="Raw",selective="Frozen selective")
    calls={arm:[r for r in usage if r["arm"]==arm and r["population"]=="all_nonanchor"] for arm in ARMS}
    rmse={(int(r["scene"]),r["arm"]):float(r["pooled_rmse"]) for r in rows}
    deltas={scene:rmse[scene,"direct_two"]-rmse[scene,"current"] for scene in TEST}
    best_scene=min(deltas,key=deltas.get)
    remaining=statistics.mean(v for k,v in deltas.items() if k!=best_scene)
    lines=["# Direct scalar gain under unchanged support","",
           "The published safeguard attenuates a scalar change as the brightest frozen channel approaches one. Direct gain scales all three frozen linear channels equally and caps the multiplier once any channel would reach one. The symmetric and asymmetric direct heads share the complete zero-initialized parameterization and the original support. The asymmetric head doubles only positive interpolated logits before support multiplication.","",
           "## Checkpoint selection on scan 24","",
           "| Input | Selected update | Four-condition mean RMSE | Clean RMSE | Added saturated fraction on clean | Eligible updates |",
           "|---|---:|---:|---:|---:|---|"]
    for run in fit["runs"]:
        arm=run["arm"]
        h=[r for r in val if r["arm"]==arm]
        picked=next(r for r in h if int(r["step"])==(run["selected"] or 0))
        eligible=", ".join(r["step"] for r in h if r["eligible"]=="True")
        lines.append(f"| {names[arm]} | {picked['step']} | {float(picked['score']):.6f} | {float(picked['clean']):.6f} | {float(picked['clean_saturation_increase']):.6f} | {eligible} |")
    lines+=["","The three-arm refit reproduced the published curve's 11 validation checkpoints and its selected state tensor-for-tensor. Inference for that arm uses a byte-for-byte copy of the original checkpoint. Selection required clean RMSE ≤0.01 and clean saturated-pixel increase ≤0.005. Every transfer run uses the resulting fixed checkpoint.","",
            "## Same-pose input photos","",
            "| Method | Mean object RMSE | Mean object pooled PSNR (dB) | Mean SSIM | VGG LPIPS | Saturated fraction | Newly saturated vs raw |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,v in summary.items():
        perceptual=f"{v['mean_lpips_vgg']:.6f}" if v["mean_lpips_vgg"] is not None else "—"
        lines.append(f"| {names[arm]} | {v['pooled_rmse']:.6f} | {v['pooled_psnr_db']:.4f} | {v['ssim']:.6f} | {perceptual} | {v['saturated_fraction']:.6f} | {v['new_saturation_vs_raw']:.6f} |")
    lines+=["",f"The wider direct gain lowered image RMSE against the published curve on {sum(v<0 for v in deltas.values())}/6 objects. Scan {best_scene} had the largest improvement ({deltas[best_scene]:+.6f}). Across the other five, the mean paired difference was {remaining:+.6f}. The symmetric comparison controls the effect of changing the gain rule before widening its positive range.","",
            "Eleven non-anchor camera images contribute equally within each object. RMSE and PSNR pool full-frame sRGB pixels, while SSIM, VGG LPIPS and saturation aggregate by camera. The six objects have equal weight. The secondary perceptual comparison uses raw and the three trained arms. Any channel equal to 255 marks a saturated pixel. Raw input was independently checked against each selected original DTU mixed-light image and targets against the original light-3 image at each same pose.","",
            "## Use of the brightening range","",
            "| Model | Requested >1 stop | Realized >1 stop | Largest realized stops | Mean realized gain (×) |",
            "|---|---:|---:|---:|---:|"]
    for arm,v in calls.items():
        def av(k):
            return statistics.mean(float(r[k]) for r in v)
        largest=max(float(r["max_realized_stops"]) for r in v)
        lines.append(f"| {names[arm]} | {100*av('requested_gt_one_fraction'):.4f}% | {100*av('realized_gt_one_fraction'):.4f}% | {largest:.5f} | {av('mean_realized_gain'):.5f} |")
    lines+=["","Fractions include all 5,068,800 non-anchor pixel coordinates across the six objects. Gains are measured from the clamped frozen linear image before 8-bit encoding; a black pixel is assigned effective gain 1. Clipping can make realized gain smaller than requested. Gain tables additionally report graph-supported and dark-input denominators for each object; inspection of hidden targets was restricted to scoring.",""]
    (out/"model_report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scenes",type=int,nargs="+",choices=TEST)
    p.add_argument("--summarize",action="store_true")
    args=p.parse_args()
    out=args.root/"outputs/shadow_brightening/model"
    for s in args.scenes or ():
        score(args.root,out,s)
    if args.summarize:
        summarize(args.root,out)
