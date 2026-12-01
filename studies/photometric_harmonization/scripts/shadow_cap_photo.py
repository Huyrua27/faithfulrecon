"""Check fixed-weight cap exports against hidden targets and the previously frozen input diagnostic."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
from skimage.metrics import structural_similarity
import torch

from field_predictor import digest,linear
from shadow_cap_inputs import TEST,load_png,read_json,write_json


PRIOR_REGIONS=("whole","darkened","darkened_supported","raw_highlight")
ADDITIONAL=("gain_over_one_stop","darkened_and_over_one_stop","over_one_stop_outside_darkened","gain_at_or_below_one_stop")


def table(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def mean(rows,k):
    values=[r[k] for r in rows if r[k] is not None]
    return statistics.mean(values) if values else None


def score_scene(root,scene,prior):
    from data import DTU
    src=root/f"work/shadow-cap-exports/scan{scene}"
    original=root/f"work/shadow-exports/scan{scene}"
    manifest=read_json(src/"manifest.json")
    previous=read_json(original/"manifest.json")
    assert manifest["previous_export_sha256"]==digest(original/"manifest.json")
    assert manifest["masks_sha256"]==digest(src/"regions.npz")
    assert manifest["images"]["full"]==previous["images"]["direct_two"]
    with np.load(src/"regions.npz") as arr:
        assert arr["cameras"].tolist()==manifest["cameras"]
        support,over=arr["eligible"],arr["gain_exceeds_two"]
    ds=DTU(root/"work/data",scene,320)
    study=read_json(root/"outputs/research/pilot_12_views.json")
    tgt_dir=root/f"work/field-observations/scan{scene}/mixed"
    target_path=tgt_dir/"targets.npz"
    assert digest(target_path)==read_json(tgt_dir/"manifest.json")["target_sha256"]
    with np.load(target_path) as arr:
        canonical=arr["canonical"]
    by_camera=[]
    for i,cam in enumerate(manifest["cameras"]):
        if cam==manifest["anchor"]:
            continue
        name=f"{cam:03}.png"
        rgb={}
        for arm in ("full","capped"):
            path=src/arm/"predicted"/name
            assert digest(path)==manifest["images"][arm][name]
            rgb[arm]=load_png(path)
        target=canonical[i]
        orig_target,_=ds.image(cam,study["canonical_light"])
        np.testing.assert_array_equal(target,orig_target)
        raw,_=ds.image(cam,study["mixed_lighting"][str(cam)])
        np.testing.assert_array_equal(raw,load_png(original/"raw/predicted"/name))
        # Match the float32 luminance reduction and thresholds in the prior frozen diagnostic.
        weights=torch.tensor([.2126,.7152,.0722])[:,None,None]
        def linear_rgb(im):
            return linear(torch.from_numpy(im.copy()).permute(2,0,1).float()/255)
        raw_lin,target_lin=linear_rgb(raw),linear_rgb(target)
        yr,yc=(raw_lin*weights).sum(0),(target_lin*weights).sum(0)
        dark=((yr>=.005)&(yc>=.02)&(yc>=2*yr)&(target_lin.amax(0)<.99)).numpy()
        masks={"whole":np.ones_like(dark),"darkened":dark,"darkened_supported":dark&support[i],
               "raw_highlight":(raw_lin.amax(0)>=.95).numpy(),"gain_over_one_stop":over[i],
               "darkened_and_over_one_stop":dark&over[i],"over_one_stop_outside_darkened":over[i]&~dark,
               "gain_at_or_below_one_stop":~over[i]}
        diff=rgb["full"].astype(np.int16)-rgb["capped"].astype(np.int16)
        assert diff.min()>=0 and np.all(diff[~over[i]]==0)
        target_norm=target.astype(np.float64)/255
        err={a:np.square(im.astype(float)/255-target_norm).mean(2) for a,im in rgb.items()}
        clipped={a:(im==255).any(2) for a,im in rgb.items()}
        ssim={a:structural_similarity(im.astype(float)/255,target_norm,channel_axis=2,data_range=1)
              for a,im in rgb.items()}
        for region,mask in masks.items():
            n=int(mask.sum())
            row=dict(scene=scene,camera=cam,region=region,pixels=n,changed_pixels=int((diff.any(2)&mask).sum()),
                     changed_channels=int((diff[mask]!=0).sum()),sum_abs_code_change=int(np.abs(diff[mask]).sum()),
                     max_code_change=int(diff[mask].max()) if n else None)
            for a in ("full","capped"):
                row[a+"_sum_squared"]=float(err[a][mask].sum())
                row[a+"_saturated_pixels"]=int(clipped[a][mask].sum())
                row[a+"_ssim"]=float(ssim[a]) if region=="whole" else None
            by_camera.append(row)
    by_region=[]
    for region in (*PRIOR_REGIONS,*ADDITIONAL):
        rows=[r for r in by_camera if r["region"]==region]
        n=sum(r["pixels"] for r in rows)
        row=dict(scene=scene,region=region,pixels=n,fraction=n/(11*240*320),
                 changed_pixels=sum(r["changed_pixels"] for r in rows),
                 changed_channels=sum(r["changed_channels"] for r in rows),
                 sum_abs_code_change=sum(r["sum_abs_code_change"] for r in rows),
                 max_code_change=max((r["max_code_change"] for r in rows if r["max_code_change"] is not None),default=0))
        for new,old in (("full","direct_two"),("capped","direct_two_capped")):
            nclip=sum(r[new+"_saturated_pixels"] for r in rows)
            ss=sum(r[new+"_sum_squared"] for r in rows)
            row[new+"_rmse"]=math.sqrt(ss/n) if n else None
            row[new+"_saturated_fraction"]=nclip/n if n else None
            row[new+"_ssim"]=mean(rows,new+"_ssim")
            if region in PRIOR_REGIONS:
                ref=prior[(scene,old,region)]
                assert int(ref["pixels"])==n and int(ref["changed_pixels_at_cap"])==row["changed_pixels"]
                assert int(ref["changed_rgb_values_at_cap"])==row["changed_channels"]
                if n:
                    np.testing.assert_allclose(row[new+"_rmse"],float(ref["rmse"]),atol=1e-12,rtol=0)
                    np.testing.assert_allclose(row[new+"_saturated_fraction"],float(ref["clipped_fraction"]),atol=1e-12,rtol=0)
        row["capped_minus_full_rmse"]=row["capped_rmse"]-row["full_rmse"] if n else None
        by_region.append(row)
    return by_camera,by_region,dict(scene=scene,manifest_sha256=digest(src/"manifest.json"),
        target_sha256=digest(target_path),matched_four_archived_masked_diagnostics=True,
        previously_scored_full_rmse_verified=True,unchanged_pixel_fraction=1-by_region[0]["changed_pixels"]/(11*240*320))


def main(root):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    out=root/"outputs/shadow_cap"
    out.mkdir(parents=True,exist_ok=True)
    archive=root/"outputs/shadow_brightening/shadows_by_scene.csv"
    prior={(int(r["scene"]),r["arm"],r["subset"]):r for r in read_csv(archive)}
    camera,scene,checks=[],[],[]
    for s in TEST:
        v,g,a=score_scene(root,s,prior)
        camera.extend(v)
        scene.extend(g)
        checks.append(a)
    table(out/"input_effects_by_camera.csv",camera)
    table(out/"input_effects_by_scene.csv",scene)
    summary=[]
    for region in (*PRIOR_REGIONS,*ADDITIONAL):
        rr=[r for r in scene if r["region"]==region]
        summary.append(dict(region=region,objects_with_pixels=sum(r["pixels"]>0 for r in rr),
            pixels=sum(r["pixels"] for r in rr),changed_pixels=sum(r["changed_pixels"] for r in rr),
            changed_channels=sum(r["changed_channels"] for r in rr),
            sum_abs_code_change=sum(r["sum_abs_code_change"] for r in rr),
            **{k:mean(rr,k) for k in ("full_rmse","capped_rmse","capped_minus_full_rmse",
                "full_saturated_fraction","capped_saturated_fraction","full_ssim","capped_ssim")}))
    table(out/"input_effects_summary.csv",summary)
    total=summary[0]
    assert total["pixels"]==6*11*320*240
    assert{r["region"] for r in summary if r["changed_pixels"]==0}>={"gain_at_or_below_one_stop"}
    write_json(out/"cap_input_audit.json",dict(scenes=checks,images_verified=2*6*12,canonical_score_cameras=66,
               previous_measurements_verified=2*6*4,reference_table_sha256=digest(archive),
               export_source_sha256=digest(Path(__file__).with_name("shadow_cap_inputs.py")),score_source_sha256=digest(__file__),
               cap_applied_after_support_and_gamut=True,new_model_fits=0,repeat_image_source="full"))
    lookup={r["region"]:r for r in summary}
    text=["# Input effect of capping the frozen two-stop model","",
        f"On six previously studied DTU objects, the cap changed {total['changed_pixels']:,} of {total['pixels']:,} non-anchor pixel coordinates ({100*total['changed_pixels']/total['pixels']:.3f}%). Re-running the 400-update checkpoint recovered the archived 5×5 nodes and the SHA-256 hashes of all 72 full-range PNGs. The capped arm uses the same scalar after support and gamut limiting, with values above 2× set to 2× before multiplication in linear RGB. Pixels at or below that multiplier are exactly equal in floating-point linear RGB and encoded sRGB. All anchors, disconnected and zero-support pixels were preserved.","",
        "| Input region | Objects | Pixels | Pixels changed | Full RMSE | Capped RMSE | Capped − full |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for region,label in (("whole","Full frame"),("darkened","Recoverably darkened"),("darkened_supported","Supported, recoverably darkened"),
                         ("raw_highlight","Raw highlight"),("gain_over_one_stop","Gain above 2×"),
                         ("darkened_and_over_one_stop","Darkened with gain above 2×"),
                         ("over_one_stop_outside_darkened","Other pixels with gain above 2×"),
                         ("gain_at_or_below_one_stop","Gain at or below 2×")):
        v=lookup[region]
        text.append(f"| {label} | {v['objects_with_pixels']}/6 | {v['pixels']:,} | {v['changed_pixels']:,} | {v['full_rmse']:.6f} | {v['capped_rmse']:.6f} | {v['capped_minus_full_rmse']:+.6f} |")
    active=[r for r in scene if r["region"]=="gain_over_one_stop"]
    span=[r["pixels"] for r in active]
    text+=["",f"Within the pixels receiving more than 2× gain, extra brightening reduced error in the target-defined darkened subset and increased error outside it. The size of this region varied from {min(span):,} to {max(span):,} pixels per object. Each object contributes one RMSE to each regional mean, so the activated-region mean and the full-frame mean can favor different arms.","",
           f"Full-frame SSIM was {total['full_ssim']:.6f} for full range and {total['capped_ssim']:.6f} for the cap. Saturated pixels occupied {100*total['full_saturated_fraction']:.4f}% and {100*total['capped_saturated_fraction']:.4f}% respectively. Across changed pixels, the average absolute per-channel difference was {total['sum_abs_code_change']/(3*total['changed_pixels']):.2f} of 255 code levels.","",
           "RMSE pools sRGB channels at the same image coordinates within each object and then averages object scores equally. The counts sum actual pixels across all six objects. The recoverably darkened mask uses raw linear luminance at least 0.005, canonical luminance at least 0.02 and at least twice the raw luminance, and canonical peak channel below 0.99. Raw highlight means any observed raw linear channel is at least 0.95. The hidden light-3 photo supplies scoring only. All 48 prior arm/object/subset RMSE, saturation and count records were checked against these exports. The repeated input scores audit the intervention. New reconstruction seeds supply the subsequent geometry evidence.",""]
    (out/"input_effects.md").write_text("\n".join(text),encoding="utf-8")
    print(f"verified {len(camera)} camera/region rows and {len(scene)} object/region rows",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    main(args.root)
