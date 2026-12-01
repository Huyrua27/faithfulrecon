"""Post-hoc target-assisted projection onto the frozen selective RGB ray, scored at input coordinates."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from field_predictor import digest
from selective_data import Case
from tone_residual import TEST, base_for, render, support, tone


ARMS = ("selective","signed","oracle_supported","oracle_full_support","oracle_direct_one_stop","oracle_free_ray")
REGIONS = ("black_base","dark_source_nonblack","disconnected_bright","unmatched_bright",
           "partial_support_bright","full_support_bright")


def table(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode(x):
    x=np.clip(x,0,1)
    return np.rint(255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)).astype(np.uint8)


def decode(x):
    u=x.astype(float)/255
    return np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)


def multiplier(m,s):
    e=np.expm1(s)
    return 1+e*(1-m)/(1+m*e)


def metrics(x,im,y,y8):
    return (float(np.square(x-y).mean()),float(np.square((im.astype(float)-y8)/255).mean()))


@torch.inference_mode()
def diagnose(root):
    out=root/"outputs/expanded_preprocessing"
    net,weights=base_for(root)
    rows, region_rows, decomposition, range_rows, inputs=[],[],[],[],{}
    for scene in TEST:
        export=root/f"work/tone-exports/scan{scene}"
        manifest=json.loads((export/"manifest.json").read_text())
        p=root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
        tdir=root/f"work/field-observations/scan{scene}/mixed"
        target=tdir/"targets.npz"
        assert manifest["base_sha256"]==digest(weights) and manifest["input_sha256"]==digest(p)
        assert digest(target)==json.loads((tdir/"manifest.json").read_text())["target_sha256"]
        inputs[scene]=dict(inputs_sha256=digest(p), targets_sha256=digest(target),
                           nodes_sha256=digest(export/"tone_nodes.npz"), exports_sha256=digest(export/"manifest.json"))
        d=Case(p,"cpu")
        with np.load(target) as z:
            canonical=z["canonical"]
        with np.load(export/"tone_nodes.npz") as f:
            assert f["ids"].tolist()==d.ids==manifest["cameras"]
            nodes=torch.from_numpy(f["tone_residual"])
        g,l=net(d)
        ub=d.render(g,l)[1]
        base=ub.clamp(0,1)
        gate=support(d)
        field=F.interpolate(nodes,size=base.shape[-2:],mode="bilinear",align_corners=True)
        signed=tone(base,gate*field)
        pngs={"selective":render(base,gate,torch.zeros_like(nodes)),"tone_residual":render(base,gate,nodes)}
        for i,view in enumerate(d.ids):
            if i==d.anchor:
                continue
            x=base[i].permute(1,2,0).numpy().astype(float)
            actual=signed[i].permute(1,2,0).numpy().astype(float)
            y8=canonical[i]
            y=decode(y8)
            peak=x.max(axis=2)
            positive=peak>0
            norm=np.sum(x*x,axis=2)
            alpha=np.divide(np.sum(x*y,axis=2),norm,out=np.zeros_like(norm),where=positive)
            top=np.divide(1,peak,out=np.ones_like(peak),where=positive)
            w=gate[i,0].numpy().astype(float)
            lim=math.log(2)
            scales={"oracle_supported":np.clip(alpha,multiplier(peak,-lim*w),multiplier(peak,lim*w)),
                    "oracle_full_support":np.clip(alpha,multiplier(peak,-lim),multiplier(peak,lim)),
                    "oracle_direct_one_stop":np.clip(alpha,.5,np.minimum(2,top)),
                    "oracle_free_ray":np.clip(alpha,0,top)}
            rgb={"selective":x,"signed":actual,**{k:x*a[:,:,None] for k,a in scales.items()}}
            ref={}
            for k,aname in (("selective","selective"),("signed","tone_residual")):
                name=f"{view:03}.png"
                path=export/aname/"predicted"/name
                assert digest(path)==manifest["images"][aname][name]
                with Image.open(path) as im:
                    ref[k]=np.asarray(im).copy()
                np.testing.assert_array_equal(ref[k],pngs[aname][i].permute(1,2,0).numpy())
            err={}
            for k in ARMS:
                image=rgb[k]
                if image.min() < -1e-10 or image.max() > 1+1e-6:
                    raise ValueError(f"Invalid gamut {k}")
                im=ref[k] if k in ref else encode(image)
                a,b=metrics(image,im,y,y8)
                rows.append(dict(scene=scene,view=view,arm=k,pixels=peak.size,linear_mse=a,linear_rmse=math.sqrt(a),
                                 srgb_u8_mse=b,srgb_u8_rmse=math.sqrt(b)))
                err[k]=np.sum((image-y)**2,axis=2)
            free=scales["oracle_free_ray"]
            for stops in (1,2,3,4):
                gain=np.clip(free,2.**-stops,np.minimum(2.**stops,top))
                bounded=x*gain[:,:,None]
                lin_mse,srgb_mse=metrics(bounded,encode(bounded),y,y8)
                range_rows.append(dict(scene=scene,view=view,stops=stops,linear_mse=lin_mse,srgb_u8_mse=srgb_mse,
                    darken_beyond_limit_pixel_fraction=np.mean(positive & (free<2.**-stops)),
                    brighten_beyond_limit_pixel_fraction=np.mean(positive & (free>2.**stops))))
            # Small float32 arithmetic differences on the original predictor are tolerated.
            for prev,nxt in zip(ARMS[1:-1],ARMS[2:]):
                assert (err[nxt]-err[prev]).max()<1e-6, (scene,view,prev,nxt)
            orth=np.where(positive,np.sum((x*alpha[:,:,None]-y)**2,axis=2),0)
            black=np.where(positive,0,np.sum(y*y,axis=2))
            gamut=norm*np.square(alpha-scales["oracle_free_ray"])
            np.testing.assert_allclose(orth+black+gamut,err["oracle_free_ray"],rtol=1e-10,atol=1e-12)
            dark=d.rgb[i].amax(0).numpy()<=.005
            enabled=bool(d.enabled[i])
            masks=[~positive,positive & dark,positive & ~dark & (not enabled),
                   positive & ~dark & enabled & (w==0),positive & ~dark & enabled & (w>0) & (w<1),
                   positive & ~dark & enabled & (w==1)]
            np.testing.assert_array_equal(np.stack(masks).sum(0),np.ones(peak.shape))
            unsigned={"free_nondark_chroma":np.where(~dark,orth,0),
                      "free_dark_chroma":np.where(dark,orth,0),"free_gamut":gamut,"black_base":black}
            terms={name:(err[a]-err[b]).sum()/y.size for name,a,b in (
                ("signed_to_per_pixel","signed","oracle_supported"),
                ("support_and_taper","oracle_supported","oracle_full_support"),
                ("headroom_shape","oracle_full_support","oracle_direct_one_stop"),
                ("one_stop_range","oracle_direct_one_stop","oracle_free_ray"))}
            terms.update({name:values.sum()/y.size for name,values in unsigned.items()})
            assert abs(sum(terms.values())-err["signed"].sum()/y.size)<1e-10
            decomposition.append(dict(scene=scene,view=view,**terms))
            for reg,mask in zip(REGIONS,masks):
                region_rows.append(dict(scene=scene,view=view,region=reg,pixels=int(mask.sum()),
                    **{k:float(v[mask].sum()/y.size) for k,v in err.items()},
                    **{k:float(v[mask].sum()/y.size) for k,v in unsigned.items()}))
    table(out/"capacity_by_camera.csv",rows)
    table(out/"capacity_region_contributions.csv",region_rows)
    table(out/"capacity_decomposition_by_camera.csv",decomposition)
    table(out/"capacity_range_by_camera.csv",range_rows)
    ranges=[]
    for stops in (1,2,3,4):
        rr=[r for r in range_rows if r["stops"]==stops]
        ranges.append(dict(stops=stops,**{
            k.replace("mse","rmse"):statistics.mean(math.sqrt(statistics.mean(r[k] for r in rr if r["scene"]==s))
                                                     for s in TEST) for k in ("linear_mse","srgb_u8_mse")},
            **{k:statistics.mean(r[k] for r in rr) for k in
              ("darken_beyond_limit_pixel_fraction","brighten_beyond_limit_pixel_fraction")}))
    table(out/"capacity_range_summary.csv",ranges)
    byscene=[]
    for s in TEST:
        for arm in ARMS:
            rr=[r for r in rows if r["scene"]==s and r["arm"]==arm]
            assert len(rr)==11
            a=statistics.mean(r["linear_mse"] for r in rr)
            b=statistics.mean(r["srgb_u8_mse"] for r in rr)
            byscene.append(dict(scene=s,arm=arm,nonanchor_views=11,linear_mse=a,linear_rmse=math.sqrt(a),
                                srgb_u8_mse=b,srgb_u8_rmse=math.sqrt(b)))
    table(out/"capacity_by_scene.csv",byscene)
    avg={k:{m:statistics.mean(r[m] for r in byscene if r["arm"]==k)
            for m in ("linear_mse","linear_rmse","srgb_u8_mse","srgb_u8_rmse")} for k in ARMS}
    table(out/"capacity_summary.csv",[dict(arm=k,**v) for k,v in avg.items()])
    details=[dict(term=k,linear_mse=statistics.mean(r[k] for r in decomposition))
             for k in decomposition[0] if k not in ("scene","view")]
    for row in details:
        row["fraction_of_signed_linear_mse"]=row["linear_mse"]/avg["signed"]["linear_mse"]
    table(out/"capacity_budget.csv",details)
    regions=[]
    for k in REGIONS:
        r=[a for a in region_rows if a["region"]==k]
        regions.append(dict(region=k,pixel_fraction=statistics.mean(a["pixels"]/(320*240) for a in r),
               signed_linear_mse_contribution=statistics.mean(a["signed"] for a in r),
               supported_oracle_linear_mse_contribution=statistics.mean(a["oracle_supported"] for a in r),
               free_oracle_linear_mse_contribution=statistics.mean(a["oracle_free_ray"] for a in r)))
    table(out/"capacity_regions.csv",regions)
    # Ensure re-scoring the baseline images matches the project's released same-pose measurements.
    with (root/"outputs/tone_residual/photo_six_scenes.csv").open() as f:
        released={(int(r["scene"]),r["arm"]):float(r["pooled_rmse"]) for r in csv.DictReader(f)}
    for r in byscene:
        if r["arm"] in ("selective","signed"):
            ref="tone_residual" if r["arm"]=="signed" else "selective"
            assert abs(r["srgb_u8_rmse"]-released[(r["scene"],ref)])<1e-10
    audit=dict(scenes=TEST, nonanchor_cameras=66, scored_pixel_coordinates=66*320*240,
               torch=str(torch.__version__),python=sys.version.split()[0],numpy=np.__version__,
               code_sha256=digest(__file__), selective_sha256=digest(weights),sources=inputs,
               matched_export_bytes=True,previous_published_rmse_reproduced=True,
               nested_pixelwise_linear_errors=True,orthogonal_error_budget_closed=True,
               all_oracles_target_assisted=True,geometry_assessed=False)
    (out/"capacity_audit.json").write_text(json.dumps(audit,indent=2))
    write_report(out,avg,byscene,details,regions,ranges)


def write_report(out,avg,byscene,details,regions,ranges):
    names={"selective":"Frozen selective", "signed":"Learned signed field",
           "oracle_supported":"Independent pixel, existing support and tone limits",
           "oracle_full_support":"Independent pixel, full support, same tone limits",
           "oracle_direct_one_stop":"Full support, direct gain between 0.5× and 2× up to gamut",
           "oracle_free_ray":"Full support, any nonnegative common gain up to gamut"}
    lines=["# How much input error can a scalar correction remove?","",
           "Post-hoc, target-assisted capacity diagnostic on the six transfer objects. Each observation uses the same three channels of the same input pixel and hidden canonical pixel at the same camera pose. The 66 non-anchor cameras contribute 5,068,800 full-frame pixel coordinates. All candidate gains are fitted independently per pixel in continuous linear RGB. The reported sRGB error is attained after display encoding and rounding. A different gain can minimize a display-space objective. These idealized fits use canonical targets unavailable at deployment and were never reconstructed.","",
           "| Method | Mean scene linear RMSE | Mean scene uint8 sRGB RMSE |",
           "|---|---:|---:|"]
    for k in ARMS:
        lines.append(f"| {names[k]} | {avg[k]['linear_rmse']:.6f} | {avg[k]['srgb_u8_rmse']:.6f} |")
    lines+=["","Each scene first pools its eleven equal-size non-anchor images. The table then averages the six scene RMSEs equally. Original PNG readback reproduces the baseline sRGB scores. The oracle uses the exact frozen floating-point RGB before 8-bit display encoding.","",
            "For a frozen linear RGB pixel x and canonical pixel y, the unrestricted scalar least-squares solution is (x·y)/(x·x). A black base pixel remains black. Clamp the solution to each allowed multiplier interval. For peak channel m and supported log gain s, the deployed curve permits multiplier exp(s)/(1+m(exp(s)−1)), with s between ±log(2) times the frozen pixel support. Its bounds meet at 1 for peak m=1. The direct-gain row removes this headroom curvature while preserving the one-stop cap and output gamut. The free-ray row relaxes the cap, using the closed interval from zero to 1/m.","",
            "## Where the signed model’s error remains","",
            "The following disjoint terms exactly partition the signed model’s equal-object mean linear MSE. Improvements correspond to relaxing constraints in the displayed order. Another relaxation order can attribute their interactions differently. The free-ray residual splits into the squared component perpendicular to a nonzero RGB ray, additional error when the required point on that ray falls outside gamut, and error on an entirely black frozen pixel.","",
            "| Source of signed model error | Linear MSE | Fraction |","|---|---:|---:|"]
    labels={"signed_to_per_pixel":"Prediction and spatial tying under the existing envelope",
            "support_and_taper":"Absent support, dark or disconnected bypass, and soft taper",
            "headroom_shape":"Headroom curve with fixed endpoints",
            "one_stop_range":"Remaining one-stop gain limit",
            "free_nondark_chroma":"Non-dark source, target color off the frozen ray",
            "free_dark_chroma":"Dark nonzero source, target color off the frozen ray",
            "free_gamut":"Target projection beyond the RGB gamut","black_base":"Black frozen RGB, positive target energy"}
    for d in details:
        lines.append(f"| {labels[d['term']]} | {d['linear_mse']:.7f} | {100*d['fraction_of_signed_linear_mse']:.2f}% |")
    lines+=["","## Same-pose sRGB RMSE by object","","| DTU | Frozen | Signed | Perfect prediction within envelope | Full support | Direct one-stop | Free scalar |","|---|---:|---:|---:|---:|---:|---:|"]
    for s in TEST:
        rr={r["arm"]:r for r in byscene if r["scene"]==s}
        lines.append(f"| {s} | "+" | ".join(f"{rr[k]['srgb_u8_rmse']:.6f}" for k in ARMS)+" |")
    lines+=["","## Support and dark pixels","",
            "The dark bypass uses raw maximum linear channel ≤0.005. All-black frozen pixels are counted first, then other dark pixels, then disconnected and unsupported bright pixels. Other bright pixels are split at full support. Columns are contributions to whole-image per-channel linear MSE, so they add across rows.","",
            "| Pixel subset | Pixel fraction | Signed MSE contribution | Existing envelope oracle | Free scalar oracle |","|---|---:|---:|---:|---:|"]
    for r in regions:
        lines.append(f"| {r['region']} | {100*r['pixel_fraction']:.2f}% | {r['signed_linear_mse_contribution']:.7f} | {r['supported_oracle_linear_mse_contribution']:.7f} | {r['free_oracle_linear_mse_contribution']:.7f} |")
    lines+=["","## How much scalar range is useful?","",
            "These target-assisted fits use full support and direct gamut-limited gain. The last columns count all scored pixel coordinates whose free optimum on a nonzero RGB ray requires more darkening or brightening than the indicated interval. Every row still grants perfect knowledge of the target.","",
            "| Gain bound in stops | Mean scene linear RMSE | Mean scene uint8 sRGB RMSE | Require more darkening | Require more brightening |",
            "|---|---:|---:|---:|---:|"]
    for r in ranges:
        lines.append(f"| ±{r['stops']} | {r['linear_rmse']:.6f} | {r['srgb_u8_rmse']:.6f} | {100*r['darken_beyond_limit_pixel_fraction']:.2f}% | {100*r['brighten_beyond_limit_pixel_fraction']:.2f}% |")
    lines+=["","The next input-only test should compare the existing predictor with a confidence-aware scalar field that can darken bright endpoints and use a larger gain range when neighboring views support the direction and magnitude. Keep the reference fixed and the zero-evidence fallback explicit. Compare the change of gain range and the change of evidence coverage separately. The free-scalar result gives limited incentive to add RGB output channels first on these six objects. The difference between the learned and independently fitted fields combines prediction and spatial representation, so it cannot identify grid resolution as the cause. Geometry and clean-image stability would require fresh tests of an implementable model."]
    lines+=["","The per-camera, per-scene, regional and error-budget tables sit beside this report. The audit records source and artifact fingerprints, pixelwise nesting and numerical budget closure. Run `python scripts/expanded_scalar_capacity.py <research-root>` to regenerate the diagnostic.",""]
    (out/"scalar_capacity.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    diagnose(args.root)
