"""Freeze scan-supported dark-surface masks, then score stored held-out geometry on CPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from shadow_geometry import ARMS, SCENES, location
from replicate_training_seeds import sha256


HELD = (12,19,28)
SEEDS = (0,1,2)
TOLERANCE_M = .003
PAIRS = (("current","raw"),("direct_one","raw"),("direct_two","raw"),
         ("direct_one","current"),("direct_two","current"),("direct_two","direct_one"))


def csv_write(path, rows):
    with path.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def independent_depths(dtu, cameras):
    """Stream the published scan_depth z-buffer and interior filters to limit host memory."""
    from data import inside
    from plyfile import PlyData

    scan=dtu.source(f"Points/stl/stl{dtu.scene:03}_total.ply")
    points=PlyData.read(scan,mmap="r")["vertex"]
    obs=dtu.observation_mask()
    volume,box,spacing=obs["ObsMask"],obs["BB"][0],float(obs["Res"].item())
    depths={v:np.full((c.height,c.width),np.inf) for v,c in cameras.items()}
    observed={v:z.copy() for v,z in depths.items()}
    for start in range(0,len(points),65536):
        block=points.data[start:start+65536]
        xyz=np.column_stack([block[a] for a in "xyz"]).astype(np.float64)/1000
        voxel=np.rint((1000*xyz-box)/spacing).astype(int)
        contained=((voxel>=0)&(voxel<volume.shape)).all(1)
        visible=np.zeros(len(xyz),bool)
        visible[contained]=volume[tuple(voxel[contained].T)]>0
        for v,c in cameras.items():
            uv,z=c.project(xyz)
            keep=inside(uv,c.width,c.height)&(z>0)
            x,y=np.rint(uv[keep]).astype(int).T
            depth=z[keep]
            np.minimum.at(depths[v],(y,x),depth)
            hits=visible[keep]
            np.minimum.at(observed[v],(y[hits],x[hits]),depth[hits])
    for v,depth in depths.items():
        measured=observed[v]
        interior=minimum_filter(np.isfinite(measured),size=3,mode="constant",cval=0)
        low=minimum_filter(depth,size=3,mode="constant",cval=np.inf)
        high=maximum_filter(depth,size=3,mode="constant",cval=np.inf)
        good=interior & np.isfinite(high)
        good[good] &= (high[good]-low[good]<=.018)&(measured[good]-depth[good]<.003)
        depths[v]=np.where(good,depth,np.nan)
    return depths


def training_masks(root,scene,dtu,inputs,expected):
    import torch
    from field_predictor import linear
    from selective_data import Case
    from tone_residual import support

    case=Case(inputs)
    gate=support(case).contiguous()
    assert hashlib.sha256(gate.numpy().tobytes()).hexdigest()==expected["shared_support_sha256"]
    assert sha256(inputs)==expected["input_sha256"]
    canonical=torch.stack([torch.from_numpy(dtu.image(v,3)[0]).permute(2,0,1) for v in case.ids])
    target=linear(canonical.float()/255)
    weights=torch.tensor([.2126,.7152,.0722]).view(1,3,1,1)
    raw_luma=(case.rgb*weights).sum(1)
    target_luma=(target*weights).sum(1)
    dark=(raw_luma>=.005)&(target_luma>=.02)&(target_luma>=2*raw_luma)&(target.amax(1)<.99)
    roi=(dark & (gate[:,0]>0) & case.use[:,None,None]).numpy()
    assert not roi[case.anchor].any()
    return {v:roi[i] for i,v in enumerate(case.ids)}


def freeze(root):
    import torch
    from data import DTU,inside,pixels
    from rescore_teammate import support

    torch.set_num_threads(1)
    out=root/"outputs/shadow_brightening"
    supports=json.loads((out/"fixed_support_audit.json").read_text())
    with (out/"shadows_by_scene.csv").open(newline="") as f:
        photo_counts={int(r["scene"]):int(r["pixels"]) for r in csv.DictReader(f)
                      if r["arm"]=="raw" and r["subset"]=="darkened_supported"}
    archive={}
    rows=[]
    provenance={}
    for scene in SCENES:
        dtu=DTU(root/"work/data",scene,320)
        cfg=json.loads((root/f"work/extension-input-{scene}/scan{scene}/E3/manifest.json").read_text())["config"]
        _,physical,registration=support(root,scene)
        inputs=root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
        roi=training_masks(root,scene,dtu,inputs,supports[str(scene)])
        assert sum(int(m.sum()) for m in roi.values())==photo_counts[scene]
        cams={v:dtu.image(v,3)[1] for v in cfg["training_views"]}
        assert len(cams)==12 and set(cams)==set(roi) and not set(cams)&set(physical)
        zmap=independent_depths(dtu,cams | {v:c for v,(c,_,_) in physical.items()})
        maximum_error=0.
        for v,(c,scan,obj) in physical.items():
            np.testing.assert_allclose(zmap[v],scan,atol=1e-12,rtol=0,equal_nan=True)
            maximum_error=max(maximum_error,float(np.nanmax(np.abs(zmap[v]-scan))))
            assert not np.any(obj & (~np.isfinite(scan) | (scan<=0)))
            xyz=c.backproject(pixels(c.height,c.width)[obj],scan[obj])
            visible=np.zeros(len(xyz),np.uint8)
            votes=np.zeros_like(visible)
            for train,cam in cams.items():
                uv,z=cam.project(xyz)
                inside_grid=inside(uv,cam.width,cam.height)&(z>0)
                idx=np.flatnonzero(inside_grid)
                x,y=np.rint(uv[idx]).astype(int).T
                nearest=zmap[train][y,x]
                same=np.isfinite(nearest)&(nearest>0)&(np.abs(z[idx]-nearest)<=TOLERANCE_M)
                if train!=cfg["anchor"]:
                    visible[idx[same]]+=1
                votes[idx[same & roi[train][y,x]]]+=1
            assert (votes<=visible).all()
            subset=np.zeros_like(obj)
            subset[obj]=votes>=2
            archive[f"scan{scene}_view{v}"]=subset
            n_obj,n_vis,n_shadow=len(xyz),int((visible>=2).sum()),int(subset.sum())
            rows.append(dict(scene=scene,view=v,foreground_rays=n_obj,visible_in_two_nonanchor=n_vis,qualifying_rays=n_shadow,
                             fraction_of_foreground=n_shadow/n_obj,fraction_of_visible=n_shadow/n_vis if n_vis else "",
                             sparse_under_100=n_shadow<100))
        provenance[scene]=dict(registered_reference=registration["scan_reference_sha256"],
                               support_sha256=supports[str(scene)]["shared_support_sha256"],dark_supported_photo_pixels=photo_counts[scene],
                               reproduced_heldout_depth_max_error_m=maximum_error,
                               raw_scan_sha256=sha256(dtu.source(f"Points/stl/stl{scene:03}_total.ply")),
                               observation_mask_sha256=sha256(dtu.source(f"ObsMask/ObsMask{scene}_10.mat")))
        print(f"Frozen scan {scene}: {[r['qualifying_rays'] for r in rows[-3:]]}",flush=True)
    assert len(archive)==len(SCENES)*len(HELD) and not torch.cuda.is_initialized()
    masks=out/"shadow_surface_masks.npz"
    temporary=masks.with_suffix(".part")
    with temporary.open("wb") as f:
        np.savez_compressed(f,**archive)
    temporary.replace(masks)
    csv_write(out/"shadow_surface_coverage.csv",rows)
    record=dict(protocol_sha256=sha256(out/"shadow_surface_protocol.md"),masks_sha256=sha256(masks),scenes=provenance)
    (out/"shadow_surface_manifest.json").write_text(json.dumps(record,indent=2))


def score(root):
    from rescore_teammate import scores

    out=root/"outputs/shadow_brightening"
    meta=json.loads((out/"shadow_surface_manifest.json").read_text())
    masks=out/"shadow_surface_masks.npz"
    assert sha256(masks)==meta["masks_sha256"] and sha256(out/"shadow_surface_protocol.md")==meta["protocol_sha256"]
    rows=[]
    with np.load(masks) as maskfile:
        for scene in SCENES:
            source=root/f"work/extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
            assert sha256(source)==meta["scenes"][str(scene)]["registered_reference"]
            with np.load(source) as fixed:
                for arm in ARMS:
                    run=location(root,scene,arm)
                    assert json.loads((run/"complete.json").read_text())["evaluations"]==3
                    for seed in SEEDS:
                        folder=run/f"seed_{seed}/{arm}/evaluation_6000"
                        info=json.loads((folder/"metrics.json").read_text())
                        assert [info[k] for k in ("scene","arm","seed","step")]==[scene,arm,seed,6000]
                        for view in HELD:
                            z=fixed[f"scan_{view}"]
                            subset=maskfile[f"scan{scene}_view{view}"]
                            with np.load(folder/f"geometry_{view:03}.npz") as data:
                                np.testing.assert_array_equal(data["scan"],z)
                                depth=data["depth"].astype(float)
                                opacity=data["premature_0.02"]
                                n=int(subset.sum())
                                keep=subset & np.isfinite(depth) & (depth>0)
                                if n and keep.any():
                                    result=scores(depth,opacity,z,subset)
                                    mae,opa,coverage=result["mae_mm"],result["opacity20"],result["depth_coverage"]
                                else:
                                    mae=np.nan
                                    opa=opacity[subset].mean() if n else np.nan
                                    coverage=0. if n else np.nan
                                rows.append(dict(scene=scene,arm=arm,seed=seed,view=view,qualifying_rays=n,
                                                 valid_depth_rays=int(keep.sum()),mae_mm=mae,opacity20=opa,depth_coverage=coverage))
    return rows


def summarize(root,rows):
    out=root/"outputs/shadow_brightening"
    cols=("mae_mm","opacity20","depth_coverage")
    # Fixed equal camera and seed counts. A missing camera makes its object's mean unavailable.
    seeds,objects,contrasts=[],[],[]
    for scene in SCENES:
        for arm in ARMS:
            for seed in SEEDS:
                group=[r for r in rows if (r["scene"],r["arm"],r["seed"])==(scene,arm,seed)]
                assert len(group)==3 and {r["view"] for r in group}==set(HELD)
                seeds.append(dict(scene=scene,arm=arm,seed=seed,**{k:float(np.mean([r[k] for r in group])) for k in cols}))
            group=[r for r in seeds if (r["scene"],r["arm"])==(scene,arm)]
            objects.append(dict(scene=scene,arm=arm,**{k:float(np.mean([r[k] for r in group])) for k in cols}))
        matched={r["arm"]:r for r in objects if r["scene"]==scene}
        for candidate,reference in PAIRS:
            a,b=matched[candidate],matched[reference]
            contrasts.append(dict(scene=scene,candidate=candidate,reference=reference,
                                  depth_gain_mm=b["mae_mm"]-a["mae_mm"],opacity20_delta=a["opacity20"]-b["opacity20"],
                                  coverage_delta_pp=100*(a["depth_coverage"]-b["depth_coverage"])))
    csv_write(out/"shadow_surface_by_camera.csv",rows)
    csv_write(out/"shadow_surface_by_seed.csv",seeds)
    csv_write(out/"shadow_surface_by_object.csv",objects)
    csv_write(out/"shadow_surface_contrasts.csv",contrasts)
    with (out/"shadow_surface_coverage.csv").open(newline="") as f:
        coverage=list(csv.DictReader(f))
    text=["# Geometry on surfaces observed dark in at least two cameras","",
          "Each selected ray hits measured foreground geometry. Its surface projects into at least two non-anchor training photographs "
          "where the independent scan confirms visibility and the locked recoverably-dark, positive-support test holds. "
          "The 18 masks were frozen before the first reconstruction map was read by this diagnostic. "
          "The masks use paired canonical photographs for evaluation only.","",
          "| Scan | Object rays | Visible in ≥2 | Qualifying rays | % of object | % of visible | Counts in cameras 12, 19, 28 |",
          "|---:|---:|---:|---:|---:|---:|:--|"]
    for scene in SCENES:
        group=[r for r in coverage if int(r["scene"])==scene]
        n,v,q=(sum(int(r[k]) for r in group) for k in ("foreground_rays","visible_in_two_nonanchor","qualifying_rays"))
        cams=", ".join(f"{int(r['qualifying_rays']):,}" for r in group)
        text.append(f"| {scene} | {n:,} | {v:,} | {q:,} | {q/n:.1%} | {q/v:.1%} | {cams} |")
    sparse=[f"scan {r['scene']} camera {r['view']} ({r['qualifying_rays']} rays)" for r in coverage if int(r["qualifying_rays"])<100]
    text+=["", "Cameras flagged by the prespecified fewer-than-100-ray rule: "+", ".join(sparse)+"." if sparse else
           "All 18 cameras exceed the prespecified 100-ray reporting threshold.","",
           "Positive depth gain means smaller MAE. A negative opacity change means less opacity more than 20 mm in front of the measured surface. "
           "Each table entry below reports depth gain in mm and absolute opacity change relative to raw. Camera and seed effects have equal weights.","",
           "| Scan | Current gain / Δ opacity | Direct one gain / Δ opacity | Direct two gain / Δ opacity |",
           "|---:|--:|--:|--:|"]
    for scene in SCENES:
        group=[r for r in contrasts if r["scene"]==scene and r["reference"]=="raw"]
        text.append(f"| {scene} | "+" | ".join(f"{r['depth_gain_mm']:+.2f} / {r['opacity20_delta']:+.4f}" for r in group)+" |")
    text+=["","| Arm | Scorable objects | Mean depth MAE (mm) | Mean premature opacity at 20 mm |",
           "|:--|--:|--:|--:|"]
    for arm in ARMS:
        valid=[r for r in objects if r["arm"]==arm and np.isfinite(r["mae_mm"])]
        means=[np.mean([r[k] for r in valid]) if valid else np.nan for k in ("mae_mm","opacity20")]
        text.append(f"| {arm} | {len(valid)}/6 | {means[0]:.2f} | {means[1]:.4f} |")
    text+=["","| Candidate vs reference | Scorable objects | Mean depth gain (mm) | Mean opacity change | Mean depth coverage change (pp) |",
           "|:--|--:|--:|--:|--:|"]
    for cand,ref in PAIRS:
        group=[r for r in contrasts if (r["candidate"],r["reference"])==(cand,ref) and np.isfinite(r["depth_gain_mm"])]
        agg=[np.mean([r[k] for r in group]) if group else np.nan for k in ("depth_gain_mm","opacity20_delta","coverage_delta_pp")]
        text.append(f"| {cand} vs {ref} | {len(group)}/6 | {agg[0]:+.2f} | {agg[1]:+.4f} | {agg[2]:+.3f} |")
    text+=["","These descriptive comparisons apply to repeatedly observed, supported and recoverably dark surfaces. Occluded, unrecoverable, "
           "unsupported, or singly observed surfaces fall outside the subset. The operational dark criterion also captures lighting discrepancy beyond cast shadows. "
           "Repeated observations of an object do not create independent scene replicates. The primary gate uses the full measured and foreground supports.","",
           "The companion CSVs contain each arm’s absolute scores, depth coverage, paired per-object gains and per-camera counts. "
           "To reproduce the masks and scores, run the two actions of `scripts/shadow_surface.py` in order, first `freeze` and then `score`, with the experiment root as the first argument.",""]
    (out/"shadow_surface_results.md").write_text("\n".join(text),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=("freeze","score"))
    args=p.parse_args()
    root=args.root.resolve()
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    if args.action=="freeze":
        freeze(root)
    else:
        summarize(root,score(root))
