"""Project actual uint8 input differences onto measured surfaces; audit fresh paired geometry."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from replicate_training_seeds import sha256
from shadow_geometry import SCENES
from shadow_surface import HELD, TOLERANCE_M, csv_write, independent_depths

SEEDS=(3,4,5)
ARMS=("full","capped")
REGIONS=("changed_once","changed_twice","visible_unchanged")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decode(path):
    with Image.open(path) as im:
        if im.mode!="RGB" or im.size!=(320,240):
            raise ValueError(f"Unexpected exported raster {path}")
        return np.asarray(im).copy()


def raster_hash(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def encoded_hash(arr):
    buf=io.BytesIO()
    Image.fromarray(arr).save(buf,format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def projection(dtu,v):
    from data import camera_from_projection
    path=dtu.source(f"Calibration/cal18/pos_{v:03d}.txt")
    return camera_from_projection(np.loadtxt(path),1600,1200).resized(320,240)


def input_maps(root,scene,dtu,meta):
    from backend import center_image
    base=root/f"work/shadow-cap-exports/scan{scene}"
    assert meta["previous_full_png_hashes_exact"] and meta["same_support"] and meta["anchor_exact"]
    assert meta["cameras"]==read_json(root/f"outputs/fresh_scene_staging/audit_{scene}.json")["training_physical_views"]
    cams={}
    changed={}
    hashes={a:{} for a in ARMS}
    announced={r["camera"]:r["changed_pixels"] for r in meta["by_camera"]}
    for v in meta["cameras"]:
        name=f"{v:03d}.png"
        cam=projection(dtu,v)
        pairs={grid:[] for grid in ("export","trainer")}
        for arm in ARMS:
            path=base/arm/"predicted"/name
            assert sha256(path)==meta["images"][arm][name]
            im=decode(path)
            centered,local,_=center_image(im,cam)
            pairs["export"].append(im)
            pairs["trainer"].append(centered)
            hashes[arm][name]=dict(png_sha256=encoded_hash(centered),rgb_sha256=raster_hash(centered))
        cams["export",v]=cam
        cams["trainer",v]=local
        for grid,(a,b) in pairs.items():
            changed[grid,v]=np.any(a!=b,axis=2)
        assert changed["export",v].sum()==announced[v]
        if v==meta["anchor"]:
            assert not changed["trainer",v].any() and not changed["export",v].any()
    return cams,changed,hashes


def foreground(root,scene,dtu,view,z,cam,audit):
    """Register the IDR silhouette without opening an RGB or canonical target photograph."""
    from data import pixels
    folder=root/f"work/object-masks/scan{scene}"
    reg=audit["frozen_support"]
    name=folder/f"mask/{view-1:03}.png"
    assert sha256(name)==reg["views"][str(view)]["mask_sha256"]
    assert sha256(folder/"cameras.npz")==reg["camera_sha256"]
    with np.load(folder/"cameras.npz") as cameras:
        world=cameras[f"world_mat_{view-1}"][:3].astype(float)
    with Image.open(name) as mr:
        silhouette=np.array(mr.convert("L"))>127
    valid=np.isfinite(z)&(z>0)
    xyz=cam.backproject(pixels(cam.height,cam.width)[valid],z[valid])
    uvw=xyz*1000@world[:,:3].T+world[:,3]
    coords=np.rint(uvw[:,:2]/uvw[:,2:3]).astype(int)
    h,w=silhouette.shape
    inside=((coords>=0)&(coords<[w,h])).all(1)
    hit=np.zeros(len(coords),bool)
    x,y=coords[inside].T
    hit[inside]=silhouette[y,x]
    obj=np.zeros_like(valid)
    obj[valid]=hit
    assert obj.sum()==reg["views"][str(view)]["object_scan_rays"]
    return obj,xyz[hit]


def classify(grid,meta,cams,zmaps,changed,xyz):
    from data import inside
    visible=np.zeros(len(xyz),np.uint8)
    votes=np.zeros_like(visible)
    for v in meta["cameras"]:
        if v==meta["anchor"]:
            continue
        key=(grid,v)
        cam=cams[key]
        uv,z=cam.project(xyz)
        idx=np.flatnonzero(inside(uv,cam.width,cam.height)&(z>0))
        x,y=np.rint(uv[idx]).astype(int).T
        nearest=zmaps[key][y,x]
        same=np.isfinite(nearest)&(nearest>0)&(np.abs(z[idx]-nearest)<=TOLERANCE_M)
        visible[idx[same]]+=1
        votes[idx[same&changed[key][y,x]]]+=1
    assert np.all(votes<=visible)
    return visible,votes


def freeze(root):
    from backend import center_image
    from data import DTU
    out=root/"outputs/shadow_cap"
    archive={}
    rows=[]
    evidence={}
    for scene in SCENES:
        src=root/f"work/shadow-cap-exports/scan{scene}/manifest.json"
        meta=read_json(src)
        dtu=DTU(root/"work/data",scene,320)
        cams,changed,hashes=input_maps(root,scene,dtu,meta)
        for v in HELD:
            _,cams["held",v],_=center_image(np.zeros((240,320,3),np.uint8),projection(dtu,v))
        zmaps=independent_depths(dtu,cams)
        audit=read_json(root/f"outputs/fresh_scene_staging/audit_{scene}.json")
        ref=root/f"work/extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
        assert sha256(ref)==audit["frozen_support"]["scan_reference_sha256"]
        with np.load(ref) as fixed:
            for v in HELD:
                z=fixed[f"scan_{v}"]
                np.testing.assert_allclose(zmaps["held",v],z,rtol=0,atol=1e-12,equal_nan=True)
                obj,xyz=foreground(root,scene,dtu,v,z,cams["held",v],audit)
                visible,votes=classify("trainer",meta,cams,zmaps,changed,xyz)
                original_vis,original_votes=classify("export",meta,cams,zmaps,changed,xyz)
                classes={"changed_once":votes>=1,"changed_twice":votes>=2,"visible_unchanged":(visible>=1)&(votes==0)}
                counts={k:int(m.sum()) for k,m in classes.items()}
                assert counts["changed_once"]+counts["visible_unchanged"]==(visible>=1).sum()
                assert np.all(~classes["changed_twice"]|classes["changed_once"])
                record=dict(scene=scene,view=v,foreground=int(obj.sum()),visible_once=int((visible>=1).sum()),
                            visible_twice=int((visible>=2).sum()),never_visible=int((visible==0).sum()),**counts)
                for name,m in classes.items():
                    arr=np.zeros_like(obj)
                    arr[obj]=m
                    archive[f"s{scene}_v{v}_{name}"]=arr
                record["precenter_visible_once"]=int((original_vis>=1).sum())
                for count in (1,2):
                    a,b=votes>=count,original_votes>=count
                    record[f"precenter_changed_{count}"]=int(b.sum())
                    record[f"precenter_intersection_{count}"]=int((a&b).sum())
                    record[f"precenter_union_{count}"]=int((a|b).sum())
                rows.append(record)
        evidence[str(scene)]=dict(export_manifest_sha256=sha256(src),reference_sha256=sha256(ref),
                                   trainer_rasters=hashes,weight_sha256=meta["weights_sha256"],support_sha256=meta["support_sha256"],
                                   changed_trainer_pixels={str(v):int(changed["trainer",v].sum()) for v in meta["cameras"]})
        print(f"Frozen {scene}",flush=True)
    path=out/"cap_surface_masks.npz"
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f,**archive)
    path.with_suffix(".part").replace(path)
    manifest=dict(masks_sha256=sha256(path),protocol_sha256=sha256(out/"cap_surface_protocol.md"),scenes=evidence)
    (out/"cap_surface_manifest.json").write_text(json.dumps(manifest,indent=2))
    # Consult the target-assisted diagnostic only after recording the treatment-mask hashes.
    old=root/"outputs/shadow_brightening"
    dark_file=old/"shadow_surface_masks.npz"
    assert sha256(dark_file)==read_json(old/"shadow_surface_manifest.json")["masks_sha256"]
    with np.load(dark_file) as f:
        for r in rows:
            dark=f[f"scan{r['scene']}_view{r['view']}"]
            r["broad_dark"]=int(dark.sum())
            for region in REGIONS:
                a=archive[f"s{r['scene']}_v{r['view']}_{region}"]
                r[region+"_and_broad_dark"]=int((a&dark).sum())
    csv_write(out/"cap_surface_counts.csv",rows)


def validate_consumed(root,manifest):
    from cap_geometry import location
    from cap_paths import artifact_path
    checks={}
    for scene in SCENES:
        recorded=manifest["scenes"][str(scene)]
        checks[scene]={}
        for arm in ARMS:
            run=location(root,scene,arm,"fresh")
            done=read_json(run/"complete.json")
            assert done==dict(runs=3,evaluations=3,inputs_and_reference_verified=True)
            settings=read_json(run/"manifest.json")
            assert settings["scene"]==scene and settings["steps"]==[6000] and settings["seeds"]==list(SEEDS)
            assert settings["fixed_reference_sha256"]==recorded["reference_sha256"]
            img_root=artifact_path(root,settings["inputs"][arm])
            for name,hashes in recorded["trainer_rasters"][arm].items():
                path=img_root/"images"/name
                assert sha256(path)==hashes["png_sha256"]==settings["input_hashes"][arm]["images/"+name]
                assert raster_hash(decode(path))==hashes["rgb_sha256"]
            for seed in SEEDS:
                cmd=read_json(run/f"seed_{seed}/{arm}/training.json")["command"]
                assert artifact_path(root,cmd[cmd.index("-s")+1]).resolve()==img_root.resolve()
                assert cmd[2:4]==["_train",str(seed)]
            checks[scene][arm]=dict(manifest_sha256=sha256(run/"manifest.json"),inputs=str(img_root))
    return checks


def read_geometry(root,manifest):
    from cap_geometry import location
    from rescore_teammate import scores
    out=root/"outputs/shadow_cap"
    masks=out/"cap_surface_masks.npz"
    assert sha256(masks)==manifest["masks_sha256"]
    assert sha256(out/"cap_surface_protocol.md")==manifest["protocol_sha256"]
    checked=validate_consumed(root,manifest)
    (out/"cap_surface_trainer_audit.json").write_text(json.dumps(checked,indent=2))
    rows=[]
    with np.load(masks) as regions:
        for scene in SCENES:
            ref=root/f"work/extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
            assert sha256(ref)==manifest["scenes"][str(scene)]["reference_sha256"]
            with np.load(ref) as fixed:
                for arm in ARMS:
                    run=location(root,scene,arm,"fresh")
                    for seed in SEEDS:
                        ev=run/f"seed_{seed}/{arm}/evaluation_6000"
                        meta=read_json(ev/"metrics.json")
                        assert [meta[k] for k in ("scene","arm","seed","step")]==[scene,arm,seed,6000]
                        for view in HELD:
                            measured=fixed[f"scan_{view}"]
                            with np.load(ev/f"geometry_{view:03}.npz") as data:
                                np.testing.assert_array_equal(data["scan"],measured)
                                z=data["depth"].astype(float)
                                opacity=data["premature_0.02"]
                            for name in REGIONS:
                                mask=regions[f"s{scene}_v{view}_{name}"]
                                n=int(mask.sum())
                                finite=int((mask & np.isfinite(z) & (z>0)).sum())
                                assert np.isfinite(opacity[mask]).all()
                                if finite:
                                    metrics=scores(z,opacity,measured,mask)
                                    depth,coverage,alpha=metrics["mae_mm"],metrics["depth_coverage"],metrics["opacity20"]
                                else:
                                    depth=np.nan
                                    coverage=0. if n else np.nan
                                    alpha=float(opacity[mask].mean()) if n else np.nan
                                rows.append(dict(scene=scene,arm=arm,seed=seed,view=view,region=name,rays=n,
                                                 valid_depth_rays=finite,mae_mm=depth,coverage=coverage,opacity20=alpha))
    assert len(rows)==324
    return rows


def averages(rows,keys):
    groups={}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    return [dict(zip(keys,key),**{m:float(np.mean([r[m] for r in values])) for m in ("mae_mm","coverage","opacity20")})
            for key,values in groups.items()]


def ratio(a,b):
    return f"{a/b:.1%}" if b else "n/a"


def number(a,digits=2):
    return f"{a:+.{digits}f}" if np.isfinite(a) else "n/a"


def score(root):
    out=root/"outputs/shadow_cap"
    rows=read_geometry(root,read_json(out/"cap_surface_manifest.json"))
    seeds=averages(rows,("scene","arm","seed","region"))
    objects=averages(seeds,("scene","arm","region"))
    lookup={(r["scene"],r["arm"],r["region"]):r for r in objects}
    contrasts=[]
    specificity=[]
    for scene in SCENES:
        for region in REGIONS:
            f,c=(lookup[scene,arm,region] for arm in ARMS)
            contrasts.append(dict(scene=scene,region=region,depth_gain_mm=c["mae_mm"]-f["mae_mm"],
                                  opacity20_delta=f["opacity20"]-c["opacity20"],
                                  coverage_delta_pp=100*(f["coverage"]-c["coverage"])))
        treated,_,control=contrasts[-3:]
        specificity.append(dict(scene=scene,depth_gain_difference_mm=treated["depth_gain_mm"]-control["depth_gain_mm"],
                                opacity20_change_difference=treated["opacity20_delta"]-control["opacity20_delta"]))
    for fname,table in (("camera",rows),("seed",seeds),("object",objects),("contrasts",contrasts),("specificity",specificity)):
        csv_write(out/f"cap_surface_{fname}.csv",table)
    with (out/"cap_surface_counts.csv").open(newline="") as f:
        counts=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    lines=["# Geometry where the deployed cap changed a visible training pixel","",
           "The frozen treatment labels use the decoded images read by the trainer. The projected physical surface had to agree with an "
           "independent observed scan depth within 3 mm. The first table partitions points observed by at least one non-anchor camera. "
           "The percent in the last column uses only points seen by at least two non-anchor cameras.","",
           "| Scan | Foreground | Visible ≥1 | Changed ≥1 | Visible unchanged | Visible ≥2 | Changed ≥2 | Changed ≥2 / visible ≥2 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    base=lambda group,field:sum(r[field] for r in group)
    for label,group in [*( (str(s),[r for r in counts if r["scene"]==s]) for s in SCENES),("All",counts)]:
        vals=[base(group,k) for k in ("foreground","visible_once","changed_once","visible_unchanged","visible_twice","changed_twice")]
        lines.append(f"| {label} | "+" | ".join(f"{i:,}" for i in vals)+f" | {ratio(vals[5],vals[4])} |")
    lines+=["", "The earlier broad dark mask is a scoring-only comparison using canonical photographs. Membership in the new treated regions "
            "comes entirely from full/capped uint8 differences and measured visibility.", "",
            "| Region | Total rays | Overlap with broad dark | Overlap / region | Overlap / broad dark | Jaccard |",
            "|:--|--:|--:|--:|--:|--:|"]
    for region in REGIONS:
        n,d,x=(base(counts,k) for k in (region,"broad_dark",region+"_and_broad_dark"))
        lines.append(f"| {region} | {n:,} | {x:,} | {ratio(x,n)} | {ratio(x,d)} | {ratio(x,n+d-x)} |")
    for k,name in ((1,"≥1"),(2,"≥2")):
        i,u=(base(counts,f"precenter_{key}_{k}") for key in ("intersection","union"))
        lines+=["",f"Using the original model exports before 3DGS recentering yields {base(counts,f'precenter_changed_{k}'):,} "
                f"changed-{name} rays. Its mask agrees with the deployed mask at {ratio(i,u)} Jaccard overlap."]
    lines+=["","## Fresh-seed geometry","",
            "Depth gain is capped MAE minus full MAE (mm). Opacity change is full minus capped, so negative favors full. "
            "Each cell shows depth gain / opacity change. Cameras and seeds are equally weighted within object. The aggregate uses "
            "only objects with all three cameras scorable on the given region. An individual camera below 100 rays is retained and flagged below.","",
            "| Scan | Changed ≥1 | Visible unchanged | Changed ≥2 | Changed ≥1 minus visible unchanged |",
            "|---:|--:|--:|--:|--:|"]
    for scene in SCENES:
        regs={r["region"]:r for r in contrasts if r["scene"]==scene}
        ss=next(r for r in specificity if r["scene"]==scene)
        cells=[f"{number(regs[k]['depth_gain_mm'])} / {number(regs[k]['opacity20_delta'],4)}" for k in ("changed_once","visible_unchanged","changed_twice")]
        cells.append(f"{number(ss['depth_gain_difference_mm'])} / {number(ss['opacity20_change_difference'],4)}")
        lines.append(f"| {scene} | "+" | ".join(cells)+" |")
    def means(group,fields):
        finite=[r for r in group if all(np.isfinite(r[k]) for k in fields)]
        if not finite:
            return "n/a (0/6)"
        a,b=[np.mean([r[k] for r in finite]) for k in fields]
        return f"{number(a)} / {number(b,4)} ({len(finite)}/6)"
    cells=[means([r for r in contrasts if r["region"]==k],("depth_gain_mm","opacity20_delta")) for k in ("changed_once","visible_unchanged","changed_twice")]
    cells.append(means(specificity,("depth_gain_difference_mm","opacity20_change_difference")))
    lines+=["| Equal-object mean | "+" | ".join(cells)+" |",""]
    for region in REGIONS:
        sparse=[f"{r['scene']}/{r['view']} ({r[region]})" for r in counts if r[region]<100]
        lines.append(f"**{region}** has {len(sparse)}/18 cameras below 100 rays"+(". " + ", ".join(sparse)+"." if sparse else "."))
        lines.append("")
    lines+=["The visible complement is a negative control for the direct pixel exposure definition. A Gaussian can affect other rays, and adjusting "
            "its color, opacity, position or densification can propagate outside the projected region. Differences between surface classes can also "
            "reflect different surfaces and camera coverage. Treat the contrasts as descriptive. The scene-level task verdict is evaluated separately.",""]
    (out/"cap_surface_results.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("action",choices=("freeze","score"))
    args=parser.parse_args()
    root=args.root.resolve()
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    if args.action=="freeze":
        freeze(root)
    else:
        score(root)
