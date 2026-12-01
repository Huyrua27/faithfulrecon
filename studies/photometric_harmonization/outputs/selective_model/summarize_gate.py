"""Reduce fixed held-out cameras first and compute paired seed differences at 6,000 steps."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def table(path, rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(work):
    rows=[]
    for scene in (1,6):
        for prefix in ("long","comparators","prior","matched-prior","partition"):
            run=work/f"{prefix}-scan{scene}"
            for p in sorted(run.glob("seed_*/*/evaluation_*/metrics.json")):
                m=read(p)
                if set(m["views"])!={"12","19","28"}:
                    raise ValueError(f"Unexpected held-out set in {p}")
                for view,x in m["views"].items():
                    rows.append(dict(scene=scene,seed=m["seed"],arm=m["arm"],step=m["step"],view=int(view),
                               mae_mm=x["scan_depth"]["mae_m"]*1000,bias_mm=x["scan_depth"]["signed_bias_m"]*1000,
                               opacity10=x["free_space"]["0.01"]["mean"],opacity20=x["free_space"]["0.02"]["mean"],
                               opacity40=x["free_space"]["0.04"]["mean"],coverage=x["scan_depth"]["coverage"],
                               scan_rays=x["scan_depth"]["reference_n"],psnr_db=x["heldout_rgb"]["psnr_db"],
                               pseudo_mae_mm=x["pseudo_depth"]["mae_m"]*1000,gaussians=m["gaussians"],
                               checkpoint_sha256=m["checkpoint_sha256"]))
    return rows


def reduce_rows(data,keys,metrics):
    groups={}
    for row in data:
        groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    return [dict(zip(keys,key),**{k:mean(r[k] for r in rows) for k in metrics}) for key,rows in sorted(groups.items())]


def compare(seeds, a,b, scene):
    def lookup(arm):
        return {r["seed"]:r for r in seeds if r["scene"]==scene and r["step"]==6000 and r["arm"]==arm}
    aa,bb=lookup(a),lookup(b)
    matched=sorted(aa.keys() & bb.keys())
    if not matched:
        return None
    depth=[bb[s]["mae_mm"]-aa[s]["mae_mm"] for s in matched]
    opacity=[aa[s]["opacity20"]-bb[s]["opacity20"] for s in matched]
    coverage=[aa[s]["coverage"]-bb[s]["coverage"] for s in matched]
    return dict(scene=scene,candidate=a,reference=b,n_seed=len(matched),depth_gain_mm=mean(depth),
                positive_depth_seeds=sum(v>0 for v in depth),opacity20_delta=mean(opacity),
                coverage_delta_pp=100*mean(coverage),meets_rule=len(matched)==3 and mean(depth)>=2 and
                sum(v>0 for v in depth)>=2 and mean(opacity)<=.005 and mean(coverage)>=-.005)


def photo(root):
    rows=[]
    for scene in (1,6):
        for case in ("E3","clean","E1"):
            if case=="E3":
                info=root/f"gate-inputs/scan{scene}/photos.json"
                chroma=root/f"chroma-exports/scan{scene}/metrics.json"
            else:
                name="clean" if case=="clean" else "attenuated"
                info=root/f"gate-controls/{name}_scan{scene}/photos.json"
                chroma=root/f"chroma-controls-{case}/scan{scene}/metrics.json"
            m=read(info)
            groups={k:v["paired"] for k,v in m["metrics"].items()}
            groups["chroma"]=read(chroma)["paired"]
            if case=="E3":
                groups["sparse_local_min4"]=read(root/f"sparse-min4/scan{scene}/photos.json")["metrics"]["sparse_local"]["paired"]
                groups["oracle_grid"]={i:v["paired"] for i,v in read(root/f"oracle-grid/scan{scene}/fit.json")["views"].items()}
                groups["local_weak_prior"]=read(root/f"prior-control-inputs/scan{scene}/fit.json")["paired"]
                groups["oracle_grid_weak"]={i:v["paired"] for i,v in read(root/f"oracle-grid-weak/scan{scene}/fit.json")["views"].items()}
            for k,values in groups.items():
                x=[v for i,v in values.items() if i!="18"]
                # Arithmetic mean MSE first so exact images (MSE = 0) remain in the denominator.
                mse=mean(0 if v["exact"] else 10**(-v["psnr_db"]/10) for v in x)
                import math
                rows.append(dict(scene=scene,case=case,arm=k,nonanchor_views=len(x),
                          exact_nonanchor=sum(v["exact"] for v in x),pooled_rmse_srgb=math.sqrt(mse),
                          pooled_psnr_db=-10*math.log10(mse) if mse else None,
                          mean_gradient_mae=mean(v["gradient_mae"] for v in x),mean_ssim=mean(v["ssim"] for v in x)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--partial",action="store_true",help="Allow incomplete results in a work directory")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=collect(args.work)
    if not args.partial:
        for scene in (1,6):
            families=["long","comparators","prior","matched-prior"]
            if (args.work/f"partition-scan{scene}").exists():
                families.append("partition")
            for family in families:
                path=args.work/f"{family}-scan{scene}"
                manifest=read(path/"manifest.json")
                done=read(path/"complete.json")
                expected=len(manifest["inputs"])*len(manifest["seeds"])*len(manifest["steps"])
                if not done["inputs_and_reference_verified"] or done["evaluations"]!=expected or len(list(path.glob("seed_*/*/evaluation_*/metrics.json")))!=expected:
                    raise ValueError(f"Incomplete run: {path}")
    metrics=("mae_mm","bias_mm","opacity10","opacity20","opacity40","coverage","psnr_db","pseudo_mae_mm")
    seeds=reduce_rows(rows,("scene","step","arm","seed"),metrics)
    means=reduce_rows(seeds,("scene","step","arm"),metrics)
    pairs=[]
    for scene in (1,6):
        names={x["arm"] for x in seeds if x["scene"]==scene}
        for a in sorted(names):
            for b in sorted(names-{a}):
                comp=compare(seeds,a,b,scene)
                if comp is not None:
                    pairs.append(comp)
    table(args.output/"heldout_views.csv",rows)
    table(args.output/"by_seed.csv",seeds)
    table(args.output/"by_scene.csv",means)
    if pairs:
        table(args.output/"paired_comparisons.csv",pairs)
    if not args.partial:
        table(args.output/"photometric_controls.csv",photo(args.work))


if __name__=="__main__":
    main()
