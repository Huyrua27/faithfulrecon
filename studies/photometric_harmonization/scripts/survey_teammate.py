"""Recalculate matched differences from the teammate's final tables without combining overlapping series."""
import json
from pathlib import Path
import sys
import pandas as pd
from hashlib import file_digest


def strict_view_count(work, out):
    strict = pd.read_csv(work/"results/final/final_strict_pool16.csv")
    subset = strict[strict.run.str.fullmatch(r"photo_(none|strong)_dtu_scan(63|83)_v(4|6|8|12|16)")
                    & strict.seed.isin([0,1,2])].copy()
    keys = ["scan", "N", "seed"]
    clean = subset[subset.exposure_stops.eq(0)].set_index(keys)
    changed = subset[subset.exposure_stops.eq(1)].set_index(keys)
    assert clean.index.is_unique and changed.index.is_unique and set(clean.index)==set(changed.index)
    assert len(clean)==30 and (subset.test_pool==16).all() and (subset.ref_mode=="strict").all()
    paired = changed[["wfloat_01", "psnr"]].join(clean[["wfloat_01", "psnr"]],
                                     rsuffix="_clean", validate="one_to_one")
    for k in ("wfloat_01", "psnr"):
        paired["delta_"+k] = paired[k] - paired[k+"_clean"]
    paired.sort_index().to_csv(out/"teammate_view_counts.csv")


def main(root):
    work=root/"work/teammate-scout"; out=root/"outputs/teammate_extension"
    manifest=json.loads((out/"drive_sources.json").read_text())
    for v in manifest["inspected_files"]:
        f=work/v["path"]
        if f.stat().st_size!=v["size"]:raise ValueError(v["path"])
        with f.open("rb") as stream:v["sha256"]=file_digest(stream,"sha256").hexdigest()
    (out/"drive_sources.json").write_text(json.dumps(manifest,indent=2))
    strict_view_count(work, out)
    metrics=["wfloat_01","chamfer","fscore_010","psnr"]
    rows=[]
    for family in ("v3","v5"):
        frame=pd.read_csv(work/f"results/{family}/{family}_final.csv")
        if frame.duplicated(["run","seed"]).any():raise ValueError("Duplicate checkpoint")
        names=["_std","_std_gc_sat","_std_aff10"] if family=="v3" else ["_std_van","_std_gc","_std_cags","_std_gccags","_std_orcmp"]
        for name in names:
            sub=frame[frame.tags.eq(name)&frame.N.eq(8)]
            clean=sub[sub.level.eq("none")].set_index(["scan","seed"])
            for level in (["strong"] if family=="v3" else ["pa","pb","pc","pac"]):
                altered=sub[sub.level.eq(level)].set_index(["scan","seed"])
                if altered.empty:continue
                matched=altered.join(clean[metrics],rsuffix="_clean",how="inner",validate="one_to_one")
                assert len(matched)==len(altered)
                for (scan,seed),r in matched.iterrows():
                    row=dict(family=family,method=name,level=level,scan=scan,seed=seed)
                    for k in metrics:
                        row["delta_"+k]=r[k]-r[k+"_clean"]
                        row["clean_"+k]=r[k+"_clean"]
                    rows.append(row)
    data=pd.DataFrame(rows)
    data.to_csv(out/"teammate_pairs.csv",index=False)
    cols=[k for k in data.columns if k.startswith(("delta_","clean_"))]
    means=data.groupby(["family","method","level","scan"])[cols].mean().reset_index()
    means.to_csv(out/"teammate_scene_effects.csv",index=False)
    grouped=means.groupby(["family","method","level"])
    table=grouped[cols].median()
    table["n_scenes"]=grouped.size()
    table["n_rows"]=data.groupby(["family","method","level"]).size()
    table.to_csv(out/"teammate_medians.csv")
    v3=means[means.family.eq("v3")].pivot(index="scan",columns="method",values=cols)
    compare=dict(n_scenes=len(v3),median_ratio=float((v3.delta_wfloat_01._std_gc_sat/v3.delta_wfloat_01._std).median()),
                 num_smaller_delta_chamfer=int((v3.delta_chamfer._std_gc_sat<v3.delta_chamfer._std).sum()),
                 median_clean_psnr_penalty_db=float((v3.clean_psnr._std_gc_sat-v3.clean_psnr._std).median()))
    (out/"external_summary.json").write_text(json.dumps(compare,indent=2))
    print(table[["delta_wfloat_01","delta_fscore_010","delta_psnr","n_scenes","n_rows"]].round(4))
    print(compare)

if __name__=="__main__":
    main(Path(sys.argv[1]))
