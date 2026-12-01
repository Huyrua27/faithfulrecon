"""Audit new reconstructions and score each paired seed on measured object and full-scan rays."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from replicate_training_seeds import read_json,sha256,write_json
from run_gc_ila import ARMS
from summarize_gate import compare


REGIONS=("full scan","object","remaining")
BASE=("mixed_raw","canonical","learned_field","chroma","local_weak_prior")
METRICS=["mae_mm","bias_mm","rmse_mm","coverage","opacity10","opacity20","opacity40"]


def inspect(root):
    from rescore_teammate import support
    w=root/"work"
    archive=root/"outputs/teammate_extension"
    old_audit=read_json(archive/"geometry_audit.json")
    rows,models,hashes=[],[],{}
    for s in (63,83):
        new=w/f"gc-ila-scan{s}"
        new_manifest=read_json(new/"manifest.json")
        assert read_json(new/"complete.json")==dict(reconstructions=12,views=36)
        assert new_manifest["protocol_sha256"]==sha256(root/"outputs/gc_ila/protocol.md")
        assert new_manifest["masks_sha256"]==sha256(new/"masks.npz")
        assert new_manifest["base_manifest_sha256"]==sha256(w/f"extension-runs-{s}/manifest.json")
        _,supports,registration=support(root,s)
        assert registration["scan_reference_sha256"]==new_manifest["reference_sha256"]
        old_registration=read_json(archive/"camera_registration.json")[str(s)]
        for v in supports:
            assert registration["views"][v]["mask_sha256"]==old_registration["views"][str(v)]["mask_sha256"]
        checked_inputs=set()
        for arm in (*ARMS,*BASE):
            fresh=arm in ARMS
            if fresh:
                base="canonical" if arm=="gc_clean" else "mixed_raw"
            else:
                base=arm
            original=w/f"extension-{'network' if base=='learned_field' else 'runs'}-{s}"
            old=read_json(original/"manifest.json")
            assert old["settings"]==new_manifest["settings"] and old["renderer"]==new_manifest["renderer"]
            assert old["fixed_reference_sha256"]==new_manifest["reference_sha256"]
            if base not in checked_inputs:
                for name,h in old["input_hashes"][base].items():
                    assert sha256(Path(old["inputs"][base])/name)==h
                checked_inputs.add(base)
            for seed in (0,1,2):
                run=(new if fresh else original)/f"seed_{seed}"/arm
                path=run/"evaluation_6000"
                record=read_json(path/"metrics.json")
                train=read_json(run/"training.json")
                assert (s,seed,arm,6000)==tuple(record[k] for k in ("scene","seed","arm","step"))
                assert set(record["views"])=={"12","19","28"}
                chk=sha256(run/"model/point_cloud/iteration_6000/point_cloud.ply")
                assert chk==record["checkpoint_sha256"]
                flags=train["command"]; assert flags[flags.index("-s")+1]==old["inputs"][base]
                key=f"{s}/{seed}/{arm}"
                if fresh:
                    assert chk==train["checkpoint_sha256"]
                    assert sha256(run/"model/alignment.json")==train["alignment_sha256"]
                    alignment=read_json(run/"model/alignment.json")
                    assert alignment["mode"]==arm and len(alignment["views"])==12
                    final=alignment["coefficients"]["6000"]
                    A=np.array([c["a"] for c in final.values()]); B=np.array([c["b"] for c in final.values()])
                    assert np.isfinite(A).all() and np.isfinite(B).all() and (A>0).all()
                    assert abs(np.log(A).mean(0)).max()<2e-6 and abs(B.mean(0)).max()<2e-6
                    assert all(v["steps"]==500 for v in alignment["views"].values())
                    original_flags=read_json(original/f"seed_{seed}/{base}/training.json")["command"]
                    assert flags[:4]==original_flags[:4] and flags[5:flags.index("-m")]==original_flags[5:original_flags.index("-m")]
                    assert flags[flags.index("-m")+2:]==original_flags[original_flags.index("-m")+2:]
                else:
                    assert chk==old_audit[key]["checkpoint"]==train["checkpoints"]["6000"]
                maps=[]
                for view,(_,z,object_mask) in supports.items():
                    measured=np.isfinite(z)&(z>0)
                    masks=(measured,object_mask,measured&~object_mask)
                    assert np.array_equal(measured,masks[1]|masks[2]) and not np.any(masks[1]&masks[2])
                    file=path/f"geometry_{view:03d}.npz"
                    maps.append(sha256(file))
                    v=record["views"][str(view)]
                    with np.load(file,allow_pickle=False) as f:
                        np.testing.assert_equal(f["scan"],z)
                        depth=f["depth"]
                        alpha={k:f[f"premature_{k}"] for k in (.01,.02,.04)}
                        assert all(np.array_equal(np.isfinite(a),measured) for a in alpha.values())
                        for region,mask in zip(REGIONS,masks,strict=True):
                            valid=mask & np.isfinite(depth) & (depth>0)
                            err=(depth[valid].astype(float)-z[valid])*1000
                            n=int(mask.sum())
                            row=dict(scene=s,seed=seed,arm=arm,view=view,region=region,reference_rays=n,
                                mae_mm=float(abs(err).mean()),bias_mm=float(err.mean()),
                                rmse_mm=float(np.sqrt(np.mean(err**2))),coverage=float(len(err)/n),
                                **{f"opacity{int(k*1000)}":float(a[mask].mean()) for k,a in alpha.items()})
                            if region=="full scan":
                                assert abs(row["mae_mm"]/1000-v["scan_depth"]["mae_m"])<1e-6
                                assert abs(row["coverage"]-v["scan_depth"]["coverage"])<1e-9
                                for k in alpha:
                                    assert abs(row[f"opacity{int(k*1000)}"]-v["free_space"][str(k)]["mean"])<2e-7
                            rows.append(row)
                if not fresh:
                    assert maps==old_audit[key]["view_map_sha256"]
                hashes[key]=dict(checkpoint_sha256=chk,maps_sha256=maps)
                models.append(dict(scene=s,seed=seed,arm=arm,seconds=train["seconds"],gaussians=record["gaussians"],
                    psnr_db=np.mean([v["heldout_rgb"]["psnr_db"] for v in record["views"].values()]),
                    ssim=np.mean([v["heldout_rgb"]["ssim"] for v in record["views"].values()])))
    return pd.DataFrame(rows),pd.DataFrame(models),hashes


def main(root):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    out=root/"outputs/gc_ila"
    rows,models,hashes=inspect(root)
    rows.to_csv(out/"by_camera.csv",index=False)
    models.to_csv(out/"reconstructions.csv",index=False)
    seeds=rows.groupby(["scene","region","arm","seed"])[METRICS].mean().reset_index()
    seeds.to_csv(out/"by_seed.csv",index=False)
    seeds.groupby(["scene","region","arm"])[METRICS].mean().to_csv(out/"by_scene.csv")
    tests=[]
    for region in REGIONS:
        sub=seeds[seeds.region.eq(region)].assign(step=6000).to_dict("records")
        for s in (63,83):
            for a in ("gc_mixed","gc_literal","sat_only","gc_clean"):
                refs=("canonical",) if a=="gc_clean" else ("mixed_raw","learned_field","chroma","local_weak_prior","sat_only","gc_literal")
                for b in refs:
                    if a==b:
                        continue
                    result=compare(sub,a,b,s)
                    assert result["n_seed"]==3
                    tests.append(dict(region=region,**result))
    tests=pd.DataFrame(tests)
    tests.to_csv(out/"paired_comparisons.csv",index=False)
    primary=tests.query("candidate=='gc_mixed' and reference=='mixed_raw' and region!='remaining'")
    write_json(out/"verdict.json",dict(meets_all_four=bool(primary.meets_rule.all()),
        passed_cells=int(primary.meets_rule.sum()),tested_cells=4,decisions=primary.to_dict("records")))
    write_json(out/"audit.json",dict(new_reconstructions=24,reused_reconstructions=30,
        new_map_count=72,reused_map_count=90,hashes=hashes))
    print(primary.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root.resolve())
