"""Validate the fresh paired headline using raw depth/opacity arrays and the physical projection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest


SCENES=(105,106,110,114,118,122)
SEEDS=(3,4,5)
VIEWS=(12,19,28)
ARMS=("full","capped")
REGIONS=("full scan","object")


def measure(root):
    from backend import center_image
    from cap_surface import foreground, projection
    from data import DTU

    objects={region:[] for region in REGIONS}
    for scene in SCENES:
        audit=json.loads((root/f"outputs/fresh_scene_staging/audit_{scene}.json").read_text())
        frozen=root/f"work/extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
        dtu=DTU(root/"work/data",scene,320)
        scores=np.zeros((2,2,3,3,3),dtype=np.float64)  # region, arm, seed, camera, metric
        shared=np.zeros((2,3,3,2))
        with np.load(frozen) as scanfile:
            for vi,view in enumerate(VIEWS):
                scan=scanfile[f"scan_{view}"]
                measured=np.isfinite(scan)&(scan>0)
                _,camera,_=center_image(np.zeros((240,320,3),np.uint8),projection(dtu,view))
                obj,_=foreground(root,scene,dtu,view,scan,camera,audit)
                for si,seed in enumerate(SEEDS):
                    valid=[]
                    depths=[]
                    for ai,arm in enumerate(ARMS):
                        base=root/f"work/shadow-cap-runs/scan{scene}/{arm}/fresh/seed_{seed}/{arm}/evaluation_6000"
                        meta=json.loads((base/"metrics.json").read_text())
                        assert [meta[k] for k in ("scene","arm","seed","step")]==[scene,arm,seed,6000]
                        with np.load(base/f"geometry_{view:03d}.npz") as f:
                            np.testing.assert_array_equal(f["scan"],scan)
                            z=f["depth"].astype(np.float64)
                            alpha=f["premature_0.02"].astype(np.float64)
                        pred=np.isfinite(z)&(z>0)
                        depths.append(z)
                        valid.append(pred)
                        for ri,mask in enumerate((measured,obj)):
                            keep=mask&pred
                            assert keep.any() and np.isfinite(alpha[mask]).all()
                            scores[ri,ai,si,vi]=[1000*np.mean(np.abs(z[keep]-scan[keep])),
                                                 np.sum(alpha[mask])/mask.sum(),keep.sum()/mask.sum()]
                    for ri,mask in enumerate((measured,obj)):
                        keep=mask&valid[0]&valid[1]
                        difference=np.abs(depths[1][keep]-scan[keep])-np.abs(depths[0][keep]-scan[keep])
                        shared[ri,si,vi]=[1000*difference.mean(),keep.sum()/mask.sum()]
        for i,name in enumerate(REGIONS):
            per_seed=scores[i].mean(axis=2)
            per_arm=per_seed.mean(axis=1)
            gain=per_seed[1,:,0]-per_seed[0,:,0]
            delta_opacity=per_arm[0,1]-per_arm[1,1]
            delta_coverage=100*(per_arm[0,2]-per_arm[1,2])
            objects[name].append(dict(scene=scene,full_mae_mm=per_arm[0,0],capped_mae_mm=per_arm[1,0],
                seed_depth_gains_mm=gain.tolist(),depth_gain_mm=gain.mean(),opacity20_delta=delta_opacity,
                coverage_delta_pp=delta_coverage,common_depth_gain_mm=shared[i,:,:,0].mean(),
                common_fraction=shared[i,:,:,1].mean(),positive_seeds=int((gain>0).sum()),
                passed=bool(gain.mean()>=2 and (gain>0).sum()>=2 and delta_opacity<=.005 and delta_coverage>=-.5)))
    tests={}
    for name,rows in objects.items():
        dif=np.array([r["depth_gain_mm"] for r in rows])
        n=int(np.count_nonzero(dif))
        wins=int((dif>0).sum())
        avg=lambda k: float(np.mean([r[k] for r in rows]))
        tests[name]=dict(full_mae_mm=avg("full_mae_mm"),capped_mae_mm=avg("capped_mae_mm"),
                         mean_depth_gain_mm=avg("depth_gain_mm"),mean_opacity20_delta=avg("opacity20_delta"),
                         mean_coverage_delta_pp=avg("coverage_delta_pp"),mean_common_depth_gain_mm=avg("common_depth_gain_mm"),
                         positive_scenes=wins,non_tied=n,engineering_passes=sum(r["passed"] for r in rows),
                         one_sided_sign_p=float(binomtest(wins,n,.5,alternative="greater").pvalue) if n else 1.)
    passed=[s for i,s in enumerate(SCENES) if all(objects[k][i]["passed"] for k in REGIONS)]
    return dict(fresh_seeds=list(SEEDS),scenes=list(SCENES),models=36,per_scene=objects,
                primary=tests,jointly_passing_scenes=passed,
                meets_general_benefit=len(passed)>=4 and all(v["one_sided_sign_p"]<.05 for v in tests.values()))


def crosscheck(out,result):
    path=out/"geometry_verdict.json"
    main=json.loads(path.read_text())
    assert main["jointly_passing_scenes"]==result["jointly_passing_scenes"]
    assert main["meets_general_benefit"]==result["meets_general_benefit"]
    assert main["primary_seeds"]==result["fresh_seeds"]
    differences={}
    for item in main["primary_tests"]:
        check=result["primary"][item["region"]]
        allowed={"mean_opacity20_delta":2e-7}
        for key,value in check.items():
            if key in ("full_mae_mm","capped_mae_mm"):
                continue
            delta=abs(value-item[key])
            assert delta<=allowed.get(key,1e-8), (item["region"],key,value,item[key])
            differences[key]=max(differences.get(key,0.),delta)
    with (out/"geometry_by_scene.csv").open(newline="") as f:
        table={(int(r["scene"]),r["arm"],r["region"]):float(r["mae_mm"]) for r in csv.DictReader(f) if r["group"]=="fresh"}
    max_mae=max(abs(r[f"{arm}_mae_mm"]-table[(r["scene"],arm,region)]) for region,rows in result["per_scene"].items() for r in rows for arm in ARMS)
    assert max_mae<1e-8
    with (out/"scene_comparisons.csv").open(newline="") as f:
        decisions={(int(r["scene"]),r["region"]):r for r in csv.DictReader(f) if r["group"]=="fresh"}
    for region,rows in result["per_scene"].items():
        for row in rows:
            published=decisions[row["scene"],region]
            assert row["passed"]==(published["meets_rule"].lower()=="true")
            assert row["positive_seeds"]==int(published["positive_depth_seeds"])
            np.testing.assert_allclose(row["depth_gain_mm"],float(published["depth_gain_mm"]),rtol=0,atol=1e-8)
    result["crosscheck"]=dict(geometry_verdict_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              fresh_tests_match=True,all_24_scene_arm_support_MAEs_match=True,
                              all_12_object_support_gate_decisions_and_seed_directions_match=True,
                              max_scene_arm_mae_difference_mm=max_mae,max_abs_test_differences=differences,
                              independent_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"independent_check.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--crosscheck",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve()
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    report=measure(root)
    if args.crosscheck:
        crosscheck(root/"outputs/shadow_cap",report)
    print(json.dumps(dict(tests=report["primary"],per_scene_depth_gain_mm={k:[r["depth_gain_mm"] for r in a]
                     for k,a in report["per_scene"].items()},joint=report["jointly_passing_scenes"]),indent=2))
