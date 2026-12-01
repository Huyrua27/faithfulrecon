"""Apply the frozen operating points to paired differences and keep oracle results explicit."""
import csv
import json
from pathlib import Path
import sys

from summarize_gate import compare


def decide(out):
    def rows(file):
        with (out/file).open() as f:
            return [{k:(v if k=="arm" else int(v) if k in ("scene","step","seed") else float(v))
                     for k,v in r.items()} for r in csv.DictReader(f)]
    seeds=rows("by_seed.csv")
    means=rows("by_scene.csv")
    decisions={}
    diagnostics={"canonical","oracle_luma","oracle_grid","oracle_grid_weak","observable","complement"}
    for scene in (1,6):
        arms={r["arm"]:r for r in means if r["scene"]==scene and r["step"]==6000}
        raw=arms["mixed_raw"]
        for arm in arms:
            if len([r for r in seeds if r["scene"]==scene and r["step"]==6000 and r["arm"]==arm])!=3:
                raise ValueError(f"Incomplete seed set: {scene}, {arm}")
        eligible=[k for k,v in arms.items() if k not in diagnostics and
                  v["opacity20"]-raw["opacity20"]<=.005 and v["coverage"]-raw["coverage"]>=-.005]
        best=min(eligible,key=lambda k:arms[k]["mae_mm"])
        names=diagnostics & arms.keys()
        decisions[scene]=dict(eligible_deployable=sorted(eligible),best_eligible=best,
            versus_best={k:compare(seeds,k,best,scene) for k in sorted(names)},
            versus_dense_local={k:compare(seeds,k,"global_local",scene) for k in sorted(names)},
            versus_raw={k:compare(seeds,k,"mixed_raw",scene) for k in sorted(names)})
    both={name:all(d["versus_best"][name]["meets_rule"] for d in decisions.values())
          for name in decisions[1]["versus_best"]}
    result=dict(scenes=decisions,meets_rule_on_both_scenes_against_best=both,
                run_conditional_partition=both["canonical"] and not (both["oracle_grid"] or both["oracle_luma"]))
    (out/"decision.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"best_eligible":{s:d["best_eligible"] for s,d in decisions.items()},"both":both}))


if __name__=="__main__":
    decide(Path(sys.argv[1]))
