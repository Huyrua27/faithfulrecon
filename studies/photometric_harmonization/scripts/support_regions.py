"""Decompose each measured camera metric into object-mask and complementary scan-supported rays."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np


def main(out):
    full = pd.read_csv(out/"heldout_views.csv").rename(columns={"scene":"scan"})
    obj = pd.read_csv(out/"common_object_rays.csv").query("source == 'local'")
    keys = ["scan","arm","seed","view"]
    if len(obj)!=len(full):
        raise ValueError("Run the common-ray checkpoint comparison after every local arm is complete")
    x=full.merge(obj[keys+["mae_mm","opacity20","depth_coverage","rays"]],on=keys,
                 validate="one_to_one",suffixes=("_full","_obj"))
    assert len(x) == len(full)
    all_valid=(x.reference_rays*x.coverage).round().astype(int)
    obj_valid=(x.rays*x.depth_coverage).round().astype(int)
    valid=all_valid-obj_valid
    total=x.reference_rays-x.rays
    assert (valid>0).all() and (total>=valid).all()
    outside=x[keys].copy()
    outside["region"]="remaining scan-supported rays"
    outside["mae_mm"]=(x.mae_mm_full*all_valid-x.mae_mm_obj*obj_valid)/valid
    outside["opacity20"]=(x.opacity20_full*x.reference_rays-x.opacity20_obj*x.rays)/total
    outside["depth_coverage"]=valid/total
    outside["rays"]=total
    assert (outside.mae_mm>=0).all() and outside.opacity20.between(0,1).all()
    inside=obj[keys+["mae_mm","opacity20","depth_coverage","rays"]].copy()
    inside["region"]="object mask"
    rows=pd.concat([inside,outside],ignore_index=True)
    rows.to_csv(out/"support_regions_by_view.csv",index=False)
    summary=rows.groupby(["scan","region","arm"])[["mae_mm","opacity20","depth_coverage","rays"]].mean()
    summary.to_csv(out/"support_regions.csv")
    print(summary[["mae_mm","opacity20"]].round(3))


if __name__=="__main__":
    main(Path(sys.argv[1]))
