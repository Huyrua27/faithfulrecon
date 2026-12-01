"""Show paired geometry effects and the measured seed spread on the two development scenes."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    with (out/"by_seed.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if int(r["step"])==6000]
    fields={"canonical":"Captured canonical light","oracle_grid":"Paired 5×5 field","oracle_grid_weak":"Paired 5×5, weaker penalty","oracle_luma":"Paired smooth luminance",
            "chroma":"Pretrained CHROMA","global_local":"Dense global + local","local_weak_prior":"Dense local, weaker penalty","sparse_local_min4":"SIFT global + local (4)",
            "sparse_local":"SIFT global + local (24)","affine":"Dense affine","global":"Dense global",
            "independent_clahe":"Independent CLAHE"}
    if any(r["arm"]=="observable" for r in rows):
        fields={"observable":"Paired, supported pixels","complement":"Paired, complementary pixels",**fields}
    colors={1:"#245b83",6:"#bb5d22"}
    fig,axes=plt.subplots(1,2,figsize=(10.6,5.9),sharey=True)
    for axis,(metric,label,sgn,margin) in zip(axes,(
            ("mae_mm","Reduction in scan-depth MAE (mm)",-1,2),
            ("opacity20","Change in premature opacity at 20 mm",1,.005))):
        for scene in (1,6):
            subset={(r["arm"],int(r["seed"])):float(r[metric]) for r in rows if int(r["scene"])==scene}
            shift=-.14 if scene==1 else .14
            for y,name in enumerate(fields):
                values=[sgn*(subset[name,s]-subset["mixed_raw",s]) for s in (0,1,2)]
                axis.plot([min(values),max(values)],[y+shift]*2,lw=1,alpha=.48,color=colors[scene])
                axis.scatter(values,[y+shift]*3,s=18,facecolors="white",edgecolors=colors[scene],zorder=3,linewidths=.8)
                axis.scatter([np.mean(values)],[y+shift],s=30,marker="D",color=colors[scene],zorder=4)
        axis.axvline(0,color="#696969",alpha=.85,lw=.9)
        axis.axvline(margin,color="#898989",linestyle="--",lw=.9)
        axis.grid(axis="y",color="#dddddd",lw=.5,zorder=-2)
        axis.set_xlabel(label,fontsize=10)
        axis.tick_params(length=0,labelsize=9)
        axis.spines[["left","top","right"]].set_visible(False)
    axes[0].set_yticks(range(len(fields)),list(fields.values()))
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.235,right=.97,top=.83,bottom=.15,wspace=.14)
    fig.suptitle("Geometry change relative to raw mixed lighting",x=.045,y=.98,ha="left",fontweight="bold",fontsize=15)
    fig.text(.045,.912,"DTU  ·  12 training views per scene  ·  6,000 iterations  ·  three paired seeds",fontsize=10)
    for scene,x in ((1,.64),(6,.78)):
        fig.text(x,.912,f"●  Scan {scene}",color=colors[scene],fontsize=10)
    fig.text(.045,.032,"Circles show seeds. Diamonds show their mean. Dashed lines mark the development decision margins.",fontsize=9)
    fig.savefig(out/"geometry_by_method.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
