"""Plot foreground registration and paired geometry changes on the two transfer scenes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def masks(root,out):
    fig,axes=plt.subplots(2,3,figsize=(9,4.8),layout="constrained")
    for row,s in enumerate((63,83)):
        with np.load(root/f"work/gc-ila-scan{s}/masks.npz") as data:
            for col,view in enumerate((7,18,34)):
                ax=axes[row,col]
                im=Image.open(root/f"work/extension-base/scan{s}/mixed_raw/images/{view:03d}.png")
                ax.imshow(im)
                ax.contour(data[str(view)],levels=[.5],colors=["#22cdd4"],linewidths=1)
                if row==0: ax.set_title(f"Training camera {view}")
                if col==0: ax.set_ylabel(f"Scan {s}")
                ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Registered foreground masks on physical-light training images")
    fig.savefig(out/"mask_registration.png",dpi=145)
    plt.close(fig)


def geometry(out):
    seeds=pd.read_csv(out/"by_seed.csv").set_index(["scene","region","arm","seed"])
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
    groups=[(r,a) for r in ("full scan","object") for a in ("gc_mixed","gc_literal","sat_only")]
    names={"gc_mixed":"Registered","gc_literal":"Literal","sat_only":"Mask only"}
    colors={"gc_mixed":"#006f68","gc_literal":"#935923","sat_only":"#566b80"}
    for row,s in enumerate((63,83)):
        for col,(measure,mult,threshold,title) in enumerate((
                ("mae_mm",-1,2,"Depth MAE reduction (mm)"),("opacity20",1,.005,"Change in premature opacity"))):
            ax=axes[row,col]
            for k,(region,a) in enumerate(groups):
                ys=mult*(seeds.loc[(s,region,a)][measure]-seeds.loc[(s,region,"mixed_raw")][measure])
                x=k+(k>=3)*.45
                ax.scatter(x+np.array([-.09,0,.09]),ys,c=colors[a],s=21,alpha=.55)
                ax.scatter(x,ys.mean(),marker="D",c=colors[a],s=38)
            ax.axhline(0,color="#999999",linewidth=.8)
            ax.axhline(threshold,ls="--",color="#603f50",linewidth=1)
            ax.axvline(2.7,color="#cccccc",linewidth=.8)
            ax.set_title(f"Scan {s}   ·   {title}",fontsize=11,loc="left")
            ax.set_xticks([k+(k>=3)*.45 for k in range(6)], [names[a] for _,a in groups],rotation=25,ha="right",fontsize=8)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#ebebeb");ax.set_axisbelow(True)
    fig.suptitle("GC-ILA changes relative to vanilla mixed-light reconstruction",x=.065,ha="left",fontsize=15)
    fig.text(.065,.07,"Each panel shows full-scan rays on the left and foreground object rays on the right. Dots are paired seeds. Diamonds are means.",fontsize=9)
    fig.text(.065,.035,"Dashed lines mark the predeclared thresholds of ≥2 mm depth gain and ≤0.005 opacity increase.",fontsize=9)
    fig.subplots_adjust(top=.87,bottom=.22,left=.075,right=.98,hspace=.24,wspace=.20)
    fig.savefig(out/"paired_geometry.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--masks-only",action="store_true")
    args=parser.parse_args()
    out=args.root/"outputs/gc_ila"
    masks(args.root,out)
    if not args.masks_only:
        geometry(out)
