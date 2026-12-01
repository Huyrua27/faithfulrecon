"""Plot individual paired reconstruction seeds and scene means against the locked criterion."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def photographs(out):
    work = out.parents[1]/"work"
    fig, axes = plt.subplots(4,6,figsize=(12,7.5))
    headers = ["Mixed capture","Classical field","Learned field","Canonical capture","Local gain (stops)","Absolute RGB error"]
    for ax, title in zip(axes[0], headers, strict=True):
        ax.set_title(title, fontsize=10)
    for row,(scene,view) in enumerate(((63,7),(63,10),(83,7),(83,10))):
        obsdir = work/f"field-observations/scan{scene}/mixed"
        with np.load(obsdir/"inputs.npz") as obs, np.load(obsdir/"targets.npz") as target:
            j = obs["view_ids"].tolist().index(view)
            raw = obs["raw"][j]
            truth = target["canonical"][j]
            prior = obs["prior"][j]
            global_gain = obs["global_gain"][j].astype(float)
        export = work/f"field-exports/scan{scene}/predicted"
        im = np.asarray(Image.open(export/f"{view:03}.png"))
        with np.load(export/"fields.npz") as result:
            gain = result["local_log_gain"][j]
        # Same centered-pixel interpolation used by the classical field; draw on input camera coordinates.
        from scipy.ndimage import map_coordinates
        yy,xx=np.meshgrid(np.linspace(0,4,raw.shape[0]),np.linspace(0,4,raw.shape[1]),indexing="ij")
        dense=np.stack([map_coordinates(prior[...,c],[yy,xx],order=1) for c in range(3)],axis=2)
        x=raw.astype(float)/255
        lin=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
        x=np.clip(lin*np.exp(global_gain+dense),0,1)
        classical=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
        for ax,img in zip(axes[row,:4],(raw,classical,im,truth),strict=True):
            ax.imshow(img)
        axes[row,4].imshow(gain.mean(2)/np.log(2),vmin=-1,vmax=1,cmap="RdBu_r",
                             interpolation="bilinear",aspect="auto")
        axes[row,5].imshow(np.abs(im.astype(float)-truth).mean(2)/255,vmin=0,vmax=.4,cmap="magma")
        axes[row,0].set_ylabel(f"Scan {scene}\nView {view}",fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle("Two physical lighting conditions on each transfer object",x=.055,ha="left",fontsize=15)
    fig.text(.055,.035,"Gain is the channel-mean learned local field (blue −1 stop, white 0, red +1). Error is mean |prediction − canonical| in sRGB (black 0, yellow ≥0.4).",fontsize=8)
    fig.subplots_adjust(left=.057,right=.99,top=.895,bottom=.086,wspace=.06,hspace=.07)
    fig.savefig(out/"prototype/transfer_examples.png",dpi=150,facecolor="white")
    plt.close(fig)


def main(out):
    scores = pd.read_csv(out/"by_seed.csv").set_index(["scene", "arm", "seed"]).sort_index()
    colors = {"canonical":"#275c85", "oracle_grid":"#9c5d18", "learned_field":"#117c62"}
    labels = {"canonical":"Captured canonical light", "oracle_grid":"Paired-target 5×5 fit",
              "learned_field":"Learned 5×5 field"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    for axis, metric, sign, limit, title in zip(axes, ("mae_mm","opacity20"), (-1,1), (2,.005),
        ("Depth MAE reduction (mm)", "Change in premature opacity at 20 mm"), strict=True):
        for scene_index, scene in enumerate((1,6,63,83)):
            reference = scores.loc[(scene, "local_weak_prior")][metric]
            for arm_index, arm in enumerate(colors):
                if (scene, arm) not in scores.index.droplevel("seed"):
                    continue
                delta = sign*(scores.loc[(scene,arm)][metric]-reference)
                pos = scene_index + (arm_index-1)*.23
                axis.scatter(pos+np.array([-.035,0,.035]), delta, color=colors[arm], s=19, alpha=.50)
                axis.scatter(pos, delta.mean(), color=colors[arm], s=43, marker="D",
                             label=labels[arm] if scene==63 else None)
        axis.axhline(0, color="#757575", linewidth=.9)
        axis.axhline(limit, color="#6b4848", linewidth=1.2, linestyle="--")
        axis.set_title(title, fontsize=12)
        axis.set_xticks(range(4), ["Scan 1","Scan 6","Scan 63","Scan 83"])
        axis.grid(axis="y", color="#d9d9d9", linewidth=.55)
        axis.spines[["right","top"]].set_visible(False)
        axis.set_axisbelow(True)
    fig.suptitle("Geometry changes relative to the locked classical field", fontsize=16, x=.06, ha="left", y=.97)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.50,.075), ncols=3, frameon=False)
    fig.text(.06,.055,"Dots show three paired reconstruction seeds. Diamonds show the scene mean.", fontsize=9)
    fig.text(.06,.022,"Dashed limits mark a depth gain of at least 2 mm and an opacity increase of at most 0.005.", fontsize=9)
    fig.subplots_adjust(left=.073, right=.98, bottom=.25, top=.83, wspace=.24)
    fig.savefig(out/"geometry_comparison.png", dpi=155, facecolor="white")
    plt.close(fig)
    if (out/"prototype/checkpoint.pt").exists():
        photographs(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
