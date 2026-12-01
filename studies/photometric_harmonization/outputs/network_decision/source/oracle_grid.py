"""Test whether the existing bounded 5x5 field can represent the paired lighting target."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main(root,scene,scale):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import export_colmap
    from data import DTU,digest,pixels
    from matching import Matches
    from photometry import apply,fit
    from pilot import linear,photo_metrics,write_json
    case=scene/"E3"
    cfg=json.loads((case/"manifest.json").read_text())["config"]
    existing=json.loads((case/"photometry.json").read_text())
    ids,anchor=cfg["training_views"],cfg["anchor"]
    ds=DTU(root/"work/data",int(scene.name[4:]),cfg["width"])
    canonical,cameras={},{}
    for i in ids:
        canonical[i],cameras[i]=ds.image(i,cfg["canonical_light"])
    raw={i:np.asarray(Image.open(case/"raw"/f"{i:03}.png").convert("RGB")) for i in ids}
    base={i:a*np.exp(existing["global"]["log_gain_coefficients"][str(i)][0]) for i,a in linear(raw).items()}
    targets=linear(canonical)
    outputs,stats={},{}
    for i in ids:
        if i==anchor:
            outputs[i]=raw[i]
            continue
        src,target=base[i],targets[i]
        uv=pixels(*src.shape[:2])[::cfg["stride"],::cfg["stride"]].reshape(-1,2)
        # Key -1 represents the paired photograph in the same training camera under canonical light.
        images={-1:target,i:src}
        clipping={k:(a>1).any(2) for k,a in images.items()}
        edge=Matches(i,-1,uv,uv,np.ones(len(uv)))
        coeff,info=fit(images,clipping,[edge],-1,grid=cfg["local_grid"],
                       penalty=scale*cfg["local_penalty"],smooth=scale*cfg["local_smooth"])
        frame=apply({i:src},{i:coeff[i]},cfg["local_grid"])[0][i]
        outputs[i]=frame
        stats[i]=dict(fit=info,coefficients=coeff[i].tolist(),paired=photo_metrics(frame,canonical[i]))
    folder="oracle-grid" if scale==1. else "oracle-grid-weak"
    dest=root/"work"/folder/scene.name
    dest.mkdir(parents=True)
    export_colmap(dest/"input",outputs,cameras,np.load(scene/"shared_initialization_xyz_m.npy"))
    write_json(dest/"fit.json",dict(source_sha256=digest(Path(__file__)),anchor=anchor,views=stats,
               global_stage=existing["global"]["log_gain_coefficients"],field_grid=cfg["local_grid"],prior_scale=scale))
    if scale==.25:
        write_json(dest/"exports.json",dict(oracle_grid_weak=str(dest/"input")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("scene",type=Path)
    parser.add_argument("--prior-scale",type=float,choices=(1.,.25),default=1.)
    args=parser.parse_args()
    main(args.root,args.scene,args.prior_scale)
