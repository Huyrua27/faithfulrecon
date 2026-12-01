"""Change only the overall prior strength in the original classical 5x5 field fit."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main(root,scene):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import export_colmap
    from data import DTU,digest
    from matching import verify
    from pilot import linear,photo_metrics,write_json
    from photometry import apply,fit
    case=scene/"E3"
    m=json.loads((case/"manifest.json").read_text())
    cfg=m["config"]
    old=json.loads((case/"photometry.json").read_text())["global"]["log_gain_coefficients"]
    raw={i:np.asarray(Image.open(case/"raw"/f"{i:03d}.png")) for i in cfg["training_views"]}
    ds=DTU(root/"work/data",int(scene.name[4:]),cfg["width"])
    targets,cams={},{}
    for i in raw:
        targets[i],cams[i]=ds.image(i,cfg["canonical_light"])
    base={i:a*np.exp(old[str(i)][0]) for i,a in linear(raw).items()}
    with np.load(case/"clipping_masks.npz") as f:
        clip={i:f[f"view_{i}"]|(base[i]>1).any(2) for i in base}
    edges=[]
    for x in m["match_cache_keys"]:
        i,j=x["i"],x["j"]
        with np.load(root/"work/matches"/(x["cache_key"]+".npz")) as data:
            edge,_=verify(i,j,cams[i],cams[j],data,cfg["stride"],cfg["confidence_min"],cfg["fb_limit_px"],cfg["epipolar_limit_px"])
        edges.append(edge)
    dest=root/"work/prior-control-inputs"/scene.name
    dest.mkdir(parents=True)
    for scale in (1.,.25):
        params,info=fit(base,clip,edges,cfg["anchor"],grid=cfg["local_grid"],
                        penalty=scale*cfg["local_penalty"],smooth=scale*cfg["local_smooth"])
        frames,_,_=apply(base,params,cfg["local_grid"])
        if scale==1.:
            for i,im in frames.items():
                np.testing.assert_array_equal(im,np.asarray(Image.open(case/"local"/f"{i:03d}.png")))
            continue
        export_colmap(dest/"input",frames,cams,np.load(scene/"shared_initialization_xyz_m.npy"))
        write_json(dest/"fit.json",dict(scale_one_pixel_parity=True,scale=scale,fit=info,
                   source_sha256=digest(Path(__file__)),paired={i:photo_metrics(im,targets[i]) for i,im in frames.items()}))
        write_json(dest/"exports.json",dict(local_weak_prior=str(dest/"input")))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
