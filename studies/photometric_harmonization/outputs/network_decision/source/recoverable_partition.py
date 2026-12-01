"""Partition a paired lighting change into a supported bounded intervention and its complement."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def main(root,scene):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU,digest,linear_to_u8
    from backend import export_colmap
    from pilot import linear,photo_metrics,write_json
    cfg=json.loads((scene/"E3/manifest.json").read_text())["config"]
    ds=DTU(root/"work/data",int(scene.name[4:]),cfg["width"])
    targets,cameras,raw={},{},{}
    for i in cfg["training_views"]:
        targets[i],cameras[i]=ds.image(i,cfg["canonical_light"])
        raw[i]=np.asarray(Image.open(scene/"E3/raw"/f"{i:03d}.png"))
    a,y=linear(raw),linear(targets)
    parts={"observable":{},"complement":{}}
    info={}
    for i,src in a.items():
        target=y[i]
        ratio=target/np.maximum(src,1e-12)
        supported=(np.minimum(src,target).min(2)>.005)&(np.maximum(src,target).max(2)<.955)
        allowed=supported & ((ratio>=.25)&(ratio<=4.)).all(2)
        weight=np.clip(distance_transform_edt(allowed)/3.,0.,1.)*allowed
        diff=target-src
        outputs={k:linear_to_u8(src+mult[...,None]*diff) for k,mult in
                 (("observable",weight),("complement",1.-weight))}
        for k,img in outputs.items():
            parts[k][i]=img
        total=np.sum(diff**2)
        info[i]=dict(valid_fraction=float(allowed.mean()),mean_observable_weight=float(weight.mean()),
                     fraction_raw_linear_squared_error_weighted=float(np.sum(weight[...,None]*diff**2)/total) if total>0 else None,
                     paired={k:photo_metrics(im,targets[i]) for k,im in outputs.items()})
    dest=root/"work/light-partition"/scene.name
    dest.mkdir(parents=True)
    xyz=np.load(scene/"shared_initialization_xyz_m.npy")
    for k,ims in parts.items():
        assert np.array_equal(ims[cfg["anchor"]],raw[cfg["anchor"]])
        export_colmap(dest/k,ims,cameras,xyz)
    write_json(dest/"stats.json",dict(source_sha256=digest(Path(__file__)),by_view=info))
    write_json(dest/"exports.json",{k:str(dest/k) for k in parts})


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
