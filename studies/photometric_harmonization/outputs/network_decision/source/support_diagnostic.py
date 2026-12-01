"""Measure mixed-light correction residuals on and off the training-match footprint."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


def analyze(root,folder):
    from data import DTU
    from matching import verify,fit_samples
    from photometry import luminance
    from pilot import linear
    scene=int(folder.name[4:])
    ds=DTU(root/"work/data",scene,320)
    case=folder/"E3"
    m=json.loads((case/"manifest.json").read_text())
    cfg=m["config"]
    ids=cfg["training_views"]
    targets,cams={},{}
    for i in ids:
        targets[i],cams[i]=ds.image(i,cfg["canonical_light"])
    def frames(arm):
        return {i:np.asarray(Image.open(case/arm/f"{i:03d}.png").convert("RGB")) for i in ids}
    raw,local,target=linear(frames("raw")),linear(frames("local")),linear(targets)
    with np.load(case/"clipping_masks.npz") as file:
        clipping={i:file[f"view_{i}"] for i in ids}
    support={i:np.zeros(v.shape[:2],bool) for i,v in raw.items()}
    for edge in m["match_cache_keys"]:
        i,j=edge["i"],edge["j"]
        with np.load(root/"work/matches"/(edge["cache_key"]+".npz")) as field:
            e,_=verify(i,j,cams[i],cams[j],field,cfg["stride"],cfg["confidence_min"],cfg["fb_limit_px"],cfg["epipolar_limit_px"])
        _,_,_,valid=fit_samples(e,raw,clipping)
        valid &= (np.floor(e.uv[:,0]/24)+2*np.floor(e.uv[:,1]/24))%5!=0
        if valid.sum()<24:
            continue
        for k,pos in ((i,e.uv),(j,e.target)):
            x,y=np.rint(pos[valid]).astype(int).T
            support[k][y,x]=True
    rows=[]
    for i in ids:
        if i==cfg["anchor"]:continue
        seen=(distance_transform_edt(~support[i])<=4.) if support[i].any() else support[i]
        x,y=local[i],target[i]
        a,b=luminance(x),luminance(y)
        safe=(a>.01)&(b>.01)&(x.max(2)<.96)&(y.max(2)<.96)
        mass=gaussian_filter(safe.astype(float),4)
        residual=np.log2(np.maximum(b,1e-6)/np.maximum(a,1e-6))
        low=gaussian_filter(np.where(safe,residual,0.),4)/np.maximum(mass,1e-6)
        issue=safe & (mass>.9) & (abs(low)>.5)
        rows.append(dict(camera=i,covered_fraction=float(seen.mean()),broad_error_fraction=float(issue.mean()),
                         fraction_broad_error_pixels_covered=float((seen&issue).sum()/max(1,issue.sum())),
                         fraction_covered_pixels_with_broad_error=float((seen&issue).sum()/max(1,seen.sum()))))
    return rows


if __name__=="__main__":
    root=Path(sys.argv[1])
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    reports={s:analyze(root,root/"work"/path/f"scan{s}") for s,path in ((1,"nested-pilot"),(6,"separate-subset"))}
    Path(sys.argv[2]).write_text(json.dumps(reports,indent=2))
    print({s:{k:round(np.mean([v[k] for v in rows]),3) for k in rows[0] if k!="camera"} for s,rows in reports.items()})
