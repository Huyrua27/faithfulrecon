"""Cache training-view-only correspondence observations separately from paired target photographs."""
import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np


def observation(raw,cams,clipping,matcher,cfg,cache):
    from pilot import graph,nearby_pairs,linear
    from matching import fit_samples
    from photometry import fit
    ids=cfg["training_views"]
    anchor=cfg["anchor"]
    edges,meta=graph(cams,raw,matcher,cache,cfg,pair_ids=nearby_pairs(cams,cfg["training_neighbor_count"]))
    src=linear(raw)
    global_gain,_=fit(src,clipping,edges,anchor,grid=1,penalty=.004,smooth=cfg["local_smooth"])
    base={i:src[i]*np.exp(global_gain[i][0]) for i in ids}
    clip={i:clipping[i]|(base[i]>1).any(2) for i in ids}
    local,state=fit(base,clip,edges,anchor,grid=5,penalty=.25*cfg["local_penalty"],smooth=.25*cfg["local_smooth"])
    index={v:j for j,v in enumerate(ids)}
    h,w=raw[anchor].shape[:2]
    gh,gw=15,20
    accum=np.zeros((len(ids),gh*gw,7))
    pair_uv=[]; pair_ids=[]
    for edge in edges:
        left,right,weights,valid=fit_samples(edge,base,clip)
        if not len(left):
            continue
        uv,xy=edge.uv[valid],edge.target[valid]
        residual=np.clip(np.log(np.maximum(right,1e-5)/np.maximum(left,1e-5)),-2,2)
        for i,pts,sign in ((edge.i,uv,1),(edge.j,xy,-1)):
            k=np.clip((pts[:,1]*gh/h).astype(int),0,gh-1)*gw+np.clip((pts[:,0]*gw/w).astype(int),0,gw-1)
            val=np.column_stack((np.ones(len(k)),sign*residual,np.abs(residual)))
            np.add.at(accum[index[i]],k,weights[:,None]*val)
        # Deterministic subset of verified observations for the auxiliary consistency loss.
        pick=np.linspace(0,len(uv)-1,min(64,len(uv)),dtype=int)
        pair_uv.extend(np.column_stack((uv[pick]/[w-1,h-1],xy[pick]/[w-1,h-1],weights[pick])))
        pair_ids.extend([[index[edge.i],index[edge.j]]]*len(pick))
    features=[]
    for j,i in enumerate(ids):
        a=accum[j].reshape(gh,gw,7)
        avg=a[:,:,1:]/np.maximum(a[:,:,:1],1e-8)
        g=global_gain[i][0]
        features.append(np.dstack((cv2.resize(raw[i]/255.,(gw,gh),interpolation=cv2.INTER_AREA),
            cv2.resize(raw[anchor]/255.,(gw,gh),interpolation=cv2.INTER_AREA),
            avg,np.log1p(a[:,:,:1])/6,np.broadcast_to(g,(gh,gw,3)),
            cv2.resize(local[i].reshape(5,5,3),(gw,gh),interpolation=cv2.INTER_LINEAR))))
    return dict(raw=np.stack([raw[i] for i in ids]),features=np.array(features,dtype=np.float32),
                global_gain=np.array([global_gain[i][0] for i in ids],dtype=np.float32),
                prior=np.array([local[i].reshape(5,5,3) for i in ids],dtype=np.float32),
                view_ids=np.array(ids),anchor_index=np.array(index[anchor]),
                supported=np.array([i in state["connected"] for i in ids]),pair_uv=np.array(pair_uv,np.float32).reshape(-1,5),
                pair_ids=np.array(pair_ids,int).reshape(-1,2)),meta["cache"]


def main(root,scenes,cases,data_root=None,matcher=None):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU,perturb,perturbation,digest
    from matching import FrozenMatcher
    from pilot import write_json
    cv2.setNumThreads(1)
    cfg=json.loads((root/"outputs/research/pilot_12_views.json").read_text())
    if matcher is None:
        matcher=FrozenMatcher("romav2")
    for scene in scenes:
        dataset=DTU(data_root or root/("work/data" if scene in (63,83) else "work/prototype-data"),scene,cfg["width"])
        for case in cases:
            path=root/f"work/field-observations/scan{scene}/{case}"
            if (path/"manifest.json").exists():
                continue
            path.mkdir(exist_ok=True,parents=True)
            raw,cams,clipping,lights={},{},{},{}
            for i in cfg["training_views"]:
                light=cfg["mixed_lighting"][str(i)] if case in ("mixed","swapped") else 3
                if case=="swapped" and light!=3:
                    light=6-light
                im,cams[i]=dataset.image(i,light)
                lights[i]=light
                ev,wb=perturbation(53,scene,i,cfg["anchor"],"E1" if case=="exposure" else "E3",
                                   .45,0.,exposure_mode="attenuation_only")
                raw[i],clipping[i]=perturb(im,ev,wb)
            arrays,keys=observation(raw,cams,clipping,matcher,cfg,root/"work/matches")
            np.savez_compressed(path/"inputs.npz",**arrays)
            # The canonical files are accessed as targets only after all inference features are fixed.
            target=np.stack([dataset.image(i,3)[0] for i in cfg["training_views"]])
            np.savez_compressed(path/"targets.npz",canonical=target)
            write_json(path/"manifest.json",dict(scene=scene,case=case,lights=lights,views=cfg["training_views"],
                       keys=keys,matcher=matcher.metadata,input_sha256=digest(path/"inputs.npz"),
                       target_sha256=digest(path/"targets.npz"),source_sha256=digest(Path(__file__))))
            print(f"Prepared {scene} {case}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scenes",type=int,nargs="+",required=True)
    p.add_argument("--cases",nargs="+",choices=("mixed","swapped","clean","exposure"),required=True)
    a=p.parse_args()
    main(a.root.resolve(),a.scenes,a.cases)
