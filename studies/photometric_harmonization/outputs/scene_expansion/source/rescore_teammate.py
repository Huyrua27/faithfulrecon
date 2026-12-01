"""Re-score exported Gaussian geometry on physically registered, mutually held-out, object-supported rays."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch


def model_from_state(renderer,params,matrix):
    scale=float(matrix[0,0])
    np.testing.assert_allclose(matrix[:3,:3],scale*np.eye(3),atol=1e-5)
    np.testing.assert_allclose(matrix[3],[0,0,0,1])
    model=renderer.model_class(3)
    m=params["means"].cuda()
    model._xyz=(m*scale+torch.tensor(matrix[:3,3],dtype=m.dtype,device=m.device))/1000.
    model._scaling=params["log_scales"].cuda()+np.log(scale/1000.)
    model._rotation=params["quats"].cuda()
    model._opacity=params["opacity_logits"].reshape(-1,1).cuda()
    # These buffers are used only for the incidental RGB pass. All metric passes override color with white.
    model._features_dc=torch.zeros_like(m[:,None,:])
    model._features_rest=torch.zeros_like(params["sh_rest"],device=m.device)
    assert all(t.isfinite().all() for t in (model._xyz,model._scaling,model._rotation,model._opacity))
    return model


def support(root,scene):
    from data import DTU,pixels
    from backend import center_image
    from data import digest
    work=root/"work"
    folder=work/f"teammate-scout/data/dtu/scan{scene}"
    camera_file=folder/"cameras_sphere.npz"
    teammate=camera_file.is_file()
    if not teammate:
        folder=work/f"object-masks/scan{scene}"
        camera_file=folder/"cameras.npz"
    refs=work/f"extension-input-{scene}/scan{scene}/references/fixed_reference.npz"
    data=DTU(work/"data",scene,320)
    cams=np.load(camera_file)
    matrix=cams["scale_mat_0"]
    centers=[]
    for k in range(sum(n.startswith("world_mat_") and not n.startswith("world_mat_inv") for n in cams.files)):
        np.testing.assert_allclose(cams[f"scale_mat_{k}"],matrix)
        p=(cams[f"world_mat_{k}"].astype(float)@matrix)[:3]
        centers.append(-np.linalg.solve(p[:,:3],p[:,3]))
    pts=torch.tensor(np.array(centers)).float()
    fps=[0]
    dist=(pts-pts[0]).norm(dim=1)
    for _ in range(7):
        v=int(dist.argmax())
        fps.append(v)
        dist=torch.minimum(dist,(pts-pts[v]).norm(dim=1))
    train={v+1 for v in fps}
    out={}
    info=dict(scan_reference_sha256=digest(refs),camera_sha256=digest(camera_file),views={})
    if teammate:
        info["teammate_train_physical_ids"]=sorted(train)
    else:
        info["mask_source"]=json.loads((folder/"provenance.json").read_text())["source_url"]
    with np.load(refs) as fixed:
        for view in (12,19,28):
            if teammate and view in train:
                raise ValueError("The proposed common evaluation camera was used for teammate training")
            rgb,cam=data.image(view,3)
            _,local,_=center_image(rgb,cam)
            z=fixed[f"scan_{view}"]
            xy=pixels(local.height,local.width)
            valid=np.isfinite(z)
            xyz=local.backproject(xy[valid],z[valid])
            world=cams[f"world_mat_{view-1}"][:3].astype(float)
            center=-np.linalg.solve(world[:,:3],world[:,3])/1000
            center_diff=np.linalg.norm(center-local.center)*1000
            # IDR uses its own image calibration; project physical 3D onto the original mask.
            uvh=xyz*1000@world[:,:3].T+world[:,3]
            uv=uvh[:,:2]/uvh[:,2:3]
            mask=np.array(Image.open(folder/f"mask/{view-1:03d}.png").convert("L"))>127
            ij=np.rint(uv).astype(int)
            inside=((ij>=0)&(ij<[mask.shape[1],mask.shape[0]])).all(1)
            hit=np.zeros(len(ij),bool)
            hit[inside]=mask[ij[inside,1],ij[inside,0]]
            obj=np.zeros_like(valid)
            obj[valid]=hit
            normalized=(xyz*1000-matrix[:3,3])/matrix[0,0]
            p=(world@matrix)
            again=normalized@p[:,:3].T+p[:,3]
            err=np.max(abs(again[:,:2]/again[:,2:3]-uv))
            if center_diff>.01 or err>1e-5 or obj.sum()<1000:
                raise ValueError((view,center_diff,err,obj.sum()))
            out[view]=(local,z,obj)
            info["views"][view]=dict(center_difference_mm=center_diff,reprojection_roundtrip_max_px=err,
                                   mask_sha256=digest(folder/f"mask/{view-1:03d}.png"),object_scan_rays=int(obj.sum()))
    return matrix,out,info


def scores(depth,opacity,reference,mask):
    keep=mask & np.isfinite(depth) & (depth>0)
    assert keep.sum()>0 and np.isfinite(opacity[mask]).all()
    delta=depth[keep]-reference[keep]
    return dict(mae_mm=float(1000*np.abs(delta).mean()),signed_bias_mm=float(1000*delta.mean()),
                opacity20=float(opacity[mask].mean()),depth_coverage=float(keep.sum()/mask.sum()),rays=int(mask.sum()))


def main(root,include_local):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import Renderer
    from data import digest
    w=root/"work"; dest=root/"outputs/teammate_extension"
    renderer=Renderer(w/"gaussian-splatting")
    rows=[]; audit={}
    for scene in (63,83):
        matrix,supports,info=support(root,scene)
        audit[scene]=info
        info["weights_sha256"]={}
        for case in ("none","pc"):
            for seed in (0,1):
                fname=w/f"teammate-scout/runs/v5_{case}_std_van_dtu_scan{scene}_v8/seed_{seed}/base.pt"
                checkpoint=torch.load(fname,map_location="cpu",weights_only=True)
                assert checkpoint["step"]==10000
                model=model_from_state(renderer,checkpoint["params"],matrix)
                info["weights_sha256"][f"{case}_{seed}"]=digest(fname)
                for view,(cam,z,obj) in supports.items():
                    fr=renderer.frame(model,cam,z,(.02,),.01)
                    rows.append(dict(source="teammate",scan=scene,arm=case,seed=seed,view=view,
                                     **scores(fr["depth"],fr["free_space"][.02],z,obj)))
        if include_local:
            paths = [path for family in ("extension-runs", "extension-network")
                     for path in (w/f"{family}-{scene}").glob("seed_*/*/evaluation_6000")]
            for path in sorted(paths):
                if not (path/"metrics.json").is_file():
                    continue
                for view,(_,z,obj) in supports.items():
                    with np.load(path/f"geometry_{view:03d}.npz") as fr:
                        np.testing.assert_equal(fr["scan"],z)
                        rows.append(dict(source="local",scan=scene,arm=path.parent.name,
                            seed=int(path.parent.parent.name.split("_")[-1]),view=view,
                            **scores(fr["depth"],fr["premature_0.02"],z,obj)))
    with (dest/"common_object_rays.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    (dest/"camera_registration.json").write_text(json.dumps(audit,indent=2))
    print(f"Scored {len(rows)} checkpoint-view combinations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--include-local",action="store_true")
    a=p.parse_args()
    main(a.root,a.include_local)
