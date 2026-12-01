"""Evaluate contribution and detection at independently specified distances from an analytic plane."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.metrics import average_precision_score


def run(root, output):
    sys.path[:0] = [str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import Renderer,renderer_version
    from data import Camera,pixels
    from replicate_training_seeds import sha256
    repo=root/"work/gaussian-splatting"
    version=renderer_version(repo)
    renderer=Renderer(repo)
    torch=renderer.torch
    npx=80
    intr=np.array([[90.,0,39.5],[0,90.,39.5],[0,0,1.]])
    uv=pixels(npx,npx)
    views=[]
    # Normalized plane points toward cameras. Plane equation z=2+0.12*x.
    front=np.array([.12,0.,-1.])/np.linalg.norm([.12,0.,-1.])
    for dx,yaw in ((-.18,-4.),(0.,0.),(.18,4.)):
        R=Rotation.from_euler("y",yaw,degrees=True).as_matrix()
        center=np.array([dx,0.,0.])
        cam=Camera(intr,R,-R@center,npx,npx)
        ray=cam.backproject(uv,np.ones(uv.shape[:2]))-center
        plane_depth=(2.+.12*center[0]-center[2])/(ray[...,2]-.12*ray[...,0])
        views.append((cam,plane_depth))
    model=renderer.model_class(3)
    model._rotation=torch.tensor([[1.,0.,0.,0.]]*2,device="cuda")
    model._features_dc=torch.zeros((2,1,3),device="cuda")
    model._features_rest=torch.zeros((2,15,3),device="cuda")
    colors=torch.eye(3,device="cuda")[:2]
    rows=[]
    # Each run observes one candidate with the identical scene primitive behind/beside it.
    # Negative examples sit exactly on the plane, positive examples have known front displacement.
    combinations=itertools.product((0.,.005,.015,.03,.06,.12),(.004,.025,.12,.55),(.006,.025,.06),(0.,.98))
    for dist,opacity,scale,x in combinations:
        surface=np.array([x,0.,2.+.12*x])
        candidate=surface+dist*front
        model._xyz=torch.tensor(np.stack(([0.,0.,2.],candidate)),device="cuda",dtype=torch.float32)
        model._scaling=torch.log(torch.tensor([[.25,.25,.01],[scale]*3],device="cuda"))
        model._opacity=torch.logit(torch.tensor([[.85],[opacity]],device="cuda"))
        weights=[]; early=[]; peak_error=[]
        for cam,depth in views:
            with torch.inference_mode():
                color=renderer.render(renderer.camera(cam),model,renderer.pipe,renderer.black,override_color=colors)["render"].cpu().numpy()
                z=cam.project(np.array([[0.,0.,2.],candidate]))[1]
                total=color[:2].sum(axis=(1,2),dtype=float)
                w=color[1].astype(float)
                weights.append(float(total[1]))
                early.append(float(w[z[1]<depth-.020].sum()))
                # Cross-check the deployed binned alpha against the full-compositing label channels.
                raster=renderer.frame(model,cam,depth,(.02,),.01)["free_space"][.02]
                cuts=np.floor((depth-.02)/.01)*.01
                direct=sum(color[j]*(z[j]<cuts) for j in (0,1))
                peak_error.append(float(np.max(np.abs(raster-direct))))
        score=sum(early)/sum(weights) if sum(weights)>0 else 0.
        assessed=sum(w>=.05 for w in weights)>=2
        rows.append(dict(distance_m=dist,opacity=opacity,scale_m=scale,lateral_x_m=x,visible=assessed,
                         weight_by_view=weights,suspicion=score,flagged=bool(assessed and score>=.5),
                         max_binned_channel_discrepancy=max(peak_error)))
    visible=[x for x in rows if x["visible"]]
    by_distance=[]
    for d in sorted({r["distance_m"] for r in rows}):
        subset=[r for r in visible if r["distance_m"]==d]
        by_distance.append(dict(distance_m=d,assessed=len(subset),flagged=sum(x["flagged"] for x in subset)))
    tp=sum(x["flagged"] and x["distance_m"]>0 for x in visible)
    fp=sum(x["flagged"] and x["distance_m"]==0 for x in visible)
    fn=sum(not x["flagged"] and x["distance_m"]>0 for x in visible)
    metrics=dict(trials=len(rows),assessed=len(visible),excluded=len(rows)-len(visible),tp=tp,fp=fp,fn=fn,
                 precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
                 average_precision=float(average_precision_score([x["distance_m"]>0 for x in visible],[x["suspicion"] for x in visible])),
                 by_distance=by_distance,peak_binned_channel_discrepancy=max(x["max_binned_channel_discrepancy"] for x in rows))
    output.write_text(json.dumps(dict(renderer=version,source_sha256=sha256(Path(__file__)),settings=dict(
        min_weight_per_view=.05,min_views=2,tolerance_m=.02,center_bin_m=.01,suspicion_threshold=.5),
        metrics=metrics,trials=rows),indent=2,allow_nan=False))
    print(json.dumps(metrics))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
