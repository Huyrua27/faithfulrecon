"""Separate response to known exposure from clean-view bias, with a leave-one-scene-out rig control."""
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def run(root,output):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import srgb_to_linear,linear_to_u8
    work=root/"work"
    rows=[]
    for s,other in ((1,6),(6,1)):
        case=work/f"recoverable-pilot/scan{s}/E1"
        clean=work/f"controlled-pilot/scan{s}/clean"
        source=work/f"controlled-pilot/scan{other}/clean"
        def gain(folder):
            content=json.loads((folder/"photometry.json").read_text())["exposure"]["log_gain_coefficients"]
            return {int(k):float(v[0][0])/math.log(2) for k,v in content.items()}
        clean_gain,fit,other_gain=gain(clean),gain(case),gain(source)
        m=json.loads((case/"manifest.json").read_text())
        for i in m["training_views"]:
            if i==m["canonical_anchor"]:
                continue
            target=-m["degradation"][str(i)]["ev"]
            truth=np.asarray(Image.open(clean/"raw"/f"{i:03d}.png"),dtype=float)/255.
            data=np.asarray(Image.open(case/"raw"/f"{i:03d}.png"),dtype=float)/255.
            images={"raw":data,"scalar":data,"other_scene_bias":data,"known_inverse":data,"clean_other_scene_bias":truth}
            corrections=dict(raw=0.,scalar=fit[i],other_scene_bias=fit[i]-other_gain[i],known_inverse=target,
                             clean_other_scene_bias=clean_gain[i]-other_gain[i])
            scores={}
            for label,img in images.items():
                pred=linear_to_u8(srgb_to_linear(img)*2**corrections[label]).astype(float)/255.
                scores[label]=float(np.mean((pred-truth)**2))
            rows.append(dict(scene=s,source_scene_for_transfer=other,camera=i,known_inverse_stops=target,
                       clean_fit_stops=clean_gain[i],attenuated_fit_stops=fit[i],absolute_error_stops=abs(fit[i]-target),
                       incremental_error_stops=abs(fit[i]-clean_gain[i]-target),transfer_absolute_error_stops=abs(corrections["other_scene_bias"]-target),
                       same_pose_srgb_mse=scores))
    summary={}
    for s in (1,6):
        group=[r for r in rows if r["scene"]==s]
        summary[s]={k:float(np.mean([r[k] for r in group])) for k in ("absolute_error_stops","incremental_error_stops","transfer_absolute_error_stops")}
        summary[s]["pooled_srgb_rmse"]={k:float(np.sqrt(np.mean([r["same_pose_srgb_mse"][k] for r in group]))) for k in group[0]["same_pose_srgb_mse"]}
    output.write_text(json.dumps(dict(summary=summary,views=rows),indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
