"""Replay the final training-camera appearance state and estimate mixed-minus-clean effects."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from replicate_training_seeds import read_json
from run_gc_ila import ARMS


def main(root):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import Renderer,center_image
    from data import DTU
    work=root/"work"
    out=root/"outputs/gc_ila"
    renderer=Renderer(work/"gaussian-splatting")
    rows=[]
    for scene in (63,83):
        run=work/f"gc-ila-scan{scene}"
        config=read_json(work/f"extension-input-{scene}/scan{scene}/E3/manifest.json")["config"]
        dataset=DTU(work/"data",scene,320)
        cameras={}
        for view in config["training_views"]:
            img,cam=dataset.image(view,config["mixed_lighting"][str(view)])
            _,cameras[view],_=center_image(img,cam)
        with np.load(run/"masks.npz") as archive:
            masks={v:archive[str(v)] for v in cameras}
        inputs=read_json(work/f"extension-runs-{scene}/manifest.json")["inputs"]
        for seed in (0,1,2):
            for arm in ARMS:
                dest=run/f"seed_{seed}"/arm/"model"
                saved=read_json(dest/"alignment.json")
                model=renderer.model(dest/"point_cloud/iteration_6000/point_cloud.ply")
                for view,cam in cameras.items():
                    raw_dir=Path(inputs["canonical" if arm=="gc_clean" else "mixed_raw"])
                    target=np.asarray(Image.open(raw_dir/f"images/{view:03}.png")).astype(np.float32)/255
                    obj=masks[view]
                    coeff=saved["coefficients"]["6000"][str(view)]
                    a,b=np.asarray(coeff["a"]),np.asarray(coeff["b"])
                    rgb=renderer.frame(model,cam)["rgb"]
                    use=(target<.99).any(2)
                    if arm!="gc_literal":
                        use &= obj
                    aligned=rgb.copy()
                    if arm!="sat_only":
                        aligned[use]=np.exp(np.log(np.maximum(rgb[use],.001))*a+b)
                    valid=~((target>=.98).any(2)&obj)
                    assert valid.sum()==saved["views"][str(view)]["loss_pixels"]
                    for region,mask in (("loss pixels",valid),("eligible object loss pixels",valid & obj)):
                        plain=float(abs(rgb[mask]-target[mask]).mean())
                        fit=float(abs(aligned[mask]-target[mask]).mean())
                        rows.append(dict(scene=scene,seed=seed,arm=arm,view=view,region=region,
                            plain_l1=plain,aligned_l1=fit,training_l1_reduction=plain-fit,
                            alignment_fraction=float(use.mean()) if arm!="sat_only" else 0.0,
                            loss_excluded_fraction=float((~valid).mean()),min_slope=float(a.min()),
                            max_slope=float(a.max()),max_abs_bias=float(abs(b).max())))
    pd.DataFrame(rows).to_csv(out/"training_alignment.csv",index=False)
    seeds=pd.read_csv(out/"by_seed.csv")
    metrics=["mae_mm","opacity20"]
    effects=[]
    group=["scene","region","seed"]
    for name,raw,clean in (("vanilla","mixed_raw","canonical"),("GC-ILA","gc_mixed","gc_clean")):
        x=seeds.query("arm==@raw").set_index(group)[metrics]-seeds.query("arm==@clean").set_index(group)[metrics]
        effects.append(x.reset_index().assign(method=name))
    pd.concat(effects).to_csv(out/"mixed_minus_clean.csv",index=False)


if __name__=="__main__":
    main(Path(sys.argv[1]))
