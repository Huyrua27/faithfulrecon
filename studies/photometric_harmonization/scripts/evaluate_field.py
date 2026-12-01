"""Export the selected predictor, measure transfer controls, and reconstruct mixed-light predictions."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image
from field_predictor import FieldPredictor, Observation, digest, load_model, predict, torch


def export(root, scene):
    from backend import center_image, export_colmap
    from data import DTU
    tag = f"scan{scene}"
    work = root/"work"
    output = root/"outputs/teammate_extension/prototype"
    weights = output/"checkpoint.pt"
    train = json.loads((output/"training.json").read_text())
    assert digest(weights) == train["checkpoint_sha256"] and scene not in train["training"]+[train["validation"]]
    directory = work/"field-observations"/tag/"mixed"
    scene_dir = work/f"extension-input-{scene}"/tag
    meta = json.loads((directory/"manifest.json").read_text())
    assert digest(directory/"inputs.npz") == meta["input_sha256"]
    assert meta["keys"] == json.loads((scene_dir/"E3/manifest.json").read_text())["match_cache_keys"]
    dest = work/"field-exports"/tag
    predict(directory/"inputs.npz", weights, dest/"predicted")
    dataset=DTU(work/"data",scene,320)
    obs=Observation(directory/"inputs.npz")
    with torch.no_grad():
        zero_model=FieldPredictor()
        zero_field=obs.field(zero_model)
        assert torch.equal(zero_field,obs.prior) and bool(obs.enabled.sum()==len(obs.ids)-1)
        zeros,_=obs.render(zero_field)
    frames,cams={},{}
    differences=[]
    for i,frame in zip(obs.ids,zeros.permute(0,2,3,1).numpy(),strict=True):
        mixed,cams[i]=dataset.image(i,meta["lights"][str(i)])
        frames[i]=np.asarray(Image.open(dest/f"predicted/{i:03d}.png"))
        expected=np.asarray(Image.open(work/f"prior-control-inputs/{tag}/input/images/{i:03d}.png"))
        differences.append(np.abs(center_image(frame,cams[i])[0].astype(int)-expected.astype(int)))
        if i==obs.ids[obs.anchor]:
            np.testing.assert_array_equal(mixed,frames[i])
    error=np.stack(differences)
    assert error.max()<=1 and np.mean(error!=0)<1e-4
    (output/f"export_scan{scene}.json").write_text(json.dumps(dict(scene=scene,input_sha256=meta["input_sha256"],
        checkpoint_sha256=digest(weights),zero_residual_coefficients_exact=True,
        zero_vs_saved_classical_max_code=int(error.max()),zero_vs_saved_classical_fraction_different=float(np.mean(error!=0)),
        anchor_exact=True,match_keys_identical_to_pilot=True),indent=2))
    if not (dest/"input").exists():
        export_colmap(dest/"input",frames,cams,np.load(scene_dir/"shared_initialization_xyz_m.npy"))
    else:
        for i in obs.ids:
            np.testing.assert_array_equal(center_image(frames[i],cams[i])[0],np.asarray(Image.open(dest/f"input/images/{i:03}.png")))
    armfile=work/f"extension-field-arms-{scene}.json"
    armfile.write_text(json.dumps(dict(learned_field=str(dest/"input"))))
    runner=Path(__file__).with_name("geometry_trajectories.py")
    subprocess.run([sys.executable,str(runner),str(root),str(scene_dir),str(armfile),
                    str(work/f"extension-network-{scene}"),"--steps","6000"],check=True)


@torch.no_grad()
def score(root):
    from pilot import photo_metrics
    output = root/"outputs/teammate_extension/prototype"
    model=load_model(output/"checkpoint.pt")
    rows=[]
    for scene in (63,83):
        for case in ("mixed","clean","exposure"):
            directory=root/f"work/field-observations/scan{scene}/{case}"
            meta=json.loads((directory/"manifest.json").read_text())
            assert digest(directory/"inputs.npz")==meta["input_sha256"]
            obs=Observation(directory/"inputs.npz")
            start=perf_counter()
            field=obs.field(model)
            corrected,clipping=obs.render(field)
            inference_ms=(perf_counter()-start)*1000
            prior,prior_clip=obs.render(obs.prior)
            assert field.abs().max()<=np.log(2)+1e-6 and torch.equal(corrected[obs.anchor],obs.raw[obs.anchor])
            assert digest(directory/"targets.npz")==meta["target_sha256"]
            with np.load(directory/"targets.npz") as data:
                target=data["canonical"]
            for arm,images,clipped in (("mixed_raw",obs.raw,torch.zeros_like(clipping)),
                    ("local_weak_prior",prior,prior_clip),("learned_field",corrected,clipping)):
                rgb=images.permute(0,2,3,1).numpy()
                use=np.arange(len(rgb))!=obs.anchor
                error=(rgb[use].astype(float)-target[use].astype(float))/255
                detail=[photo_metrics(x,y) for x,y in zip(rgb[use],target[use],strict=True)]
                rows.append(dict(scene=scene,case=case,arm=arm,nonanchor=int(use.sum()),
                    srgb_rmse=float(np.sqrt(np.mean(error**2))),ssim=float(np.mean([q["ssim"] for q in detail])),
                    gradient_mae=float(np.mean([q["gradient_mae"] for q in detail])),
                    saturated_pixel_fraction=float(np.any(rgb[use]==255,axis=-1).mean()),
                    gain_clipped_pixel_fraction=clipped[use].float().mean().item(),anchor_exact=bool(np.array_equal(rgb[obs.anchor],target[obs.anchor])),
                    case_inference_ms=inference_ms if arm=="learned_field" else None))
    with (output/"transfer_photometry.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    sub=p.add_subparsers(dest="task",required=True)
    sub.add_parser("geometry").add_argument("scene",type=int,choices=(63,83))
    sub.add_parser("photometry")
    args=p.parse_args()
    root=args.root.resolve()
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    torch.set_num_threads(2)
    if args.task=="geometry":
        export(root,args.scene)
    else:
        score(root)
