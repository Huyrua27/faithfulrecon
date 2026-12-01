"""Reconstruct the four registered GC-ILA arms on a fixed physical-light scene."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from replicate_training_seeds import sha256, read_json, write_json, load_reference


ARMS = ("gc_mixed","sat_only","gc_literal","gc_clean")
UPSTREAM_HASH = "078cb36bde69090fbd48936a7dfd0d204fe411498a8a4d1649f75b6d2260717c"


def adapt(source, path):
    if sha256(source) != UPSTREAM_HASH:
        raise ValueError("Graphdeco trainer differs from the inspected revision")
    text=source.read_text()
    start=text.index("        Ll1 = l1_loss(image, gt_image)")
    end=text.index("        loss = (1.0 - opt.lambda_dssim)",start)
    text=text[:start]+"        Ll1, ssim_value = alignment.losses(viewpoint_cam, image, gt_image, iteration)\n"+text[end:]
    text=text.replace("    first_iter = 0\n","    from gc_ila import from_archive\n"
        '    alignment = from_archive(os.environ["GC_MASKS"], os.environ["GC_MODE"])\n    first_iter = 0\n',1)
    text=text.replace("                scene.save(iteration)","                scene.save(iteration)\n"
        "                alignment.save(scene.model_path)",1)
    path.write_text(text,encoding="utf-8")


def prepare_masks(root,scene,ids,run):
    from backend import center_image
    from data import DTU,pixels
    directory=root/f"work/teammate-scout/data/dtu/scan{scene}"
    ds=DTU(root/"work/data",scene,320)
    masks={}
    info={}
    cfg=read_json(root/f"work/extension-input-{scene}/scan{scene}/E3/manifest.json")["config"]
    with np.load(directory/"cameras_sphere.npz") as cams:
        for i in ids:
            rgb,cam=ds.image(i,cfg["mixed_lighting"][str(i)])
            _,cam,_=center_image(rgb,cam)
            p=cams[f"world_mat_{i-1}"][:3].astype(float)
            center=-np.linalg.solve(p[:,:3],p[:,3])/1000
            xy=pixels(cam.height,cam.width)
            def project(z):
                xyz=cam.backproject(xy,np.full(xy.shape[:2],z))
                uv=xyz*1000@p[:,:3].T+p[:,3]
                return uv[:,:,:2]/uv[:,:,2:]
            uv=project(.6)
            drift=float(abs(uv-project(1.0)).max())
            center_mm=float(np.linalg.norm(cam.center-center)*1000)
            if center_mm>.01 or drift>.02:
                raise ValueError(f"Training camera {i} fails registration")
            path=directory/f"mask/{i-1:03d}.png"
            mask=np.asarray(Image.open(path).convert("L"))>127
            x,y=np.rint(uv).astype(int).transpose(2,0,1)
            valid=(x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
            m=np.zeros_like(valid)
            m[valid]=mask[y[valid],x[valid]]
            if m.sum()<500:
                raise ValueError(f"Insufficient foreground support for {scene} camera {i}")
            masks[str(i)]=m
            info[i]=dict(file=str(path),sha256=sha256(path),object_pixels=int(m.sum()),
                         camera_center_difference_mm=center_mm,ray_drift_px=drift)
    np.savez_compressed(run/"masks.npz",**masks)
    write_json(run/"registration.json",dict(calibration_sha256=sha256(directory/"cameras_sphere.npz"),views=info))


def run_scene(root,scene):
    work=root/"work"
    repo=work/"gaussian-splatting"
    source_dir=Path(__file__).resolve().parent
    sys.path[:0]=[str(root/"outputs/research"),str(work/"vendor")]
    from backend import Renderer,renderer_version
    from pilot import evaluate
    base=work/f"extension-runs-{scene}"
    old=read_json(base/"manifest.json")
    directory=work/f"extension-input-{scene}/scan{scene}"
    cfg=read_json(directory/"E3/manifest.json")["config"]
    run=work/f"gc-ila-scan{scene}"
    run.mkdir(parents=True,exist_ok=True)
    prepare_masks(root,scene,cfg["training_views"],run)
    trainer=run/"train_gc.py"
    adapt(repo/"train.py",trainer)
    cams,ref,ref_hash=load_reference(root,directory,cfg,scene)
    if ref_hash!=old["fixed_reference_sha256"] or renderer_version(repo)!=old["renderer"]:
        raise ValueError("Reference or renderer changed since vanilla runs")
    if sha256(directory/"E3/manifest.json")!=old["source_manifest_sha256"]:
        raise ValueError("Pilot manifest changed")
    paths=[source_dir/f for f in ("gc_ila.py","run_gc_ila.py","replicate_training_seeds.py")]
    for f in ("backend.py","geometry.py","pilot.py","matching.py","data.py"):
        if old["source_sha256"][f]!=sha256(root/"outputs/research"/f):
            raise ValueError(f"Evaluator changed: {f}")
    options=dict(source_hashes={p.name:sha256(p) for p in paths},trainer_hash=sha256(trainer),
        original_trainer_hash=UPSTREAM_HASH,base_manifest_sha256=sha256(base/"manifest.json"),
        reference_sha256=ref_hash,masks_sha256=sha256(run/"masks.npz"),
        protocol_sha256=sha256(root/"outputs/gc_ila/protocol.md"),arms=ARMS,seeds=[0,1,2],
        settings=old["settings"],heldout=old["heldout"],renderer=old["renderer"],scene=scene)
    options=json.loads(json.dumps(options))
    if (run/"manifest.json").exists() and read_json(run/"manifest.json")!=options:
        raise ValueError("Manifest differs from the existing GC-ILA experiment")
    write_json(run/"manifest.json",options)
    renderer=Renderer(repo)
    env=os.environ.copy()
    env["PYTHONPATH"]=os.pathsep.join([str(repo),str(source_dir),str(work/"vendor")])
    env["GC_MASKS"]=str(run/"masks.npz")
    for key in ("mixed_raw","canonical"):
        for f,h in old["input_hashes"][key].items():
            if sha256(Path(old["inputs"][key])/f)!=h:
                raise ValueError(f"Frozen training export changed: {f}")
    for seed in options["seeds"]:
        for arm in ARMS:
            name="canonical" if arm=="gc_clean" else "mixed_raw"
            dest=run/f"seed_{seed}"/arm
            dest.mkdir(parents=True,exist_ok=True)
            record=read_json(base/f"seed_{seed}/{name}/training.json")
            cmd=list(record["command"])
            assert cmd[2:4]==["_train",str(seed)] and Path(cmd[4])==repo/"train.py"
            assert cmd[cmd.index("-s")+1]==old["inputs"][name]
            cmd[0],cmd[1],cmd[4]=sys.executable,str(source_dir/"replicate_training_seeds.py"),str(trainer)
            cmd[cmd.index("-m")+1]=str(dest/"model")
            chk=dest/"model/point_cloud/iteration_6000/point_cloud.ply"
            env["GC_MODE"]=arm
            if not (dest/"training.json").exists():
                print(f"Training scan {scene}, {arm}, seed {seed}",flush=True)
                start=perf_counter()
                with (dest/"train.log").open("w") as log:
                    subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                align=read_json(dest/"model/alignment.json")
                counts={int(k):v["steps"] for k,v in align["views"].items()}
                assert set(counts)==set(cfg["training_views"]) and set(counts.values())=={500}
                assert align["mode"]==arm and f"Applied training RNG seed {seed} " in (dest/"train.log").read_text()
                write_json(dest/"training.json",dict(command=cmd,seconds=perf_counter()-start,
                    checkpoint_sha256=sha256(chk),alignment_sha256=sha256(dest/"model/alignment.json")))
            train=read_json(dest/"training.json")
            assert train["checkpoint_sha256"]==sha256(chk) and train["alignment_sha256"]==sha256(dest/"model/alignment.json")
            evaluation=dest/"evaluation_6000"
            evaluation.mkdir(exist_ok=True)
            if not (evaluation/"metrics.json").exists():
                metrics=evaluate(renderer,chk,cams,ref,cfg,evaluation)
                metrics.update(scene=scene,arm=arm,seed=seed,step=6000,checkpoint_sha256=sha256(chk))
                write_json(evaluation/"metrics.json",metrics)
            print(f"Evaluated {scene}, {arm}, seed {seed}",flush=True)
    assert sha256(directory/"references/fixed_reference.npz")==ref_hash
    write_json(run/"complete.json",dict(reconstructions=len(ARMS)*3,views=len(ARMS)*9))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scene",type=int,choices=(63,83))
    a=p.parse_args()
    run_scene(a.root.resolve(),a.scene)
