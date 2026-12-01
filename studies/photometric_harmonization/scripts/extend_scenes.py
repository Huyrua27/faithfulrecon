"""Run the frozen five-arm physical-lighting extension on one staged DTU scan."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main(root, scan):
    out = root / "outputs/teammate_extension"
    work = root / "work"
    research = root / "outputs/research"
    sources = Path(__file__).resolve().parent
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","PYTHONDONTWRITEBYTECODE"):
        os.environ[key] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str,(work/"vendor",work/"chroma-vendor")))
    def run(script,*args):
        subprocess.run([sys.executable,str(script),*map(str,args)],cwd=root,check=True)
    tag=f"scan{scan}"
    config = json.loads((research/"pilot_12_views.json").read_text())
    config["scenes"]=[scan]
    cfg=out/f"config_{tag}.json"
    cfg.write_text(json.dumps(config,indent=2))
    scene=work/f"extension-input-{scan}"/tag
    if not (scene/"E3/manifest.json").is_file():
        run(research/"pilot.py","--config",cfg,"--data",work/"data","--cache",work/"matches","--repo",
            work/"gaussian-splatting","--jobs",work/"jobs","--output",scene.parent,"--photos-only","--cases","E3")
    primary=work/"extension-base"/tag
    if not (primary/"exports.json").is_file():
        run(sources/"gate_baselines.py",root,scene,primary)
    prior=work/"prior-control-inputs"/tag
    if not (prior/"exports.json").is_file():
        run(sources/"local_prior_control.py",root,scene)
    oracle=work/"oracle-grid"/tag
    if not (oracle/"fit.json").is_file():
        run(sources/"oracle_grid.py",root,scene)
    chroma=work/"chroma-exports"/tag
    if not (chroma/"metrics.json").is_file():
        run(sources/"chroma_comparator.py",root,scene)
    inputs=json.loads((primary/"exports.json").read_text())
    arms={k:inputs[k] for k in ("canonical","mixed_raw")}
    arms.update(local_weak_prior=str(prior/"input"),oracle_grid=str(oracle/"input"),chroma=str(chroma/"input"))
    armfile=work/f"extension-arms-{scan}.json"
    armfile.write_text(json.dumps(arms,indent=2))
    run(sources/"geometry_trajectories.py",root,scene,armfile,work/f"extension-runs-{scan}","--steps",6000)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scan",type=int,choices=(63,83))
    a=p.parse_args()
    main(a.root.resolve(),a.scan)
