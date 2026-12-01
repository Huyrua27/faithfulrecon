"""Evaluate paired vanilla 3DGS trajectories with fixed training exports and references."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from replicate_training_seeds import load_reference, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("inputs", type=Path, help="JSON mapping arm names to COLMAP training exports")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", default=[1500, 3000, 6000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    steps = sorted(set(args.steps))
    root, scene = args.root.resolve(), args.scene_dir.resolve()
    repo, vendor = root / "work/gaussian-splatting", root / "work/vendor"
    cfg = json.loads((scene / "E3/manifest.json").read_text())["config"]
    sys.path[:0] = [str(root / "outputs/research"), str(vendor)]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(vendor), os.environ.get("PYTHONPATH")]))
    from backend import Renderer, renderer_version
    from pilot import evaluate
    import torch

    scene_id = int(scene.name.removeprefix("scan"))
    cameras, references, ref_hash = load_reference(root, scene, cfg, scene_id)
    inputs = {k: Path(v) for k, v in json.loads(args.inputs.read_text(encoding="utf-8-sig")).items()}
    hashes = {}
    for name, source in inputs.items():
        imgs = sorted((source / "images").glob("*.png"))
        if sorted(int(p.stem) for p in imgs) != sorted(cfg["training_views"]):
            raise ValueError(f"Unexpected training views: {source}")
        files = imgs + [source / "sparse/0" / f for f in ("cameras.txt", "images.txt", "points3D.ply")]
        hashes[name] = {p.relative_to(source).as_posix(): sha256(p) for p in files}
    for f in ("cameras.txt", "images.txt", "points3D.ply"):
        if len({h["sparse/0/" + f] for h in hashes.values()}) != 1:
            raise ValueError(f"Different initialization or cameras across arms: {f}")
    args.output.mkdir(parents=True, exist_ok=True)
    launcher = Path(__file__).with_name("replicate_training_seeds.py").resolve()
    settings = dict(cfg["training"], iterations=steps[-1])
    sources = {str(p.name): sha256(p) for p in [Path(__file__), launcher, *[
        root / "outputs/research" / (n + ".py") for n in ("backend", "data", "matching", "geometry", "pilot")]]}
    manifest = dict(scene=scene_id, steps=steps, seeds=args.seeds, settings=settings,
                    heldout=cfg["heldout_views"], inputs={k: str(v) for k,v in inputs.items()},
                    input_hashes=hashes, fixed_reference_sha256=ref_hash, source_sha256=sources,
                    renderer=renderer_version(repo), python=sys.version, torch=str(torch.__version__),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), source_manifest_sha256=sha256(scene / "E3/manifest.json"))
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing trajectory manifest differs from the requested run")
    write_json(path, manifest)
    renderer = Renderer(repo)
    for seed in args.seeds:
        for arm, source in inputs.items():
            run = args.output / f"seed_{seed}" / arm
            run.mkdir(parents=True, exist_ok=True)
            model = run / "model"
            train_info = run / "training.json"
            checkpoints = {i: model / f"point_cloud/iteration_{i}/point_cloud.ply" for i in steps}
            if not train_info.exists():
                cmd = [sys.executable, str(launcher), "_train", str(seed), str(repo / "train.py"),
                       "-s", str(source), "-m", str(model), "--disable_viewer", "--quiet", "--resolution", "1",
                       "--test_iterations", str(steps[-1]+1), "--save_iterations", *map(str, steps),
                       "--depth_l1_weight_init", "0", "--depth_l1_weight_final", "0"]
                for key, value in settings.items():
                    cmd.extend(["--" + key, str(value)])
                print(f"Training scan {scene_id}, {arm}, seed {seed}", flush=True)
                start = perf_counter()
                with (run / "train.log").open("w", encoding="utf-8") as log:
                    subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = perf_counter()-start
                if f"Applied training RNG seed {seed} " not in (run / "train.log").read_text():
                    raise ValueError("Missing training seed marker")
                write_json(train_info, dict(command=cmd, seconds=elapsed,
                            checkpoints={str(i): sha256(p) for i,p in checkpoints.items()}))
            trained = json.loads(train_info.read_text())
            for step, checkpoint in checkpoints.items():
                checksum = sha256(checkpoint)
                if checksum != trained["checkpoints"][str(step)]:
                    raise ValueError(f"Checkpoint checksum changed: {checkpoint}")
                dest = run / f"evaluation_{step}"
                dest.mkdir(exist_ok=True)
                if not (dest / "metrics.json").exists():
                    metrics = evaluate(renderer, checkpoint, cameras, references, cfg, dest)
                    metrics.update(step=step, arm=arm, seed=seed, scene=scene_id, checkpoint_sha256=checksum)
                    write_json(dest / "metrics.json", metrics)
            print(f"Evaluated {arm}, seed {seed}, steps {steps}", flush=True)
    for arm, files in hashes.items():
        if any(sha256(inputs[arm]/f) != h for f,h in files.items()):
            raise ValueError(f"Input changed during training: {arm}")
    if sha256(scene / "references/fixed_reference.npz") != ref_hash:
        raise ValueError("Reference changed during training")
    write_json(args.output / "complete.json", dict(runs=len(inputs)*len(args.seeds),
               evaluations=len(inputs)*len(args.seeds)*len(steps), inputs_and_reference_verified=True))


if __name__ == "__main__":
    main()
