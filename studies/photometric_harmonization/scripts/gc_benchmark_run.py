"""Run the two frozen GC-ILA variants on the capped-model DTU benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from cap_paths import artifact_path
from replicate_training_seeds import read_json, sha256, write_json, load_reference
from run_gc_ila import adapt


SCENES = (105, 106, 110, 114, 118, 122)
ARMS = ("gc_mixed", "gc_literal")
GROUPS = {"original": (0, 1, 2), "fresh": (3, 4, 5)}
SCRIPTS = Path(__file__).resolve().parent
OUT = Path("outputs/gc_benchmark")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def run_path(root, s, arm, group):
    return root / f"work/gc-benchmark-runs/scan{s}/{arm}/{group}"


def train_group(root, scene, arm, group):
    work = root / "work"
    sys.path[:0] = [str(root / "outputs/research"), str(work / "vendor")]
    from backend import Renderer, renderer_version
    from pilot import evaluate
    import torch

    src = work / f"extension-input-{scene}/scan{scene}"
    cfg = read_json(src / "E3/manifest.json")["config"]
    raw = read_json(work / f"shadow-runs/scan{scene}/raw/manifest.json")
    old = read_json(work / f"shadow-cap-runs/scan{scene}/capped/{group}/manifest.json")
    repo = work / "gaussian-splatting"
    recipe = read_json(work / "gc-ila-scan63/manifest.json")
    target = run_path(root, scene, arm, group)
    target.mkdir(parents=True, exist_ok=True)
    prepared = work / f"gc-benchmark-inputs/scan{scene}"
    assets = read_json(prepared / "manifest.json")
    masks = prepared / "masks.npz"
    raw_dir = artifact_path(root, raw["inputs"]["raw"])
    require(raw_dir == work / f"extension-base/scan{scene}/mixed_raw", "Wrong raw source")
    files = raw["input_hashes"]["raw"]
    for name, digest in files.items():
        require(sha256(raw_dir / name) == digest, "Raw input mismatch " + name)
        if name.startswith("sparse/") or name == f"images/{cfg['anchor']:03}.png":
            require(
                old["input_hashes"]["capped"][name] == digest, "Camera, initializer or anchor differs"
            )
    require(
        assets["masks_sha256"] == sha256(masks)
        and assets["registration_sha256"] == sha256(prepared / "registration.json"),
        "Training-mask registration changed",
    )
    cameras, refs, ref_sha = load_reference(root, src, cfg, scene)
    versions = dict(
        renderer=renderer_version(repo),
        python=sys.version,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
    )
    for k, value in versions.items():
        require(value == old[k] == raw[k], "Runtime differs at " + k)
    require(versions["renderer"] == recipe["renderer"], "Renderer differs from validated GC-ILA")
    for name, digest in recipe["source_hashes"].items():
        require(sha256(SCRIPTS / name) == digest, "Historical GC-ILA source differs " + name)
    sources = {}
    for name, digest in old["source_sha256"].items():
        d = (
            SCRIPTS
            if name in ("geometry_trajectories.py", "replicate_training_seeds.py")
            else root / "outputs/research"
        )
        require(sha256(d / name) == digest, "Shared pipeline source differs " + name)
        sources[name] = digest
    trainer = target / "train_gc.py"
    adapt(repo / "train.py", trainer)
    require(sha256(trainer) == recipe["trainer_hash"], "Adapted trainer differs from validated prior")
    require(
        ref_sha == old["fixed_reference_sha256"] == raw["fixed_reference_sha256"],
        "Physical reference changed",
    )
    require(
        sha256(src / "E3/manifest.json")
        == old["source_manifest_sha256"]
        == raw["source_manifest_sha256"],
        "Dataset manifest changed",
    )
    require(
        old["settings"] == raw["settings"] == dict(cfg["training"], iterations=6000),
        "Training settings differ",
    )
    require(
        old["heldout"] == list(cameras) == cfg["heldout_views"] and len(cfg["training_views"]) == 12,
        "View mismatch",
    )
    record = dict(
        **versions,
        scene=scene,
        steps=[6000],
        seeds=list(GROUPS[group]),
        settings=old["settings"],
        heldout=old["heldout"],
        inputs={arm: str(raw_dir)},
        input_hashes={arm: files},
        source_sha256=sources,
        fixed_reference_sha256=ref_sha,
        source_manifest_sha256=old["source_manifest_sha256"],
        gc_mode=arm,
        training_mask_sha256=sha256(masks),
        alignment_source_sha256=sha256(SCRIPTS / "gc_ila.py"),
        adapted_trainer_sha256=sha256(trainer),
        launcher_sha256=sha256(Path(__file__)),
        preparation_manifest_sha256=sha256(prepared / "manifest.json"),
        gc_source_sha256=recipe["source_hashes"],
        upstream_trainer_sha256=recipe["original_trainer_hash"],
        protocol_sha256=sha256(root / OUT / "protocol.md"),
    )
    manifest = target / "manifest.json"
    if manifest.exists():
        require(record == read_json(manifest), "Existing run differs from requested conditions")
    else:
        write_json(manifest, record)
    renderer = Renderer(repo)
    env = dict(
        os.environ,
        GC_MASKS=str(masks),
        GC_MODE=arm,
        PYTHONPATH=os.pathsep.join(map(str, (repo, SCRIPTS, work / "vendor"))),
    )
    for seed in GROUPS[group]:
        dest = target / f"seed_{seed}/{arm}"
        dest.mkdir(parents=True, exist_ok=True)
        model = dest / "model"
        weights = model / "point_cloud/iteration_6000/point_cloud.ply"
        alignment = model / "alignment.json"
        previous = work / f"shadow-cap-runs/scan{scene}/capped/{group}/seed_{seed}/capped/training.json"
        cmd = read_json(previous)["command"]
        require(
            cmd[2:4] == ["_train", str(seed)] and Path(cmd[4]).name == "train.py", "Wrong prior command"
        )
        cmd[:2] = [sys.executable, str(SCRIPTS / "replicate_training_seeds.py")]
        cmd[4] = str(trainer)
        cmd[cmd.index("-s") + 1] = str(raw_dir)
        cmd[cmd.index("-m") + 1] = str(model)
        info = dest / "training.json"
        if not info.exists():
            print(f"Training {scene} {arm} seed {seed}", flush=True)
            start = time.perf_counter()
            with (dest / "train.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            meta = read_json(alignment)
            require(
                meta["mode"] == arm
                and {int(k) for k in meta["views"]} == set(cfg["training_views"])
                and all(v["steps"] == 500 for v in meta["views"].values()),
                "Wrong fit schedule",
            )
            require(
                f"Applied training RNG seed {seed} " in (dest / "train.log").read_text(),
                "Missing seed marker",
            )
            write_json(
                info,
                dict(
                    command=cmd,
                    seconds=time.perf_counter() - start,
                    checkpoints={"6000": sha256(weights)},
                    alignment_sha256=sha256(alignment),
                ),
            )
        saved = read_json(info)
        digest = sha256(weights)
        require(
            saved["checkpoints"]["6000"] == digest and saved["alignment_sha256"] == sha256(alignment),
            "Fit changed",
        )
        ev = dest / "evaluation_6000"
        ev.mkdir(exist_ok=True)
        metric = ev / "metrics.json"
        if not metric.exists():
            scores = evaluate(renderer, weights, cameras, refs, cfg, ev)
            scores.update(step=6000, arm=arm, seed=seed, scene=scene, checkpoint_sha256=digest)
            write_json(metric, scores)
        require(read_json(metric)["checkpoint_sha256"] == digest, "Evaluation mismatch")
        print(f"Evaluated {scene} {arm} seed {seed}", flush=True)
    require(
        sha256(masks) == record["training_mask_sha256"]
        and sha256(src / "references/fixed_reference.npz") == ref_sha
        and all(sha256(raw_dir / n) == h for n, h in files.items()),
        "Reference or input mutated during training",
    )
    write_json(target / "complete.json", dict(runs=3, evaluations=3, inputs_and_reference_verified=True))


def queue(root, workers):
    logs = root / "work/gc-benchmark-runs/logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = [
        (s, a, g)
        for a in ARMS
        for s in SCENES
        for g in GROUPS
        if not (run_path(root, s, a, g) / "complete.json").is_file()
    ]

    def launch(s, a, g):
        with (logs / f"{s}_{a}_{g}.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", __file__, str(root), "--scene", str(s), "--arm", a, "--group", g],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    active, retried = {}, set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for job, future in list(active.items()):
                if not future.done():
                    continue
                del active[job]
                try:
                    future.result()
                except subprocess.CalledProcessError:
                    if job in retried:
                        raise
                    retried.add(job)
                    retry = root / OUT / "retries"
                    retry.mkdir(exist_ok=True)
                    for p in [
                        logs / ("_".join(map(str, job)) + ".log"),
                        *run_path(root, *job).glob("seed_*/*/train.log"),
                    ]:
                        if not (p.parent / "training.json").exists():
                            shutil.copyfile(
                                p,
                                retry
                                / (
                                    "_".join(map(str, job))
                                    + f"_{p.parent.parent.name}_{p.name}_{time.time_ns()}.log"
                                ),
                            )
                    pending.append(job)
                    print("Retrying", *job, flush=True)
                else:
                    print("Complete", *job, flush=True)
            for job in pending.copy():
                if len(active) >= workers:
                    break
                if (root / f"work/gc-benchmark-inputs/scan{job[0]}/manifest.json").is_file():
                    active[job] = pool.submit(launch, *job)
                    pending.remove(job)
                    print("Started", *job, flush=True)
            if active or pending:
                time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--scene", type=int, choices=SCENES)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--group", choices=GROUPS)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", MKL_THREADING_LAYER="SEQUENTIAL", OPENBLAS_NUM_THREADS="1")
    if a.scene is None and a.arm is None and a.group is None and a.workers > 0:
        queue(a.root.resolve(), a.workers)
    elif a.scene and a.arm and a.group:
        train_group(a.root.resolve(), a.scene, a.arm, a.group)
    else:
        p.error("Specify a complete scene/arm/group or run the queue.")
