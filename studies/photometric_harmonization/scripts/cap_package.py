"""Package and verify the fixed-weight gain-cap evidence, including checkpoints and per-ray maps."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import zipfile

from cap_geometry import GROUPS,JOBS,location
from cap_paths import artifact_path
from shadow_geometry import SCENES


NAME="shadow_cap_evidence.zip"
INVENTORY="ARCHIVE_MANIFEST.json"
PRIOR_SHA="d14f253dfcc4f3a073b5813001126845899c8a9f95aad9d4067fc0f89013d483"
HELD=(12,19,28)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path,data):
    text=json.dumps(data,indent=2)+"\n"
    partial=path.with_suffix(path.suffix+".part")
    partial.write_text(text,encoding="utf-8")
    partial.replace(path)


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sources(folder):
    starts={p.stem for pattern in ("cap_*.py","shadow_cap_*.py") for p in folder.glob(pattern)}
    starts.update({"geometry_trajectories","replicate_training_seeds","shadow_model","shadow_lift",
                   "stage_scene_split","stage_survey_masks","prepare_survey_scene","audit_survey_scene",
                   "survey_reference_calibration","shadow_surface","shadow_score"})
    found=set()
    pending=list(starts)
    while pending:
        name=pending.pop()
        if name in found:
            continue
        script=folder/(name+".py")
        found.add(name)
        for node in ast.walk(ast.parse(script.read_text(encoding="utf-8-sig"))):
            deps=[]
            if isinstance(node,ast.ImportFrom) and node.module:
                deps=[node.module.split(".")[0]]
            elif isinstance(node,ast.Import):
                deps=[a.name.split(".")[0] for a in node.names]
            elif isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value.endswith(".py"):
                if Path(node.value).name==node.value:
                    deps=[Path(node.value).stem]
            pending.extend(n for n in deps if (folder/(n+".py")).is_file() and n not in found)
    return [folder/(n+".py") for n in sorted(found)]


class Files:
    def __init__(self,root):
        self.root=root
        self.paths={}

    def add(self,path,name=None):
        require(path.is_file(),f"Missing archive input {path}")
        name=str(name or path.relative_to(self.root).as_posix())
        require(name not in self.paths or self.paths[name]==path,f"Conflicting archive member {name}")
        self.paths[name]=path

    def tree(self,path,skip=()):
        require(path.is_dir(),f"Missing directory {path}")
        for p in sorted(path.rglob("*")):
            if (p.is_file() and "__pycache__" not in p.parts and p.name not in skip
                    and p.suffix not in (".partial",".part",".pyc")):
                self.add(p)


def input_files(root):
    ff=Files(root)
    out=root/"outputs/shadow_cap"
    prior=root/"outputs/shadow_brightening"
    old_zip=prior/"shadow_evidence.zip"
    require(sha(old_zip)==PRIOR_SHA,"Earlier signed geometry release changed")
    ff.tree(out,skip=(NAME,"release.json","release_replay.json","trajectory_inventory.json"))
    ff.tree(prior)
    ff.tree(root/"outputs/research")
    ff.tree(root/"outputs/fresh_scene_staging")
    capacity=root/"outputs/expanded_preprocessing"
    for p in [capacity/"scalar_capacity.md",capacity/"release.json",*sorted(capacity.glob("capacity_*.csv")),
              capacity/"capacity_audit.json"]:
        ff.add(p)
    ff.add(root/"outputs/selective_model/selective.pt")
    for path in sources(Path(__file__).resolve().parent):
        ff.add(path,"scripts/"+path.name)
    cfg=read(root/"outputs/research/pilot_12_views.json")
    for s in SCENES:
        w=root/"work"
        tag=f"scan{s}"
        src=w/f"extension-input-{s}"/tag
        ff.add(src/"E3/manifest.json")
        ff.add(src/"shared_initialization_xyz_m.npy")
        ff.tree(src/"references")
        ff.tree(w/f"shadow-cap-exports/{tag}")
        ff.tree(w/f"shadow-exports/{tag}")
        ff.tree(w/f"object-masks/{tag}")
        ff.tree(w/f"extension-base/{tag}/mixed_raw")
        for name in ("manifest.json","targets.npz"):
            ff.add(w/f"field-observations/{tag}/mixed"/name)
        for name in ("inputs.npz","provenance.json"):
            ff.add(w/f"selective-inputs/{tag}/mixed"/name)
        data=w/"data"
        ff.add(data/f"Points/stl/stl{s:03d}_total.ply")
        ff.add(data/f"ObsMask/ObsMask{s}_10.mat")
        for cam in sorted(set(cfg["training_views"])|set(HELD)):
            ff.add(data/f"Calibration/cal18/pos_{cam:03d}.txt")
            lights={cfg["canonical_light"]}
            if cam in cfg["training_views"]:
                lights.add(cfg["mixed_lighting"][str(cam)])
            for light in lights:
                ff.add(data/f"Rectified/{tag}/rect_{cam:03d}_{light}_r5000.png")
        for label in ("current","direct_two"):
            run=w/f"shadow-runs/{tag}/{label}"
            for name in ("inputs.json","manifest.json","complete.json"):
                ff.add(run/name)
            source=artifact_path(root,read(run/"manifest.json")["inputs"][label])
            ff.tree(source)
    return ff


def records(root):
    for s,arm,group in JOBS:
        yield "new",s,arm,group,arm,location(root,s,arm,group)
    for s in SCENES:
        for role,label in (("full","direct_two"),("current","current")):
            yield "reused",s,role,"original",label,root/f"work/shadow-runs/scan{s}/{label}"


def add_models(root,ff):
    result=[]
    prior=root/"outputs/shadow_brightening"
    with zipfile.ZipFile(prior/"shadow_evidence.zip") as z:
        historical=json.loads(z.read("outputs/shadow_brightening/geometry_audit.json"))
    require(historical==read(prior/"geometry_audit.json"),"Earlier evidence audit differs")
    for origin,s,arm,group,label,run in records(root):
        seeds=GROUPS[group]
        require(read(run/"complete.json")==dict(runs=3,evaluations=3,inputs_and_reference_verified=True),
                f"Unfinished {s}/{arm}/{group}")
        meta=read(run/"manifest.json")
        require(meta["scene"]==s and meta["seeds"]==list(seeds) and meta["steps"]==[6000],"Mismatched run")
        source=artifact_path(root,meta["inputs"][label])
        for name,h in meta["input_hashes"][label].items():
            require(sha(source/name)==h,f"Trainer input mismatch {source/name}")
            ff.add(source/name)
        for name in ("inputs.json","manifest.json","complete.json"):
            ff.add(run/name)
        for seed in seeds:
            dest=run/f"seed_{seed}/{label}"
            ev=dest/"evaluation_6000"
            ck=dest/"model/point_cloud/iteration_6000/point_cloud.ply"
            metrics=read(ev/"metrics.json")
            trained=read(dest/"training.json")
            expected=trained["checkpoints"]["6000"]
            require(metrics["checkpoint_sha256"]==expected==sha(ck) and
                    [metrics[k] for k in ("scene","arm","seed","step")]==[s,label,seed,6000],
                    f"Checkpoint identity mismatch {dest}")
            for p in (ck,dest/"training.json",ev/"metrics.json"):
                ff.add(p)
            for name in ("cfg_args","cameras.json","exposure.json","input.ply"):
                path=dest/"model"/name
                if path.is_file():
                    ff.add(path)
            if (dest/"train.log").is_file():
                ff.add(dest/"train.log")
            maps,renders={},{}
            for cam in HELD:
                mp=ev/f"geometry_{cam:03d}.npz"
                img=ev/f"render_{cam:03d}.png"
                ff.add(mp)
                ff.add(img)
                maps[str(cam)]=sha(mp)
                renders[str(cam)]=sha(img)
            if origin=="reused":
                locked=historical[str(s)]["runs"][label]
                model=locked["models"][f"{label}/{seed}"]
                require(locked["manifest_sha256"]==sha(run/"manifest.json") and
                        expected==model["checkpoint_sha256"] and maps==model["map_hashes"],
                        f"Historical checkpoint or evaluation differs from the signed release: {dest}")
            result.append(dict(origin=origin,scene=s,arm=arm,archived_label=label,group=group,seed=seed,
                 folder=dest.relative_to(root).as_posix(),training_input=source.relative_to(root).as_posix(),
                 trajectory_manifest_sha256=sha(run/"manifest.json"),training_sha256=sha(dest/"training.json"),
                 checkpoint_sha256=expected,evaluation_sha256=sha(ev/"metrics.json"),
                 geometry_maps_sha256=maps,renders_sha256=renders))
    require(sum(r["origin"]=="new" for r in result)==78 and sum(r["origin"]=="reused" for r in result)==36,
            "Expected 78 new and 36 historical reconstructions")
    return result


def stream_copy(src,dest=None):
    h=hashlib.sha256()
    size=0
    while block:=src.read(1024*1024):
        if dest is not None:
            dest.write(block)
        h.update(block)
        size+=len(block)
    return {"bytes":size,"sha256":h.hexdigest()}


def verify(path,outer=None):
    if outer:
        require(sha(path)==outer["sha256"] and path.stat().st_size==outer["bytes"],"ZIP fingerprint mismatch")
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)),"Duplicate ZIP paths")
        inventory=json.loads(z.read(INVENTORY))
        members=inventory["members"]
        require(set(names)==set(members)|{INVENTORY},"Inventory and members disagree")
        for name,expected in members.items():
            parts=PurePosixPath(name)
            require(not parts.is_absolute() and ".." not in parts.parts and "\\" not in name and ":" not in name,
                    f"Invalid extraction path {name}")
            with z.open(name) as f:
                require(stream_copy(f)==expected,f"Archive member failed SHA-256 or byte-count check: {name}")
        counts=inventory["models"]
        require(counts=={"new":78,"reused":36},"Incomplete trajectory population")
        return dict(entries=len(names),bytes=path.stat().st_size,sha256=sha(path),models=counts,
                    indexed_members=len(members),inventory_sha256=hashlib.sha256(z.read(INVENTORY)).hexdigest())


def headroom(folder,required):
    free=shutil.disk_usage(folder).free
    require(free>=required,f"Need {required:,} bytes of temporary disk; {free:,} available in {folder}")
    return free


def build(root):
    out=root/"outputs/shadow_cap"
    for name in ("report.md","reproduce.md","geometry_report.md","cap_surface_results.md",
                 "geometry_audit.json","cap_surface_trainer_audit.json","independent_check.json",
                 "replication_summary.json","replication_audit.json","cap_input_audit.json","input_effects.md",
                 "input_relocation_replay.json"):
        require((out/name).is_file(),f"Missing final evidence {name}")
    decision=read(out/"geometry_verdict.json")
    require((decision["reconstructions"],decision["newly_trained"],decision["archived_full"])==(72,54,18),
            "Primary geometry audit incomplete")
    ff=input_files(root)
    population=add_models(root,ff)
    index=out/"trajectory_inventory.json"
    save(index,{"new":78,"reused":36,"trajectories":population})
    ff.add(index)
    total=sum(p.stat().st_size for p in ff.paths.values())
    free=headroom(out,int(total*1.02)+16*1024**2)
    print(f"Packaging {len(ff.paths):,} files, {total:,} input bytes, {free:,} bytes free",flush=True)
    with NamedTemporaryFile(dir=out,suffix=".partial",delete=False) as handle:
        part=Path(handle.name)
    try:
        members={}
        with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name,p in sorted(ff.paths.items()):
                st=p.stat()
                info=zipfile.ZipInfo(name)
                info.compress_type=(zipfile.ZIP_STORED if p.suffix.lower() in (".png",".jpg",".jpeg",".npz",".zip",".pt")
                                    else zipfile.ZIP_DEFLATED)
                info._compresslevel=1
                with p.open("rb") as f,z.open(info,"w",force_zip64=True) as dst:
                    members[name]=stream_copy(f,dst)
                require(members[name]["bytes"]==st.st_size and st.st_mtime_ns==p.stat().st_mtime_ns,
                        f"Source changed during collection: {p}")
            payload={"format_version":1,"models":{"new":78,"reused":36},"members":members}
            z.writestr(zipfile.ZipInfo(INVENTORY),json.dumps(payload,indent=2).encode("utf-8"))
        result=verify(part)
        path=out/NAME
        part.replace(path)
        save(out/"release.json",{NAME:result})
        return result
    finally:
        part.unlink(missing_ok=True)


def run(root,script,*args):
    env=os.environ.copy()
    env.update(MKL_THREADING_LAYER="SEQUENTIAL",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,str(root/"scripts"/script),str(root),*args],cwd=root,check=True,env=env)


def test_inputs(root):
    ff=input_files(root)
    with TemporaryDirectory(dir=root/"work",prefix="cap-relocation-") as tmp:
        stage=Path(tmp)
        for name,p in ff.paths.items():
            # Outputs under test are generated in isolation. Read-only inputs share their cached file contents.
            if name.startswith(("work/shadow-cap-exports/","outputs/shadow_cap/")):
                continue
            dest=stage/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.link(p,dest)
        (stage/"outputs/shadow_cap").mkdir(parents=True)
        run(stage,"shadow_cap_inputs.py")
        run(stage,"shadow_cap_photo.py")
        expected=["outputs/shadow_cap/"+n for n in ("input_effects_by_camera.csv","input_effects_by_scene.csv",
                  "input_effects_summary.csv","input_effects.md","cap_input_audit.json")]
        for s in SCENES:
            expected.append(f"work/shadow-cap-exports/scan{s}/manifest.json")
        for name in expected:
            require(sha(stage/name)==sha(root/name),f"Relocated input replay changed {name}")
        return dict(relocated=True,cpu=True,scenes=6,exported_images=144,
                    reproduced={n:sha(stage/n) for n in expected})


def replay(root):
    """Recalculate scores on a separately extracted copy; retain original artifact hashes for comparison."""
    out=root/"outputs/shadow_cap"
    baselines={p.name:sha(p) for p in out.glob("*.csv")}
    require(bool(baselines),"No archived score tables to compare")
    old_masks={name:sha(out/name) for name in ("cap_surface_masks.npz","cap_surface_manifest.json")}
    decisions={name:sha(out/name) for name in ("geometry_verdict.json","independent_check.json","replication_summary.json")}
    run(root,"shadow_cap_inputs.py")
    run(root,"shadow_cap_photo.py")
    run(root,"cap_surface.py","freeze")
    require(all(sha(out/name)==v for name,v in old_masks.items()),"Reconstructed surface support differs")
    run(root,"cap_score.py")
    run(root,"cap_independent_check.py","--crosscheck")
    check=read(out/"independent_check.json")["crosscheck"]
    require(check["fresh_tests_match"] and check["all_24_scene_arm_support_MAEs_match"],
            "Independent map-level headline check failed")
    run(root,"cap_surface.py","score")
    run(root,"cap_replication.py")
    after={name:sha(out/name) for name in baselines}
    require(after==baselines,"A replayed score table differs from the archived evidence")
    require(all(sha(out/name)==v for name,v in decisions.items()),"A replayed verdict or replication summary differs")
    return dict(byte_identical_score_tables=len(baselines),hashes=after,reproduced_support=old_masks,
                reproduced_verdicts=decisions,independent_primary_check=check)


def verify_extracted(root):
    out=root/"outputs/shadow_cap"
    path=out/NAME
    release=read(out/"release.json")[NAME]
    checked=verify(path,release)
    with zipfile.ZipFile(path) as z,TemporaryDirectory(dir=root/"work",prefix="cap-zip-replay-") as tmp:
        stage=Path(tmp)
        headroom(stage,sum(i.file_size for i in z.infolist())+256*1024**2)
        z.extractall(stage)
        run(stage,"cap_package.py","replay")
        receipt=read(stage/"outputs/shadow_cap/release_replay.json")
    receipt.update(archive_sha256=checked["sha256"],archive_bytes=checked["bytes"],
                   extracted_from_verified_zip=True,all_payloads_sha256_checked=True)
    save(out/"release_replay.json",receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=["preflight","test-inputs","build","verify","replay","verify-extracted"])
    a=p.parse_args()
    root=a.root.resolve()
    out=root/"outputs/shadow_cap"
    if a.action=="build":
        result=build(root)
    elif a.action=="verify":
        result=verify(out/NAME,read(out/"release.json")[NAME])
    elif a.action=="test-inputs":
        result=test_inputs(root)
        save(out/"input_relocation_replay.json",result)
    elif a.action=="replay":
        result=replay(root)
        save(out/"release_replay.json",result)
    elif a.action=="verify-extracted":
        result=verify_extracted(root)
    else:
        ff=input_files(root)
        result=dict(static_files=len(ff.paths),static_input_bytes=sum(p.stat().st_size for p in ff.paths.values()),
                    free_bytes=shutil.disk_usage(root).free,new_trajectories=78,historical_trajectories=36)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
