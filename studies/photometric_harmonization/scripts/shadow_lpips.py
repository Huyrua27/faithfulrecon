"""Score four matched frozen input methods using the project's CPU LPIPS VGG evaluator."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from time import sleep

import psutil


ARMS=("raw","current","direct_one","direct_two")
SCENES=(105,106,110,114,118,122)


def available_memory():
    physical=psutil.virtual_memory().available
    if sys.platform!="win32":
        return physical,physical+psutil.swap_memory().free
    class MemoryState(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[
            (name,ctypes.c_uint64) for name in ("total_phys","available_phys","total_commit",
             "available_commit","total_virtual","available_virtual","available_extended")]
    state=MemoryState()
    state.length=ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise ctypes.WinError()
    return physical,state.available_commit


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def table(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(root):
    work=root/"work"
    out=root/"outputs/shadow_brightening/model"
    fit=json.loads((out/"training.json").read_text())
    for s in SCENES:
        audit=json.loads((out/f"photo_audit_{s}.json").read_text())
        assert sha(work/f"shadow-exports/scan{s}/manifest.json")==audit["exports_sha256"]
    # Full torchvision VGG initialization transiently loads classifier parameters as well as features.
    # Defer that peak while per-scene preparation or concurrent reconstruction occupies host RAM.
    physical,commit=available_memory()
    while physical<2.5*1024**3 or commit<3*1024**3:
        sleep(20)
        physical,commit=available_memory()
    sys.path[:0]=[str(root/"outputs/research"),str(work/"vendor")]
    os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
    from perceptual_metrics import evaluate
    cfg=json.loads((root/"outputs/research/pilot_12_views.json").read_text())
    cfg.update(schedule={"mixed":None},exposure_mode="physical lighting")
    with TemporaryDirectory(dir=work,prefix="shadow-lpips-") as tmp:
        stage=Path(tmp)
        (stage/"run.json").write_text(json.dumps({"config":cfg}))
        for s in SCENES:
            source=work/f"shadow-exports/scan{s}"
            manifest=json.loads((source/"manifest.json").read_text())
            for arm in ARMS:
                folder=stage/f"scan{s}/mixed/{arm}"
                folder.mkdir(parents=True)
                for cam in manifest["cameras"]:
                    name=f"{cam:03}.png"
                    src=source/arm/"predicted"/name
                    assert sha(src)==manifest["images"][arm][name]
                    os.link(src,folder/name)
        rows,info=evaluate([stage],work/"data","cpu")
    assert len(rows)==len(ARMS)*len(SCENES)*12
    for row in rows:
        row.pop("run")
        if row["image_kind"]=="same_pose_anchor":
            assert row["lpips"]==0.
    table(out/"lpips_by_camera.csv",rows)
    scenes=[]
    for s in SCENES:
        for arm in ARMS:
            values=[r["lpips"] for r in rows if r["scene"]==s and r["method"]==arm and r["image_kind"]=="same_pose_nonanchor"]
            assert len(values)==11
            scenes.append(dict(scene=s,arm=arm,nonanchor_views=len(values),mean_lpips_vgg=statistics.mean(values)))
    table(out/"lpips_by_scene.csv",scenes)
    (out/"lpips_audit.json").write_text(json.dumps(dict(source_sha256=sha(Path(__file__)),
        evaluator_sha256=sha(root/"outputs/research/perceptual_metrics.py"),model_protocol_sha256=fit["protocol_sha256"],
        available_ram_bytes_before_import=physical,available_commit_bytes_before_import=commit,
        weights_and_runtime=info,nonanchor_rows=264),indent=2))
    print({arm:statistics.mean(r["mean_lpips_vgg"] for r in scenes if r["arm"]==arm) for arm in ARMS},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
