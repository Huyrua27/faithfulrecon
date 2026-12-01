"""Create verified experiment evidence and reusable GC-ILA checkpoint archives."""
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED,ZipFile
from replicate_training_seeds import sha256
from run_gc_ila import ARMS


def write_archive(path,files):
    import hashlib
    temp=path.with_suffix(".tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=4) as z:
        manifest={}
        for name,source in sorted(files.items()):
            z.write(source,name)
            manifest[name]=sha256(source)
        z.writestr("sha256.json",json.dumps(manifest,indent=2))
    with ZipFile(temp) as z:
        for name,h in manifest.items():
            with z.open(name) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=h:
                    raise ValueError(f"Archive hash mismatch for {name}")
    temp.replace(path)
    return dict(entries=len(manifest),bytes=path.stat().st_size,sha256=sha256(path))


def main(root):
    out=root/"outputs/gc_ila"
    scripts=Path(__file__).parent
    evidence={}
    artifacts={}
    for p in out.iterdir():
        if p.is_file() and p.suffix not in (".zip",".tmp") and p.name!="release.json":
            evidence[p.relative_to(root).as_posix()]=p
    for name in ("gc_ila","run_gc_ila","validate_gc_ila","score_gc_ila","diagnose_gc_ila","plot_gc_ila",
                 "archive_gc_ila","summarize_gate","rescore_teammate","replicate_training_seeds"):
        evidence[f"scripts/{name}.py"]=scripts/(name+".py")
    for s in (63,83):
        run=root/f"work/gc-ila-scan{s}"
        for n in ("masks.npz","registration.json","manifest.json","complete.json"):
            p=run/n;evidence[p.relative_to(root).as_posix()]=p
        for region in ("extension-runs","extension-network"):
            p=root/f"work/{region}-{s}/manifest.json"
            evidence[p.relative_to(root).as_posix()]=p
        for arm in ARMS:
            for seed in (0,1,2):
                job=run/f"seed_{seed}"/arm
                for n in ("training.json","train.log","model/alignment.json","evaluation_6000/metrics.json"):
                    p=job/n;evidence[p.relative_to(root).as_posix()]=p
                for p in ([job/"model/point_cloud/iteration_6000/point_cloud.ply",job/"model/alignment.json",
                           job/"model/cameras.json",job/"model/cfg_args",job/"evaluation_6000/metrics.json"]
                          +sorted((job/"evaluation_6000").glob("geometry_*.npz"))):
                    artifacts[p.relative_to(root).as_posix()]=p
    for n in ("reproduce.md","camera_registration.json","geometry_audit.json","drive_sources.json"):
        p=root/"outputs/teammate_extension"/n
        evidence[p.relative_to(root).as_posix()]=p
    release={name:write_archive(out/name,files) for name,files in
             (("reproduction.zip",evidence),("reconstructions.zip",artifacts))}
    (out/"release.json").write_text(json.dumps(release,indent=2))
    print(release)


if __name__=="__main__":
    main(Path(sys.argv[1]))
