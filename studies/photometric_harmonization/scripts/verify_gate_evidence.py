"""Verify every trajectory checkpoint, held-out reference and training export, and archive provenance."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from replicate_training_seeds import sha256


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main(root, out):
    work=root/"work"
    evidence={}
    paths=set()
    technical=[]
    for scene,base in ((1,"nested-pilot"),(6,"separate-subset")):
        source=work/base/f"scan{scene}"
        ref=source/"references/fixed_reference.npz"
        reference=sha256(ref)
        paths.update([source/"E3/manifest.json",source/"E3/matches.json",source/"E3/photometry.json",
                      source/"shared_initialization_xyz_m.npy",ref,source/"references/reference_metrics.json"])
        cameras=("12","19","28")
        with np.load(ref) as archive:
            fixed={v:archive["scan_"+v] for v in cameras}
        geometry_files={}
        families=["long","comparators","prior","matched-prior"]
        if (work/f"partition-scan{scene}").exists():
            families.append("partition")
        for family in families:
            folder=work/f"{family}-scan{scene}"
            m=read(folder/"manifest.json")
            assert m["fixed_reference_sha256"]==reference
            paths.update([folder/"manifest.json",folder/"complete.json"])
            for arm,export in m["inputs"].items():
                checks=m["input_hashes"][arm]
                for file,h in checks.items():
                    assert sha256(Path(export)/file)==h,(arm,file)
                    if file.startswith("sparse/"):
                        assert geometry_files.setdefault(file,h)==h,(scene,arm,file)
                for seed in m["seeds"]:
                    run=folder/f"seed_{seed}"/arm
                    train=read(run/"training.json")
                    paths.update([run/"training.json",run/"train.log"])
                    hashes=[]
                    for step in m["steps"]:
                        dest=run/f"evaluation_{step}"
                        result=read(dest/"metrics.json")
                        checkpoint=run/f"model/point_cloud/iteration_{step}/point_cloud.ply"
                        assert sha256(checkpoint)==result["checkpoint_sha256"]==train["checkpoints"][str(step)]
                        assert (result["seed"],result["scene"],result["arm"],result["step"])==(seed,scene,arm,step)
                        paths.add(dest/"metrics.json")
                        for v in cameras:
                            geom=dest/f"geometry_{int(v):03d}.npz"
                            with np.load(geom) as arr:
                                np.testing.assert_equal(arr["scan"],fixed[v])
                                for mm in (.01,.02,.04):
                                    field=arr[f"premature_{mm}"]
                                    assert np.array_equal(np.isfinite(field),np.isfinite(fixed[v]))
                                    assert abs(np.nanmean(field)-result["views"][v]["free_space"][str(mm)]["mean"])<1e-7
                            hashes.append((geom.relative_to(work).as_posix(),sha256(geom)))
                    evidence[f"{folder.name}/{seed}/{arm}"]=dict(checkpoints=train["checkpoints"],map_hashes=hashes)
        paths.update([work/f"gate-inputs/scan{scene}/photos.json",work/f"sparse-min4/scan{scene}/photos.json",
                      work/f"oracle-grid/scan{scene}/fit.json",work/f"chroma-exports/scan{scene}/metrics.json",
                      work/f"prior-control-inputs/scan{scene}/fit.json",work/f"light-partition/scan{scene}/stats.json",
                      work/f"oracle-grid-weak/scan{scene}/fit.json"])
        for case,tag in (("clean","clean"),("E1","attenuated")):
            paths.update([work/f"gate-controls/{tag}_scan{scene}/photos.json",
                          work/f"chroma-controls-{case}/scan{scene}/metrics.json"])
    traces=[]
    for name in ("a","b"):
        run=work/f"tech-repeat/{name}"
        paths.update([run/"trace.json",work/f"tech-repeat-{name}.log"])
        traces.append(read(run/"trace.json"))
        for step in (1500,3000,6000):
            p=run/f"evaluation_{step}/metrics.json"
            result=read(p)
            assert result["checkpoint_sha256"]==sha256(run/f"model/point_cloud/iteration_{step}/point_cloud.ply")
            paths.add(p)
            technical.append(dict(repeat=name,step=step,gaussians=result["gaussians"],
                                  depth_mae_mm=mean(x["scan_depth"]["mae_m"]*1000 for x in result["views"].values()),
                                  opacity20=mean(x["free_space"]["0.02"]["mean"] for x in result["views"].values())))
    trace_checks=dict(camera_sequence_equal=traces[0]["camera_sequence"]==traces[1]["camera_sequence"],
                      initial_xyz_equal=traces[0]["samples"][0]["xyz"]==traces[1]["samples"][0]["xyz"],
                      initial_dc_and_opacity_equal=all(traces[0]["samples"][0][k]==traces[1]["samples"][0][k] for k in ("dc","opacity")),
                      sampled_cuda_rng_equal=all(a["cuda_rng"]==b["cuda_rng"] for a,b in zip(traces[0]["samples"],traces[1]["samples"],strict=True)),
                      first_observed_xyz_difference=next(a["iteration"] for a,b in zip(traces[0]["samples"],traces[1]["samples"]) if a["xyz"]!=b["xyz"]))
    summary=dict(primary_reconstructions=len(evidence),primary_checkpoints=sum(len(x["checkpoints"]) for x in evidence.values()),
                 primary_heldout_maps=sum(len(x["map_hashes"]) for x in evidence.values()),technical_reconstructions=2,
                 fixed_masks_verified=True,camera_and_init_hashes_match_across_families=True,
                 all_checkpoint_and_input_hashes_verified=True,technical_trace=trace_checks,technical_metrics=technical)
    (out/"audit.json").write_text(json.dumps(summary,indent=2))
    with ZipFile(out/"reproduction_evidence.zip","w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(paths):
            archive.write(p,"work/"+p.relative_to(work).as_posix())
        for p in sorted((out/"source").glob("*")):
            if p.is_file():
                archive.write(p,"source/"+p.name)
        archive.writestr("geometry_checksums.json",json.dumps(evidence,indent=2))
        for name in ("protocol.md","scan6_subset.json","audit.json","implementation_checks.json","future_scene_split.json",
                     "free_space_sweep.json","exposure_bias_control.json","training_match_support.json","decision.json",
                     "photometric_controls.csv","by_seed.csv","heldout_views.csv","by_scene.csv","paired_comparisons.csv"):
            archive.write(out/name,name)
    with ZipFile(out/"reproduction_evidence.zip") as archive:
        assert archive.testzip() is None
    print(json.dumps(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.root,args.output)
