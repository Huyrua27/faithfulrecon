"""Package replay inputs, decisions and manifests alongside the prototype weights."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

from replicate_training_seeds import sha256


def main(root):
    out = root/"outputs/teammate_extension"
    work = root/"work"
    source = Path(__file__).parent
    filenames = ("stage_scene_split", "extend_scenes", "gate_baselines", "local_prior_control", "oracle_grid",
        "chroma_comparator", "geometry_trajectories", "replicate_training_seeds", "field_observations",
        "field_predictor", "evaluate_field", "survey_teammate", "rescore_teammate", "extension_results",
        "plot_extension", "support_regions", "summarize_gate", "verify_field", "archive_extension")
    files = {f"scripts/{n}.py":source/f"{n}.py" for n in filenames}
    for p in sorted((root/"outputs/research").glob("*.py")):
        files["outputs/research/"+p.name] = p
    for name in ("pilot_12_views.json", "requirements.txt", "METHODS.md", "README.md"):
        files["outputs/research/"+name] = root/"outputs/research"/name
    for name in ("by_seed.csv","future_scene_split.json","audit.json","decision_report.md","reproduce.md",
                 "protocol.md","decision.json","implementation_checks.json","free_space_sweep.json"):
        path = root/"outputs/network_decision"/name
        files[path.relative_to(root).as_posix()] = path
    for scene in (63, 83):
        tag = f"scan{scene}"
        directory = work/f"extension-input-{scene}"/tag
        paths = [directory/n for n in ("E3/manifest.json", "E3/matches.json", "E3/photometry.json",
            "references/reference_metrics.json", "references/fixed_reference.npz", "shared_initialization_xyz_m.npy")]
        paths += [work/k/tag/f for k,f in (("prior-control-inputs","fit.json"), ("oracle-grid","fit.json"),
            ("extension-base","photos.json"), ("chroma-exports","metrics.json"))]
        for family in ("extension-runs","extension-network"):
            run = work/f"{family}-{scene}"
            paths += [run/"manifest.json", run/"complete.json"]
            for pattern in ("seed_*/*/training.json", "seed_*/*/evaluation_6000/metrics.json"):
                paths += list(run.glob(pattern))
        paths += list((work/"field-observations"/tag).glob("*/manifest.json"))
        for p in paths:
            files[p.relative_to(root).as_posix()] = p
    for p in sorted((work/"field-observations").glob("scan*/*/manifest.json")):
        files[p.relative_to(root).as_posix()] = p
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix not in (".zip", ".tmp"):
            files[p.relative_to(root).as_posix()] = p
    dest = out/"reproduction.zip"
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        hashes = {}
        for name, path in sorted(files.items()):
            archive.write(path, name)
            hashes[name] = sha256(path)
        archive.writestr("sha256.json", json.dumps(hashes, indent=2))
    with ZipFile(temp) as archive:
        assert archive.testzip() is None
    temp.replace(dest)
    print(len(files), dest.stat().st_size, sha256(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
