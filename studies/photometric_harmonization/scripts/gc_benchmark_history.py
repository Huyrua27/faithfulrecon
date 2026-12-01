"""Reproduce the historical teammate context on the six benchmark objects."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

SCENES = (105, 106, 110, 114, 118, 122)
METRICS = ("wfloat_01", "chamfer", "fscore_010", "psnr")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def main(root):
    out = root / "outputs/gc_benchmark"
    sources = json.loads((out / "historical_source_hashes.json").read_text())
    for name, expected in sources.items():
        with (root / name).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected, name

    archive = root / "work/teammate-scout/results"
    v3 = table(archive / "v3/v3_final.csv")
    v5 = table(archive / "v5/v5_final.csv")
    scan_names = {f"scan{s}" for s in SCENES}
    gc_v3 = [r for r in v3 if (r["tags"], r["appearance"]) == ("_std_gc_sat", "gc_log")]
    assert len(gc_v3) == 90 and sum(r["scan"] in scan_names for r in gc_v3) == 36
    matched_v5 = [r for r in v5 if r["scan"] in scan_names]
    assert len(matched_v5) == 60 and all(r["tags"] == "_std_van" for r in matched_v5)
    gc_v5 = [r for r in v5 if r["tags"] in ("_std_gc", "_std_gccags")]
    assert {r["scan"] for r in gc_v5} == {"scan63", "scan83"} and {r["seed"] for r in gc_v5} == {"0"}

    expected = {(int(r["scene"]), r["method"]): r for r in table(out / "teammate_v3_context.csv")}
    assert len(expected) == len(SCENES) * 2
    for tag, appearance, method in (("_std", "none", "vanilla"), ("_std_gc_sat", "gc_log", "GC-ILA")):
        estimates = {metric: [] for metric in METRICS}
        for scene in SCENES:
            selected = [
                r
                for r in v3
                if r["tags"] == tag
                and r["appearance"] == appearance
                and r["scan"] == f"scan{scene}"
                and r["level"] in ("none", "strong")
            ]
            runs = {(int(r["seed"]), r["level"]): r for r in selected}
            assert len(selected) == len(runs) == 6 and all(
                r["N"] == "8" and r["renderer"] == "gsplat" for r in selected
            )
            for metric in METRICS:
                effect = mean(
                    float(runs[s, "strong"][metric]) - float(runs[s, "none"][metric]) for s in range(3)
                )
                assert abs(effect - float(expected[scene, method]["delta_" + metric])) < 1e-12
                estimates[metric].append(effect)
        print(method, {metric: median(values) for metric, values in estimates.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
