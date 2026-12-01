"""Assemble the prepared dataset and independently repeat the frozen training recipe."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import torch

from field_predictor import digest


def reproduce(root):
    out = root / "outputs/selective_model"
    replay = root / "work/selective-replay"
    replay.mkdir(exist_ok=True)
    files = [root / "outputs/teammate_extension/prototype/checkpoint.pt", out / "protocol.md"]
    for manifest in sorted((root / "work/field-observations").glob("scan*/*/manifest.json")):
        rel = manifest.parent.relative_to(root / "work/field-observations")
        extra = root / "work/selective-inputs" / rel
        files.extend(
            [
                manifest,
                manifest.with_name("inputs.npz"),
                manifest.with_name("targets.npz"),
                extra / "inputs.npz",
                extra / "provenance.json",
            ]
        )
    assert len(files) == 2 + 5 * 26
    archive = out / "prepared_data.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in files:
            z.write(f, f.relative_to(root))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(replay)
    src = replay / "scripts"
    src.mkdir(exist_ok=True)
    for name in ("field_predictor.py", "selective_data.py", "selective_model.py", "selective_inputs.py"):
        shutil.copy2(out / "training_source" / name, src / name)
    subprocess.run([sys.executable, str(src / "selective_model.py"), "train", str(replay)], check=True)
    eq = {}
    dest = replay / "outputs/selective_model"
    for arm in ("constant", "selective", "no_neighbors"):
        a, b = [torch.load(p / f"{arm}.pt", weights_only=True, map_location="cpu") for p in (out, dest)]
        assert a["step"] == b["step"] and a["raw_fallback"] == b["raw_fallback"]
        eq[arm] = dict(
            selected_step=a["step"],
            max_abs_tensor_difference=max(
                (v - b["state"][k]).abs().max().item() for k, v in a["state"].items()
            ),
        )
    histories = []
    for p in (out, dest):
        with (p / "validation.csv").open() as f:
            histories.append(list(csv.DictReader(f)))
    result = dict(
        arms=eq,
        validation_byte_identical=digest(out / "validation.csv") == digest(dest / "validation.csv"),
        validation_max_score_difference=max(
            abs(float(a["score"]) - float(b["score"])) for a, b in zip(*histories)
        ),
        dataset_sha256=digest(archive),
    )
    (out / "training_replay.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    reproduce(p.parse_args().root)
