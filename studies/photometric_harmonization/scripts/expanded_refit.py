"""Refit the locked correction networks in a separate directory and compare exported weights."""

import argparse
import importlib
from pathlib import Path
import shutil

import torch

from replicate_training_seeds import sha256


def main(root, family, replay):
    module = importlib.import_module(family)
    fitted = root / "outputs" / family
    if replay.resolve() == fitted.resolve():
        raise ValueError("Choose a new replay directory distinct from the original weights.")
    replay.mkdir(parents=True, exist_ok=True)
    protocol = replay / "protocol.md"
    if not protocol.exists():
        shutil.copyfile(fitted / "protocol.md", protocol)
    assert sha256(protocol) == sha256(fitted / "protocol.md")
    if not (replay / "training.json").is_file():
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        module.train(root, replay)
    for name in [*(f"{arm}.pt" for arm in module.ARMS), "validation.csv"]:
        if sha256(replay / name) != sha256(fitted / name):
            raise ValueError(f"Replay differed on {name}")
        print(name, sha256(replay / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=("tone_residual", "tone_guides"))
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    main(args.root.resolve(), args.family, args.replay.resolve())
