"""Prepare one fresh DTU survey scene with the frozen extension recipe and no geometry training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def prepare(root, scene, report=None):
    work = root / "work"
    research = root / "outputs/research"
    report = report or root / "outputs/scene_expansion"
    sources = Path(__file__).resolve().parent
    tag = f"scan{scene}"
    stage = json.loads((report / f"stage_{scene}.json").read_text())
    assert stage["comparison_scene_ids"] == [scene] and stage["final_scene_files_fetched"] == 0
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
        os.environ[key] = "1"
    os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, (work / "vendor", work / "chroma-vendor")))
    cfg = json.loads((research / "pilot_12_views.json").read_text())
    cfg["scenes"] = [scene]
    config = report / f"config_{tag}.json"
    config.write_text(json.dumps(cfg, indent=2))
    inputs = work / f"extension-input-{scene}"
    if not (inputs / tag / "E3/manifest.json").is_file():
        with tempfile.TemporaryDirectory(prefix=f"pilot-{scene}-", dir=work) as tmp:
            new = Path(tmp) / "run"
            subprocess.run([sys.executable, research / "pilot.py", "--config", config, "--data", work / "data",
                            "--cache", work / "matches", "--repo", work / "gaussian-splatting", "--jobs",
                            work / "jobs", "--output", new, "--photos-only", "--cases", "E3"], check=True)
            new.rename(inputs)
    base = work / "extension-base" / tag
    if not (base / "exports.json").is_file():
        subprocess.run([sys.executable, sources / "gate_baselines.py", root, inputs / tag, base], check=True)
    print(f"Ready: {base / 'mixed_raw'}", flush=True)
    sys.path[:0] = [str(research), str(work / "vendor")]
    from field_observations import main as observations
    from matching import FrozenMatcher
    from selective_inputs import prepare as selective_inputs

    class CachedMatcher(FrozenMatcher):
        def __init__(self, metadata):
            self.metadata = metadata

        def direction(self, source, target):
            raise ValueError("Frozen mixed-light matches must be present from the pilot stage")

    metadata = json.loads((inputs / "run.json").read_text())["matcher"]
    observations(root, [scene], ["mixed"], work / "data", matcher=CachedMatcher(metadata))
    selective_inputs(root, scene, "mixed", work / "data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scene", type=int, choices=(37, 40, 55, 65, 69, 97, 105, 106, 110, 114, 118, 122))
    parser.add_argument("--report", type=Path, help="Directory containing the acquisition manifest and per-scene config")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.scene,args.report)
