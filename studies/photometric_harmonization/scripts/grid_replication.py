"""Run three fresh seeds using the original frozen raw and target-fitted image exports."""
import argparse
from pathlib import Path
import subprocess
import sys

from replicate_training_seeds import read_json, sha256, write_json

ARMS = ("mixed_raw", "oracle_5", "oracle_10")
SEEDS = (3, 4, 5)
MATCHED = ("settings", "renderer", "source_sha256", "source_manifest_sha256",
           "fixed_reference_sha256", "heldout", "steps", "gpu", "torch", "cuda")


def verify_inputs(root, scene):
    work = root / "work"
    raw_path = work / f"extension-runs-{scene}/manifest.json"
    grid_path = work / f"target-grid-runs-{scene}/manifest.json"
    raw, grid = read_json(raw_path), read_json(grid_path)
    audit = read_json(root / "outputs/target_grid/geometry_audit.json")[str(scene)]
    assert sha256(grid_path) == audit["manifest_sha256"]
    for key in MATCHED:
        assert grid[key] == raw[key], key
    assert grid["seeds"] == raw["seeds"] == [0,1,2]
    inputs, hashes = {}, {}
    for arm in ARMS:
        old = raw if arm=="mixed_raw" else grid
        path = Path(old["inputs"][arm])
        # Resolve the original relative workspace layout when replaying on another host.
        parts = path.parts
        if "work" in parts:
            path = work.joinpath(*parts[parts.index("work")+1:])
        inputs[arm] = str(path)
        hashes[arm] = old["input_hashes"][arm]
        assert len(hashes[arm]) == 15
        for name, h in hashes[arm].items():
            assert sha256(path/name) == h, (scene, arm, name)
            if name.startswith("sparse/") or name=="images/018.png":
                assert h == raw["input_hashes"]["mixed_raw"][name]
    return inputs, hashes, grid


def launch(root, scene):
    inputs, hashes, original = verify_inputs(root,scene)
    work = root/"work"
    out = root/"outputs/grid_replication"
    source = work/f"extension-input-{scene}/scan{scene}"
    assert sha256(source/"references/fixed_reference.npz") == original["fixed_reference_sha256"]
    runner = Path(__file__).with_name("geometry_trajectories.py")
    assert sha256(runner) == original["source_sha256"][runner.name]
    for name,h in original["source_sha256"].items():
        path = runner.with_name(name) if name in ("geometry_trajectories.py","replicate_training_seeds.py") else root/"outputs/research"/name
        assert sha256(path) == h
    spec = work/f"grid-replication-arms-{scene}.json"
    write_json(spec,inputs)
    write_json(out/f"inputs_{scene}.json",dict(scene=scene,seeds=SEEDS,arms=ARMS,input_hashes=hashes,
               protocol_sha256=sha256(out/"protocol.md"),source_sha256=sha256(Path(__file__)),
               original_reference=original["fixed_reference_sha256"]))
    subprocess.run([sys.executable,str(runner),str(root),str(source),str(spec),
                    str(work/f"grid-replication-runs-{scene}"),"--steps","6000","--seeds",*map(str,SEEDS)],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scene",type=int,choices=(63,83))
    a=p.parse_args()
    launch(a.root.resolve(),a.scene)
