"""Measure repeatability on the same reference masks as the main experiment."""
import json
from pathlib import Path
import sys

from replicate_training_seeds import load_reference, sha256, write_json


def main(root):
    sys.path[:0] = [str(root/"outputs/research"),str(root/"work/vendor")]
    from backend import Renderer
    from pilot import evaluate
    scene = root/"work/nested-pilot/scan1"
    cfg = json.loads((scene/"E3/manifest.json").read_text())["config"]
    cameras,reference,reference_hash = load_reference(root,scene,cfg,1)
    renderer = Renderer(root/"work/gaussian-splatting")
    for repeat in ("a","b"):
        base=root/"work/tech-repeat"/repeat
        for step in (1500,3000,6000):
            checkpoint=base/f"model/point_cloud/iteration_{step}/point_cloud.ply"
            dest=base/f"evaluation_{step}"
            dest.mkdir(exist_ok=True)
            m=evaluate(renderer,checkpoint,cameras,reference,cfg,dest)
            m.update(scene=1,seed=0,arm="canonical",step=step,repeat=repeat,
                     checkpoint_sha256=sha256(checkpoint),reference_sha256=reference_hash)
            write_json(dest/"metrics.json",m)


if __name__=="__main__":
    main(Path(sys.argv[1]))
