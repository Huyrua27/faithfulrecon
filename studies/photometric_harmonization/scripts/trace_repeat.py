"""Trace exact reruns of an unchanged upstream training call without altering tensor values."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def main():
    from replicate_training_seeds import launch_upstream
    import torch

    root, out = map(Path, sys.argv[1:])
    repo = root/"work/gaussian-splatting"
    sys.path[:0] = [str(repo),str(root/"work/vendor")]
    import gaussian_renderer
    source = json.loads((root/"work/long-scan1/seed_0/canonical/training.json").read_text())["command"]
    flags = source[source.index("-s"):]
    flags[flags.index("-m")+1] = str(out/"model")
    out.mkdir(parents=True)
    original = gaussian_renderer.render
    cam_names, samples = [], []

    def digest(tensor):
        return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def trace(camera, model, *args, **kwargs):
        cam_names.append(camera.image_name)
        iteration = len(cam_names)
        if iteration in (1,2,10,349,400,401,501,1101,1151,1500,3000,6000):
            samples.append(dict(iteration=iteration, count=len(model._xyz), xyz=digest(model._xyz),
                                dc=digest(model._features_dc),opacity=digest(model._opacity),
                                cuda_rng=digest(torch.cuda.get_rng_state())))
        return original(camera,model,*args,**kwargs)

    gaussian_renderer.render = trace
    try:
        launch_upstream(0,repo/"train.py",flags)
    finally:
        (out/"trace.json").write_text(json.dumps(dict(camera_sequence=cam_names, samples=samples,flags=flags)))


if __name__ == "__main__":
    main()
