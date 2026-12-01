"""Run the released +1-stop capped correction on the prepared scan 63 example."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from fetch_evidence import DEFAULT_CACHE, fetch, load_assets
from verify_study import STUDY, sha256, verify_file

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
sys.path.insert(0, str(STUDY / "scripts"))

import torch
from PIL import Image
from torch.nn import functional as F

from field_predictor import srgb
from selective_data import Case
from shadow_cap_inputs import WEIGHTS_SHA
from shadow_model import scalar_gains
from tone_residual import ToneHead, base_for, feature_maps, support


ASSET = "study-models-and-arrays.zip"
SAMPLE = "outputs/selective_model/example_inputs.npz"
BASE = "outputs/selective_model/selective.pt"
HEAD = "outputs/shadow_brightening/model/direct_two.pt"


@torch.inference_mode()
def predict(root, inputs, destination):
    case = Case(inputs)
    model, base_weights = base_for(root)
    verify_file(root / HEAD, WEIGHTS_SHA)
    checkpoint = torch.load(root / HEAD, map_location="cpu", weights_only=True)
    verify_file(base_weights, checkpoint["base_sha256"])
    head = ToneHead("tone_residual").eval()
    head.load_state_dict(checkpoint["state"])

    global_scale, local_scale = model(case)
    base = case.render(global_scale, local_scale)[1].clamp(0, 1)
    nodes = head(*feature_maps(case, global_scale, local_scale))
    field = F.interpolate(nodes, size=base.shape[-2:], mode="bilinear", align_corners=True)
    gain, _ = scalar_gains(base, field, support(case), "direct_two")
    capped = gain.clamp(max=2)
    if not torch.isfinite(capped).all() or not torch.isfinite(base).all():
        raise ValueError("Model produced a nonfinite value")
    rgb = (255 * srgb(base * capped)).round().byte()
    if not torch.equal(rgb[case.anchor], case.raw[case.anchor]):
        raise ValueError("The reference photograph changed")

    destination.mkdir()
    for camera, image in zip(case.ids, rgb, strict=True):
        Image.fromarray(image.permute(1, 2, 0).numpy()).save(destination / f"{camera:03d}.png")
    receipt = {
        "physical_cameras": case.ids,
        "reference_camera": case.ids[case.anchor],
        "residual_grid_shape": list(nodes.shape[-2:]),
        "maximum_residual_gain": capped.max().item(),
        "input_sha256": sha256(inputs),
        "first_stage_sha256": checkpoint["base_sha256"],
        "residual_head_sha256": WEIGHTS_SHA,
        "torch_version": str(torch.__version__),
    }
    (destination / "prediction.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, help="Use a previously downloaded model and array ZIP")
    parser.add_argument("--output", type=Path, default=STUDY / "work/capped-example",
                        help="New directory for the corrected PNGs and prediction receipt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new directory: {args.output}")
    records = load_assets(STUDY / "assets-manifest.json")
    record = next(item for item in records if item["name"] == ASSET)
    if args.asset:
        archive = args.asset
        verify_file(archive, record["sha256"], record["size"])
    else:
        archive = fetch(record, DEFAULT_CACHE)

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)
        with ZipFile(archive) as bundle:
            for name in (SAMPLE, BASE, HEAD):
                bundle.extract(name, root)
        result = root / "corrected"
        receipt = predict(root, root / SAMPLE, result)
        result.rename(args.output)
    print(f"Saved {len(receipt['physical_cameras'])} corrected views to {args.output}")
    print(f"Reference camera {receipt['reference_camera']} is byte-identical to the input.")


if __name__ == "__main__":
    main()
