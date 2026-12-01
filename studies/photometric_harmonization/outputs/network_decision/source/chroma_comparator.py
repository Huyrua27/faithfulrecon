"""Run the released frozen CHROMA model using the same designated training anchor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose, Resize, ToTensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scenes",type=Path,nargs="+")
    p.add_argument("--case",default="E3",choices=("E3","clean","E1"))
    args = p.parse_args()
    root = args.root
    repo = root/"work/chroma-reference"
    sys.path[:0] = [str(repo),str(root/"outputs/research"),str(root/"work/vendor")]
    from models.BGTR_models.transformers import BGFormer
    from data import DTU,digest
    from pilot import photo_metrics,write_json
    from backend import export_colmap
    source = root/"work/chroma-final.pth"
    model = BGFormer(img_size=(224,224),patch_size=(8,8),embed_dim=384,encoder="dinov1")
    state = torch.load(source,map_location="cpu",weights_only=True)["state_dict"]
    if not all(k.startswith("module.") for k in state):
        raise ValueError("Unexpected CHROMA checkpoint namespace")
    model.load_state_dict({k[7:]:v for k,v in state.items()},strict=True)
    del state
    model.eval().requires_grad_(False).cuda()
    transform = Compose([Resize((224,224)),ToTensor()])
    for scene in args.scenes:
        case = scene/args.case
        cfg = json.loads((case/"manifest.json").read_text())["config"]
        anchor = cfg["anchor"]
        views = [anchor]+sorted(set(cfg["training_views"])-{anchor})
        images = [Image.open(case/"raw"/f"{v:03d}.png").convert("RGB") for v in views]
        low = torch.stack([transform(im) for im in images]).cuda()
        originals = torch.stack([ToTensor()(im) for im in images[1:]]).cuda()
        with torch.inference_mode():
            grids = model(low.unsqueeze(0))["bilateral_grids"]
            corrected = model.apply_coeffs(model.slice(grids,originals),originals)
        if not corrected.isfinite().all():
            raise ValueError("Non-finite CHROMA outputs")
        frames = {anchor: np.asarray(images[0])}
        for v,im in zip(views[1:],corrected,strict=True):
            frames[v] = (im.clamp(0,1)*255+.5).to(torch.uint8).permute(1,2,0).cpu().numpy()
        scene_id = int(scene.name[4:])
        dataset = DTU(root/"work/data",scene_id,cfg["width"])
        canonical,cameras = {},{}
        for v in views:
            canonical[v],cameras[v] = dataset.image(v,cfg["canonical_light"])
        folder = "chroma-exports" if args.case=="E3" else f"chroma-controls-{args.case}"
        dest = root/"work"/folder/scene.name
        dest.mkdir(parents=True)
        export_colmap(dest/"input",frames,cameras,np.load(scene/"shared_initialization_xyz_m.npy"))
        write_json(dest/"metrics.json",dict(revision=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
                   weights_sha256=digest(source),script_sha256=digest(__file__),reference=anchor,
                   view_order=views,paired={i:photo_metrics(im,canonical[i]) for i,im in frames.items()},
                   out_of_range_fraction=float(((corrected<0)|(corrected>1)).any(1).float().mean()),
                   chunk_length=len(views)-1))
        print(f"Verified frozen CHROMA export for {scene.name}",flush=True)


if __name__ == "__main__":
    main()
