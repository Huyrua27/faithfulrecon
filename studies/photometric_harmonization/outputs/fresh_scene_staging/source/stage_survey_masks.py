"""Fetch the three held-out object masks and the corresponding IDR camera file at a fixed revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


REPO = "turandai/gaussian-surfels-dtu"
REVISION = "70ec15cd824556d17493e1c18e7e6c8b79f3ad94"


def stage(root, scene):
    folder = root / f"work/object-masks/scan{scene}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "mask").mkdir(exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/scan{scene}"
    artifacts = {}
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                      status_forcelist=(429, 500, 502, 503, 504))))
        for name in ("cameras.npz", "mask/011.png", "mask/018.png", "mask/027.png"):
            res = session.get(f"{url}/{name}", timeout=45)
            res.raise_for_status()
            data = res.content
            if name.endswith(".png"):
                with Image.open(io.BytesIO(data)) as im:
                    assert im.size == (1600,1200) and len(np.unique(np.asarray(im.convert("L")) > 127)) == 2
            else:
                with np.load(io.BytesIO(data)) as cameras:
                    for view in (11,18,27):
                        assert cameras[f"world_mat_{view}"].shape == (4,4)
                        assert cameras[f"scale_mat_{view}"].shape == (4,4)
            path = folder / name
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            artifacts[name] = hashlib.sha256(data).hexdigest()
    (folder / "provenance.json").write_text(json.dumps(dict(scene=scene, source_url=url,
                 revision=REVISION, heldout_physical_views=[12,19,28], sha256=artifacts),indent=2))
    print(f"Verified camera and 3 masks for scan {scene}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scenes", type=int, nargs="+", choices=(37,40,55,65,69,97,105,106,110,114,118,122))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(lambda scene: stage(args.root, scene), args.scenes))
