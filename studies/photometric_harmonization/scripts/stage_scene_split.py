"""Stage only named DTU members for a prospective train/validation split; seal the final scene."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import sleep
import zipfile
import zlib


COMPARISON_SCENES = (37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)


def main(root,out,train,comparison=None):
    from replicate_training_seeds import sha256,write_json
    sys.path.insert(0,str(root/"work/vendor"))
    from remotezip import RemoteZip
    from PIL import Image
    import numpy as np
    from scipy.io import loadmat
    from plyfile import PlyData
    val=24 if comparison is None else comparison
    if comparison is not None and (train or val not in COMPARISON_SCENES):
        raise ValueError("Each comparison scene must be staged separately.")
    if comparison is None and (not train or len(set(train))!=len(train) or set(train)&{1,6,15,val}):
        raise ValueError("Training objects must be unique and disjoint from development, validation and test.")
    train_cameras=[7,8,10,13,15,18,22,23,26,27,32,34]
    heldout=[12,19,28]
    base="https://roboimagedata2.compute.dtu.dk/data/MVS/"
    prefix="SampleSet/MVS Data/"
    groups={"Rectified.zip":[],"Points.zip":[f"Points/stl/stl{val:03}_total.ply"],
            "SampleSet.zip":[f"ObsMask/ObsMask{val}_10.mat"]+
            [f"Calibration/cal18/pos_{i:03}.txt" for i in train_cameras+heldout]}
    for scene in train+[val]:
        for view in train_cameras+(heldout if scene==val else []):
            for light in ([0,3,6] if view in train_cameras else [3]):
                groups["Rectified.zip"].append(f"Rectified/scan{scene}/rect_{view:03}_{light}_r5000.png")
    destination=root/("work/prototype-data" if comparison is None else "work/data")
    destination.mkdir(exist_ok=True)
    def download(item):
        archive,files=item
        remaining=list(files)
        for attempt in range(3):
            try:
                with RemoteZip(base+archive,initial_buffer_size=8388608 if archive=="Rectified.zip" else 65536,
                               timeout=45,headers={"Accept-Encoding":"identity"}) as z:
                    for name in list(remaining):
                        member=(prefix if archive=="SampleSet.zip" else "")+name
                        meta=z.getinfo(member)
                        path=destination/name
                        path.parent.mkdir(parents=True,exist_ok=True)
                        if path.is_file() and path.stat().st_size==meta.file_size and zlib.crc32(path.read_bytes())==meta.CRC:
                            remaining.remove(name)
                            continue
                        # A new extraction verifies the ZIP member CRC at end of stream.
                        tmp=path.with_suffix(path.suffix+".part")
                        with z.open(meta) as src,tmp.open("wb") as dst:
                            shutil.copyfileobj(src,dst)
                        if tmp.stat().st_size!=meta.file_size:
                            raise IOError(f"Wrong extracted length: {member}")
                        tmp.replace(path)
                        remaining.remove(name)
                return
            except (OSError,zipfile.BadZipFile,EOFError):
                if attempt==2:
                    raise
                sleep(2)
    batches=[]
    for archive,files in groups.items():
        n=4 if archive=="Rectified.zip" else 1
        batches.extend((archive,files[k::n]) for k in range(n))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download,batches))
    hashes={}
    for archive,files in groups.items():
        for name in files:
            p=destination/name
            if p.suffix==".png":
                with Image.open(p) as im:
                    im.load()
                    assert im.size==(1600,1200) and im.mode=="RGB"
            hashes[name]=sha256(p)
    dims={i:np.loadtxt(destination/f"Calibration/cal18/pos_{i:03}.txt").shape for i in train_cameras+heldout}
    assert all(x==(3,4) for x in dims.values())
    scan=PlyData.read(destination/groups["Points.zip"][0])["vertex"]
    mask=loadmat(destination/f"ObsMask/ObsMask{val}_10.mat")["ObsMask"]
    role={"validation_scene_ids":[val]} if comparison is None else {"comparison_scene_ids":[val]}
    write_json(out,dict(training_scene_ids=train,**role,prior_development_scene_ids=[1,6],
               reserved_final_scene_ids=[15],final_scene_files_fetched=0,training_camera_ids=train_cameras,
               geometry_only_heldout_camera_ids=heldout,training_image_light_ids=[0,3,6],
               official_archives={a:base+a for a in groups},sha256=hashes,validation_scan_points=len(scan),
               mask_shape=list(mask.shape),png_count=len(groups["Rectified.zip"]),source_sha256=sha256(Path(__file__))))
    print(f"Validated {len(hashes)} members, including {len(groups['Rectified.zip'])} images.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--training",nargs="+",type=int,default=[])
    parser.add_argument("--comparison",type=int,choices=COMPARISON_SCENES)
    args=parser.parse_args()
    main(args.root,args.output,args.training,args.comparison)
