"""Export a fixed-checkpoint counterfactual that caps realized linear RGB gain at 2x."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from field_predictor import digest,srgb
from selective_data import Case
from shadow_model import TEST,scalar_gains
from tone_residual import ToneHead,base_for,feature_maps,support


WEIGHTS_SHA="06deea5877887dbc9366fb7089d3b1712903ce6018dd74d091447f462f6ee229"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path,data):
    # The geometry queue treats manifest discovery as its readiness signal.
    partial=path.with_suffix(path.suffix+".partial")
    partial.write_text(json.dumps(data,indent=2),encoding="utf-8")
    partial.replace(path)


def load_png(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


@torch.inference_mode()
def export(root,scene):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU
    old=root/f"work/shadow-exports/scan{scene}"
    dest=root/f"work/shadow-cap-exports/scan{scene}"
    dest.mkdir(parents=True,exist_ok=True)
    archive=root/"outputs/shadow_brightening"
    source=read_json(old/"manifest.json")
    bundle=root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
    assert digest(bundle)==source["input_sha256"]==read_json(bundle.parent/"provenance.json")["input_sha256"]
    cp=archive/"model/direct_two.pt"
    training=read_json(archive/"model/training.json")
    run=next(r for r in training["runs"] if r["arm"]=="direct_two")
    assert digest(cp)==run["sha256"]==WEIGHTS_SHA==source["checks"]["direct_two"]["weights_sha256"]
    for name in ("shadow_model.py",):
        assert digest(Path(__file__).with_name(name))==training["source_sha256"]
    d=Case(bundle)  # Inference accepts only training-view observations.
    assert d.ids==source["cameras"] and d.ids[d.anchor]==source["anchor"]
    model,base_weights=base_for(root)
    assert digest(base_weights)==source["base_sha256"]
    g,l=model(d)
    base=d.render(g,l)[1].clamp(0,1)
    gate=support(d)
    ck=torch.load(cp,weights_only=True,map_location="cpu")
    assert ck["step"]==run["selected"]==400 and ck["base_sha256"]==source["base_sha256"]
    head=ToneHead("tone_residual").eval()
    head.load_state_dict(ck["state"],strict=True)
    nodes=head(*feature_maps(d,g,l))
    with np.load(old/"nodes.npz",allow_pickle=False) as f:
        assert f["ids"].tolist()==d.ids
        np.testing.assert_array_equal(nodes.numpy(),f["direct_two"])
    support_hash=hashlib.sha256(gate.contiguous().numpy().tobytes()).hexdigest()
    old_audit=read_json(archive/"fixed_support_audit.json")[str(scene)]
    assert old_audit["shared_support_sha256"]==support_hash and old_audit["nodes_sha256"]==digest(old/"nodes.npz")
    field=F.interpolate(nodes,size=base.shape[-2:],mode="bilinear",align_corners=True)
    gain,_=scalar_gains(base,field,gate,"direct_two")
    capped_gain=gain.clamp(max=2.)
    full_linear=base*gain
    capped_linear=base*capped_gain
    full=(255*srgb(full_linear)).round().byte()
    capped=(255*srgb(capped_linear)).round().byte()
    differs=(capped!=full)
    active=gain[:,0]>2.
    assert torch.equal(gain[~active[:,None]], capped_gain[~active[:,None]])
    assert torch.equal(capped_linear[(~active)[:,None].expand_as(base)],full_linear[(~active)[:,None].expand_as(base)])
    assert not (differs.any(1)&~active).any() and not (active & (gate[:,0]==0)).any()
    assert torch.equal(full[d.anchor],d.raw[d.anchor]) and torch.equal(capped[d.anchor],d.raw[d.anchor])
    assert capped_gain.min()>=.5-1e-6 and capped_gain.max()<=2 and full_linear.max()<=1+1e-6
    assert capped_linear.min()>=0 and capped_linear.max()<=1+1e-6 and (capped<=full).all()
    assert (capped_linear[base==0]==0).all()
    ds=DTU(root/"work/data",scene,320)
    schedule=read_json(root/"outputs/research/pilot_12_views.json")["mixed_lighting"]
    files={a:{} for a in ("full","capped")}
    counts=[]
    for arm in files:
        (dest/arm/"predicted").mkdir(parents=True,exist_ok=True)
    for i,cam in enumerate(d.ids):
        name=f"{cam:03}.png"
        raw,_=ds.image(cam,schedule[str(cam)])
        np.testing.assert_array_equal(raw,d.raw[i].permute(1,2,0).numpy())
        for key in ("raw","direct_two"):
            path=old/key/"predicted"/name
            assert digest(path)==source["images"][key][name]
            expected=raw if key=="raw" else full[i].permute(1,2,0).numpy()
            np.testing.assert_array_equal(expected,load_png(path))
        for arm,bytes_ in (("full",full),("capped",capped)):
            path=dest/arm/"predicted"/name
            x=bytes_[i].permute(1,2,0).numpy()
            Image.fromarray(x).save(path)
            np.testing.assert_array_equal(load_png(path),x)
            files[arm][name]=digest(path)
        assert files["full"][name]==source["images"]["direct_two"][name]
        counts.append(dict(camera=cam,anchor=i==d.anchor,above_one_stop=int(active[i].sum()),
                           changed_pixels=int(differs[i].any(0).sum()),changed_channels=int(differs[i].sum())))
    np.savez_compressed(dest/"regions.npz",cameras=d.ids,eligible=gate[:,0].numpy()>0,
                        gain_exceeds_two=active.numpy())
    proof=dict(scene=scene,cameras=d.ids,anchor=d.ids[d.anchor],images=files,repeat_source_arm="full",
               input_sha256=digest(bundle),weights_sha256=digest(cp),base_sha256=digest(base_weights),
               nodes_sha256=digest(old/"nodes.npz"),support_sha256=support_hash,
               masks_sha256=digest(dest/"regions.npz"),previous_export_sha256=digest(old/"manifest.json"),
               inference_code_sha256=digest(Path(__file__).with_name("shadow_model.py")),
               source_sha256=digest(__file__),torch=str(torch.__version__),device="cpu",step=ck["step"],
               raw_source_sha256=ds.sources,source_nodes_exact=True,previous_full_png_hashes_exact=True,
               same_support=True,unchanged_outside_overcap_linear_and_u8=True,anchor_exact=True,
               min_full_gain=gain.min().item(),max_full_gain=gain.max().item(),max_capped_gain=capped_gain.max().item(),
               by_camera=counts)
    write_json(dest/"manifest.json",proof)
    print(f"scan{scene}: verified {sum(r['changed_pixels'] for r in counts):,} changed pixels",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--scenes",nargs="+",type=int,choices=TEST,default=TEST)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for scene in args.scenes:
        export(args.root,scene)
