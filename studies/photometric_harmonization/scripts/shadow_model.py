"""Fit fixed-support scalar gain heads and export fresh mixed-light input images."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from field_predictor import CASES, SEED, digest, srgb
from selective_data import Case, bilinear, get_case
from selective_model import table
from tone_residual import TRAIN, ToneHead, TrainingCase, base_for, feature_maps, support, tone, write_json


ARMS = ("current","direct_one","direct_two")
TEST = (105,106,110,114,118,122)
LOG2 = math.log(2)


def scalar_gains(base, logit, gate, arm):
    """Return actual and requested gains as multiplicative factors on frozen linear RGB."""
    s = gate * (logit + F.relu(logit) if arm=="direct_two" else logit)
    peak = base.amax(1,keepdim=True)
    request = s.exp()
    if arm == "current":
        diff = s.expm1()
        gain = 1 + diff * (1-peak) / (1+peak*diff)
    elif arm in ("direct_one","direct_two"):
        gain = torch.minimum(request, peak.clamp_min(1e-12).reciprocal())
    else:
        raise ValueError(arm)
    return gain, request


def corrected(base, logit, gate, arm):
    if arm == "current":
        return tone(base,logit*gate)
    return base*scalar_gains(base,logit,gate,arm)[0]


class ShadowCase(TrainingCase):
    def fit_loss(self,model,clean,arm):
        nodes = model(*self.features)
        z = F.grid_sample(nodes,self.grid,align_corners=True)
        rgb = srgb(corrected(self.base,z,self.support,arm))
        err=(rgb-self.target)[self.use]
        weights=err.new_tensor([.2126,.7152,.0722])[None,:,None,None]
        luma=(err*weights).sum(1)
        grad=(luma.diff(dim=1).abs().mean()+luma.diff(dim=2).abs().mean())/2
        colors=[srgb(corrected(src,bilinear(nodes,i,uv),sup,arm))
                for i,uv,src,sup in self.sides]
        rho=((colors[0]-colors[1]).square()+1e-6).sqrt()-.001
        pair=(rho.mean(1)*self.weight).sum()/self.weight.sum().clamp_min(1e-8)
        return (1+.25*clean)*err.abs().mean()+.10*grad+.02*pair

    @torch.no_grad()
    def evaluate(self,model,arm):
        z=F.interpolate(model(*self.features),size=self.full_base.shape[-2:],mode="bilinear",align_corners=True)
        im=(255*srgb(corrected(self.full_base,z,self.full_support,arm))).round().byte()[self.use]
        err=(im.float()-self.full_target[self.use].float())/255
        return err.square().mean().sqrt().item(),(im==255).any(1).float().mean().item()


def check_operator():
    x=torch.tensor([[.02,.04,.08],[.25,.5,1.],[0.,0.,0.]],dtype=torch.float64)
    gate=torch.ones(3,1,dtype=x.dtype)
    for arm in ARMS:
        z=torch.zeros(3,1,dtype=x.dtype,requires_grad=True)
        y=corrected(x,z,gate,arm)
        assert torch.equal(x,y)
        grad=torch.autograd.grad(y[0].sum(),z)[0][0].item()
        assert grad>0, (arm,grad)
        if arm != "current":
            np.testing.assert_allclose(grad,x[0].sum().item(),atol=1e-12)
        assert torch.all(corrected(x,z.detach()+LOG2,gate*0,arm)==x)
    negative=gate*-.4
    assert torch.equal(corrected(x,negative,gate,"direct_one"),corrected(x,negative,gate,"direct_two"))
    assert torch.equal(corrected(x,-LOG2*gate,gate,"direct_one"),x*.5)
    np.testing.assert_allclose(corrected(x[:1],LOG2*gate[:1],gate[:1],"direct_two"),4*x[:1])
    np.testing.assert_allclose(corrected(x[1:2],LOG2*gate[:1],gate[:1],"direct_two"),x[1:2])


def fit(root,out):
    if not (out/"protocol.md").exists() or any((out/f"{a}.pt").exists() for a in ARMS):
        raise ValueError("Need the prewritten protocol and a fresh output directory")
    base,weights=base_for(root)
    published=root/"outputs/tone_residual"
    archive=json.loads((published/"training.json").read_text())
    assert archive["selective_sha256"]==digest(weights)
    for name,expected in archive["source_hashes"].items():
        assert digest(Path(__file__).with_name(name))==expected
    with (published/"validation.csv").open() as f:
        original_val={int(r["step"]):r for r in csv.DictReader(f) if r["arm"]=="tone_residual"}
    cases,val=[],{}
    for scene in (*TRAIN,24):
        for case in CASES:
            prefix=f"scan{scene}/{case}"
            fingerprints={"inputs":digest(root/f"work/selective-inputs/{prefix}/inputs.npz"),
                          "target":digest(root/f"work/field-observations/{prefix}/targets.npz")}
            assert fingerprints==archive["inputs"][prefix]
            record=ShadowCase(get_case(root,scene,case,"cpu"),base,full=scene==24)
            if scene==24:
                val[case]=record
            else:
                cases.append((case,record))
    history, runs=[],[]
    for arm in ARMS:
        tic=perf_counter()
        torch.manual_seed(SEED)
        rng=np.random.default_rng(SEED)
        model=ToneHead("tone_residual")
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        selected,best=None,math.inf
        checkpoint=None
        for step in range(401):
            if step%40==0:
                stats={k:d.evaluate(model,arm) for k,d in val.items()}
                val_rmse=float(np.mean([s[0] for s in stats.values()]))
                sat=stats["clean"][1]-val["clean"].raw_sat
                ok=stats["clean"][0]<=.01 and sat<=.005
                row=dict(arm=arm,step=step,score=val_rmse,eligible=ok,
                         clean_saturation_increase=sat,**{k:s[0] for k,s in stats.items()})
                if arm=="current":
                    for k in ("score","clean_saturation_increase",*CASES):
                        if row[k]!=float(original_val[step][k]):
                            raise ValueError(f"Curved model replay diverged on {k} at update {step}")
                history.append(row)
                if step==0 or (ok and val_rmse<best):
                    if ok:
                        selected,best=step,val_rmse
                    checkpoint=dict(arm=arm,step=step,eligible=ok,base_sha256=digest(weights),
                                    state={k:v.detach().clone() for k,v in model.state_dict().items()})
            if step==400:
                break
            if step%len(cases)==0:
                order=rng.permutation(len(cases))
            case,d=cases[order[step%len(cases)]]
            loss=d.fit_loss(model,case=="clean",arm)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite preprocessing loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if arm=="current":
            original=torch.load(published/"tone_residual.pt",weights_only=True,map_location="cpu")
            assert checkpoint["step"]==original["step"]
            assert all(torch.equal(v,original["state"][k]) for k,v in checkpoint["state"].items())
            shutil.copyfile(published/"tone_residual.pt",out/f"{arm}.pt")
        else:
            torch.save(checkpoint,out/f"{arm}.pt")
        runs.append(dict(arm=arm,selected=selected,eligible=selected is not None,score=best if selected is not None else None,
                         parameters=sum(p.numel() for p in model.parameters()),seconds=perf_counter()-tic,
                         sha256=digest(out/f"{arm}.pt")))
        print(runs[-1],flush=True)
    table(out/"validation.csv",history)
    write_json(out/"training.json",dict(runs=runs,seed=SEED,train=TRAIN,validation=24,updates=400,threads=2,
               python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,
               device="cpu",source_sha256=digest(__file__),protocol_sha256=digest(out/"protocol.md"),
               original_inputs=archive["inputs"],base_sha256=digest(weights),transfer=TEST,
               original_checkpoint_and_trajectory_reproduced=True))
    shutil.copyfile(__file__,out/"training_source.py")


def usage(scene,d,gate,base,arm,requested,gain):
    use=d.use
    nonblack=base.amax(1,keepdim=True)>0
    requested=torch.where(nonblack,requested,1.)
    effective=torch.where(nonblack,gain,1.)
    raw_y=(d.rgb*d.rgb.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
    rows=[]
    for label,mask in (("all_nonanchor",torch.ones_like(nonblack)),("supported_nonblack",nonblack & (gate>0)),
                       ("raw_linear_luma_le_0.05",raw_y<=.05)):
        mask=mask[use]
        rr,ee=requested[use][mask].cpu().numpy(),effective[use][mask].cpu().numpy()
        if not len(rr):
            rows.append(dict(scene=scene,arm=arm,population=label,pixels=0,
                requested_gt_one_fraction=None,realized_gt_one_fraction=None,realized_brightened_fraction=None,
                realized_darkened_fraction=None,mean_realized_gain=None,mean_realized_stops=None,
                p95_realized_stops=None,max_realized_stops=None,min_realized_stops=None,
                max_requested_stops=None,mean_stops_gt_one_realized=None))
            continue
        rs,es=np.log2(rr),np.log2(ee)
        over=es>1+1e-6
        rows.append(dict(scene=scene,arm=arm,population=label,pixels=len(rs),
            requested_gt_one_fraction=float(np.mean(rs>1+1e-6)),realized_gt_one_fraction=float(np.mean(over)),
            realized_brightened_fraction=float(np.mean(es>1e-6)),realized_darkened_fraction=float(np.mean(es < -1e-6)),
            mean_realized_gain=float(ee.mean()),mean_realized_stops=float(es.mean()),
            p95_realized_stops=float(np.percentile(es,95)),max_realized_stops=float(es.max()),
            min_realized_stops=float(es.min()),max_requested_stops=float(rs.max()),
            mean_stops_gt_one_realized=float(es[over].mean()) if np.any(over) else None))
    return rows


@torch.inference_mode()
def export(root,out,scene):
    sys.path[:0]=[str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU
    bundle=root/f"work/selective-inputs/scan{scene}/mixed/inputs.npz"
    assert digest(bundle)==json.loads((bundle.parent/"provenance.json").read_text())["input_sha256"]
    fit_record=json.loads((out/"training.json").read_text())
    d=Case(bundle)
    if set(d.ids)!=set(json.loads((root/"outputs/research/pilot_12_views.json").read_text())["training_views"]):
        raise ValueError("Unexpected cameras")
    ds=DTU(root/"work/data",scene,320)
    light=json.loads((root/"outputs/research/pilot_12_views.json").read_text())["mixed_lighting"]
    for i,view in enumerate(d.ids):
        source,_=ds.image(view,light[str(view)])
        np.testing.assert_array_equal(source,d.raw[i].permute(1,2,0).numpy())
    frozen,weights=base_for(root)
    g,l=frozen(d)
    sr,unclipped=d.render(g,l)
    base=unclipped.clamp(0,1)
    frozen_bytes=(255*sr).round().byte()
    gate=support(d)
    ft=feature_maps(d,g,l)
    rev=feature_maps(d,g,l,list(reversed(range(len(d.ids)))))
    dest=root/f"work/shadow-exports/scan{scene}"
    dest.mkdir(parents=True,exist_ok=True)
    images={"raw":d.raw,"selective":frozen_bytes}
    checks,fields,usage_rows={},{},[]
    for run in fit_record["runs"]:
        arm=run["arm"]
        cp=out/f"{arm}.pt"
        assert digest(cp)==run["sha256"]
        ck=torch.load(cp,map_location="cpu",weights_only=True)
        assert ck["base_sha256"]==digest(weights)
        head=ToneHead("tone_residual").eval()
        head.load_state_dict(ck["state"])
        nodes=head(*ft)
        diff=(nodes-head(*rev)).abs().max().item()
        assert diff<1e-5
        z=F.interpolate(nodes,size=base.shape[-2:],mode="bilinear",align_corners=True)
        gain,requested=scalar_gains(base,z,gate,arm)
        result=corrected(base,z,gate,arm)
        max_allowed=4 if arm=="direct_two" else 2
        assert requested.min()>=.5-1e-6 and requested.max()<=max_allowed+1e-6
        assert result.min()>=0 and result.max()<=1+1e-6
        assert torch.allclose(result,base*gain,atol=1e-7,rtol=1e-7)
        im=(255*srgb(result)).round().byte()
        bypass=(gate==0).expand_as(im)
        assert torch.equal(im[bypass],frozen_bytes[bypass]) and torch.equal(im[d.anchor],d.raw[d.anchor])
        assert torch.equal(corrected(base,z*0,gate,arm),base)
        assert torch.all(result[base==0]==0)
        checks[arm]=dict(step=ck["step"],weights_sha256=digest(cp),neighbor_permutation_max_abs=diff,
            max_float_gamut_excess=max(0.,result.max().item()-1),bypass_exact=True,hue_scalar_verified=True)
        usage_rows.extend(usage(scene,d,gate,base,arm,requested,gain))
        images[arm]=im
        fields[arm]=nodes.numpy()
    hashes={}
    for arm,im in images.items():
        folder=dest/arm/"predicted"
        folder.mkdir(parents=True,exist_ok=True)
        hashes[arm]={}
        for cam,array in zip(d.ids,im.permute(0,2,3,1).numpy(),strict=True):
            f=folder/f"{cam:03}.png"
            Image.fromarray(array).save(f)
            with Image.open(f) as saved:
                np.testing.assert_array_equal(array,np.asarray(saved))
            hashes[arm][f.name]=digest(f)
    np.savez_compressed(dest/"nodes.npz",ids=d.ids,**fields)
    table(out/f"gain_usage_scan{scene}.csv",usage_rows)
    write_json(dest/"manifest.json",dict(scene=scene,cameras=d.ids,anchor=d.ids[d.anchor],
               images=hashes,input_sha256=digest(bundle),base_sha256=digest(weights),checks=checks,
               raw_source_hashes=ds.sources,raw_matches_original=True,protocol_sha256=fit_record["protocol_sha256"],
               source_sha256=digest(__file__)))
    print(f"scan{scene}: 60 source-only PNGs verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd",choices=["fit","export"])
    p.add_argument("root",type=Path)
    p.add_argument("--scenes",type=int,nargs="+",choices=TEST)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out=a.root/"outputs/shadow_brightening/model"
    check_operator()
    if a.cmd=="fit":
        fit(a.root,out)
    elif not a.scenes:
        p.error("--scenes required for export")
    else:
        for s in a.scenes:
            export(a.root,out,s)
