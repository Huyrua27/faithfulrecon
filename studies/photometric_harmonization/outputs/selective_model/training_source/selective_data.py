"""Camera observations, bounded photometric rendering and metric reduction."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field_predictor import linear,srgb,digest


def bilinear(images,view,uv):
    h,w=images.shape[-2:]
    xy=uv.clamp(0,1)*uv.new_tensor([w-1,h-1])
    x,y=xy.floor().long().T
    dx,dy=(xy-xy.floor()).T[:,:,None]
    xx,yy=(x+1).clamp_max(w-1),(y+1).clamp_max(h-1)
    top=images[view,:,y,x]*(1-dx)+images[view,:,y,xx]*dx
    bottom=images[view,:,yy,x]*(1-dx)+images[view,:,yy,xx]*dx
    return top*(1-dy)+bottom*dy


class Case:
    def __init__(self,path,device="cpu",target=None):
        with np.load(path,allow_pickle=False) as z:
            def t(k):
                return torch.from_numpy(z[k]).to(device)
            self.raw=t("raw").permute(0,3,1,2).contiguous()
            self.prior=t("prior").permute(0,3,1,2).contiguous()
            self.gain=t("global_gain")[:,:,None,None]
            self.edges=t("edges")
            self.anchor=int(z["anchor_index"])
            self.ids=z["view_ids"].tolist()
            self.enabled=t("supported").bool()
            self.enabled[self.anchor]=False
            self.fit=t("fit_pairs")
            self.diagnostic=t("diagnostic_pairs")
        self.use=torch.arange(len(self.ids),device=device)!=self.anchor
        self.rgb=linear(self.raw.float()/255)
        shape=self.rgb.shape[-2:]
        occupied=(self.edges[:,:,6].sum(1,keepdim=True)>0).float()
        self.support=F.interpolate(occupied,size=shape,mode="nearest")*F.interpolate(occupied,size=shape,mode="bilinear",align_corners=False)
        self.valid=(self.rgb>.005)&(self.rgb<.955)
        self.mask=self.valid*self.support
        self.target=None
        if target:
            with np.load(target) as z:
                self.target=torch.from_numpy(z["canonical"]).to(device).permute(0,3,1,2)
        rgb=self.raw.float()/255
        luma=(rgb*rgb.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
        dx,dy=torch.gradient(luma,dim=(-1,-2))
        self.appearance=torch.cat((F.adaptive_avg_pool2d(rgb,(15,20)),
            F.adaptive_avg_pool2d(torch.sqrt(dx.square()+dy.square()),(15,20)),
            F.interpolate(self.prior,size=(15,20),mode="bilinear",align_corners=True)),1)
        self.small_grid=F.affine_grid(torch.eye(2,3,device=device)[None].expand(len(self.ids),-1,-1),
                             (len(self.ids),3,60,80),align_corners=True)
        self.indices=[torch.linspace(0,n-1,m,device=device).round().long() for n,m in zip(shape,(60,80))]
        y,x=self.indices
        self.small_grid[:,:,:,0]=2*x.float()/(shape[1]-1)-1
        self.small_grid[:,:,:,1]=(2*y.float()/(shape[0]-1)-1)[:,None]
        self.small_rgb=self.rgb[:,:,y,:][:,:,:,x]
        self.small_mask=self.mask[:,:,y,:][:,:,:,x]
        if self.target is not None:
            self.small_target=self.target[:,:,y,:][:,:,:,x].float()/255

    def ones(self):
        n=len(self.ids)
        return self.gain.new_ones(n,1,1,1),self.gain.new_ones(n,1,5,5)

    def render(self,g,l,small=False):
        nodes=self.prior*l
        if small:
            field=F.grid_sample(nodes,self.small_grid,align_corners=True)
            source,mask=self.small_rgb,self.small_mask
        else:
            field=F.interpolate(nodes,size=self.raw.shape[-2:],mode="bilinear",align_corners=True)
            source,mask=self.rgb,self.mask
        log_gain=(self.gain*g+field*mask)*self.enabled[:,None,None,None]
        value=source*log_gain.exp()
        return srgb(value),value

    def pair_loss(self,g,l,pairs):
        if not len(pairs):
            return g.sum()*0
        colors=[]
        for side in (0,1):
            i=pairs[:,side].long()
            uv=pairs[:,2+side*2:4+side*2]
            local=bilinear(self.prior*l,i,uv)*bilinear(self.mask,i,uv)
            coeff=(local+(self.gain*g)[i,:,0,0])*self.enabled[i,None]
            colors.append(srgb(bilinear(self.rgb,i,uv)*coeff.exp()))
        residual=colors[0]-colors[1]
        rho=(residual.square()+1e-6).sqrt()-.001
        w=pairs[:,6]
        return (rho.mean(1)*w).sum()/w.sum().clamp_min(1e-8)

    @torch.no_grad()
    def metrics(self,g,l):
        output,pre=self.render(g,l)
        im=(output*255).round().byte()
        assert torch.equal(im[~self.enabled],self.raw[~self.enabled])
        u=self.use
        err=((im[u].float()-self.target[u].float())/255).square()
        def rms(mask):
            return err[mask].mean().sqrt().item() if mask.any() else None
        return dict(rmse=err.mean().sqrt().item(),supported_rmse=rms(self.mask[u]>.0),
            extreme_channel_rmse=rms(~self.valid[u]),overflow=(pre[u]>1+1e-6).any(1).float().mean().item(),
            saturation=(im[u]==255).any(1).float().mean().item(),
            contrast=float((im[u].float()/255).std(dim=(-1,-2)).mean()),
            diagnostic_residual=self.pair_loss(g,l,self.diagnostic).item())


def get_case(root,scene,case,device):
    directory=root/f"work/field-observations/scan{scene}/{case}"
    inputs=root/f"work/selective-inputs/scan{scene}/{case}"
    target=directory/"targets.npz"
    assert digest(target)==json.loads((directory/"manifest.json").read_text())["target_sha256"]
    assert digest(inputs/"inputs.npz")==json.loads((inputs/"provenance.json").read_text())["input_sha256"]
    return Case(inputs/"inputs.npz",device,target)
