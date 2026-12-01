"""Check against the archived numerical reference before the physical-light runs."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from replicate_training_seeds import sha256,write_json


def main(root):
    sys.path.insert(0,str(root/"work/vendor"))
    import numpy as np
    import torch
    from torch.nn import functional as F
    from gc_ila import Alignment,weighted_loss
    notebook=root/"work/teammate-scout/colab_v3_causal.ipynb"
    if sha256(notebook)!="12fb1bd68550a79ec03097ba53193c954e19e574f9de77f96bd5d85482682429":
        raise ValueError("Archived v3 source checksum differs")
    # Select only the inspected, pure tensor function. The notebook is never run.
    source=next("".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
                if "def _gc_appearance(tr, img, target_cam):" in "".join(c["source"]))
    body=source[source.index("def _gc_appearance(tr, img, target_cam):"):].split("'''",1)[0]
    module=ast.parse(body)
    assert len(module.body)==1 and module.body[0].name=="_gc_appearance"
    context={"torch":torch}
    exec(compile(module,"v3-gc-reference","exec"),context)
    reference=context["_gc_appearance"]
    torch.manual_seed(53)
    device="cuda"
    masks={v:np.ones((36,48),bool) for v in (1,2,3)}
    for m in masks.values():
        m[:4]=False
    align=Alignment(masks,"gc_literal")
    ref=SimpleNamespace(cfg=SimpleNamespace())
    targets={v:torch.rand((3,36,48),device=device) for v in masks}
    targets[3][:]=0
    for t in targets.values():
        t[:,:4]=1
    max_forward=max_grad=max_state=0.
    for v in [1,2,3,2,1,3]*4:
        x=torch.rand_like(targets[v]).requires_grad_()
        cam=SimpleNamespace(image=targets[v].permute(1,2,0),name=v)
        a=align.transform(v,x,targets[v])
        b=reference(ref,x.permute(1,2,0),cam).permute(2,0,1)
        max_forward=max(max_forward,(a-b).abs().max().item())
        da=torch.autograd.grad(a.sum(),x)[0]
        db=torch.autograd.grad(b.sum(),x)[0]
        max_grad=max(max_grad,(da-db).abs().max().item())
        for k,i in align.index.items():
            max_state=max(max_state,(align.slopes[i]-ref.gc[k][0]).abs().max().item(),
                          (align.biases[i]-ref.gc[k][1]).abs().max().item())
    assert max_forward<2e-5 and max_grad<2e-4 and max_state<2e-5
    assert not align.targets[3][3]
    # Nonwhite background is preserved by the registered arm; all-valid images can still carry shadows.
    x=torch.rand((3,36,48),device=device).requires_grad_()
    t=torch.rand_like(x)
    t[:,5:8,12:18]=1
    adapter=Alignment(masks,"gc_mixed")
    corrected=adapter.transform(1,x,t)
    assert torch.equal(corrected[:,:4],x[:,:4])
    w,den=adapter.targets[1][-2:]
    assert not w[5:8,12:18].any() and w[:4].all()
    l1,ss=weighted_loss(x,t,w,den)
    g=torch.arange(-5,6,device=device).float()
    g=(-g.square()/(2*1.5**2)).exp();g/=g.sum()
    win=(g[:,None]*g[None,:]).expand(3,1,11,11).contiguous()
    def convolve(im):
        return F.conv2d(im[None],win,padding=5,groups=3)[0]
    mx,my=convolve(x),convolve(t)
    vx,vy=convolve(x*x)-mx*mx,convolve(t*t)-my*my
    cov=convolve(x*t)-mx*my
    smap=(2*mx*my+.01**2)*(2*cov+.03**2)/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))
    reference_ss=(smap.mean(0)*w).sum()/den
    ref_l1=((x-t).abs().mean(0)*w).sum()/den
    grad=torch.autograd.grad(ss,x)[0]
    ref_grad=torch.autograd.grad(reference_ss,x)[0]
    ds=(ss-reference_ss).abs().item();dg=(grad-ref_grad).abs().max().item()
    assert ds<5e-5 and dg<1e-5 and torch.allclose(l1,ref_l1)
    result=dict(archived_notebook_sha256=sha256(notebook),source_function="_gc_appearance",
        visits=24,max_forward_abs_difference=max_forward,max_gradient_abs_difference=max_grad,
        max_coefficient_abs_difference=max_state,insufficient_support_fallback=True,
        registered_background_unchanged=True,saturated_object_excluded=True,
        ssim_value_abs_difference=ds,ssim_gradient_max_abs_difference=dg)
    write_json(root/"outputs/gc_ila/implementation_checks.json",result)
    print(result)


if __name__=="__main__":
    main(Path(sys.argv[1]))
