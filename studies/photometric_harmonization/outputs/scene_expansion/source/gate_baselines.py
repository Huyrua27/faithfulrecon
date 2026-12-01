"""Prepare classical comparator exports and a paired-target diagnostic on frozen DTU inputs."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear


def fit_affine(images, clipping, edges, anchor):
    from matching import fit_samples
    from data import linear_to_u8

    records = []
    neighbors = {i: set() for i in images}
    for edge in edges:
        a, b, w, usable = fit_samples(edge, images, clipping)
        uv = edge.uv[usable]
        train = (np.floor(uv[:, 0]/24) + 2*np.floor(uv[:, 1]/24)) % 5 != 0
        if train.sum() >= 24:
            records.append((edge.i, edge.j, a[train], b[train], w[train]))
            neighbors[edge.i].add(edge.j)
            neighbors[edge.j].add(edge.i)
    reached, frontier = {anchor}, [anchor]
    while frontier:
        new = neighbors[frontier.pop()] - reached
        reached.update(new)
        frontier.extend(new)
    variables = {view: 2*i for i,view in enumerate(sorted(reached - {anchor}))}
    pars = {i: np.tile([1.,0.], (3,1)) for i in images}
    records = [r for r in records if r[0] in reached and r[1] in reached]
    if variables:
        w = np.concatenate([v[4] for v in records])
        w /= w.sum()
        n = len(variables)
        # Per-channel change from unit gain and zero offset. Offset prior is four times stiffer in amplitude.
        prior = sparse.diags(np.tile([1.,4.], n)*np.sqrt(.0005/n), format="csr")
        for c in range(3):
            rows, cols, vals, y, start = [], [], [], [], 0
            for i,j,a,b,weight in records:
                indices = np.arange(start, start+len(weight))
                for view, color, sign in ((i,a,1.), (j,b,-1.)):
                    if view in variables:
                        rows.extend((indices, indices))
                        cols.extend((np.full(len(weight), variables[view]), np.full(len(weight), variables[view]+1)))
                        vals.extend((sign*color[:,c], np.full(len(weight),sign)))
                y.append(b[:,c]-a[:,c])
                start += len(weight)
            design = sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))), shape=(len(w),2*n))
            target = np.concatenate(y)
            x = np.zeros(2*n)
            for _ in range(8):
                weights = np.sqrt(w*np.minimum(1., .025/np.maximum(np.abs(design@x-target),1e-12)))
                lhs = sparse.vstack((design.multiply(weights[:,None]), prior), format="csr")
                result = lsq_linear(lhs, np.r_[weights*target,np.zeros(2*n)],
                                    bounds=(np.tile([-.5,-.08],n),np.tile([1.,.08],n)), tol=1e-8)
                if not result.success:
                    raise RuntimeError(result.message)
                x = result.x
            for view,k in variables.items():
                pars[view][c] += x[k:k+2]
    pred = {i:images[i]*p[:,0]+p[:,1] for i,p in pars.items()}
    return {i:linear_to_u8(v) for i,v in pred.items()}, {
        "affine": {i:p.tolist() for i,p in pars.items()}, "connected":sorted(reached),
        "clipped_fraction":{i:float(((v<0)|(v>1)).any(2).mean()) for i,v in pred.items()}}


def enhance(images, anchor):
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8,8))
    result = {}
    for i,im in images.items():
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        result[i] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) if i != anchor else im.copy()
    return result


def oracle_luma(current, canonical):
    """Oracle applies only the bounded low-frequency, same-pose luminance residual."""
    from photometry import luminance
    from data import linear_to_u8
    from pilot import linear
    outputs, stats = {}, {}
    targets = linear(canonical)
    for i,src in linear(current).items():
        ys, yt = luminance(src), luminance(targets[i])
        valid = (ys > .01) & (yt > .01) & (src.max(2)<.96) & (targets[i].max(2)<.96)
        mass = gaussian_filter(valid.astype(float),4)
        residual = np.log2(np.maximum(yt,1e-6)/np.maximum(ys,1e-6))
        low = gaussian_filter(np.where(valid,residual,0.),4)/np.maximum(mass,1e-6)
        # Soft onset around half a stop avoids creating a sharp mask boundary.
        strength = np.clip((np.abs(low)-.375)/.25,0,1) * np.clip((mass-.7)/.2,0,1) * valid
        gain = np.clip(low,-1.,1.)*strength
        outputs[i] = linear_to_u8(src*np.exp2(gain[:,:,None]))
        stats[i] = {"adjusted_fraction":float((np.abs(gain)>.01).mean()),
                    "above_half_stop_fraction":float((valid & (mass>.9) & (np.abs(low)>.5)).mean())}
    return outputs, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("scene_dir",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--case",default="E3")
    parser.add_argument("--sparse-min-edge",type=int,default=24)
    parser.add_argument("--photos-only",action="store_true")
    args = parser.parse_args()
    root,scene,case = args.root,args.scene_dir,args.scene_dir/args.case
    sys.path[:0] = [str(root/"outputs/research"),str(root/"work/vendor")]
    from data import DTU, digest
    from backend import export_colmap
    from matching import verify,sift_edges
    from pilot import linear,photo_metrics,residual,write_json
    from photometry import apply,fit
    cv2.setNumThreads(1)
    manifest = json.loads((case/"manifest.json").read_text())
    cfg = manifest["config"]
    ids,anchor = cfg["training_views"],cfg["anchor"]
    ds = DTU(root/"work/data",int(scene.name[4:]),cfg["width"])
    canonical, cameras = {}, {}
    for i in ids:
        canonical[i], cameras[i] = ds.image(i,cfg["canonical_light"])
    def read_images(folder):
        return {i:np.array(Image.open(case/folder/f"{i:03}.png").convert("RGB")) for i in ids}
    raw, glob, loc = (read_images(k) for k in ("raw","global","local"))
    with np.load(case/"clipping_masks.npz") as masks:
        clipping = {i:masks[f"view_{i}"] for i in ids}
    dense, pairs = [], set()
    for item in manifest["match_cache_keys"]:
        i,j = item["i"], item["j"]
        pairs.add((i,j))
        with np.load(root/"work/matches"/(item["cache_key"]+".npz")) as fields:
            e,_ = verify(i,j,cameras[i],cameras[j],fields,cfg["stride"],cfg["confidence_min"],cfg["fb_limit_px"],cfg["epipolar_limit_px"])
            dense.append(e)
    obs = linear(raw)
    affinity, affine_stats = fit_affine(obs,clipping,dense,anchor)
    sift,_,_ = sift_edges(raw,cameras)
    sparse_edges = [e for e in sift if (e.i,e.j) in pairs]
    gains, global_info = fit(obs,clipping,sparse_edges,anchor,grid=1,penalty=.004,smooth=cfg["local_smooth"],
                             min_edge=args.sparse_min_edge)
    base = {i:a*np.exp(gains[i][0]) for i,a in obs.items()}
    cl = {i:clipping[i]|(base[i]>1).any(2) for i in ids}
    grid = cfg["local_grid"]
    coeff, local_info = fit(base,cl,sparse_edges,anchor,grid=grid,penalty=cfg["local_penalty"],smooth=cfg["local_smooth"],
                            min_edge=args.sparse_min_edge)
    sift_local,_,_ = apply(base,coeff,grid)
    oracle, oracle_info = oracle_luma(loc,canonical)
    imgs = dict(canonical=canonical,mixed_raw=raw,global_local=loc,affine=affinity,sparse_local=sift_local,
                independent_clahe=enhance(raw,anchor),oracle_luma=oracle)
    imgs["global"] = glob
    args.out.mkdir(parents=True,exist_ok=True)
    stats = {}
    paths = {}
    xyz = np.load(scene/"shared_initialization_xyz_m.npy")
    for name,frames in imgs.items():
        if not np.array_equal(frames[anchor],canonical[anchor]):
            raise ValueError(f"Anchor changed: {name}")
        stats[name] = {"paired":{i:photo_metrics(frames[i],canonical[i]) for i in ids},
                       "match_residual":residual(linear(frames),dense)}
        if not args.photos_only:
            path = args.out/name
            export_colmap(path,frames,cameras,xyz)
            paths[name] = str(path.resolve())
    write_json(args.out/"photos.json", dict(metrics=stats, sparse_global=global_info,sparse_local=local_info,
               min_sparse_matches_per_edge=args.sparse_min_edge,
               dense_pairs=len(dense),sift_pairs=len(sparse_edges),affine=affine_stats,oracle=oracle_info,
               source_manifest_sha256=digest(case/"manifest.json"),code_sha256=digest(__file__)))
    if paths:
        write_json(args.out/"exports.json",paths)


if __name__ == "__main__":
    main()
