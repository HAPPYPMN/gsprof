import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData

from common import base_manifest, canonical_gt, finalize, make_parser, measure_repeats, quality, save_ppm, setup, view_summary

COMMIT="937e29912570c372bed6747a5c9bf85fed877bae"

def load_ply(p):
    v=PlyData.read(p).elements[0]; names=v.data.dtype.names
    xyz=np.stack([v[x] for x in ("x","y","z")],1); dc=np.stack([v[f"f_dc_{i}"] for i in range(3)],1)[:,None,:]
    rs=sorted([n for n in names if n.startswith("f_rest_")],key=lambda x:int(x.rsplit('_',1)[1]))
    rest=np.stack([v[n] for n in rs],1).reshape(-1,3,15).transpose(0,2,1)
    op=np.asarray(v["opacity"]); sc=np.stack([v[f"scale_{i}"] for i in range(3)],1); q=np.stack([v[f"rot_{i}"] for i in range(4)],1)
    t=lambda x:torch.from_numpy(np.ascontiguousarray(x)).float().cuda()
    return t(xyz),F.normalize(t(q),dim=-1),torch.exp(t(sc)),torch.sigmoid(t(op)),t(np.concatenate([dc,rest],1))

def cam(c,w,h):
    c2w=torch.eye(4); c2w[:3,:3]=torch.tensor(c["rotation"]); c2w[:3,3]=torch.tensor(c["position"])
    view=torch.linalg.inv(c2w).cuda()[None]; sx=w/c["width"]; sy=h/c["height"]
    K=torch.tensor([[c["fx"]*sx,0,w/2],[0,c["fy"]*sy,h/2],[0,0,1]],device="cuda")[None]
    return view,K

def main():
    a=setup(make_parser("gsplat").parse_args()); from gsplat import rasterization
    ply=Path(a.model)/"point_cloud"/f"iteration_{a.iteration}"/"point_cloud.ply"; means,quats,scales,ops,shs=load_ply(ply)
    cams=json.load(open(Path(a.model)/"cameras.json")); bg=torch.zeros(3,device="cuda"); allraw=[]; views=[]
    for vid in a.view_ids:
        c=cams[vid]; V,K=cam(c,a.resolution,a.height)
        def once(): return rasterization(means,quats,scales,ops,shs,V,K,a.resolution,a.height,near_plane=.01,far_plane=100.,sh_degree=3,packed=True,tile_size=16,backgrounds=bg,render_mode="RGB")
        def extract(o):
            im,_,m=o; return {"image":im[0].permute(2,0,1),"gaussian_count":int(means.shape[0]),"active_count":int((m["tiles_per_gauss"]>0).sum()),"pair_count":int(m["isect_ids"].numel())}
        raw,payload,mem=measure_repeats(once,extract,a.warmup,a.repeats,a.backend,vid,c["img_name"]); gt=canonical_gt(a.source,c["img_name"],a.resolution,a.height)
        q=quality(payload["image"],gt); save_ppm(payload["image"],a.output/"images"/f"{vid:02d}.ppm"); allraw+=raw; views.append(view_summary(raw,payload,mem,q))
    man=base_manifest(a,COMMIT,"gsplat internal CUDA extension at same commit",{"active_count":"count(meta.tiles_per_gauss > 0), i.e. packed Gaussian entries that emit at least one materialized pair","pair_count":"actual materialized intersections = len(meta.isect_ids)"}); finalize(a,man,allraw,views)
if __name__=="__main__": main()
