import os
from common import *
from graphdeco_direct import load_scene,inputs
COMMIT="34c45c6d9b8bd6110231864f2f358b6d3abbf73d"
def main():
 a=setup(make_parser("speedy_splat").parse_args()); pc,cams=load_scene(a.source,a.model,a.iteration,a.resolution,os.getcwd()); from diff_gaussian_rasterization import _C; allraw=[]; views=[]
 for vid in a.view_ids:
  v=cams[vid]; x=inputs(v,pc)
  def once(): return _C.rasterize_gaussians(x['bg'],x['means'],x['colors'],x['opacity'],x['scales'],x['rot'],1.,x['cov'],x['view'],x['proj'],x['tanx'],x['tany'],x['h'],x['w'],x['sh'],x['degree'],x['cam'],False,False)
  def extract(o): return {'image':o[1],'gaussian_count':int(pc.get_xyz.shape[0]),'active_count':int((o[2]>0).sum()),'pair_count':int(o[0])}
  raw,p,mem=measure_repeats(once,extract,a.warmup,a.repeats,a.backend,vid,v.image_name); q=quality(p['image'],canonical_gt(a.source,v.image_name,a.resolution,a.height)); save_ppm(p['image'],a.output/'images'/f'{vid:02d}.ppm'); allraw+=raw; views.append(view_summary(raw,p,mem,q))
 man=base_manifest(a,COMMIT,"embedded Speedy-Splat rasterizer",{'active_count':'count(radii>0)','pair_count':'actual materialized Gaussian-tile items = C++ num_rendered','repository_forward_timer':'not used for raw protocol'}); finalize(a,man,allraw,views)
if __name__=='__main__': main()
