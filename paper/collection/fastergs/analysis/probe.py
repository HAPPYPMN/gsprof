"""Matched fixed-checkpoint FasterGSTestbed microsteps; no convergence claims."""
import argparse, csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ADAPTERS='/data/peiminnan/fig8-same-input-r1/adapters'
LEGACY='/data/peiminnan/gaussian-splatting-official-legacy'
sys.path.insert(0, ADAPTERS)
# Select the verified Graphdeco extension rather than inherited DEG-S packages.
sys.path.insert(0, '/data/peiminnan/3dgs-qfig-r2-20260830/measurement_r2/venv/base21_attempt3/lib/python3.10/site-packages')
from graphdeco_direct_legacy import load_scene, inputs
from common_legacy import canonical_gt, quality, save_ppm
from FasterGSTestbedCudaBackend import _C
from FasterGSTestbedCudaBackend.torch_bindings.rasterization import diff_rasterize, RasterizerSettings
from FasterGSTestbedCudaBackend.torch_bindings.adam import FusedAdam

VARIANTS={
 'basis': (False,False,False,False,False,False,False),
 'gaussian_backward': (False,False,False,False,False,True,False),
 'optimized_torch_adam': (True,True,True,True,True,True,True),
 'optimized_fused_adam': (True,True,True,True,True,True,True),
}

def write_csv(path, rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scene',default='truck');p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--views',default='0,1,2,3');p.add_argument('--repeats',type=int,default=30)
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--output',required=True)
    p.add_argument('--ncu-stage',choices=['forward','backward','update'])
    p.add_argument('--width',type=int,default=800)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(20260905);torch.cuda.set_device(0)
    if a.scene=='truck':
        source='/data/peiminnan/gaussian-splatting/data/truck';model='/data/peiminnan/gaussian-splatting/output/truck'
    else:
        source='/data/peiminnan/3DGS-Arch/data/'+a.scene;model='/data/peiminnan/3DGS-Arch/model/'+a.scene
    g,cameras=load_scene(source,model,30000,a.width,LEGACY)
    from utils.loss_utils import ssim
    from diff_gaussian_rasterization import _C as legacy_c
    params=[g._xyz,g._features_dc,g._features_rest,g._opacity,g._scaling,g._rotation]
    saved=[x.detach().clone() for x in params]
    lrs=[1.6e-6,0.0025,0.000125,0.025,0.005,0.001]
    groups=[{'params':[x],'lr':lr} for x,lr in zip(params,lrs)]
    opt=FusedAdam(groups,lr=0.,eps=1e-15) if a.variant=='optimized_fused_adam' else torch.optim.Adam(groups,lr=0.,eps=1e-15)
    # Allocate optimizer arrays before measurements; replay identical initialized moments.
    for x in params:x.grad=torch.zeros_like(x)
    opt.step();opt.zero_grad(set_to_none=True)
    flags=VARIANTS[a.variant];empty=torch.empty(0,device='cuda')
    raws=[];checks=[]
    def restore():
        with torch.no_grad():
            for x,v in zip(params,saved):
                x.copy_(v);x.grad=None
                state=opt.state[x];state['exp_avg'].zero_();state['exp_avg_sq'].zero_()
                if isinstance(state['step'],torch.Tensor):state['step'].fill_(0)
                else:state['step']=0
    for vi in map(int,a.views.split(',')):
        view=cameras[vi];w,h=view.image_width,view.image_height
        settings=RasterizerSettings(view.world_view_transform.T.contiguous(),view.camera_center.contiguous(),torch.zeros(3,device='cuda'),16,w,h,
            w/(2*math.tan(view.FoVx/2)),h/(2*math.tan(view.FoVy/2)),w/2,h/2,0.2,10000.,*flags)
        matches=[x for x in (Path(source)/'images').iterdir() if x.stem==view.image_name and x.suffix.lower() in ['.jpg','.jpeg','.png']]
        if len(matches)!=1:raise RuntimeError(f'Expected one source image: {view.image_name}, got {matches}')
        gt_array=np.asarray(Image.open(matches[0]).convert('RGB').resize((w,h)),dtype=np.uint8).copy()
        gt=torch.from_numpy(gt_array).permute(2,0,1).float().cuda()/255.
        def args():
            return (params[0],params[4] if flags[2] else params[4].exp(),
                    params[5] if flags[2] else torch.nn.functional.normalize(params[5],dim=-1),
                    params[3] if flags[2] else params[3].sigmoid(),
                    torch.cat((params[1],params[2]),dim=1).contiguous(),empty,empty)
        def forward():return diff_rasterize(*args(),empty,settings)
        restore()
        with torch.no_grad():
            direct=_C.forward(*args(),*settings.as_tuple());im=direct[0];pairs=int(direct[5])
            d=inputs(view,g)
            reference=legacy_c.rasterize_gaussians(d['bg'],d['means'],d['colors'],d['opacity'],d['scales'],d['rot'],1.,d['cov'],d['view'],d['proj'],d['tanx'],d['tany'],h,w,d['sh'],d['degree'],d['cam'],False,False)[1]
            check={'scene':a.scene,'variant':a.variant,'view':vi,'image':view.image_name,'width':w,'height':h,'gaussians':len(g._xyz),'pairs':pairs,
                   **quality(im,gt),'reference_psnr_db':quality(reference,gt)['psnr_db'],
                   'reference_max_abs':(im-reference).abs().max().item(),'reference_rmse':(im-reference).square().mean().sqrt().item(),
                   'reference_ssim':ssim(reference.clamp(0,1),gt).item(),'ssim':ssim(im.clamp(0,1),gt).item()}
            save_ppm(im,out/f'view{vi}.ppm')
            del direct,reference,im,d
        # Separate complete-render-call timings (not sum of stage medians).
        if not a.ncu_stage:
            with torch.no_grad():
                for ri in range(-a.warmup,a.repeats):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();t=time.perf_counter();start.record();im=forward();end.record();end.synchronize()
                    if ri>=0:raws.append({'scene':a.scene,'variant':a.variant,'view':vi,'repeat':ri,'scope':'forward_independent','gpu_ms':start.elapsed_time(end),'wall_ms':(time.perf_counter()-t)*1000})
                    del im
        for ri in range(-a.warmup,a.repeats):
            restore();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
            capture=bool(a.ncu_stage and ri==0)
            def cap(stage,start):
                if capture and a.ncu_stage==stage:
                    torch.cuda.synchronize()
                    if start:torch.cuda.cudart().cudaProfilerStart()
                    else:torch.cuda.cudart().cudaProfilerStop()
            t=time.perf_counter();ev[0].record();cap('forward',True);im=forward();cap('forward',False);ev[1].record()
            loss=0.8*(im-gt).abs().mean()+0.2*(1-ssim(im,gt));ev[2].record()
            cap('backward',True);loss.backward();cap('backward',False);ev[3].record()
            if ri==0:
                # Checks copied outside timed/captured ranges in a separate pass below.
                pass
            cap('update',True);opt.step();cap('update',False);ev[4].record();ev[4].synchronize()
            step_wall_ms=(time.perf_counter()-t)*1000
            if ri>=0:
                for si,scope in enumerate(['forward_in_step','loss','backward','update']):
                    raws.append({'scene':a.scene,'variant':a.variant,'view':vi,'repeat':ri,'scope':scope,'gpu_ms':ev[si].elapsed_time(ev[si+1]),'wall_ms':''})
                raws.append({'scene':a.scene,'variant':a.variant,'view':vi,'repeat':ri,'scope':'microstep_total','gpu_ms':ev[0].elapsed_time(ev[4]),'wall_ms':step_wall_ms})
            if ri==0:
                check['loss']=loss.item();check['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                gradstats=[]
                for x in params:
                    grad=x.grad
                    gradstats.append({'finite':bool(torch.isfinite(grad).all()),'l2':grad.norm().item(),'max_abs':grad.abs().max().item()})
                check['grad_stats']=gradstats
                # Full gradients permit exact cross-variant verification; one view only limits disk use.
                if vi==0 and not a.ncu_stage:torch.save({'grads':[x.grad.detach().cpu() for x in params],'params_after':[x.detach().cpu() for x in params]},out/'gradient_update_view0.pt')
            del loss,im
        checks.append(check);print(json.dumps(check),flush=True)
    write_csv(out/'raw.csv',raws)
    ply=Path(model)/'point_cloud/iteration_30000/point_cloud.ply'
    hasher=hashlib.sha256()
    with ply.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):hasher.update(chunk)
    manifest={'args':vars(a),'source_commit':'7ebae160fa1bc388f082bd4ec74316de6dd9992a','device':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,
       'ply':str(ply),'ply_sha256':hasher.hexdigest(),'settings':list(flags),'checks':checks,
       'boundary':'fixed-checkpoint replay: independent full forward; Forward + 0.8 L1/0.2 DSSIM + Backward + Adam. Restore excluded. No densification/pruning/data-loading; no convergence claim.',
       'optimizer':'official FasterGS FusedAdam' if a.variant=='optimized_fused_adam' else 'torch.optim.Adam default foreach=None, fused=None',
       'optimizer_state':'allocated arrays reset to zero moments/step before every repeat; identical checkpoint restored; first-update arithmetic without allocation',
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'ncu_timing_not_for_speedup':bool(a.ncu_stage)}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('DONE',out,flush=True)
if __name__=='__main__':main()
