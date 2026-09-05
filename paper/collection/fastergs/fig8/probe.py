"""Matched Fig. 8 direct native forward; counts are outside timed/captured scope."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/data/peiminnan/fig8-same-input-r1/adapters')
sys.path.insert(0, '/data/peiminnan/3dgs-qfig-r2-20260830/measurement_r2/venv/base21_attempt3/lib/python3.10/site-packages')
from graphdeco_direct_legacy import load_scene, inputs
from common_legacy import save_ppm, measure_repeats
from FasterGSTestbedCudaBackend import _C
from FasterGSTestbedCudaBackend.torch_bindings.rasterization import RasterizerSettings

ROOT=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs')
SOURCE=Path('/data/peiminnan/gaussian-splatting/data/truck')
MODEL=Path('/data/peiminnan/gaussian-splatting/output/truck')
LEGACY='/data/peiminnan/gaussian-splatting-official-legacy'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def dump(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def active_ids(output,n):
    # buffer_utils.h: 128-byte aligned KeyT[n] x2, uint[n] x2.
    # separate_sorting=True uses ushort keys; selector returned by native API.
    blob=output[3];count=int(output[5]);selector=int(output[7])
    assert selector in (0,1)
    base=blob.data_ptr();cursor=base;starts=[]
    for itemsize in (2,2,4,4):
        cursor=(cursor+127)&~127;starts.append(cursor-base);cursor+=itemsize*count
    offset=starts[2+selector]
    ids=blob[offset:offset+4*count].view(torch.int32)
    assert ids.numel()==count and int(ids.min())>=0 and int(ids.max())<n
    return int(torch.unique(ids).numel()),count,selector

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True)
    p.add_argument('--views',default='0,1,2,3');p.add_argument('--ncu',action='store_true')
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.cuda.set_device(0)
    g,views=load_scene(str(SOURCE),str(MODEL),30000,800,LEGACY)
    empty=torch.empty(0,device='cuda')
    native=(g._xyz,g._scaling,g._rotation,g._opacity,torch.cat((g._features_dc,g._features_rest),dim=1).contiguous(),empty,empty)
    rows=[];raws=[]
    for vi in map(int,a.views.split(',')):
        view=views[vi];w,h=view.image_width,view.image_height
        s=RasterizerSettings(view.world_view_transform.T.contiguous(),view.camera_center.contiguous(),torch.zeros(3,device='cuda'),16,w,h,
            w/(2*math.tan(view.FoVx/2)),h/(2*math.tan(view.FoVy/2)),w/2,h/2,.2,10000.,*(True,)*7)
        args=(*native,*s.as_tuple())
        def render():return _C.forward(*args)
        check=render();active,pairs,selector=active_ids(check,len(g._xyz))
        save_ppm(check[0],out/f'view{vi}.ppm');del check
        # Match old Fig. 8 harness, without counting/quality work in event range.
        if a.ncu:
            for _ in range(5):render()
            torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
            result=render();torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop();del result
            raw=[];memory={}
        else:
            raw,payload,memory=measure_repeats(render,lambda o:{'active_count':active,'pair_count':int(o[5])},5,30,'Faster-GS',vi,view.image_name)
            assert all(r['pair_count']==pairs for r in raw)
            raws.extend(raw)
        row={'backend':'Faster-GS','view':vi,'image_name':view.image_name,'n_active':active,'n_pair':pairs,'selector':selector,'width':w,'height':h,**memory}
        if raw:row.update(forward_ms=float(np.median([r['gpu_ms'] for r in raw])),forward_p95_ms=float(np.percentile([r['gpu_ms'] for r in raw],95)))
        rows.append(row);print(json.dumps(row),flush=True)
    dump(out/'per_view.csv',rows)
    if raws:dump(out/'raw_repeats.csv',raws)
    manifest={'commit':'7ebae160fa1bc388f082bd4ec74316de6dd9992a','flags':[True]*7,'morton':False,'split_sh':False,
        'boundary':'Native C++ forward with native inputs, concatenated SH and camera tensors prepared before timing. Fused activations remain inside native call. No Python activation/SH preparation, loss, backward, optimizer or I/O inside capture.',
        'counts':'Final materialized pair buffer: ushort keys; final uint primitive-index buffer selected by returned selector; unique IDs = N_active. No extra counting CUDA kernels inside timed/NCU range.',
        'ncu':a.ncu,'warmup':5,'repeats':1 if a.ncu else 30,'views':rows,
        'ply_sha256':sha(MODEL/'point_cloud/iteration_30000/point_cloud.ply'),'cameras_sha256':sha(MODEL/'cameras.json'),
        'script_sha256':sha(__file__),'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
