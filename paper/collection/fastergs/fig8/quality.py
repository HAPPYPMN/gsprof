"""Apply the original Fig. 8 frozen uint8/LANCZOS PSNR, SSIM, LPIPS pipeline."""
import sys, json, math, csv, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,'/data/peiminnan/gaussian-splatting-official-legacy')
from utils.loss_utils import ssim
import lpips
ROOT=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs/fig8_matched_r1')
SOURCE=Path('/data/peiminnan/gaussian-splatting/data/truck/images')
def tensor(path,resize):
    im=Image.open(path).convert('RGB')
    if resize:im=im.resize((800,446),Image.Resampling.LANCZOS)
    a=np.asarray(im,dtype=np.float32)/255.
    assert a.shape==(446,800,3)
    return torch.from_numpy(a).permute(2,0,1).cuda()
model=lpips.LPIPS(net='alex').cuda().eval();rows=[]
with torch.no_grad():
    for row in csv.DictReader((ROOT/'timings/per_view.csv').open()):
        path=SOURCE/(row['image_name']+'.jpg');renderpath=ROOT/'timings'/('view'+row['view']+'.ppm')
        render=tensor(renderpath,False).clamp(0,1);gt=tensor(path,True)
        mse=float(torch.mean((render-gt)**2).item())
        rows.append({'view':row['view'],'image_name':row['image_name'],'psnr':-10*math.log10(max(mse,1e-12)),
            'ssim':float(ssim(render[None],gt[None]).item()),'lpips':float(model(render[None]*2-1,gt[None]*2-1).item()),
            'gt_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'render_sha256':hashlib.sha256(renderpath.read_bytes()).hexdigest()})
with (ROOT/'quality.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows,indent=2))
