"""Isolate Adam correctness with identical recorded tensors and gradients."""
import json
from pathlib import Path
import torch
from FasterGSTestbedCudaBackend.torch_bindings.adam import FusedAdam
root=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs')
torch.set_num_threads(2)
data=torch.load(root/'results/truck_optimized_torch_adam_timing_r1/gradient_update_view0.pt',map_location='cpu')
left=[torch.nn.Parameter(x.cuda()) for x in data['params_after']]
right=[torch.nn.Parameter(x.detach().clone()) for x in left]
lrs=[1.6e-6,0.0025,0.000125,0.025,0.005,0.001]
opts=[torch.optim.Adam([{'params':[x],'lr':lr} for x,lr in zip(left,lrs)],lr=0.,eps=1e-15),
      FusedAdam([{'params':[x],'lr':lr} for x,lr in zip(right,lrs)],lr=0.,eps=1e-15)]
for x,y,g in zip(left,right,data['grads']):x.grad=g.cuda();y.grad=x.grad.clone()
rows=[]
for step in range(1,4):
    for opt in opts:opt.step()
    torch.cuda.synchronize()
    for i,(x,y) in enumerate(zip(left,right)):
        delta=(x-y).detach();scale=x.abs().clamp_min(1)
        rows.append({'step':step,'parameter':i,'max_abs':delta.abs().max().item(),
          'max_scaled_abs':(delta.abs()/scale).max().item(),'relative_l2':delta.norm().item()/max(x.norm().item(),1e-30),
          'finite':bool(torch.isfinite(x).all() and torch.isfinite(y).all())})
assert all(x['finite'] and x['max_scaled_abs']<2e-6 for x in rows),rows
(root/'analysis/adam_identical_validation.json').write_text(json.dumps(rows,indent=2))
print('PASS identical-gradient Adam; max_scaled_abs',max(x['max_scaled_abs'] for x in rows))
