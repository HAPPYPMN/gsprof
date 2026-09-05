import json
from pathlib import Path
import torch
torch.set_num_threads(2)
root=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs')
rows=[]
for scene,revision in [('truck','r1'),('bonsai','r2')]:
    for baseline,optimized in [('basis','gaussian_backward'),('optimized_torch_adam','optimized_fused_adam')]:
        bp=root/'results'/f'{scene}_{baseline}_timing_{revision}'
        op=root/'results'/f'{scene}_{optimized}_timing_{revision}'
        if not (bp/'manifest.json').exists() or not (op/'manifest.json').exists():continue
        b=torch.load(bp/'gradient_update_view0.pt',map_location='cpu');o=torch.load(op/'gradient_update_view0.pt',map_location='cpu')
        mb=json.loads((bp/'manifest.json').read_text());mo=json.loads((op/'manifest.json').read_text())
        assert mb['ply_sha256']==mo['ply_sha256']
        for label,tensors in [('grads',b['grads']),('params_after',b['params_after'])]:
            for i,x in enumerate(tensors):
                y=o[label][i];d=x-y
                row={'scene':scene,'baseline':baseline,'optimized':optimized,'quantity':label,'parameter':i,
                     'max_abs':d.abs().max().item(),'relative_l2':d.norm().item()/max(x.norm().item(),1e-30),
                     'finite':bool(torch.isfinite(x).all() and torch.isfinite(y).all())}
                rows.append(row)
        print(scene,baseline,optimized,'image_hash_equal',all(x['render_sha256_u8']==y['render_sha256_u8'] for x,y in zip(mb['checks'],mo['checks'])),flush=True)
        del b,o,x,y,d
(root/'analysis/gradient_comparison.json').write_text(json.dumps(rows,indent=2))
for r in rows:print(json.dumps(r),flush=True)
