import csv, hashlib, json, math, statistics
from pathlib import Path
import numpy as np
ROOT=Path('/data/peiminnan/gsprof-new-baselines-20260905/fastergs')
out=ROOT/'analysis';out.mkdir(exist_ok=True)
def dump(name,rows):
    if not rows:return
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[];quality=[];validations=[]
for path in sorted((ROOT/'results').glob('*_timing_r*')):
    if not (path/'manifest.json').exists():continue
    m=json.loads((path/'manifest.json').read_text());rows=list(csv.DictReader((path/'raw.csv').open()))
    seen=set()
    for r in rows:
        key=(r['view'],r['repeat'],r['scope']);assert key not in seen;seen.add(key)
        assert math.isfinite(float(r['gpu_ms'])) and float(r['gpu_ms'])>0
    assert len(rows)==4*30*6,(path,len(rows))
    for v in range(4):
        scopes={s:[float(r['gpu_ms']) for r in rows if int(r['view'])==v and r['scope']==s] for s in {r['scope'] for r in rows}}
        for ri in range(30):
            subtotal=sum(scopes[s][ri] for s in ['forward_in_step','loss','backward','update'])
            assert abs(subtotal-scopes['microstep_total'][ri])<.01,(path,v,ri)
        q=next(c for c in m['checks'] if c['view']==v)
        assert all(x['finite'] for x in q['grad_stats'])
        result={'scene':m['args']['scene'],'variant':m['args']['variant'],'view':v,'image':q['image'],'pairs':q['pairs'],'gaussians':q['gaussians']}
        for s,values in scopes.items():result[s+'_ms']=statistics.median(values)
        result['update_fraction']=statistics.median([u/t for u,t in zip(scopes['update'],scopes['microstep_total'])])
        summary.append(result)
        quality.append({k:q[k] for k in ['scene','variant','view','psnr_db','reference_psnr_db','reference_rmse','reference_max_abs','ssim','reference_ssim','render_sha256_u8','gt_sha256_u8']})
    validations.append({'run':path.name,'rows':len(rows),'unique':True,'stage_sum_check':True,'gradients_finite':True,'ply_sha256':m['ply_sha256']})
dump('per_view.csv',summary);dump('quality.csv',quality)
pairs=[]
for scene in sorted({r['scene'] for r in summary}):
    for base,opt,scope in [('basis','gaussian_backward','backward'),('basis','optimized_torch_adam','forward_independent'),('optimized_torch_adam','optimized_fused_adam','update')]:
        for v in range(4):
            b=next((r for r in summary if (r['scene'],r['variant'],r['view'])==(scene,base,v)),None)
            o=next((r for r in summary if (r['scene'],r['variant'],r['view'])==(scene,opt,v)),None)
            if not b or not o:continue
            pairs.append({'scene':scene,'view':v,'baseline':base,'optimized':opt,'scope':scope,
                'workload_pair_ratio':b['pairs']/o['pairs'],'scope_speedup':b[scope+'_ms']/o[scope+'_ms'],
                'microstep_speedup':b['microstep_total_ms']/o['microstep_total_ms'],
                'baseline_update_fraction':b['update_fraction'],'optimized_update_fraction':o['update_fraction']})
dump('paired_ratios.csv',pairs)
(out/'validation.json').write_text(json.dumps(validations,indent=2))
for scene in sorted({r['scene'] for r in summary}):
    for var in ['basis','gaussian_backward','optimized_torch_adam','optimized_fused_adam']:
        rr=[r for r in summary if r['scene']==scene and r['variant']==var]
        if rr:print(scene,var, json.dumps({k:round(statistics.median([r[k] for r in rr]),4) for k in ['forward_independent_ms','backward_ms','update_ms','microstep_total_ms','update_fraction']}))
