"""Rebuild Local-GS and tile summaries and join them to the frozen Fig6 inputs."""
from pathlib import Path
import argparse,csv,math,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'paper'
def read(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def near(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9),(a,b)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=ROOT/'build/runtime-joins');a=parser.parse_args();out=a.output_dir.resolve()
    assert out!=P and P not in out.parents
    subprocess.run([sys.executable,str(P/'collection/runtime/analyze_localgs_forward.py'),'--result-root',str(P/'raw/runtime/localgs_forward'),'--pair-root',str(P/'raw/runtime/localgs_pair_counts'),'--out-dir',str(out/'localgs')],check=True)
    subprocess.run([sys.executable,str(P/'collection/runtime/analyze_tile_distribution.py'),'--new-root',str(P/'raw/runtime/tile_distribution'),'--historical-view-csv',str(P/'data/VIEW_LEVEL_COMBINED.csv'),'--out-dir',str(out/'tiles')],check=True)
    local={(r['scene'],int(r['view_id'])):r for r in read(out/'localgs/localgs_paired_view_metrics.csv')}
    count=0
    for r in read(P/'data/runtime_synthesis_condition_level.csv'):
        if r['work']!='Local-GS':continue
        scene,view=r['condition_id'].removeprefix('LocalGS-').split('-view');base=local[(scene,int(view))]
        for public,native in [('w_base','n_pair_baseline'),('w_opt','n_pair_localgs'),('t_base','external_gpu_ms_median_baseline_bracket'),('t_opt','external_gpu_ms_median_opt')]:near(r[public],base[native])
        count+=1
    assert count==64
    def key(r):return r['scene'],int(r['view_id']),int(r['tile_x'])
    joined={key(r):r for r in read(out/'tiles/paired_view_metrics.csv')}
    fields=['task_count','mean','cv','p95_over_mean','p99_over_mean','max_over_mean','gini','top1pct_work_share','n_pair','n_candidate','n_eval','n_blend','pair_pipeline_ms_median','raster_ms_median','e2e_gpu_ms_median']
    for f in (P/'raw/tile_extra/count').glob('*/tile_distribution.csv'):
        for r in read(f):
            values=np.load(f.parent/r['raw_file'])['tile_list_length']
            r['p99_over_mean']=float(np.percentile(values,99)/np.mean(values))
            joined[key(r)]=r
    for f in (P/'raw/tile_extra/profile').glob('*/profile_summary.csv'):
        for r in read(f):
            dst=joined[key(r)]
            dst['pair_pipeline_ms_median']=sum(float(r[k+'_ms_median']) for k in ('pair_scan','pair_materialize','sort','range'))
            for k in ('raster_ms_median','e2e_gpu_ms_median'):dst[k]=r[k]
    expected=read(P/'data/runtime_tile_paired_view_metrics_5tiles.csv');assert len(expected)==len(joined)==320
    for r in expected:
        for k in fields:near(r[k],joined[key(r)][k])
    print('PASS: 64 Local-GS conditions and 320 tile-view rows match original records; historical pair_pipeline field is preserved, not renamed full Sorting')
if __name__=='__main__':main()
