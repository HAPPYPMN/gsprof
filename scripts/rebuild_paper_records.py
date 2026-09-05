"""Validate raw paper measurements and export the six-backend/six-method release."""
from pathlib import Path
import argparse,csv,hashlib,json,math,statistics,sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1];P=ROOT/'paper'
sys.path.insert(0,str(ROOT/'src'))
from gsprof.schema import PROFILE_FIELDS,MATCHED_FIELDS,read_csv,write_csv,validate_file
from gsprof.normalize import same_input_backends,workload_3090,runtime_synthesis
from gsprof.aggregate import aggregate_rows,quantile

def read(p):return read_csv(p)[1]
def near(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9),(a,b)
def ncu_rows(path):
    lines=path.read_text(encoding='utf-8').splitlines()
    start=next(i for i,line in enumerate(lines) if line.startswith('"ID","Process ID"'))
    return [r for r in csv.DictReader(lines[start:]) if r.get('Kernel Name')]
def raw_medians(rows,view='view_index',value='gpu_ms',repeat='repeat_index'):
    groups=defaultdict(list);ids=set()
    for r in rows:
        key=(int(r[view]),int(r[repeat]));assert key not in ids,key;ids.add(key);groups[key[0]].append(float(r[value]))
    assert all(len(v)==30 for v in groups.values())
    return {k:statistics.median(v) for k,v in groups.items()}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,default=ROOT/'validation')
    args=ap.parse_args();out=args.output_dir.resolve()
    if out==P or P in out.parents:ap.error('Never overwrite paper inputs')
    out.mkdir(parents=True,exist_ok=True)
    registry=json.loads((P/'BACKENDS.json').read_text())
    native=read(P/'data/same_input_backend_per_view.csv')
    assert len(native)==24 and len({r['backend'] for r in native})==6
    # No normal-run stage timers are inferred from NCU replay data.
    backend=same_input_backends(P/'data/same_input_backend_per_view.csv')
    kernels=read(P/'data/canonical_kernel_mapping.csv');assert len(kernels)==532
    grouped=defaultdict(list);ids=set()
    for r in kernels:
        key=(r['backend'],int(r['view']),int(r['kernel_index']));assert key not in ids,key
        ids.add(key);grouped[key[:2]].append(r)
    # Check every mapped launch against the original NCU export, not only a derived table.
    ncu_files={'Graphdeco':'graphdeco','gsplat':'gsplat','FlashGS':'flashgs','StopThePop':'stopthepop','Speedy-Splat':'speedy'}
    for method in registry:
        original=ncu_rows(P/'raw/backends/ncu'/f'{ncu_files[method]}_samegpu_allviews_r2.csv') if method!='Faster-GS' else None
        if original is not None:assert len(original)%4==0
        for view in range(4):
            measured=ncu_rows(P/'raw/fastergs_fig8/ncu'/f'view{view}.csv') if original is None else original[view*len(original)//4:(view+1)*len(original)//4]
            mapped=grouped[(method,view)];assert len(measured)==len(mapped)
            for a,b in zip(measured,mapped):
                assert a['Kernel Name']==b['kernel_name'],(method,view)
                for metric,col in [('gpu__time_duration.sum','duration_ns'),('dram__bytes_read.sum','dram_read_bytes'),('dram__bytes_write.sum','dram_write_bytes'),('lts__t_bytes.sum','l2_bytes')]:near(a[metric].replace(',',''),b[col])
    mapping={'projection_ms':'ncu_projection_ms','sorting_ms':'ncu_sorting_ms','blending_ms':'ncu_blending_ms',
             'projection_sorting_ms':'ncu_projection_sorting_joint_ms','other_ms':'ncu_unassigned_ms'}
    repeats=0
    for method,info in registry.items():
        raw=read(ROOT/info['raw_timings'])
        if method=='FlashGS':
            raw=[{**r,'gpu_ms':r['total_forward_ms'],'repeat_index':r['repeat'],'active_count':r['n_active'],'pair_count':r['n_pair']} for r in raw]
        med=raw_medians(raw);repeats+=len(raw)
        for r in (x for x in native if x['backend']==method):
            view=int(r['view']);near(r['forward_ms'],med[view])
            for sample in (x for x in raw if int(x['view_index'])==view):
                assert int(sample['active_count'])==int(r['n_active']) and int(sample['pair_count'])==int(r['n_pair'])
    for b,r in zip(backend,native):
        key=(r['backend'],int(r['view']));launches=grouped[key]
        assert len(launches)==int(r['kernel_count'])
        sums={s:sum(float(x['duration_ns'])/1e6 for x in launches if x['canonical_stage']==s) for s in mapping}
        near(sum(sums.values()),r['ncu_kernel_sum_ms'])
        for s,dst in mapping.items():near(sums[s],r[s]);b[dst]=sums[s]
        for col in ['dram_read_bytes','dram_write_bytes','l2_bytes']:near(sum(float(x[col]) for x in launches),r[col])
        near(float(r['dram_read_bytes'])+float(r['dram_write_bytes']),r['dram_total_bytes'])
        b['source_commit']=registry[r['backend']]['commit'];b['source_locator']='paper/data/same_input_backend_per_view.csv::'+str(key)
        b['raw_timing_source']=registry[r['backend']]['raw_timings']
        b['stage_timing_scope']='NCU replay canonical scopes, including joint Projection+Sorting; not unprofiled stage timers'
        b['notes']='N_active is post-projection pair-producing IDs; see paper/COUNTERS.md and paper/BACKENDS.json'
        b['ncu_sort_kernel_ms']=sum(float(x['duration_ns'])/1e6 for x in launches if 'RadixSort' in x['kernel_name'])
    reference=workload_3090(P/'raw/reference/analysis/VIEW_LEVEL_COMBINED.csv',P/'raw/reference/profiles')
    assert len(reference)==320
    reference_repeats=0
    for p in sorted((P/'raw/reference/profiles').glob('*/timing_raw.csv')):
        rows=read(p);reference_repeats+=len(rows)
        ids=[(r['run_id'],r['view_id'],r.get('repeat_id',r.get('repeat',''))) for r in rows]
        assert len(set(ids))==len(ids),p
    assert reference_repeats==9600
    for r in reference:
        raw=[x for x in read(P/'raw/reference/profiles'/r['condition_id']/'timing_raw.csv') if int(x['view_id'])==int(r['view_id'])]
        assert len(raw)==30
        near(r['sorting_ms'],statistics.median(sum(float(x[k]) for k in ('pair_scan_ms','pair_materialize_ms','sort_ms','range_ms')) for x in raw))
        r['source_locator']='paper/raw/reference/analysis/VIEW_LEVEL_COMBINED.csv::'+r['condition_id']+'/view='+str(r['view_id'])
        r['raw_timing_source']='paper/raw/reference/profiles/'+r['condition_id']+'/timing_raw.csv'
    matched=runtime_synthesis(P/'data/runtime_synthesis_condition_level.csv');assert len(matched)==98
    faster=[]
    for scene,run in [('truck','1'),('bonsai','2')]:
        variants={}
        for variant in ['basis','optimized_torch_adam']:
            folder=P/'raw/fastergs_fig6'/f'{scene}_{variant}_timing_r{run}'
            manifest=json.loads((folder/'manifest.json').read_text())
            rows=[r for r in read(folder/'raw.csv') if r['scope']=='forward_independent']
            med=raw_medians(rows,'view','gpu_ms','repeat')
            variants[variant]=(med,{int(c['view']):c for c in manifest['checks']},folder)
        for view in range(4):
            base,opt=variants['basis'],variants['optimized_torch_adam']
            faster.append({'schema_version':'3.0','record_id':f'fastergs:{scene}:{view}','work':'Faster-GS',
                'evidence_type':'survey-reproduced','workload_type':'association/list/sorting','workload_counter':'materialized Gaussian--tile associations (N_pair)',
                'condition_id':f'{scene}-view{view}','dataset':'Tanks and Temples / Mip-NeRF360','scene':scene,'resolution':f"{base[1][view]['width']}x{base[1][view]['height']}",
                'baseline':'official testbed basis','optimized':'official testbed seven rasterizer flags',
                'w_base':base[1][view]['pairs'],'w_opt':opt[1][view]['pairs'],'t_base':base[0][view],'t_opt':opt[0][view],
                'timing_unit':'ms/independent complete Forward wrapper','platform':'RTX 3090; PyTorch2.1.1+cu118',
                'source_locator':f'paper/raw/fastergs_fig6/{scene}_basis_timing_r{run} and {scene}_optimized_torch_adam_timing_r{run}; view{view}',
                'matched_boundary':'same model/view, official testbed; no Morton/split-SH; wrapper scope differs from Fig8 native call'})
    original={(r['scene'],int(r['view'])):r for r in read(P/'data/fastergs_conditions_preview.csv')}
    for r in faster:
        prev=original[(r['scene'],int(r['condition_id'].split('view')[1]))]
        near(float(r['w_base'])/float(r['w_opt']),prev['workload_pair_ratio']);near(float(r['t_base'])/float(r['t_opt']),prev['scope_speedup'])
    matched+=faster;aggregated=aggregate_rows(matched);assert len(aggregated)==6
    expected={r['work']:r for r in read(P/'data/runtime_synthesis_master.csv')+read(P/'data/fastergs_master_preview.csv')}
    for r in aggregated:
        for k in ('n_conditions','x_geomean','x_q1','x_q3','x_min','x_max','y_geomean','y_q1','y_q3','y_min','y_max'):near(r[k],expected[r['work']][k])
    for name,rows,fields in [('backend_profiles.csv',backend,PROFILE_FIELDS),('reference_profiles.csv',reference,PROFILE_FIELDS),('matched_conditions.csv',matched,MATCHED_FIELDS),('matched_aggregate.csv',aggregated,list(aggregated[0]))]:
        write_csv(out/name,fields,rows)
        if name!='matched_aggregate.csv':assert validate_file(out/name).ok
    scene_summary=[]
    for scene in sorted({r['scene'] for r in reference}):
        rs=[r for r in reference if r['scene']==scene]
        scene_summary.append({'scene':scene,'views':len(rs),**{k:statistics.median(float(r[k]) for r in rs) for k in ('projection_ms','sorting_ms','blending_ms','sort_kernel_ms','e2e_ms')}})
    replay=[]
    for method in sorted(registry):
        rs=[r for r in backend if r['method']==method]
        replay.append({'backend':method,'views':len(rs),**{k:statistics.mean(float(r[k]) for r in rs) for k in ('ncu_projection_ms','ncu_sorting_ms','ncu_blending_ms','ncu_projection_sorting_joint_ms','ncu_unassigned_ms','ncu_kernel_sum_ms')}})
    for name,rows in [('reference_scene_summary.csv',scene_summary),('backend_replay_mean.csv',replay),('ncu_launch_mapping.csv',kernels)]:write_csv(out/name,list(rows[0]),rows)
    sys.path.insert(0,str(P/'scripts'))
    import rebuild_evidence_coverage as coverage
    metrics,joints=coverage.aggregate(read(P/'data/ch7_reporting_coverage.csv'),read(P/'data/ch7_reporting_coverage_counts.csv'),read(P/'data/ch7_joint_evidence_coverage.csv'))
    assert len(read(P/'data/ch7_reporting_coverage.csv'))==62
    for old,new in zip(read(P/'data/ch7_reporting_coverage_counts.csv'),metrics):
        for field in ['available_n','applicable_n','available_percent']:near(old[field],new[field])
    for old,new in zip(read(P/'data/ch7_joint_evidence_coverage.csv'),joints):
        for field in ['available_n','applicable_n','available_percent']:near(old[field],new[field])
    report={'status':'pass','backend_views':24,'backend_repeats':repeats,'ncu_launches':532,'reference_views':320,'reference_repeats':reference_repeats,'matched_conditions':106,'matched_aggregates':6,'coverage_rows':62}
    (out/'paper_record_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
