"""Sum measured counters once per kernel; keep captured scopes separate."""
import csv, io, json, math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
data=root/'data';out=data/'analysis'
metrics=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum']
summaries=[];kernels=[]
for path in sorted((data/'ncu').glob('*.csv')):
    text=path.read_text();start=text.find('"ID","Process ID"')
    if start<0:continue
    reader=csv.DictReader(io.StringIO(text[start:]));units=next(reader)
    values=list(reader);assert values,path
    seen=set();sums={k:0. for k in metrics}
    stem=path.stem.removeprefix('truck_').removesuffix('_ncu_r1');variant,scope=stem.rsplit('_',1)
    for row in values:
        if not row.get('ID','').isdigit():continue
        key=(row['Process ID'],row['ID']);assert key not in seen,(path,key);seen.add(key)
        vals={k:float(row[k].replace(',','')) for k in metrics};assert all(math.isfinite(x) and x>=0 for x in vals.values())
        for k,x in vals.items():sums[k]+=x
        kernels.append({'variant':variant,'captured_scope':scope,'kernel_id':row['ID'],'kernel':row['Kernel Name'],**vals})
    assert seen,path
    summaries.append({'scene':'truck','view':0,'variant':variant,'scope':scope,'kernel_count':len(seen),
       'dram_read_bytes':sums[metrics[1]],'dram_write_bytes':sums[metrics[2]],'dram_total_bytes':sums[metrics[1]]+sums[metrics[2]],
       'l2_bytes':sums[metrics[3]],'ncu_kernel_time_sum':sums[metrics[0]],'ncu_time_unit':units[metrics[0]],
       'cache_control':'all (NCU default)','clock_control':'base (NCU default)','replay_mode':'kernel (NCU default)'})
def dump(name,rows):
    if rows:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dump('ncu_scope_summary.csv',summaries);dump('ncu_kernel_counters.csv',kernels)
timing=list(csv.DictReader((out/'per_view.csv').open()))
paired=[]
for base,opt,scope in [('basis','gaussian_backward','backward'),('basis','optimized_torch_adam','forward'),('optimized_torch_adam','optimized_fused_adam','update')]:
    b=next((r for r in summaries if r['variant']==base and r['scope']==scope),None)
    o=next((r for r in summaries if r['variant']==opt and r['scope']==scope),None)
    if b is None or o is None:continue
    bt=next(r for r in timing if r['scene']=='truck' and r['view']=='0' and r['variant']==base)
    ot=next(r for r in timing if r['scene']=='truck' and r['view']=='0' and r['variant']==opt)
    key=('forward_independent' if scope=='forward' else scope)+'_ms'
    paired.append({'scene':'truck','view':0,'baseline':base,'optimized':opt,'scope':scope,
        'dram_ratio':b['dram_total_bytes']/o['dram_total_bytes'],'unprofiled_speedup':float(bt[key])/float(ot[key]),
        'counter_condition':'NCU kernel replay, cache flush all, base clocks; not natural warm-cache traffic'})
dump('ncu_matched_ratios.csv',paired)
print(json.dumps(paired,indent=2));print('profiled scopes:',len(summaries),'unique kernel records:',len(kernels))
