"""Deterministic checks on the actual collected measurement package."""
import csv,hashlib,json,math,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1];data=root/'data'
checked=0
for line in (data/'MEASUREMENT_SHA256SUMS.txt').read_text().splitlines():
    expected,name=line.split('  ',1);p=data/name
    assert p.is_file(),p
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,p
    checked+=1
runs=0;rows_total=0
for path in (data/'results').glob('*_timing_r*'):
    if not (path/'manifest.json').exists():continue
    m=json.loads((path/'manifest.json').read_text());rows=list(csv.DictReader((path/'raw.csv').open()))
    expected={(str(v),str(r),s) for v in range(4) for r in range(30) for s in ['forward_independent','forward_in_step','loss','backward','update','microstep_total']}
    actual={(r['view'],r['repeat'],r['scope']) for r in rows}
    assert len(rows)==len(actual)==720 and actual==expected,path
    assert m['source_commit']=='7ebae160fa1bc388f082bd4ec74316de6dd9992a'
    assert all(x['finite'] for c in m['checks'] for x in c['grad_stats'])
    for v in range(4):
        for i in range(30):
            rr={r['scope']:float(r['gpu_ms']) for r in rows if r['view']==str(v) and r['repeat']==str(i)}
            assert abs(sum(rr[s] for s in ['forward_in_step','loss','backward','update'])-rr['microstep_total'])<.01
    runs+=1;rows_total+=len(rows)
assert runs==8 and rows_total==5760
scope=list(csv.DictReader((data/'analysis/ncu_scope_summary.csv').open()))
assert len(scope)==12
assert sum(int(r['kernel_count']) for r in scope)==554
ratios=list(csv.DictReader((data/'analysis/ncu_matched_ratios.csv').open()))
assert len(ratios)==3 and all(r['scene']=='truck' and r['view']=='0' for r in ratios)
adam=json.loads((data/'analysis/adam_identical_validation.json').read_text())
assert len(adam)==18 and all(r['finite'] and r['max_scaled_abs']<2e-6 for r in adam)
result={'status':'PASS','sha256_files_checked':checked,'timing_runs':runs,'timing_rows':rows_total,'ncu_scopes':len(scope),'ncu_kernels':554,
    'matched_ncu_comparisons':len(ratios),'adam_checks':len(adam),'exclusions':['failed Bonsai R1','smoke','NCU times from speedup','full-training/convergence claims']}
(root/'audit/VALIDATION.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
