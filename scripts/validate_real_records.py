"""Rebuild release evidence from read-only survey measurements."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gsprof.normalize import workload_3090, same_input_backends, runtime_synthesis
from gsprof.schema import PROFILE_FIELDS, read_csv, write_csv, validate_file
from gsprof.timing import classify_kernel, REFERENCE_STAGES
from gsprof.aggregate import aggregate_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'validation')
    args=parser.parse_args()
    repo=args.repo_root.resolve();out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    reference=repo/'experiments/3dgs_workload_validation/results/pilot_e0_20260805'
    summary=reference/'analysis/VIEW_LEVEL_COMBINED.csv'
    backend=repo/'experiments/fig8_same_input_backends/derived/unified_per_view.csv'
    kernels=backend.with_name('ncu_kernel_raw_normalized.csv')
    matched=repo/'experiments/gpu_runtime_profiling/runtime_synthesis/data/runtime_synthesis_condition_level.csv'
    _,native=read_csv(summary)
    sources=[summary,backend,kernels,matched]+[reference/'profiles'/run/'timing_raw.csv'
               for run in sorted({r['run_id'] for r in native})]
    before={p.relative_to(repo).as_posix():digest(p) for p in sources}
    records=workload_3090(summary, reference/'profiles')
    backend_records=same_input_backends(backend,kernels)
    assert len(records)==320 and len(backend_records)==20
    raw_count=0
    for p in sources[4:]:raw_count+=len(read_csv(p)[1])
    assert raw_count==9600
    # Cross-check from raw columns independently of the production mapper.
    lookup={(r['run_id'],int(r['view_id'])):r for r in native}
    changed=0
    max_difference=0.0
    groups=defaultdict(list)
    for p in sources[4:]:
        for row in read_csv(p)[1]:groups[(row['run_id'],int(row['view_id']))].append(row)
    for row in records:
        key=(row['condition_id'],int(row['view_id']));raw=groups[key]
        assert len(raw)==30
        independent=[sum(float(r[k]) for k in ('pair_scan_ms','pair_materialize_ms','sort_ms','range_ms')) for r in raw]
        expected=statistics.median(independent)
        assert math.isclose(float(row['sorting_ms']),expected,rel_tol=1e-12)
        assert math.isclose(float(row['e2e_ms']),float(lookup[key]['e2e_gpu_ms_median']),rel_tol=1e-12)
        delta=abs(expected-float(row['sorting_component_medians_sum_ms']))
        changed+=delta>1e-10;max_difference=max(max_difference,delta)
    write_csv(out/'reference_profiles.csv',PROFILE_FIELDS,records)
    write_csv(out/'backend_profiles.csv',PROFILE_FIELDS,backend_records)
    for name in ('reference_profiles.csv','backend_profiles.csv'):
        report=validate_file(out/name)
        assert report.ok, report.errors
    _,launches=read_csv(kernels)
    mapped=[]
    for row in launches:
        mapped.append({**row,'stage':classify_kernel(row['backend'],row['kernel_name'])})
    write_csv(out/'ncu_launch_mapping.csv',list(mapped[0]),mapped)
    # Matched arithmetic is intentionally unchanged by the stage correction.
    matched_rows=runtime_synthesis(matched)
    aggregated=aggregate_rows(matched_rows)
    assert len(matched_rows)==98 and len(aggregated)==5
    write_csv(out/'matched_aggregate.csv',list(aggregated[0]),aggregated)
    stage_summary=[]
    for scene in sorted({r['scene'] for r in records}):
        rows=[r for r in records if r['scene']==scene]
        stage_summary.append({'scene':scene,'views':len(rows),**{
            k:statistics.median(float(r[k]) for r in rows)
            for k in ('projection_ms','sorting_ms','blending_ms','sort_kernel_ms','e2e_ms')}})
    write_csv(out/'reference_scene_summary.csv',list(stage_summary[0]),stage_summary)
    replay_summary=[]
    keys=('ncu_projection_ms','ncu_sorting_ms','ncu_blending_ms',
          'ncu_projection_sorting_joint_ms','ncu_unassigned_ms','ncu_kernel_sum_ms')
    for method in sorted({r['method'] for r in backend_records}):
        rows=[r for r in backend_records if r['method']==method]
        replay_summary.append({'backend':method,'views':len(rows),**{
            k:statistics.mean(float(r[k]) for r in rows) for k in keys}})
    write_csv(out/'backend_replay_mean.csv',list(replay_summary[0]),replay_summary)
    after={p.relative_to(repo).as_posix():digest(p) for p in sources}
    assert before==after, 'source mutation'
    report={'status':'pass','schema_version':'3.0','reference_views':len(records),
            'raw_repetitions':raw_count,'backend_views':len(backend_records),
            'ncu_launches':len(launches),'matched_conditions':len(matched_rows),
            'matched_aggregates':len(aggregated),'stage_partition':REFERENCE_STAGES,
            'sorting_median_differs_from_component_median_sum_views':changed,
            'max_sorting_median_difference_ms':max_difference,
            'original_forward_medians_preserved':True,'raw_sources_unchanged':True,
            'source_sha256':before}
    (out/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()
