"""Freeze the live four-panel Fig. 8, append one measured row, keep its geometry."""
import csv, hashlib, importlib.util, io, json, math, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT=Path(__file__).resolve().parents[1]
LIVE=Path('F:/OneDrive/3dgs-survey-tpds')
STEM='fig_same_input_backend_realization'
BEFORE=ROOT/'before';DATA=ROOT/'data';FIG=ROOT/'figures';REMOTE=ROOT/'remote'
for p in (BEFORE,DATA,FIG):p.mkdir(exist_ok=True)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open(newline='',encoding='utf-8-sig')))
def dump(p,rows,fields=None):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

sources=['scripts/plot_same_input_backends.py','scripts/figure_theme.py','data/same_input_backend_summary.csv','data/same_input_backend_per_view.csv']
sources+=['figures/'+STEM+ext for ext in ('.pdf','.png','.svg')]
manifestpath=BEFORE/'sha256.json'
if not manifestpath.exists():
    hashes={}
    for rel in sources:
        dst=BEFORE/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(LIVE/rel,dst);hashes[rel]=sha(dst)
    manifestpath.write_text(json.dumps(hashes,indent=2))
hashes=json.loads(manifestpath.read_text())
assert all(sha(LIVE/r)==h==sha(BEFORE/r) for r,h in hashes.items()),'Live input changed: do not overwrite snapshot'
old=read(BEFORE/'data/same_input_backend_per_view.csv')
old_summary=read(BEFORE/'data/same_input_backend_summary.csv')
timing={int(r['view']):r for r in read(REMOTE/'timings/per_view.csv')}
quality={int(r['view']):r for r in read(REMOTE/'quality.csv')}
raw=read(REMOTE/'timings/raw_repeats.csv');assert len(raw)==120
assert len({(r['view_index'],r['repeat_index']) for r in raw})==120
manifest=json.loads((REMOTE/'timings/manifest.json').read_text())
assert manifest['ply_sha256']=='65ecf4058135a030cddd2198326f67172a4101344b0b54a3fa370cf45ea9688c'
assert manifest['cameras_sha256']=='802e9eb9ee7deb034309baecca6d7de2a02b0cb70897a06bdb9ae36ba5bfd5c6'

def classify(name,bucket):
    # Preserve original Fig. 8 implementation bins (NOT canonical stages).
    # Keep a second semantic scope column to expose fused/joint boundaries.
    if 'RadixSort' in name:return 'sorting_ms','Sorting'
    if 'preprocess_w_tile_based_culling' in name:return 'preprocess_binning_ms','Projection+Sorting (joint footprint/count computation)'
    if 'apply_depth_ordering' in name or 'create_instances_' in name:return 'preprocess_binning_ms','Sorting'
    if 'DeviceScan' in name:return ('rasterization_ms','Blending (bucket-state preparation)') if bucket else ('preprocess_binning_ms','Sorting')
    if 'extract_instance_ranges_' in name:return 'rasterization_ms','Sorting'
    if 'extract_bucket_counts' in name:return 'rasterization_ms','Blending (bucket-state preparation)'
    if 'blend_and_write_bucket_data' in name:return 'rasterization_ms','Blending+backward-state storage (joint kernel)'
    raise AssertionError('Unclassified kernel: '+name)

kernels=[];new=[];quality_deltas=[]
metrics=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum']
stages=['preprocess_binning_ms','sorting_ms','rasterization_ms','other_ms']
for vi in range(4):
    t=timing[vi];q=quality[vi];rows=[r for r in raw if int(r['view_index'])==vi]
    assert len(rows)==30 and {int(r['repeat_index']) for r in rows}==set(range(30))
    assert math.isclose(np.median([float(r['gpu_ms']) for r in rows]),float(t['forward_ms']))
    text=(REMOTE/'ncu'/f'view{vi}.csv').read_text();reader=csv.DictReader(io.StringIO(text[text.index('"ID","Process ID"'):]))
    units=next(reader);assert units[metrics[0]]=='nsecond' and all(units[x]=='byte' for x in metrics[1:])
    seen=set();acc={s:0. for s in stages};sums=np.zeros(4);bucket=False
    for row in reader:
        if not row.get('ID','').isdigit():continue
        key=(row['Process ID'],row['ID']);assert key not in seen;seen.add(key)
        name=row['Kernel Name'];bucket=bucket or 'extract_bucket_counts' in name
        category,scope=classify(name,bucket)
        val=np.array([float(row[x].replace(',','')) for x in metrics]);assert np.isfinite(val).all() and (val>=0).all()
        acc[category]+=val[0]/1e6;sums+=val
        kernels.append({'view':vi,'kernel_id':row['ID'],'kernel':name,'legacy_figure_bin':category,'semantic_scope':scope,'duration_ms':val[0]/1e6,'dram_read_bytes':val[1],'dram_write_bytes':val[2],'l2_bytes':val[3]})
    assert seen and math.isclose(sum(acc.values()),sums[0]/1e6,rel_tol=1e-12)
    ncum=json.loads((REMOTE/f'ncu_view{vi}'/'manifest.json').read_text())
    assert ncum['ncu'] and all(ncum['views'][0][k]==int(t[k]) for k in ('n_active','n_pair'))
    ref=next(r for r in old if r['backend']=='Graphdeco' and int(r['view'])==vi)
    assert ref['image_name']==t['image_name']==q['image_name']
    delta=float(q['psnr'])-float(ref['psnr']);assert delta>=-.5
    quality_deltas.append(delta)
    new.append({'backend':'Faster-GS','view':vi,'image_name':t['image_name'],'n_active':int(t['n_active']),'n_pair':int(t['n_pair']),
        'forward_ms':float(t['forward_ms']),'forward_p95_ms':float(t['forward_p95_ms']),
        'peak_allocated_bytes':float(t['peak_allocated_mib'])*2**20,'peak_reserved_bytes':float(t['peak_reserved_mib'])*2**20,
        **acc,'ncu_kernel_sum_ms':sums[0]/1e6,'dram_read_bytes':sums[1],'dram_write_bytes':sums[2],'dram_total_bytes':sums[1]+sums[2],'l2_bytes':sums[3],'kernel_count':len(seen),
        **{k:float(q[k]) for k in ('psnr','ssim','lpips')}})
new_summary={'backend':'Faster-GS','views':4}
for key in old_summary[0]:
    if key in ('backend','views'):continue
    metric,op=key.rsplit('_',1);values=[r[metric] for r in new]
    new_summary[key]=float({'median':np.median,'min':np.min,'max':np.max}[op](values))
dump(DATA/'same_input_backend_per_view.csv',old+new,list(old[0]))
dump(DATA/'same_input_backend_summary.csv',old_summary+[new_summary],list(old_summary[0]))
dump(DATA/'fastergs_kernel_mapping.csv',kernels)
assert read(DATA/'same_input_backend_per_view.csv')[:len(old)]==old
assert read(DATA/'same_input_backend_summary.csv')[:len(old_summary)]==old_summary

sys.path.insert(0,str(BEFORE/'scripts'))
spec=importlib.util.spec_from_file_location('original_plot',BEFORE/'scripts/plot_same_input_backends.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.configure_style();captured=[]
save=matplotlib.figure.Figure.savefig;close=plt.close
matplotlib.figure.Figure.savefig=lambda fig,*args,**kwargs:None
plt.close=lambda fig:captured.append(fig)
mod.build_main_figure({r['backend']:r for r in old_summary});before=captured.pop()
before.canvas.draw();bounds=before.get_tightbbox(before.canvas.get_renderer()).padded(plt.rcParams['savefig.pad_inches'])
original_axes=[list(ax.get_position().bounds) for ax in before.axes]
original_xlim=[ax.get_xlim() for ax in before.axes]
matplotlib.figure.Figure.savefig=save;plt.close=close
save(before,FIG/'baseline_regenerated.png',dpi=300,bbox_inches='tight')
mod.ORDER=(*mod.ORDER,'Faster-GS');mod.COLORS['Faster-GS']='#88742A'
matplotlib.figure.Figure.savefig=lambda fig,*args,**kwargs:None
plt.close=lambda fig:captured.append(fig)
mod.build_main_figure({r['backend']:r for r in old_summary+[new_summary]});after=captured.pop()
matplotlib.figure.Figure.savefig=save;plt.close=close
for ax,xlim in zip(after.axes,original_xlim):ax.set_xlim(xlim)
assert original_axes==[list(ax.get_position().bounds) for ax in after.axes]
for ext in ('.pdf','.svg','.png'):save(after,FIG/('fig8_fastergs_preview'+ext),dpi=300,bbox_inches='tight')
close(before);close(after)
with fitz.open(BEFORE/'figures'/f'{STEM}.pdf') as d:oldpdf=list(d[0].mediabox)
with fitz.open(FIG/'fig8_fastergs_preview.pdf') as d:newpdf=list(d[0].mediabox)
oldsize=Image.open(BEFORE/'figures'/f'{STEM}.png').size;newsize=Image.open(FIG/'fig8_fastergs_preview.png').size
assert oldsize==newsize,(oldsize,newsize)
assert np.allclose(oldpdf,newpdf,atol=.001),(oldpdf,newpdf)
assert np.array_equal(np.asarray(Image.open(BEFORE/'figures'/f'{STEM}.png')),np.asarray(Image.open(FIG/'baseline_regenerated.png')))
assert all(sha(LIVE/r)==h for r,h in hashes.items())
control=[]
for row in read(REMOTE/'reference_control/per_view.csv'):
    ref=next(r for r in old if r['backend']=='Graphdeco' and r['view']==row['view'])
    assert row['image_name']==ref['image_name'] and all(int(row[k])==int(ref[k]) for k in ('n_active','n_pair'))
    drift=float(row['forward_ms'])/float(ref['forward_ms'])-1
    assert abs(drift)<.01
    frozen_image=ROOT.parents[1]/'fig8_same_input_backends/remote_evidence/results/graphdeco_formal_samegpu_r2/images'/f"{int(row['view']):02d}.ppm"
    fresh_image=REMOTE/'reference_control'/f"view{row['view']}.ppm"
    assert sha(frozen_image)==sha(fresh_image)
    control.append({'view':int(row['view']),'relative_timing_drift':drift,'render_sha256_matches_frozen':True})
validation={'status':'PASS','old_rows_unchanged':True,'old_per_view_rows':len(old),'added_per_view_rows':4,'added_summary_rows':1,'timing_repeats':120,
    'unique_ncu_kernels':len(kernels),'no_missing_or_duplicate_kernels':True,'quality_delta_psnr_db':quality_deltas,
    'png_dimensions_original':oldsize,'png_dimensions_preview':newsize,'pdf_mediabox_original':oldpdf,'pdf_mediabox_preview':newpdf,
    'axes_positions_unchanged':True,'x_limits_unchanged':True,'live_files_unchanged':True,'baseline_regeneration_pixel_identical':True,'same_day_graphdeco_control':control,'new_summary':new_summary,
    'composition_note':'Preserved original implementation bins. Sorting bin is radix-sort kernels, NOT complete semantic Sorting stage. Fused scopes kept intact; full semantic mapping in fastergs_kernel_mapping.csv.'}
(ROOT/'VALIDATION.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))
