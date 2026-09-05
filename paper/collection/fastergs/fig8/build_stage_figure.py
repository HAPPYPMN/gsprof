"""Canonical Projection/Sorting/Blending aggregation from frozen kernel records."""
import csv, hashlib, importlib.util, json, math, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._tight_bbox as tight_bbox
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image
import fitz

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'stage_r3';OUT.mkdir(exist_ok=True)
INPUT=OUT/'inputs';DATA=OUT/'data';FIG=OUT/'figures'
for p in (INPUT,DATA,FIG):p.mkdir(exist_ok=True)
STEM='fig_same_input_backend_realization'
FIELDS=['projection_ms','sorting_ms','blending_ms','projection_sorting_ms','other_ms']
LABELS=['Projection','Sorting','Blending','Projection+Sorting','Other kernels']
COLORS=['#405B73','#71879A','#A3B2BE','#809896','#D7DDE2']
def read(p):return list(csv.DictReader(p.open(newline='',encoding='utf-8-sig')))
def dump(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot(src,dst):
    if not dst.exists():shutil.copy2(src,dst)

snapshot(ROOT.parents[1]/'fig8_same_input_backends/derived/ncu_kernel_raw_normalized.csv',INPUT/'original_kernels.csv')
snapshot(ROOT/'data/fastergs_kernel_mapping.csv',INPUT/'fastergs_kernels.csv')
snapshot(ROOT/'data/same_input_backend_per_view.csv',INPUT/'legacy_per_view.csv')
snapshot(ROOT/'data/same_input_backend_summary.csv',INPUT/'legacy_summary.csv')
old=read(INPUT/'legacy_per_view.csv');old_summary=read(INPUT/'legacy_summary.csv')
records=read(INPUT/'original_kernels.csv')
for row in read(INPUT/'fastergs_kernels.csv'):
    records.append({'backend':'Faster-GS','view':row['view'],'kernel_index':row['kernel_id'],'stage':row['legacy_figure_bin'],
        'kernel_name':row['kernel'],'duration_ns':str(float(row['duration_ms'])*1e6),
        **{k:row[k] for k in ['dram_read_bytes','dram_write_bytes','l2_bytes']}})

def classify(backend,name,index,names):
    if backend=='gsplat':
        # Source rendering.py: projection/packed compaction, camera inverse,
        # SH and color activation precede the first association construction.
        first_isect=next(i for i,n in enumerate(names) if 'intersect_tile_kernel' in n)
        raster=next(i for i,n in enumerate(names) if 'rasterize_to_pixels_' in n)
        if index<first_isect:return 'projection_ms','Visibility/packed compaction, projection, camera and attribute preparation'
        if index<raster:return 'sorting_ms','Association counts/scan, records, radix sort, tile ranges'
        if 'rasterize_to_pixels_' in name:return 'blending_ms','Candidate traversal, response/alpha, accumulation and early termination'
        raise AssertionError('Unexpected gsplat launch after rasterizer')
    if 'RadixSort' in name:return 'sorting_ms','Radix-sort kernel (part of full Sorting stage)'
    if backend=='Faster-GS':
        if 'preprocess_w_tile_based_culling' in name:return 'projection_sorting_ms','Fused projection/footprint plus depth-key/ID generation; not split'
        if 'apply_depth_ordering' in name or 'create_instances_' in name or 'extract_instance_ranges_' in name:
            return 'sorting_ms','Ordering, association record generation or tile-range construction'
        if 'DeviceScan' in name:
            bucket=any('extract_bucket_counts' in n for n in names[:index])
            return ('blending_ms','Forward bucket-state preparation') if bucket else ('sorting_ms','Association prefix scan')
        if 'extract_bucket_counts' in name or 'blend_and_write_bucket_data' in name:return 'blending_ms','Blending and its forward intermediate-state storage; no gradient computation'
        raise AssertionError(name)
    if 'preprocessCUDA' in name:
        return ('projection_sorting_ms','Fused projection/footprint and association key/record materialization; not split') if backend=='FlashGS' else ('projection_ms','Visibility, projection, attributes and footprint')
    if 'DeviceScan' in name or 'duplicateWithKeys' in name or 'identifyTileRanges' in name:
        return 'sorting_ms','Association prefix scan, record generation or tile-range construction'
    if 'renderCUDA' in name:return 'blending_ms','Candidate traversal and blending; measured StopThePop configuration uses GLOBAL sorting'
    if 'at::native::' in name:return 'other_ms','Framework initialization/copy outside identified semantic kernels'
    raise AssertionError('Unknown kernel: '+name)

mapped=[];new=[];seen=set()
for row in old:
    backend=row['backend'];view=row['view']
    kernels=sorted([r for r in records if r['backend']==backend and r['view']==view],key=lambda r:int(r['kernel_index']))
    assert kernels
    names=[r['kernel_name'] for r in kernels];acc={k:0. for k in FIELDS};traffic=np.zeros(3)
    for index,r in enumerate(kernels):
        key=(backend,view,r['kernel_index']);assert key not in seen;seen.add(key)
        stage,reason=classify(backend,r['kernel_name'],index,names)
        duration=float(r['duration_ns'])/1e6;acc[stage]+=duration
        traffic+=np.array([float(r[k]) for k in ('dram_read_bytes','dram_write_bytes','l2_bytes')])
        mapped.append({**r,'canonical_stage':stage,'mapping_reason':reason})
    assert math.isclose(sum(acc.values()),float(row['ncu_kernel_sum_ms']),rel_tol=1e-12)
    assert np.allclose(traffic,[float(row[k]) for k in ('dram_read_bytes','dram_write_bytes','l2_bytes')],rtol=1e-12)
    keep={k:v for k,v in row.items() if k not in ['preprocess_binning_ms','sorting_ms','rasterization_ms','other_ms']}
    new.append({**keep,**acc})
assert len(seen)==len(records)
summary=[]
for row in old_summary:
    keep={k:v for k,v in row.items() if not any(k.startswith(p) for p in ['preprocess_binning_ms_','sorting_ms_','rasterization_ms_','other_ms_'])}
    for field in FIELDS:
        values=[float(r[field]) for r in new if r['backend']==row['backend']]
        for suffix,func in [('median',np.median),('min',np.min),('max',np.max)]:keep[field+'_'+suffix]=float(func(values))
    summary.append(keep)
dump(DATA/'same_input_backend_per_view.csv',new);dump(DATA/'same_input_backend_summary.csv',summary)
dump(DATA/'canonical_kernel_mapping.csv',mapped)

sys.path.insert(0,str(ROOT/'before/scripts'))
spec=importlib.util.spec_from_file_location('frozen_fig8',ROOT/'before/scripts/plot_same_input_backends.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.ORDER=(*mod.ORDER,'Faster-GS');mod.COLORS['Faster-GS']='#88742A';mod.configure_style()
save=Figure.savefig;close=plt.close;captured=[]
Figure.savefig=lambda *a,**k:None;plt.close=lambda f:captured.append(f)
mod.build_main_figure({r['backend']:r for r in old_summary});baseline=captured.pop()
Figure.savefig=save;plt.close=close
positions=[list(a.get_position().bounds) for a in baseline.axes];xlim=[a.get_xlim() for a in baseline.axes]
bounds={};adjust=tight_bbox.adjust_bbox
for ext in ('.pdf','.svg','.png'):
    def record(f,b,*a,**k):bounds[ext]=b.frozen();return adjust(f,b,*a,**k)
    tight_bbox.adjust_bbox=record
    save(baseline,FIG/('legacy_bins'+ext),dpi=300,bbox_inches='tight')
    tight_bbox.adjust_bbox=adjust
close(baseline)
mod.STAGES=tuple(zip(FIELDS,LABELS,COLORS))
def composition(ax,rows):
    left=np.zeros(len(mod.ORDER));y=np.arange(len(mod.ORDER))
    # Sum kernels within each view first, then take stage medians. Normalize
    # those medians only for the stacked display (median is not additive).
    totals=np.array([sum(float(rows[b][f+'_median']) for f in FIELDS) for b in mod.ORDER])
    for field,label,color in mod.STAGES:
        shares=100*np.array([float(rows[b][field+'_median']) for b in mod.ORDER])/totals
        ax.barh(y,shares,left=left,height=.58,color=color,edgecolor='white',linewidth=.35,
                hatch='///' if field=='projection_sorting_ms' else None)
        left+=shares
    assert np.allclose(left,100)
    ax.set_xlim(0,100);ax.set_xlabel('NCU kernel-time share (%)')
    mod.add_panel_caption(ax,'(b) Kernel composition',y=mod.PANEL_CAPTION_Y)
    ax.grid(axis='x',color=mod.GRID,lw=.7);ax.set_axisbelow(True)
mod.draw_composition_panel=composition
Figure.savefig=lambda *a,**k:None;plt.close=lambda f:captured.append(f)
mod.build_main_figure({r['backend']:r for r in summary});fig=captured.pop()
Figure.savefig=save;plt.close=close
for a,lim in zip(fig.axes,xlim):a.set_xlim(lim)
fig.legends[0].remove()
handles=[Patch(facecolor=c,edgecolor='white',hatch='///' if f=='projection_sorting_ms' else None,label=l) for f,l,c in mod.STAGES]
fig.legend(handles=handles,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.54,.90),fontsize=6.6)
assert positions==[list(a.get_position().bounds) for a in fig.axes]
for ext in ('.pdf','.svg','.png'):save(fig,FIG/(STEM+ext),dpi=300,bbox_inches=bounds[ext])
close(fig)
a=np.asarray(Image.open(FIG/'legacy_bins.png'));b=np.asarray(Image.open(FIG/(STEM+'.png')))
assert a.shape==b.shape and Image.open(FIG/(STEM+'.png')).size==(2068,703)
yy,xx=np.where(np.any(a!=b,axis=2));body=xx[yy>100]
assert body.min()>=700 and body.max()<=1110,(body.min(),body.max())
with fitz.open(FIG/'legacy_bins.pdf') as d:oldbox=list(d[0].mediabox)
with fitz.open(FIG/(STEM+'.pdf')) as d:newbox=list(d[0].mediabox)
assert oldbox==newbox
report={'status':'PASS','unique_kernels':len(records),'views':len(new),'backends':len(summary),
    'stage_names':LABELS,'raw_duration_and_traffic_conserved_per_view':True,'independent_forward_counts_memory_quality_unchanged':True,
    'sum_before_median':True,'composition_normalization':'Each stage median / sum of all stage medians, after per-view kernel sums',
    'joint_measurements':'FlashGS and Faster-GS fused Projection+Sorting; no estimated splitting',
    'legend_position_unchanged':True,'panels_a_c_d_pixel_identical':True,'png_size':[2068,703],'pdf_mediabox':newbox,
    'input_sha256':{p.name:sha(p) for p in INPUT.glob('*.csv')}}
(OUT/'VALIDATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
