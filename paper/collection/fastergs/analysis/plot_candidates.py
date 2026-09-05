"""Generate separate review figures; do not modify manuscript assets."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'data/analysis/per_view.csv').open()))
variants=['basis','gaussian_backward','optimized_torch_adam','optimized_fused_adam']
labels=['Basis','Gaussian\nbackward','Raster opts\n+ Torch Adam','Raster opts\n+ fused Adam']
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,scene in zip(axs,['truck','bonsai']):
    for key,label,marker in [('forward_in_step_ms','Forward','o'),('backward_ms','Loss-to-parameter backward','s'),('update_ms','Adam Update','^'),('microstep_total_ms','Microstep total','D')]:
        values=[[float(r[key]) for r in rows if r['scene']==scene and r['variant']==v] for v in variants]
        centers=np.array([np.median(x) for x in values]);low=np.array([min(x) for x in values]);high=np.array([max(x) for x in values])
        ax.errorbar(range(4),centers,yerr=np.array([centers-low,high-centers]),label=label,marker=marker,capsize=3,lw=1.5)
    ax.set_xticks(range(4),labels);ax.set_title(scene.title());ax.set_ylabel('GPU time (ms)');ax.grid(axis='y',alpha=.2)
axs[0].legend(fontsize=8)
fig.suptitle('Faster-GS testbed: fixed-checkpoint microstep ablations\nMedian of per-view medians; ranges across four views; 30 repeats/view',fontsize=11)
for ext in ['png','pdf']:fig.savefig(root/'figures'/f'fastergs_bottleneck_candidates.{ext}',dpi=200)
plt.close(fig)

ratios=list(csv.DictReader((root/'data/analysis/paired_ratios.csv').open()))
points=[r for r in ratios if r['scope']=='forward_independent']
x=np.array([float(r['workload_pair_ratio']) for r in points]);y=np.array([float(r['scope_speedup']) for r in points])
fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
for scene,marker in [('truck','o'),('bonsai','s')]:
    mask=np.array([p['scene']==scene for p in points]);ax.scatter(x[mask],y[mask],label=scene.title(),marker=marker,s=50)
cx=np.exp(np.log(x).mean());cy=np.exp(np.log(y).mean())
ax.scatter([cx],[cy],s=95,marker='D',color='black',label='Geometric mean (8 conditions)')
ax.axhline(1,color='gray',ls='--',lw=.8);ax.axvline(1,color='gray',ls='--',lw=.8)
ax.set_xlabel('Materialized association ratio: basis / raster opts')
ax.set_ylabel('Independent full-forward speedup')
ax.set_title('Candidate for Chapter 4: within-source comparison\nOfficial testbed subset; no Morton ordering')
ax.legend(fontsize=8);ax.grid(alpha=.2)
for ext in ['png','pdf']:fig.savefig(root/'figures'/f'fastergs_workload_candidate.{ext}',dpi=200)
print('candidate point',cx,cy,'conditions',len(points))
