import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'data/analysis/ncu_scope_summary.csv').open()))
variants=['basis','gaussian_backward','optimized_torch_adam','optimized_fused_adam']
labels=['Basis','Gaussian\nbackward','Raster opts\n+ Torch Adam','Raster opts\n+ fused Adam']
plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
for j,(scope,label) in enumerate([('forward','Complete Forward'),('backward','Loss-to-parameter backward'),('update','Adam Update')]):
    values=[float(next(r for r in rows if r['variant']==v and r['scope']==scope)['dram_total_bytes'])/1e9 for v in variants]
    ax.bar(np.arange(4)+(j-1)*.24,values,width=.23,label=label)
ax.set_xticks(range(4),labels);ax.set_ylabel('Measured DRAM read + write (GB)');ax.legend(fontsize=8)
ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.set_title('Truck view 0: separate NCU scope captures\nKernel replay; cache-control all; base clocks; one capture per scope',fontsize=10)
for ext in ['pdf','png']:fig.savefig(root/'figures'/f'fastergs_ncu_traffic.{ext}',dpi=200)
