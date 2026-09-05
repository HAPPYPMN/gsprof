"""Plot validated repository statistics without modifying manuscript assets."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT/'validation'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def main():
    plt.rcParams.update({'font.size':9,'svg.hashsalt':'gsprof-v030','pdf.fonttype':42})
    rows=read('reference_scene_summary.csv')
    fig,ax=plt.subplots(figsize=(9,4.3),layout='constrained')
    metrics=['projection_ms','sorting_ms','blending_ms','sort_kernel_ms','e2e_ms']
    labels=['Projection','Sorting (complete stage)','Blending','Sort kernel only','Forward (independent)']
    x=np.arange(len(rows));width=.15
    for i,(metric,label) in enumerate(zip(metrics,labels)):
        ax.bar(x+(i-2)*width,[float(r[metric]) for r in rows],width,label=label)
    ax.set_xticks(x,[r['scene'] for r in rows]);ax.set_ylabel('Median across 80 view/configuration records (ms)')
    ax.set_title('Reference renderer: per-repeat stage sums, then per-view medians')
    ax.legend(ncol=3,loc='upper left',fontsize=8)
    ax.set_ylim(0,max(float(r[k]) for r in rows for k in metrics)*1.22)
    ax.spines[['top','right']].set_visible(False)
    save(fig,'reference_stage_timing')
    rows=read('backend_replay_mean.csv');fig,ax=plt.subplots(figsize=(9,4.3),layout='constrained')
    keys=['ncu_projection_ms','ncu_sorting_ms','ncu_blending_ms','ncu_projection_sorting_joint_ms','ncu_unassigned_ms']
    labels=['Projection kernels','Sorting kernels','Blending kernels','Joint Projection + Sorting','Unassigned helpers']
    bottom=np.zeros(len(rows));x=np.arange(len(rows))
    for key,label in zip(keys,labels):
        values=np.array([float(r[key]) for r in rows]);ax.bar(x,values,bottom=bottom,label=label);bottom+=values
    ax.set_xticks(x,[r['backend'] for r in rows]);ax.set_ylabel('Mean replay kernel duration across four views (ms)')
    ax.set_title('NCU replay: disjoint launch buckets, separate from Forward latency')
    ax.legend(ncol=3,loc='upper left',fontsize=8)
    ax.set_ylim(0,max(bottom)*1.3);ax.spines[['top','right']].set_visible(False)
    save(fig,'backend_replay_scopes')


def save(fig,name):
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/(name+'.svg'),metadata={'Date':None})
    svg=out/(name+'.svg')
    # Matplotlib emits trailing spaces in path data; normalize serialization
    # without changing coordinates or rendering.
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    fig.savefig(out/(name+'.png'),dpi=160)
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':main()
