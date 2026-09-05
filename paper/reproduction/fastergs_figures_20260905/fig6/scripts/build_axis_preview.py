"""Fig. 6(d) only: smooth expansion around ratio=1, unaltered data and canvas."""
import hashlib
import json
import sys
from pathlib import Path

import fitz
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.text import Annotation
from matplotlib.figure import Figure

import plot_runtime_workload_execution as original

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'axis_r2'
NAME='fig_runtime_workload_execution_synthesis_5tiles_4x1_r1p3a'
COLOR='#88742A'
SCALE=.05
LIMITS=(.975,24.)
TICKS=[1,1.1,1.5,2,4,8,16]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def transform(r):return np.arcsinh((np.asarray(r)-1)/SCALE)
def inverse(u):return 1+SCALE*np.sinh(np.asarray(u))

def main():
    OUT.mkdir(exist_ok=True)
    protected={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'data').glob('*.csv')}
    summary=pd.read_csv(ROOT/'data/fastergs_master_preview.csv').iloc[0]
    draw_original=original.panel_d
    sys.argv=[__file__,'--variant','4x1','--tile-input','5tiles','--layout-revision','r1.3a']
    original.write_audit=lambda *a,**k:None
    original.FIGURES=OUT/'baseline';original.AUDIT_DIR=OUT/'baseline'
    native_save=Figure.savefig
    layouts={}
    def save_baseline(fig,path,**kwargs):
        result=native_save(fig,path,**kwargs)
        layouts[(Path(path).suffix,kwargs.get('dpi'))]=[ax.get_position().frozen() for ax in fig.axes]
        return result
    Figure.savefig=save_baseline
    original.main()
    Figure.savefig=native_save
    def panel_d(ax,condition,master,**kwargs):
        draw_original(ax,condition,master,**kwargs)
        for artist in list(ax.texts):
            if isinstance(artist,Annotation):artist.remove()
        # Same strictly increasing transform on x and y: y=x stays diagonal.
        ax.set_xscale('function',functions=(transform,inverse))
        ax.set_yscale('function',functions=(transform,inverse))
        ax.set_xlim(*LIMITS);ax.set_ylim(*LIMITS)
        labels=[str(t) for t in TICKS]
        ax.set_xticks(TICKS,labels);ax.set_yticks(TICKS,labels)
        ax.minorticks_off()
        ax.tick_params(axis='both',labelsize=6.3)
        # Label offsets are in points; measured coordinates remain untouched.
        offsets={'Local-GS':(5,5),'CLM':(4,-8),'gsplat':(5,-7),
                 'FlashGS':(-10,9),'HiGS':(0,-10),'Faster-GS':(5,4)}
        for row in master.itertuples(index=False):
            dx,dy=offsets[row.work]
            ax.annotate(row.work,(row.x_geomean,row.y_geomean),xytext=(dx,dy),
                textcoords='offset points',color=original.METHOD_COLORS[row.work],
                fontsize=6.3,fontweight='semibold',ha='right' if row.work in ('FlashGS','HiGS') else 'left',
                va='top' if dy<0 else 'bottom')
        x,y=summary.x_geomean,summary.y_geomean
        xmid=(summary.x_q1+summary.x_q3)/2;ymid=(summary.y_q1+summary.y_q3)/2
        ax.errorbar(xmid,y,xerr=(summary.x_q3-summary.x_q1)/2,fmt='none',
            ecolor=COLOR,elinewidth=.85,capsize=1.4,zorder=4)
        ax.errorbar(x,ymid,yerr=(summary.y_q3-summary.y_q1)/2,fmt='none',
            ecolor=COLOR,elinewidth=.85,capsize=1.4,zorder=4)
        ax.plot(x,y,marker='o',linestyle='none',markersize=6,markerfacecolor='white',
            markeredgecolor=COLOR,markeredgewidth=1.05,zorder=4)
        ax.annotate('Faster-GS',(x,y),xytext=offsets['Faster-GS'],textcoords='offset points',
            color=COLOR,fontsize=6.3,fontweight='semibold',ha='left',va='bottom')
        ax.text(.025,.975,'asinh scale',transform=ax.transAxes,ha='left',va='top',
                fontsize=5.8,color='#777777')
        grid=np.linspace(*LIMITS,10001)
        assert np.all(np.diff(transform(grid))>0)
        assert np.allclose(inverse(transform(grid)),grid)
        assert condition.workload_reduction_factor.between(*LIMITS).all()
        assert condition.execution_speedup.between(*LIMITS).all()
    original.panel_d=panel_d
    original.FIGURES=OUT/'figures';original.AUDIT_DIR=OUT/'figures'
    def save_fixed(fig,path,**kwargs):
        fig.set_layout_engine(None)
        for ax,position in zip(fig.axes,layouts[(Path(path).suffix,kwargs.get('dpi'))]):
            ax.set_position(position)
        return native_save(fig,path,**kwargs)
    Figure.savefig=save_fixed
    original.main()
    Figure.savefig=native_save
    old=ROOT/'before'/f'{NAME}.png';new=OUT/'figures'/f'{NAME}.png'
    a=np.asarray(Image.open(old));b=np.asarray(Image.open(new))
    assert a.shape==b.shape,(a.shape,b.shape)
    cutoff=int(a.shape[1]*.745)
    assert np.array_equal(a[:,:cutoff],b[:,:cutoff]),'Change outside panel d'
    with fitz.open(ROOT/'before'/f'{NAME}.pdf') as d:oldbox=list(d[0].mediabox)
    with fitz.open(OUT/'figures'/f'{NAME}.pdf') as d:newbox=list(d[0].mediabox)
    assert oldbox==newbox,(oldbox,newbox)
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    report={'status':'PASS','scope':'Panel d axis transform and label placement only; preview, no paper integration',
            'transform':'asinh((ratio - 1) / 0.05), identical on both axes',
            'tick_labels':'Actual ratios, not transformed values','limits':LIMITS,'ticks':TICKS,
            'monotonic_invertible':True,'all_conditions_visible':True,'data_unchanged':True,
            'panels_abc_pixel_identical':True,'png_dimensions':Image.open(new).size,
            'pdf_mediabox_unchanged':oldbox,'protected_sha256':protected}
    (OUT/'VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='protected_sha256'},indent=2))

if __name__=='__main__':main()
