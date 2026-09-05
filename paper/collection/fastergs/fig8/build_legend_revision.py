"""Lower Fig. 8 legend without changing canvas, panels, data or axis limits."""
import csv, importlib.util, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._tight_bbox as tight_bbox
from matplotlib.figure import Figure
import fitz
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'legend_r2'
STEM='fig8_fastergs_preview'

def main():
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0,str(ROOT/'before/scripts'))
    spec=importlib.util.spec_from_file_location('original_fig8',ROOT/'before/scripts/plot_same_input_backends.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.ORDER=(*mod.ORDER,'Faster-GS');mod.COLORS['Faster-GS']='#88742A'
    summary={r['backend']:r for r in csv.DictReader((ROOT/'data/same_input_backend_summary.csv').open())}
    mod.configure_style();figures=[]
    save=Figure.savefig;close=plt.close
    Figure.savefig=lambda *a,**k:None;plt.close=lambda fig:figures.append(fig)
    mod.build_main_figure(summary)
    Figure.savefig=save;plt.close=close;fig=figures.pop()
    old_axes=[list(ax.get_position().bounds) for ax in fig.axes]
    bounds={};adjust=tight_bbox.adjust_bbox
    for ext in ('.pdf','.svg','.png'):
        def record(f,bbox_inches,*a,**k):
            bounds[ext]=bbox_inches.frozen()
            return adjust(f,bbox_inches,*a,**k)
        tight_bbox.adjust_bbox=record
        save(fig,OUT/('before_legend'+ext),dpi=300,bbox_inches='tight')
        tight_bbox.adjust_bbox=adjust
    assert len(fig.legends)==1
    fig.legends[0].set_bbox_to_anchor((.54,.855))
    for ext in ('.pdf','.svg','.png'):
        save(fig,OUT/(STEM+ext),dpi=300,bbox_inches=bounds[ext])
    assert old_axes==[list(ax.get_position().bounds) for ax in fig.axes]
    close(fig)
    old=Image.open(OUT/'before_legend.png');new=Image.open(OUT/(STEM+'.png'))
    assert old.size==new.size==(2068,703)
    a=np.asarray(old);b=np.asarray(new)
    yy,xx=np.where(np.any(a!=b,axis=2))
    # Only the upper legend band may change; data and labels below it are frozen.
    assert int(yy.max())<110,int(yy.max())
    with fitz.open(OUT/'before_legend.pdf') as d:oldbox=list(d[0].mediabox)
    with fitz.open(OUT/(STEM+'.pdf')) as d:newbox=list(d[0].mediabox)
    assert oldbox==newbox
    report={'status':'PASS','legend_anchor_before':[.54,.90],'legend_anchor_after':[.54,.855],
        'legend_downward_shift_pt':.045*2.72*72,'png_dimensions':new.size,'pdf_mediabox':newbox,
        'data_axes_and_lower_pixels_unchanged':True,'changed_pixel_bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]}
    (OUT/'VALIDATION.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
