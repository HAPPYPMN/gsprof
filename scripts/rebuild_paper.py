"""Rebuild all empirical paper figures offline from bundled immutable inputs."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT/'paper'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=ROOT/'build/paper')
    ap.add_argument('--figure',choices=['all','4','6','7','8','9'],default='all')
    args=ap.parse_args();out=args.output_dir.resolve()
    if out==ROOT or PAPER==out or PAPER in out.parents:
        ap.error('Output must be outside the immutable paper input directory')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['data','scripts','reproduction']:
        shutil.copytree(PAPER/name,out/name,dirs_exist_ok=True)
    (out/'figures').mkdir(exist_ok=True)
    env=os.environ.copy();env['MPLBACKEND']='Agg';env['PYTHONDONTWRITEBYTECODE']='1'
    if args.figure in ['all','4','7','9']:
        names={'4':'plot_fig6_four_stage','7':'plot_fig11','9':'plot_fig14'}
        selected=list(names) if args.figure=='all' else [args.figure]
        code="import sys;sys.path.insert(0,'scripts');import plot_survey_figures as p;p.apply_style();"
        code+=';'.join('p.'+names[n]+'()' for n in selected)
        subprocess.run([sys.executable,'-c',code],cwd=out,env=env,check=True)
    for n,script in [('6','plot_runtime_workload_execution.py'),('8','plot_same_input_backends.py')]:
        if args.figure in ['all',n]:subprocess.run([sys.executable,'scripts/'+script],cwd=out,env=env,check=True)
    # Compare actual rendered PDF pixels; PDF creation timestamps are irrelevant.
    import fitz
    comparisons=[]
    for figure in json.loads((PAPER/'FIGURES.json').read_text())['figures']:
        if figure.get('kind')!='empirical' or args.figure not in ['all',str(figure['number'])]:continue
        name=figure['output'];a=fitz.open(PAPER/'expected'/name);b=fitz.open(out/'figures'/name)
        assert len(a)==len(b)==1
        pa=a[0].get_pixmap(matrix=fitz.Matrix(2,2));pb=b[0].get_pixmap(matrix=fitz.Matrix(2,2))
        same=pa.width==pb.width and pa.height==pb.height and pa.samples==pb.samples
        comparisons.append({'figure':figure['number'],'same_dimensions':a[0].rect==b[0].rect,'pixel_identical':same})
        assert a[0].rect==b[0].rect and same, f'Render differs: {name}; use pinned requirements-paper.txt'
    (out/'REBUILD_REPORT.json').write_text(json.dumps({'status':'pass','figures':comparisons},indent=2)+'\n')
    print(json.dumps({'status':'pass','output':str(out),'figures':comparisons}))

if __name__=='__main__':main()
