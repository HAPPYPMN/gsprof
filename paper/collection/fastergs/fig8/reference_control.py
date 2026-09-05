"""Same-day Graphdeco drift/image control; never replaces frozen old figure rows."""
from probe import *
from diff_gaussian_rasterization import _C as graph
@torch.no_grad()
def main():
    out=ROOT/'fig8_matched_r1/reference_control';out.mkdir(exist_ok=False)
    g,views=load_scene(str(SOURCE),str(MODEL),30000,800,LEGACY);raws=[];rows=[]
    for vi in range(4):
        view=views[vi];d=inputs(view,g)
        args=(d['bg'],d['means'],d['colors'],d['opacity'],d['scales'],d['rot'],1.,d['cov'],d['view'],d['proj'],d['tanx'],d['tany'],d['h'],d['w'],d['sh'],d['degree'],d['cam'],False,False)
        def render():return graph.rasterize_gaussians(*args)
        check=render();active=int((check[2]>0).sum());pairs=int(check[0]);save_ppm(check[1],out/f'view{vi}.ppm');del check
        raw,_,memory=measure_repeats(render,lambda o:{'active_count':active,'pair_count':int(o[0])},5,30,'Graphdeco control',vi,view.image_name)
        raws.extend(raw);rows.append({'view':vi,'image_name':view.image_name,'n_active':active,'n_pair':pairs,'forward_ms':float(np.median([r['gpu_ms'] for r in raw]))})
    dump(out/'raw_repeats.csv',raws);dump(out/'per_view.csv',rows);print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
