import math
from argparse import Namespace
import torch

def load_scene(source,model,iteration,resolution,repo):
    import sys; sys.path.insert(0,repo)
    from scene import Scene
    from scene.gaussian_model import GaussianModel
    a=Namespace(model_path=model,source_path=source,images="images",resolution=resolution,white_background=False,data_device="cuda",eval=True,sh_degree=3)
    g=GaussianModel(3); s=Scene(a,g,load_iteration=iteration,shuffle=False); return g,s.getTestCameras()

def inputs(view,pc):
    e=torch.Tensor([])
    return dict(bg=torch.zeros(3,device="cuda"),means=pc.get_xyz,colors=e,opacity=pc.get_opacity,scales=pc.get_scaling,rot=pc.get_rotation,cov=e,
      view=view.world_view_transform,proj=view.full_proj_transform,tanx=math.tan(view.FoVx*.5),tany=math.tan(view.FoVy*.5),h=int(view.image_height),w=int(view.image_width),sh=pc.get_features,degree=pc.active_sh_degree,cam=view.camera_center)
