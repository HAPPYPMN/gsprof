from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

def loadCam(id, cam_info, resolution_scale=1.0, target_width=None, target_height=None):
    orig_w, orig_h = cam_info.image.size

    if target_width is not None or target_height is not None:
        if target_width is not None and target_height is not None:
            resolution = (int(target_width), int(target_height))
        elif target_width is not None:
            aspect = orig_h / orig_w
            resolution = (int(target_width), int(round(target_width * aspect)))
        else:  # only height provided
            aspect = orig_w / orig_h
            resolution = (int(round(target_height * aspect)), int(target_height))
    else:
        scale = float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    resized_image_rgb = PILtoTorch(cam_info.image, resolution)

    gt_image = resized_image_rgb[:3, ...]
    loaded_mask = None

    if resized_image_rgb.shape[1] == 4:
        loaded_mask = resized_image_rgb[3:4, ...]

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask,
                  image_name=cam_info.image_name, uid=id, data_device="cuda")

def cameraList_from_camInfos(cam_infos, resolution_scale=1.0, target_width=None, target_height=None):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(id, c, resolution_scale, target_width, target_height))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry
