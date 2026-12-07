import sys
from math import ceil
from pathlib import Path

import numpy as np
import pyrender
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlp_models import MLP, MLP3D
from Pointnet_Pointnet2_pytorch.log.classification.pointnet2_ssg_wo_normals import (
    pointnet2_cls_ssg,
)
from src.models import OccupancyField
from torchmetrics_fid import FrechetInceptionDistance

RENDER_SIZE = 800

def calculate_fid_3d(
    sample_pcs,
    ref_pcs,
    wandb_logger,
    path="Pointnet_Pointnet2_pytorch/log/classification/pointnet2_ssg_wo_normals/checkpoints/best_model.pth",
):
    fid = FrechetInceptionDistance(feature=torch.nn.Identity(), reset_real_features=True)
    batch_size = 10
    point_net = pointnet2_cls_ssg.get_model(40, normal_channel=False)
    # The bundled checkpoint stores two NumPy float64 accuracy values alongside the model.
    legacy_numpy_types = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(legacy_numpy_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    point_net.load_state_dict(checkpoint["model_state_dict"])
    point_net.eval().to(sample_pcs.device)
    count = len(sample_pcs)
    for i in range(ceil(count / batch_size)):
        if i * batch_size >= count:
            break
        print(
            ref_pcs[i * batch_size : (i + 1) * batch_size].shape,
            i * batch_size,
            (i + 1) * batch_size,
        )
        real_features = point_net(
            ref_pcs[i * batch_size : (i + 1) * batch_size].transpose(2, 1)
        )[2]
        fake_features = point_net(
            sample_pcs[i * batch_size : (i + 1) * batch_size].transpose(2, 1)
        )[2]
        fid.update(real_features, real=True, features=real_features)
        fid.update(fake_features, real=False, features=fake_features)

    x = fid.compute()
    fid.reset()
    print("x fid_value", x)
    return x


class Config:
    config = None

    @staticmethod
    def get(param):
        return Config.config[param] if param in Config.config else None


def state_dict_to_weights(state_dict, layout):
    expected = {name for name, _ in layout}
    if set(state_dict) != expected:
        raise ValueError(
            f"Parameter keys differ: missing={expected - set(state_dict)}, "
            f"extra={set(state_dict) - expected}"
        )
    pieces = []
    for name, shape in layout:
        value = state_dict[name]
        if tuple(value.shape) != shape:
            raise ValueError(
                f"{name}: expected {shape}, got {tuple(value.shape)}"
            )
        pieces.append(value.detach().cpu().reshape(-1))
    return torch.cat(pieces).float()


def get_mlp(mlp_kwargs):
    if mlp_kwargs.get("variant") == "shared_sparse":
        return OccupancyField(
            variant="shared_sparse",
            width=mlp_kwargs.get("width", 128),
            frequencies=mlp_kwargs.get("frequencies", 4),
            backbone_depth=mlp_kwargs.get("backbone_depth", 1),
            num_parts=mlp_kwargs.get("num_parts", 3),
            composition=mlp_kwargs.get("composition", "max"),
            agg=mlp_kwargs.get("agg"),
        )

    if mlp_kwargs.get("model_type") == "mlp_3d":
        return MLP3D(**mlp_kwargs)

    return MLP(**mlp_kwargs)


def parameter_layout(mlp_kwargs):
    model = get_mlp(mlp_kwargs)
    return [
        (name, tuple(parameter.shape))
        for name, parameter in model.named_parameters()
    ]


def generate_mlp_from_weights(weights, mlp_kwargs):
    model = get_mlp(mlp_kwargs)
    weights = weights.detach().reshape(-1)
    expected = sum(parameter.numel() for parameter in model.parameters())
    if weights.numel() != expected:
        raise ValueError(
            f"Expected {expected} weights, got {weights.numel()}"
        )
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            count = parameter.numel()
            parameter.copy_(
                weights[offset:offset + count].reshape(parameter.shape)
            )
            offset += count
    return model


def render_meshes(meshes):
    out_imgs = []
    for mesh in meshes:
        img, _ = render_mesh(mesh)
        out_imgs.append(img)
    return out_imgs


def render_mesh(obj):
    if isinstance(obj, trimesh.Trimesh):
        # Handle mesh rendering
        mesh = pyrender.Mesh.from_trimesh(
            obj,
            material=pyrender.MetallicRoughnessMaterial(
                alphaMode="BLEND",
                baseColorFactor=[1, 0.3, 0.3, 1.0],
                metallicFactor=0.2,
                roughnessFactor=0.8,
            ),
        )
    else:
        # Handle point cloud rendering, (converting it into a mesh instance)
        pts = obj
        sm = trimesh.creation.uv_sphere(radius=0.01)
        sm.visual.vertex_colors = [1.0, 0.0, 0.0]
        tfs = np.tile(np.eye(4), (len(pts), 1, 1))
        tfs[:, :3, 3] = pts
        mesh = pyrender.Mesh.from_trimesh(sm, poses=tfs)

    scene = pyrender.Scene()
    scene.add(mesh)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0)
    eye = np.array([2, 1.4, -2])
    target = np.array([0, 0, 0])
    up = np.array([0, 1, 0])

    camera_pose = look_at(eye, target, up)
    scene.add(camera, pose=camera_pose)
    light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=1e3)
    scene.add(light, pose=camera_pose)
    r = pyrender.OffscreenRenderer(RENDER_SIZE, RENDER_SIZE)
    color, depth = r.render(scene)
    r.delete()
    return color, depth


# Calculate look-at matrix for rendering
def look_at(eye, target, up):
    forward = eye - target
    forward = forward / np.linalg.norm(forward)
    right = np.cross(up, forward)
    camera_pose = np.eye(4)
    camera_pose[:-1, 0] = right
    camera_pose[:-1, 1] = up
    camera_pose[:-1, 2] = forward
    camera_pose[:-1, 3] = eye
    return camera_pose
