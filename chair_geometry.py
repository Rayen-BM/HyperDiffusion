"""Semantic surfaces for the static three-part chair diffusion runs."""

import json
from pathlib import Path
from zlib import crc32

import numpy as np
import torch
import trimesh

from siren.sdf_meshing import convert_sdf_samples_to_ply
from src.data.chair_3_part_preparation import PART_NAMES, grouped_objects, load_mesh
from src.models import global_output


PARTS = tuple(name.removeprefix("chair_") for name in PART_NAMES)


def reference_part_clouds(chair_id, source_dir, normalization_dir, n_points):
    source = Path(source_dir) / chair_id
    preparation = Path(normalization_dir) / chair_id / "preparation.json"
    metadata = json.loads(preparation.read_text())
    normalization = metadata["normalization"]
    groups = grouped_objects(source)
    clouds = {}
    for index, (part, name) in enumerate(zip(PARTS, PART_NAMES)):
        accepted = metadata["part_quality"][name]["accepted"]
        if accepted["method"] == "replacement_mesh":
            # The recorded repair is already in the final MLP coordinate frame.
            mesh = load_mesh(accepted["mesh"], volume=True)
        else:
            if not groups[name]:
                raise ValueError(f"Chair {chair_id} is missing the reference surface for {name}")
            mesh = trimesh.util.concatenate([
                load_mesh(source / "objs" / f"{obj}.obj") for obj in groups[name]
            ])
            mesh.apply_translation(-np.asarray(normalization["center"]))
            mesh.apply_scale(normalization["scale"])
        points = mesh.sample(n_points, seed=crc32(chair_id.encode()) + index)
        clouds[part] = torch.as_tensor(points, dtype=torch.float32)
    return clouds


@torch.no_grad()
def extract_chair_surfaces(model, resolution, device):
    """Evaluate the field once and extract the union and each branch at level zero."""
    spacing = 1 / (resolution - 1)
    volumes = torch.empty((len(PARTS) + 1, resolution**3), dtype=torch.float32)
    batch_size = 64**3
    for start in range(0, resolution**3, batch_size):
        end = min(start + batch_size, resolution**3)
        indices = torch.arange(start, end, device=device)
        xyz = torch.stack(
            (indices // resolution**2, indices // resolution % resolution, indices % resolution),
            dim=1,
        ).float()
        logits = model(xyz * spacing - 0.5)
        volumes[0, start:end] = global_output(model, logits).cpu()
        volumes[1:, start:end] = logits.T.cpu()

    surfaces = {}
    for name, volume in zip(("whole", *PARTS), volumes):
        vertices, faces, _ = convert_sdf_samples_to_ply(
            volume.reshape((resolution,) * 3), [-0.5] * 3, spacing, None, 0,
        )
        surfaces[name] = trimesh.Trimesh(vertices, faces[:, [0, 2, 1]])
    return surfaces
