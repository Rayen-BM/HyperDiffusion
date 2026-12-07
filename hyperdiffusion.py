import copy
import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from scipy.spatial.transform import Rotation
from tensorboard.compat.proto.summary_pb2 import Summary
from tqdm import tqdm

import wandb
from chair_geometry import PARTS, extract_chair_surfaces, reference_part_clouds
from diffusion.gaussian_diffusion import (GaussianDiffusion, LossType,
                                          ModelMeanType, ModelVarType)
from evaluation_metrics_3d import compute_all_metrics, compute_all_metrics_4d
from hd_utils import (RENDER_SIZE, Config, calculate_fid_3d, generate_mlp_from_weights,
                      render_mesh, render_meshes)
from siren import sdf_meshing
from siren.dataio import anime_read
from siren.experiment_scripts.test_sdf import SDFDecoder


class HyperDiffusion(pl.LightningModule):
    def __init__(
        self, model, train_dt, val_dt, test_dt, mlp_kwargs, image_shape, method, cfg
    ):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.method = method
        self.mlp_kwargs = mlp_kwargs
        self.part_evaluation = cfg.get("part_evaluation")
        self.part_reference_cache = {}
        if self.part_evaluation is not None:
            if (method != "hyper_3d" or mlp_kwargs.get("variant") != "shared_sparse"
                    or mlp_kwargs.get("move") or mlp_kwargs.get("num_parts") != len(PARTS)):
                raise ValueError("Part evaluation requires static three-part shared_sparse chair fields")
            for path in (self.part_evaluation.source_dir, self.part_evaluation.normalization_dir):
                if not Path(path).is_dir():
                    raise FileNotFoundError(f"Part evaluation reference directory does not exist: {path}")
        self.val_dt = val_dt
        self.train_dt = train_dt
        self.test_dt = test_dt
        self.ae_model = None
        self.sample_count = min(
            8, Config.get("batch_size")
        )  # it shouldn't be more than 36 limited by batch_size
        fake_data = torch.randn(*image_shape)

        encoded_outs = fake_data
        print("encoded_outs.shape", encoded_outs.shape)
        timesteps = Config.config["timesteps"]
        betas = torch.tensor(np.linspace(1e-4, 2e-2, timesteps))
        self.image_size = encoded_outs[:1].shape

        # Initialize diffusion utiities
        self.diff = GaussianDiffusion(
            betas=betas,
            model_mean_type=ModelMeanType[cfg.diff_config.params.model_mean_type],
            model_var_type=ModelVarType[cfg.diff_config.params.model_var_type],
            loss_type=LossType[cfg.diff_config.params.loss_type],
            diff_pl_module=self,
        )

    def forward(self, images):
        t = (
            torch.randint(0, high=self.diff.num_timesteps, size=(images.shape[0],))
            .long()
            .to(self.device)
        )
        images = images * self.cfg.normalization_factor
        x_t, e = self.diff.q_sample(images, t)
        x_t = x_t.float()
        e = e.float()
        return self.model(x_t, t), e

    def configure_optimizers(self):
        optimizer_options = {"fused": True} if self.cfg.get("fused_adamw", False) else {}
        optimizer = torch.optim.AdamW(self.parameters(), lr=Config.get("lr"), **optimizer_options)
        if self.cfg.scheduler:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=self.cfg.scheduler_step, gamma=0.9
            )
            return [optimizer], [scheduler]
        return optimizer

    def grid_to_mesh(self, grid):
        grid = np.where(grid > 0, True, False)
        vox_grid = trimesh.voxel.VoxelGrid(grid)
        try:
            vox_grid = vox_grid.marching_cubes
        except:
            return vox_grid.as_boxes()
        vert = vox_grid.vertices
        if len(vert) == 0:
            return vox_grid
        vert /= grid.shape[-1]
        vert = 2 * vert - 1
        vox_grid.vertices = vert
        return vox_grid

    def log_preview(self, tag, data, kind="images", *, fps=12):
        if not self.trainer.is_global_zero or len(data) == 0:
            return
        step = self.global_step
        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                writer = logger.experiment
                if kind == "images":
                    writer.add_images(tag, np.stack(data), step, dataformats="NHWC")
                elif kind == "points":
                    writer.add_mesh(tag, torch.as_tensor(data, dtype=torch.float32)[None],
                                    global_step=step)
                elif kind == "video":
                    frames = [Image.fromarray(frame) for frame in data]
                    buffer = BytesIO()
                    frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                                   duration=round(1000 / fps), loop=0)
                    image = Summary.Image(height=frames[0].height, width=frames[0].width,
                                          colorspace=3, encoded_image_string=buffer.getvalue())
                    writer.file_writer.add_summary(
                        Summary(value=[Summary.Value(tag=tag, image=image)]), step
                    )
            elif isinstance(logger, WandbLogger) and not self.cfg.get("disable_wandb", False):
                key = tag if "/parts/" in tag else tag.rsplit("/", 1)[-1]
                if kind == "images":
                    logger.log_image(key, list(data), step=step)
                elif kind == "points":
                    logger.experiment.log({key: wandb.Object3D(data)})
                elif kind == "video":
                    video = np.stack(data).transpose(0, 3, 1, 2)
                    logger.experiment.log({key: wandb.Video(video, fps=fps)})

    def training_step(self, train_batch, batch_idx):
        # Extract input_data (either voxel or weight) which is the first element of the tuple
        input_data = train_batch[0]

        # At the first step output first element in the dataset as a sanit check
        if "hyper" in self.method and self.trainer.global_step == 0:
            curr_weights = Config.get("curr_weights")
            img = input_data[0].flatten()[:curr_weights]
            print(img.shape)
            mlp = generate_mlp_from_weights(img, self.mlp_kwargs)
            sdf_decoder = SDFDecoder(
                self.mlp_kwargs.model_type,
                None,
                "nerf" if self.mlp_kwargs.model_type == "nerf" else "mlp",
                self.mlp_kwargs,
            )
            sdf_decoder.model = mlp.cuda()
            if not self.mlp_kwargs.move:
                sdf_meshing.create_mesh(
                    sdf_decoder,
                    "meshes/first_mesh",
                    N=128,
                    level=0.5 if self.mlp_kwargs.output_type == "occ" else 0,
                )

            print("Input images shape:", input_data.shape)
        elif self.method == "raw_3d" and self.trainer.global_step == 0:
            if self.cfg.mlp_config.params.move:
                out_imgs = []
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)

                for voxel in input_data[0]:
                    grid = voxel.cpu().numpy()
                    vox_grid_mesh = self.grid_to_mesh(grid)
                    vox_grid_mesh.vertices = (
                        rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
                    )
                    img, _ = render_mesh(vox_grid_mesh)
                    out_imgs.append(img)
                self.log_preview("train/first_voxel_move", out_imgs, "video")
            else:
                grid = np.array(input_data[0, 0].cpu())
                vox_grid_mesh = self.grid_to_mesh(grid)
                img, _ = render_mesh(vox_grid_mesh)
                self.log_preview("train/first_voxel", [img])

        # Output statistics every 100 step
        if self.trainer.global_step % 100 == 0:
            print(input_data.shape)
            stats = {
                "min": input_data.min(), "max": input_data.max(),
                "mean": input_data.mean(), "std": input_data.std(),
            }
            print("Orig weights[0].stats", *(value.item() for value in stats.values()))
            self.log_dict({f"input_weights/{key}": value for key, value in stats.items()})

        # Sample a diffusion timestep
        t = (
            torch.randint(0, high=self.diff.num_timesteps, size=(input_data.shape[0],))
            .long()
            .to(self.device)
        )

        # Execute a diffusion forward pass
        loss_terms = self.diff.training_losses(
            self.model,
            input_data * self.cfg.normalization_factor,
            t,
            self.mlp_kwargs,
            self.logger,
            model_kwargs=None,
        )
        loss_mse = loss_terms["loss"].mean()
        self.log("train_loss", loss_mse)
        self.log("epoch_loss", loss_mse, on_step=False, on_epoch=True)

        loss = loss_mse
        return loss

    def validation_step(self, val_batch, batch_idx):
        metric_fn = (
            self.calc_metrics_4d
            if self.cfg.mlp_config.params.move
            else self.calc_metrics
        )
        metrics = metric_fn("train")
        for metric_name in metrics:
            self.log("train/" + metric_name, metrics[metric_name])
        metrics = metric_fn("val")
        for metric_name in metrics:
            self.log("val/" + metric_name, metrics[metric_name])

    def on_train_epoch_end(self) -> None:
        # Handle 3D/4D sample generation
        if self.method == "hyper_3d":
            render_interval = self.cfg.get("render_every_n_epochs", 10)
            if render_interval and (self.current_epoch + 1) % render_interval == 0:
                x_0s = (
                    self.diff.ddim_sample_loop(self.model, (4, *self.image_size[1:]))
                    .cpu()
                    .float()
                )
                x_0s = x_0s / self.cfg.normalization_factor
                print(
                    "x_0s[0].stats",
                    x_0s.min().item(),
                    x_0s.max().item(),
                    x_0s.mean().item(),
                    x_0s.std().item(),
                )
                if self.mlp_kwargs.move:
                    for i, x_0 in enumerate(x_0s):
                        out_imgs = []
                        mesh_frames, _ = self.generate_meshes(
                            x_0.unsqueeze(0), None, res=256
                        )
                        for mesh in mesh_frames:
                            rot_matrix = Rotation.from_euler(
                                "zyx", [45, 180, 90], degrees=True
                            )
                            mesh.vertices = rot_matrix.apply(mesh.vertices)
                            img, _ = render_mesh(mesh)

                            out_imgs.append(img)
                        self.log_preview(f"train/generated_renders_{i}", out_imgs, "video")
                else:
                    resolution = self.cfg.get("render_resolution", 512)
                    if self.part_evaluation is not None:
                        chairs = [self.generate_chair_surfaces(weights, resolution) for weights in x_0s]
                        self.log_part_renders("train", chairs)
                        meshes = [chair["whole"] for chair in chairs]
                    else:
                        meshes, sdfs = self.generate_meshes(x_0s, None, res=resolution)
                        print(
                            "sdfs.stats",
                            sdfs.min().item(),
                            sdfs.max().item(),
                            sdfs.mean().item(),
                            sdfs.std().item(),
                        )
                    for mesh in meshes:
                        mesh.vertices *= 2
                    out_imgs = render_meshes([mesh for mesh in meshes if len(mesh.faces)])
                    self.log_preview("train/generated_renders", out_imgs)
        # Handle Voxel baseline sample generation
        elif self.method == "raw_3d":
            if self.current_epoch % 5 == 0:
                x_0s = (
                    self.diff.ddim_sample_loop(
                        self.model, (self.cfg.batch_size, *self.image_size[1:])
                    )
                    .cpu()
                    .float()
                )
                print(
                    "x_0s[0].stats",
                    x_0s.min().item(),
                    x_0s.max().item(),
                    x_0s.mean().item(),
                    x_0s.std().item(),
                )
                if self.cfg.mlp_config.params.move:
                    rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
                    for i, voxel_frames in enumerate(x_0s):
                        out_imgs = []
                        for voxel in voxel_frames[0]:
                            grid = voxel.cpu().numpy()
                            vox_grid_mesh = self.grid_to_mesh(grid)
                            vox_grid_mesh.vertices = (
                                rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
                            )
                            img, _ = render_mesh(vox_grid_mesh)
                            out_imgs.append(img)
                        self.log_preview(f"train/generated_render_videos_{i}", out_imgs, "video")
                else:
                    imgs = []
                    for vox_grid in x_0s:
                        vox_grid_mesh = self.grid_to_mesh(vox_grid[0])
                        img, _ = render_mesh(vox_grid_mesh)
                        imgs.append(img)
                    self.log_preview("train/generated_renders", imgs)

    def generate_chair_surfaces(self, weights, resolution):
        mlp = generate_mlp_from_weights(weights, self.mlp_kwargs).to(self.device).eval()
        return extract_chair_surfaces(mlp, resolution, self.device)

    def log_part_renders(self, split, chairs):
        if not self.trainer.is_global_zero:
            return
        empty = Image.new("RGB", (RENDER_SIZE, RENDER_SIZE), "white")
        ImageDraw.Draw(empty).text(
            (RENDER_SIZE / 2, RENDER_SIZE / 2), "No surface", anchor="mm",
            font=ImageFont.load_default(size=30), fill="black",
        )
        empty = np.asarray(empty)
        for part in PARTS:
            images = []
            for chair in chairs:
                mesh = chair[part]
                if not len(mesh.faces):
                    images.append(empty)
                    continue
                mesh = mesh.copy()
                mesh.vertices *= 2
                image, _ = render_mesh(mesh)
                images.append(image)
            self.log_preview(f"{split}/parts/{part}/generated_renders", images)

    def score_point_clouds(self, generated, reference):
        # FP32 preserves small distances in PointNet's neighborhood search and in Chamfer.
        with torch.autocast(device_type=self.device.type, enabled=False):
            generated = generated.to(device=self.device, dtype=torch.float32)
            reference = reference.to(device=self.device, dtype=torch.float32)
            fid = calculate_fid_3d(generated, reference, self.logger)
            metrics = compute_all_metrics(generated, reference, 16, self.logger)
        metrics["fid"] = fid.item()
        return metrics

    def generate_meshes(self, x_0s, folder_name="meshes", info="0", res=64, level=0):
        x_0s = x_0s.view(len(x_0s), -1)
        curr_weights = Config.get("curr_weights")
        x_0s = x_0s[:, :curr_weights]
        meshes = []
        sdfs = []
        for i, weights in enumerate(x_0s):
            mlp = generate_mlp_from_weights(weights, self.mlp_kwargs)
            sdf_decoder = SDFDecoder(
                self.mlp_kwargs.model_type,
                None,
                "nerf" if self.mlp_kwargs.model_type == "nerf" else "mlp",
                self.mlp_kwargs,
            )
            sdf_decoder.model = mlp.cuda().eval()
            with torch.no_grad():
                effective_file_name = (
                    f"{folder_name}/mesh_epoch_{self.current_epoch}_{i}_{info}"
                    if folder_name is not None
                    else None
                )
                if self.mlp_kwargs.move:
                    for i in range(16):
                        v, f, sdf = sdf_meshing.create_mesh(
                            sdf_decoder,
                            effective_file_name,
                            N=res,
                            level=0
                            if self.mlp_kwargs.output_type in ["occ", "logits"]
                            else 0,
                            time_val=i,
                        )  # 0.9
                        if (
                            "occ" in self.mlp_kwargs.output_type
                            or "logits" in self.mlp_kwargs.output_type
                        ):
                            tmp = copy.deepcopy(f[:, 1])
                            f[:, 1] = f[:, 2]
                            f[:, 2] = tmp
                        sdfs.append(sdf)
                        mesh = trimesh.Trimesh(v, f)
                        meshes.append(mesh)
                else:
                    v, f, sdf = sdf_meshing.create_mesh(
                        sdf_decoder,
                        effective_file_name,
                        N=res,
                        level=level
                        if self.mlp_kwargs.output_type in ["occ", "logits"]
                        else 0,
                    )
                    if (
                        "occ" in self.mlp_kwargs.output_type
                        or "logits" in self.mlp_kwargs.output_type
                    ):
                        tmp = copy.deepcopy(f[:, 1])
                        f[:, 1] = f[:, 2]
                        f[:, 2] = tmp
                    sdfs.append(sdf)
                    mesh = trimesh.Trimesh(v, f)
                    meshes.append(mesh)
        sdfs = torch.stack(sdfs)
        return meshes, sdfs

    def print_summary(self, flat, func):
        var = func(flat, dim=0)
        print(
            var.shape,
            var.mean().item(),
            var.std().item(),
            var.min().item(),
            var.max().item(),
        )
        print(var.shape, func(flat))

    def calc_metrics_4d(self, split_type):
        dataset_path = os.path.join(
            Config.config["dataset_dir"], Config.config["dataset"]
        )
        n_points = self.cfg.val.num_points
        test_object_names = np.genfromtxt(
            os.path.join(dataset_path, f"{split_type}_split.lst"), dtype="str"
        )
        print(f"{split_type}_object_names.length", len(test_object_names))
        if split_type == "val" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        elif split_type == "train" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]

        # This parameter is for 4D
        total_time = (
            16
            if self.cfg.method == "hyper_3d"
            else self.cfg.unet_config.params.image_size
        )

        ref_pcs = []
        sample_pcs = []

        def normalize_vertices(vertices, v_min, v_max):
            vertices -= np.mean(vertices, axis=0, keepdims=True)
            vertices *= 0.95 / (max(abs(v_min), abs(v_max)))
            return vertices

        for file in test_object_names:
            pc_per_anim = []
            seq_path = os.path.join(dataset_path, file, file + ".anime")
            nf, nv, nt, vert_data, face_data, offset_data = anime_read(seq_path)

            v_min, v_max = float("inf"), float("-inf")
            pcs = []
            for t in np.linspace(0, nf, total_time, dtype=int, endpoint=False):
                vert_data_copy = vert_data
                if t > 0:
                    vert_data_copy = vert_data + offset_data[t - 1]
                obj = trimesh.Trimesh(vert_data_copy, face_data)
                pc = obj.sample(n_points)
                pcs.append(pc)
                pc_zero_cent = pc - np.mean(pc, axis=0, keepdims=True)
                v_min = min(v_min, np.amin(pc_zero_cent))
                v_max = max(v_max, np.amax(pc_zero_cent))
            for i, pc in enumerate(pcs):
                pc = normalize_vertices(pc, v_min, v_max)
                pc_per_anim.append(pc)
            ref_pcs.append(pc_per_anim)
        ref_pcs = np.array(ref_pcs)

        num_mesh_to_generates = len(ref_pcs)
        sample_x_0s = []
        test_batch_size = (
            100 if self.cfg.method == "hyper_3d" else self.cfg.batch_size + 1
        )
        for _ in tqdm(range(num_mesh_to_generates // test_batch_size)):
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model, (test_batch_size, *self.image_size[1:])
                )
            )

        if num_mesh_to_generates % test_batch_size != 0:
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model,
                    (num_mesh_to_generates % test_batch_size, *self.image_size[1:]),
                )
            )

        sample_x_0s = torch.vstack(sample_x_0s)
        print("Sampled")

        for i, x_0 in enumerate(tqdm(sample_x_0s)):
            v_min, v_max = float("inf"), float("-inf")
            if "hyper" in self.cfg.method:
                mesh_frames, _ = self.generate_meshes(x_0.unsqueeze(0), None, res=128)
            else:
                mesh_frames = []
                for x_0_frame in x_0:
                    grid = np.where(x_0_frame.cpu() > 0, True, False)
                    vox_grid = trimesh.voxel.VoxelGrid(grid)
                    if np.any(grid):
                        vox_mesh = vox_grid.marching_cubes
                        mesh_frames.append(vox_mesh)
                    else:
                        mesh_frames.append(vox_grid.as_boxes())
            pcs = []
            for mesh in mesh_frames:
                if len(mesh.vertices) > 0:
                    pc = mesh.sample(n_points)
                    pcs.append(pc)
                    vert = pc - np.mean(pc, axis=0, keepdims=True)
                    v_min = min(v_min, np.amin(vert))
                    v_max = max(v_max, np.amax(vert))
                else:
                    pcs.append([])

            pc_per_anim = []
            for j, pc in enumerate(pcs):
                if len(pc) > 0:
                    pc = normalize_vertices(pc, v_min, v_max)
                else:
                    pc = np.zeros((n_points, 3))
                pc_per_anim.append(pc)
            sample_pcs.append(pc_per_anim)
        sample_pcs = sample_pcs[: len(ref_pcs)]
        sample_pcs = np.array(sample_pcs)
        print(sample_pcs.shape, ref_pcs.shape)
        metrics = compute_all_metrics_4d(
            torch.tensor(sample_pcs).float().to(self.device),
            torch.tensor(ref_pcs).float().to(self.device),
            160,
            self.logger,
        )
        return metrics

    def calc_metrics(self, split_type):
        dataset_path = os.path.join(
            Config.config["dataset_dir"],
            Config.config["dataset"] + f"_{self.cfg.val.num_points}_pc",
        )
        test_object_names = np.genfromtxt(
            os.path.join(dataset_path, f"{split_type}_split.lst"), dtype="str", ndmin=1,
        )
        print("test_object_names.length", len(test_object_names))

        geometry_dir = self.cfg.get("geometry_output_dir") if split_type == "test" else None
        orig_meshes_dir = geometry_dir or f"orig_meshes/run_{wandb.run.name}"
        os.makedirs(orig_meshes_dir, exist_ok=True)

        # During validation, only use some of the val and train shapes for speed
        if split_type == "val" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        elif split_type == "train" and self.cfg.val.num_samples is not None:
            test_object_names = test_object_names[: self.cfg.val.num_samples]
        n_points = self.cfg.val.num_points

        # First process ground truth shapes
        pcs = []
        part_references = {part: [] for part in PARTS} if self.part_evaluation is not None else {}
        for obj_name in test_object_names:
            pc = np.load(os.path.join(dataset_path, obj_name + ".npy"))
            pc = pc[:, :3]

            pc = torch.tensor(pc).float()
            shift, scale = 0, 1
            if split_type == "test":
                shift = pc.mean(dim=0).reshape(1, 3)
                scale = pc.flatten().std().reshape(1, 1)
                pc = (pc - shift) / scale
            pcs.append(pc)
            if part_references:
                if obj_name not in self.part_reference_cache:
                    self.part_reference_cache[obj_name] = reference_part_clouds(
                        obj_name, self.part_evaluation.source_dir,
                        self.part_evaluation.normalization_dir, n_points,
                    )
                for part, cloud in self.part_reference_cache[obj_name].items():
                    part_references[part].append((cloud - shift) / scale)
        r = Rotation.from_euler("x", 90, degrees=True)
        self.log_preview(f"samples/{split_type}/3d_gt", r.apply(np.array(pcs[0])), "points")
        ref_pcs = torch.stack(pcs)

        # We are generating slightly more than ref_pcs
        number_of_samples_to_generate = int(len(ref_pcs) * self.cfg.test_sample_mult)

        # Then process generated shapes
        sample_x_0s = []
        test_batch_size = 100 if self.cfg.method == "hyper_3d" else self.cfg.batch_size

        for _ in tqdm(range(number_of_samples_to_generate // test_batch_size)):
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model, (test_batch_size, *self.image_size[1:])
                )
            )

        if number_of_samples_to_generate % test_batch_size != 0:
            sample_x_0s.append(
                self.diff.ddim_sample_loop(
                    self.model,
                    (
                        number_of_samples_to_generate % test_batch_size,
                        *self.image_size[1:],
                    ),
                )
            )

        sample_x_0s = torch.vstack(sample_x_0s)
        torch.save(sample_x_0s, f"{orig_meshes_dir}/prev_sample_x_0s.pth")
        print(sample_x_0s.shape)
        if self.cfg.dedup:
            sample_dist = torch.cdist(
                sample_x_0s,
                sample_x_0s,
                p=2,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            sample_dist_min = sample_dist.kthvalue(k=2, dim=1)[0]
            sample_dist_min_sorted = torch.argsort(sample_dist_min, descending=True)[
                : int(len(ref_pcs) * 1.01)
            ]
            sample_x_0s = sample_x_0s[sample_dist_min_sorted]
            print(
                "sample_dist.shape, sample_x_0s.shape",
                sample_dist.shape,
                sample_x_0s.shape,
            )
        torch.save(sample_x_0s, f"{orig_meshes_dir}/sample_x_0s.pth")
        print("Sampled")

        print("Running marching cubes")
        sample_batch = []
        part_samples = {part: [] for part in part_references}
        part_empty_counts = dict.fromkeys(part_references, 0)
        preview_chairs = []
        shared_sparse = self.mlp_kwargs.get("variant") == "shared_sparse"
        resolution = 356 if split_type == "test" else 256
        surface_seed = self.cfg.get("seed")
        empty_count = 0
        for sample_index, x_0s in enumerate(tqdm(sample_x_0s)):
            if part_samples:
                chair = self.generate_chair_surfaces(x_0s / self.cfg.normalization_factor, resolution)
                mesh = chair["whole"]
            elif "hyper" in self.cfg.method:
                mesh, _ = self.generate_meshes(
                    x_0s.unsqueeze(0) / self.cfg.normalization_factor,
                    None,
                    res=resolution,
                    level=1.386 if split_type == "test" and not shared_sparse else 0,
                )
                mesh = mesh[0]
            else:
                grid = np.where(x_0s[0].cpu() > 0, True, False)
                vox_grid = trimesh.voxel.VoxelGrid(grid)
                if np.any(grid):
                    vox_mesh = vox_grid.marching_cubes
                    vert = vox_mesh.vertices
                    vert = vert - np.mean(vert, axis=0, keepdims=True)
                    v_max = np.amax(vert)
                    v_min = np.amin(vert)
                    vert *= 0.95 / (max(abs(v_min), abs(v_max)))
                    vox_mesh.vertices = vert
                else:
                    vox_mesh = vox_grid.as_boxes()
                mesh = vox_mesh
            seed = surface_seed + sample_index if surface_seed is not None else None
            shift, scale = 0, 1
            if len(mesh.vertices) > 0:
                pc = torch.tensor(mesh.sample(n_points, seed=seed))
                if "hyper" in self.cfg.method and not self.mlp_kwargs.move and not shared_sparse:
                    pc = pc * 2
                pc = pc.float()
                if split_type == "test":
                    pc = pc.float()
                    shift = pc.mean(dim=0).reshape(1, 3)
                    scale = pc.flatten().std().reshape(1, 1)
                    pc = (pc - shift) / scale
            else:
                print("Empty mesh")
                if len(sample_batch) < len(ref_pcs):
                    empty_count += 1
                if split_type in ["val", "train"] or shared_sparse:
                    pc = torch.zeros_like(ref_pcs[0])
                else:
                    continue
            if part_samples and len(sample_batch) < len(ref_pcs):
                for index, (part, clouds) in enumerate(part_samples.items()):
                    part_mesh = chair[part]
                    if len(part_mesh.faces):
                        part_seed = seed + (index + 1) * len(sample_x_0s) if seed is not None else None
                        cloud = torch.as_tensor(part_mesh.sample(n_points, seed=part_seed), dtype=torch.float32)
                        clouds.append((cloud - shift) / scale)
                    else:
                        part_empty_counts[part] += 1
                        clouds.append(torch.zeros_like(ref_pcs[0]))
                if geometry_dir and len(preview_chairs) < 4:
                    preview_chairs.append(chair)
            sample_batch.append(pc)
        print("Marching cubes completed")

        print("number of samples generated:", len(sample_batch))
        sample_batch = sample_batch[: len(ref_pcs)]
        print("number of samples generated (after clipping):", len(sample_batch))
        sample_pcs = torch.stack(sample_batch)
        assert len(sample_pcs) == len(ref_pcs)
        torch.save(sample_pcs, f"{orig_meshes_dir}/samples.pth")

        self.log_preview(f"samples/{split_type}/3d_gen", r.apply(np.array(sample_pcs[0])), "points")
        print("Starting metric computation for", split_type)

        metrics = self.score_point_clouds(sample_pcs, ref_pcs)
        for part, clouds in part_samples.items():
            generated = torch.stack(clouds)
            reference = torch.stack(part_references[part])
            self.log_preview(f"samples/{split_type}/parts/{part}/3d_gt", r.apply(reference[0].numpy()), "points")
            self.log_preview(f"samples/{split_type}/parts/{part}/3d_gen", r.apply(generated[0].numpy()), "points")
            part_metrics = self.score_point_clouds(generated, reference)
            part_metrics["empty_rate"] = part_empty_counts[part] / len(clouds)
            metrics.update({f"parts/{part}/{name}": value for name, value in part_metrics.items()})
        if geometry_dir:
            metrics["empty_chairs"] = empty_count
            metrics["evaluated_chairs"] = len(ref_pcs)
            metrics.update({f"parts/{part}/empty_count": count for part, count in part_empty_counts.items()})
        if preview_chairs and self.trainer.is_global_zero:
            self.log_part_renders(split_type, preview_chairs)
            whole_meshes = [chair["whole"] for chair in preview_chairs if len(chair["whole"].faces)]
            for mesh in whole_meshes:
                mesh.vertices *= 2
            self.log_preview("test/generated_renders", render_meshes(whole_meshes))

        print("Completed metric computation for", split_type)

        return metrics

    def test_step(self, *args, **kwargs):
        if self.cfg.calculate_metric_on_test:
            metric_fn = (
                self.calc_metrics_4d
                if self.cfg.mlp_config.params.move
                else self.calc_metrics
            )
            metrics = metric_fn("test")
            print("test", metrics)
            for metric_name in metrics:
                self.log("test/" + metric_name, metrics[metric_name])
            if geometry_dir := self.cfg.get("geometry_output_dir"):
                if self.trainer.is_global_zero:
                    report = {name: float(value) for name, value in metrics.items()}
                    (Path(geometry_dir) / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
                return

        # If it's baseline voxel diffusion, then output some shapes and exit
        if self.method == "raw_3d":
            x_0s = (
                self.diff.ddim_sample_loop(self.model, (32, *self.image_size[1:]))
                .cpu()
                .float()
            )
            print(
                "x_0s[0].stats",
                x_0s.min().item(),
                x_0s.max().item(),
                x_0s.mean().item(),
                x_0s.std().item(),
            )
            os.makedirs(f"gen_meshes/{wandb.run.name}")

            if self.cfg.mlp_config.params.move:
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
                for i, voxel_frames in enumerate(x_0s):
                    out_imgs = []
                    for voxel in voxel_frames:
                        grid = voxel.cpu().numpy()
                        vox_grid_mesh = self.grid_to_mesh(grid)
                        vox_grid_mesh.vertices = (
                            rot_matrix.apply(vox_grid_mesh.vertices) * 0.9
                        )
                        vox_grid_mesh.export(
                            f"gen_meshes/{wandb.run.name}/voxel_animation_{i}_{len(out_imgs)}.obj"
                        )
                        img, _ = render_mesh(vox_grid_mesh)
                        out_imgs.append(img)
                    self.log_preview(f"test/generated_render_videos_{i}", out_imgs, "video")
            else:
                imgs = []
                for vox_grid in x_0s:
                    vox_grid_mesh = self.grid_to_mesh(vox_grid[0])
                    # vox_grid_mesh.show()
                    vox_grid_mesh.export(f"gen_meshes/{wandb.run.name}/{len(imgs)}.obj")
                    img, _ = render_mesh(vox_grid_mesh)
                    imgs.append(img)
                self.log_preview("test/generated_renders", imgs)
            return
        # If it's HyperDiffusion, let's calculate some statistics on training dataset
        elif self.method == "hyper_3d":
            x_0s = []
            for i, img in enumerate(self.train_dt):
                x_0s.append(img[0])
            x_0s = torch.stack(x_0s).to(self.device)
            flat = x_0s.view(len(x_0s), -1)
            # return
            print(x_0s.shape, flat.shape)
            print("Variance With zero-padding")
            self.print_summary(flat, torch.var)
            print("Variance Without zero-padding")
            self.print_summary(flat[:, : Config.get("curr_weights")], torch.var)

            print("Mean With zero-padding")
            self.print_summary(flat, torch.mean)
            print("Mean Without zero-padding")
            self.print_summary(flat[:, : Config.get("curr_weights")], torch.mean)

            stdev = x_0s.flatten().std(unbiased=True).item()
            oai_coeff = (
                0.538 / stdev
            )  # 0.538 is the variance of ImageNet pixels scaled to [-1, 1]
            print(f"Standard Deviation: {stdev}")
            print(f"OpenAI Coefficient: {oai_coeff}")

            # Then, sampling some new shapes -> outputting and rendering them
            x_0s = self.diff.ddim_sample_loop(
                self.model, (16, *self.image_size[1:]), clip_denoised=False
            )
            x_0s = x_0s / self.cfg.normalization_factor

            print(
                "x_0s[0].stats",
                x_0s.min().item(),
                x_0s.max().item(),
                x_0s.mean().item(),
                x_0s.std().item(),
            )
            out_pc_imgs = []

            # Handle 4D generation
            if self.cfg.mlp_config.params.move:
                rot_matrix = Rotation.from_euler("zyx", [45, 180, 90], degrees=True)
                os.makedirs(f"gen_meshes/{wandb.run.name}")

                for sample_i, x_0 in enumerate(tqdm(x_0s)):
                    out_imgs = []
                    mesh_frames, _ = self.generate_meshes(
                        x_0.unsqueeze(0), None, res=180
                    )
                    if len(mesh_frames[0].vertices) == 0:
                        continue
                    for mesh in mesh_frames:
                        mesh.vertices = rot_matrix.apply(mesh.vertices)
                        mesh.vertices *= 2
                        mesh.export(
                            f"gen_meshes/{wandb.run.name}/obj_{sample_i}_frame_{len(out_imgs)}.obj"
                        )
                        # trimesh.smoothing.filter_laplacian(mesh, iterations=5)
                        img, _ = render_mesh(mesh)
                        out_imgs.append(img)
                    self.log_preview(f"test/generated_renders_{sample_i}", out_imgs, "video")
                return
            # Handle 3D generation
            else:
                out_imgs = []
                preview_chairs = []
                output_dir = Path("gen_meshes") / wandb.run.name
                output_dir.mkdir(parents=True)
                shared_sparse = self.mlp_kwargs.get("variant") == "shared_sparse"
                for sample_i, x_0 in enumerate(tqdm(x_0s)):
                    mesh_id = sample_i if shared_sparse else len(out_imgs)
                    stem = output_dir / f"mesh_{mesh_id}"
                    if shared_sparse:
                        field = generate_mlp_from_weights(x_0, self.mlp_kwargs)
                        torch.save(
                            {"config": dict(self.mlp_kwargs),
                             "part_names": ["chair_back", "chair_base", "chair_seat"],
                             "model_state_dict": field.state_dict()},
                            stem.with_suffix(".pth"),
                        )
                    resolution = self.cfg.get("render_resolution", 700)
                    if self.part_evaluation is not None:
                        chair = self.generate_chair_surfaces(x_0, resolution)
                        preview_chairs.append({part: chair[part] for part in PARTS})
                        for part in PARTS:
                            if len(chair[part].faces):
                                part_mesh = chair[part].copy()
                                part_mesh.vertices *= 2
                                part_mesh.export(stem.with_name(f"{stem.name}_{part}.obj"))
                        mesh = chair["whole"]
                    else:
                        mesh, _ = self.generate_meshes(x_0.unsqueeze(0), None, res=resolution)
                        mesh = mesh[0]
                    if len(mesh.vertices) == 0:
                        continue
                    mesh.vertices *= 2
                    mesh.export(stem.with_suffix(".obj"))

                    # Scaling the chairs down so that they fit in the camera
                    if self.cfg.dataset == "03001627":
                        mesh.vertices *= 0.7
                    img, _ = render_mesh(mesh)

                    if len(mesh.vertices) > 0:
                        pc = torch.tensor(mesh.sample(2048))
                    else:
                        print("Empty mesh")
                        pc = torch.zeros(2048, 3)
                    pc_img, _ = render_mesh(pc)
                    out_imgs.append(img)
                    out_pc_imgs.append(pc_img)

            self.log_preview("test/generated_renders", out_imgs)
            self.log_preview("test/generated_renders_pc", out_pc_imgs)
            if not self.cfg.mlp_config.params.move and preview_chairs:
                self.log_part_renders("test", preview_chairs)
