"""Measure CUDA throughput and memory for chair diffusion training updates."""
import argparse
import gc
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from diffusion.gaussian_diffusion import GaussianDiffusion, LossType, ModelMeanType, ModelVarType
from transformer import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.models import OccupancyField


def load_chairs(folder, mlp_config):
    model = OccupancyField.from_config(mlp_config["variant"], mlp_config)
    layout = [(name, parameter.shape) for name, parameter in model.named_parameters()]
    ids = (folder / "chair_ids.txt").read_text().split()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique chair IDs in chair_ids.txt")
    vectors = []
    for chair_id in ids:
        weights = torch.load(folder / f"occ_{chair_id}.pth",
                             map_location="cpu", weights_only=True)
        if set(weights) != {name for name, _ in layout}:
            raise ValueError(f"Unexpected parameter names for chair {chair_id}")
        if any(weights[name].shape != shape for name, shape in layout):
            raise ValueError(f"Unexpected parameter shape for chair {chair_id}")
        vectors.append(torch.cat([weights[name].reshape(-1) for name, _ in layout]))
    data = torch.stack(vectors).float()
    if not torch.isfinite(data).all():
        raise ValueError("Chair weights must be finite")
    return data, layout


def benchmark(data, layout, cfg, width, depth, batch_size, args):
    torch.manual_seed(args.seed)
    transformer_config = dict(cfg["transformer_config"]["params"])
    transformer_config.update(n_embd=width, n_layer=depth,
                              n_head=width // 64)
    model = Transformer([shape.numel() for _, shape in layout],
                        [name for name, _ in layout], **transformer_config).cuda()
    model.train()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    diffusion_config = cfg["diff_config"]["params"]
    diffusion = GaussianDiffusion(
        betas=np.linspace(1e-4, 2e-2, cfg["timesteps"]),
        model_mean_type=ModelMeanType[diffusion_config["model_mean_type"]],
        model_var_type=ModelVarType[diffusion_config["model_var_type"]],
        loss_type=LossType[diffusion_config["loss_type"]],
        diff_pl_module=torch.nn.Module(),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], fused=args.fused_adamw)
    accumulation = args.effective_batch_size // batch_size

    def update():
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulation):
            indices = torch.randint(len(data), (batch_size,), device=data.device)
            timesteps = torch.randint(diffusion.num_timesteps, (batch_size,), device=data.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                batch = data[indices] * cfg["normalization_factor"]
                loss = diffusion.training_losses(model, batch, timesteps, None, None)["loss"].mean()
                scaled_loss = loss / accumulation
            scaled_loss.backward()
            losses.append(loss.detach())
        optimizer.step()
        return torch.stack(losses).mean()

    for _ in range(args.warmup):
        update()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    losses = [update() for _ in range(args.steps)]
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if not torch.isfinite(torch.stack(losses)).all():
        raise RuntimeError("Nonfinite training loss during benchmark")
    gib = 1024 ** 3
    print(f"{width:>4}  {depth:>5}  {batch_size:>5}  {parameter_count:>12,}  "
          f"{args.steps * args.effective_batch_size / elapsed:>9.1f}  "
          f"{torch.cuda.max_memory_allocated() / gib:>9.2f}  "
          f"{torch.cuda.max_memory_reserved() / gib:>9.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE.parent / "HD_chairs_top500")
    parser.add_argument("--models", nargs="+", default=["512x6", "768x8", "1024x8", "1280x10"],
                        metavar="WIDTHxDEPTH")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--effective-batch-size", type=int, default=32)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        models = [tuple(map(int, name.split("x"))) for name in args.models]
        if any(width < 64 or width % 64 or depth < 1 for width, depth in models):
            raise ValueError
    except ValueError:
        parser.error("--models must use WIDTHxDEPTH with a width divisible by 64")
    if min(args.effective_batch_size, args.warmup, args.steps, *args.batch_sizes) < 1:
        parser.error("Batch sizes and step counts must be positive")
    if any(args.effective_batch_size % batch for batch in args.batch_sizes):
        parser.error("Each microbatch must divide --effective-batch-size")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("This GPU does not support BF16")

    cfg = yaml.safe_load((HERE / "configs/diffusion_configs/train_chair.yaml").read_text())
    data, layout = load_chairs(args.weights, cfg["mlp_config"]["params"])
    data = data.cuda()
    device = torch.cuda.get_device_properties(0)
    free_memory, _ = torch.cuda.mem_get_info()
    print(f"{device.name}, {device.total_memory / 1024 ** 3:.2f} GiB total, "
          f"{free_memory / 1024 ** 3:.2f} GiB free, {len(data)} chairs, "
          f"{args.precision}, fused AdamW {args.fused_adamw}", flush=True)
    print("width  depth  batch    parameters   chairs/s  alloc GiB   res GiB", flush=True)
    for width, depth in models:
        for batch_size in args.batch_sizes:
            try:
                benchmark(data, layout, cfg, width, depth, batch_size, args)
            except torch.cuda.OutOfMemoryError:
                print(f"{width:>4}  {depth:>5}  {batch_size:>5}  out of memory", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
