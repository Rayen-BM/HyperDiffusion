"""Train or compare chair attention experiments."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
HEAD_COUNTS = (0, 4, 8)


def run_job(output, overrides, *, saved_config=None):
    output.mkdir(parents=True, exist_ok=False)
    if saved_config is None:
        config_args = ["--config-name=train_chair_standard"]
    else:
        config_args = ["--config-path", str(saved_config.parent), "--config-name", saved_config.stem]
    env = os.environ.copy()
    env.setdefault("PYGLET_HEADLESS", "true")
    command = [
        sys.executable, str(ROOT / "main.py"), *config_args,
        "hydra.job.chdir=false", f"hydra.run.dir={json.dumps(str(output / 'hydra'))}",
        f"tensorboard_log_dir={json.dumps(str(output))}", *overrides,
    ]
    print(f"Running HyperDiffusion in {output}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def compare_geometry(training_dir, output, seed, preview_count, resolution, *, blockwise=False):
    from omegaconf import OmegaConf

    if blockwise:
        counts, prefix, setting, label = (0, 2, 4), "blocks", "partwise_blocks", "part-wise blocks"
    else:
        counts, prefix, setting, label = HEAD_COUNTS, "heads", "masked_heads", "masked heads"
    runs = []
    for count in counts:
        run_name = f"{prefix}_{count}"
        run = training_dir / run_name
        config_path = run / "hydra/.hydra/config.yaml"
        config = OmegaConf.load(config_path)
        if config.transformer_config.params.get(setting, 0) != count:
            raise ValueError(f"{config_path} does not describe a run with {count} {label}")
        checkpoints = list(run.glob("lightning_checkpoints/*/best-val-mmd-*.ckpt"))
        if len(checkpoints) != 1:
            raise ValueError(f"Expected one best validation MMD-CD checkpoint in {run}, found {len(checkpoints)}")
        runs.append((run_name, config_path, checkpoints[0], config))

    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for count, (run_name, config_path, checkpoint, _) in zip(counts, runs, strict=True):
        job_dir = output / run_name
        geometry_dir = job_dir / "geometry"
        run_job(job_dir, [
            "mode=test", "calculate_metric_on_test=true", "++devices=1", f"++seed={seed}",
            f"best_model_save_path={json.dumps(str(checkpoint))}",
            f"+geometry_output_dir={json.dumps(str(geometry_dir))}",
        ], saved_config=config_path)
        metrics = json.loads((geometry_dir / "metrics.json").read_text())
        reports.append({setting: count, "sampling_seed": seed, "checkpoint": str(checkpoint), **metrics})

    with (output / "geometry_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)

    render_part_comparison(output, runs, preview_count, resolution, [f"{count} {label}" for count in counts])


def render_part_comparison(output, runs, preview_count, resolution, labels):
    sys.path.insert(0, str(ROOT.parent))
    import torch
    from torch.nn.utils import vector_to_parameters

    from src.edit_chair import PARTS, render_comparison
    from src.evaluate_occupancy import extract_mesh, make_query_grid, predict_raw_logits, save_mesh
    from src.models import OccupancyField, global_output

    points = make_query_grid(resolution)
    previews = []
    for run_name, _, _, config in runs:
        geometry_dir = output / run_name / "geometry"
        samples = torch.load(geometry_dir / "sample_x_0s.pth", map_location="cpu", weights_only=True)
        mlp = OccupancyField.from_config("shared_sparse", config.mlp_config.params).eval()
        chairs = []
        for index, weights in enumerate(samples[:preview_count]):
            vector_to_parameters(weights / config.normalization_factor, mlp.parameters())
            logits = predict_raw_logits(mlp, points, "cpu")
            parts = [extract_mesh(part, resolution) for part in logits.unbind(dim=1)]
            meshes = {"whole": extract_mesh(global_output(mlp, logits), resolution), **dict(zip(PARTS, parts))}
            for name, mesh in meshes.items():
                save_mesh(mesh, geometry_dir / f"sample_{index:02d}" / f"{name}.ply")
            chairs.append(parts)
        previews.append(chairs)

    for index, chairs in enumerate(zip(*previews, strict=True)):
        render_comparison(chairs, output / f"sample_{index:02d}.png", f"Matched sample {index + 1}", labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "compare"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, help="Output directory from the train action")
    parser.add_argument("--seed", type=int, default=0, help="Training seed, or sampling seed for compare")
    attention_group = parser.add_mutually_exclusive_group()
    attention_group.add_argument("--partwise-blocks", type=int, choices=range(9), metavar="N",
                                 help="Run one job with N part-wise blocks first (0–8)")
    attention_group.add_argument("--masked-heads", type=int, choices=range(17), metavar="N",
                                 help="Run one job with N part-wise heads per block (0–16)")
    parser.add_argument("--blockwise", action="store_true", help="Compare the 0-, 2-, and 4-block jobs")
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--preview-resolution", type=int, default=96)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.action == "compare" and (args.partwise_blocks is not None or args.masked_heads is not None):
        parser.error("Use compare without a run count, or use compare --blockwise")
    if args.blockwise and args.action != "compare":
        parser.error("--blockwise is for compare; set --partwise-blocks for a single job")

    attention = []
    run_name = None
    if args.partwise_blocks is not None:
        attention = [f"transformer_config.params.partwise_blocks={args.partwise_blocks}"]
        run_name = f"blocks_{args.partwise_blocks}"
    elif args.masked_heads is not None:
        attention = [
            f"transformer_config.params.masked_heads={args.masked_heads}",
            "transformer_config.params.masked_heads_allow_shared_keys=true",
        ]
        run_name = f"heads_{args.masked_heads}"

    if args.action == "train":
        if run_name is not None:
            run_job(output / run_name, [f"seed={args.seed}", *attention])
        else:
            output.mkdir(parents=True, exist_ok=False)
            for heads in HEAD_COUNTS:
                run_job(output / f"heads_{heads}", [f"seed={args.seed}", f"transformer_config.params.masked_heads={heads}"])
    else:
        if args.training_dir is None:
            parser.error("compare requires --training-dir")
        if args.preview_count < 1 or args.preview_resolution < 2:
            parser.error("compare requires --preview-count >= 1 and --preview-resolution >= 2")
        compare_geometry(
            args.training_dir.resolve(), output, args.seed, args.preview_count, args.preview_resolution,
            blockwise=args.blockwise,
        )


if __name__ == "__main__":
    main()
