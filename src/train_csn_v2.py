"""Train Next-Gen Constellation Voronoi Denoiser (CSN-v2) for radio-IDP.

This model incorporates:
  1. Soft-min Voronoi Manifold loss (strictly non-zero at origin).
  2. Asymptotic log-ratio power regularization barrier (lambda_power=2.0).
  3. Gated additive displacement with learnable blend factor to prevent signal cancellation.
  4. Burst-level RMS power stabilization.
  5. Single pilot symbol anchor (lambda_anchor=1.0) to break 4-fold rotational quadrant ambiguity.
  6. Tighter sigma schedule (0.4 -> 0.02).

Experiment tracking is strictly isolated in Aim as 'csn_voronoi_denoiser'
and checkpoints are saved in 'checkpoints/csn_voronoi_denoiser/'.
"""

import argparse
import os
from pathlib import Path

# Disable JAX VRAM preallocation so real on-demand GPU memory usage can be observed
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

# Persistent JAX / XLA disk compilation cache
_cache_dir = Path(__file__).resolve().parent.parent / ".jax_cache"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["JAX_COMPILATION_CACHE_DIR"] = str(_cache_dir)
os.environ["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0.5"
os.environ["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"

from flax import nnx

import radio_idp
from radio_idp.models import ConstellationVoronoiDenoiser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Constellation Voronoi Denoiser (CSN-v2) Blind RF Denoiser."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50_000,
        help="Total training steps (default: 50000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=1.0,
        help="Pilot anchor loss weight (default: 1.0). Set to 0.0 for pure blind.",
    )
    parser.add_argument(
        "--power-weight",
        type=float,
        default=2.0,
        help="Log-ratio power barrier loss weight (default: 2.0).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Automatically resume training from latest available checkpoint in checkpoint_dir.",
    )
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        help="Explicit directory path of checkpoint run to resume from.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = args.seed

    resume_target = None
    if args.resume_dir:
        resume_target = args.resume_dir
    elif args.resume:
        resume_target = "auto"

    # 1. Instantiate Next-Gen Constellation Voronoi Denoiser (CSN-v2)
    # Features C-FNO spectral operator, dynamic Cross-Attention Constellation Bridge,
    # gated residual head, and burst-level RMS power stabilization.
    model = ConstellationVoronoiDenoiser(
        d_model=128,
        modes=48,
        num_cfno_layers=4,
        num_cross_attn_heads=4,
        num_refine_blocks=2,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters with dedicated Aim experiment
    train_config = radio_idp.CSNTrainConfig(
        num_steps=args.steps,
        batch_size=args.batch_size,
        sample_len=1024,
        learning_rate=args.lr,
        weight_decay=1e-4,
        warmup_steps=500,
        val_interval=500,
        val_bursts=1024,
        val_file="data/validation/val_sobol_16qam_32k.nc",
        checkpoint_dir="checkpoints/csn_voronoi_denoiser",
        log_dir="runs",
        aim_repo=".",
        experiment_name="csn_voronoi_denoiser",
        seed=seed,
        resume_from=resume_target,
        loss_type="voronoi",
        power_loss_type="log",
        sigma_start=0.4,
        sigma_end=0.02,
        lambda_manifold=1.0,
        lambda_diff=0.5,
        lambda_entropy=0.01,
        lambda_power=args.power_weight,
        lambda_anchor=args.anchor_weight,
    )

    print("=" * 65)
    print("Training Constellation Voronoi Denoiser (CSN-v2)")
    print("Architecture: C-FNO + Voronoi Soft-Min + RMS Power Stabilizer")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print(f"Checkpoints Dir: {train_config.checkpoint_dir}")
    print(f"Pilot Anchor: lambda={train_config.lambda_anchor} | Power Barrier: lambda={train_config.lambda_power}")
    print("=" * 65)

    train_results = radio_idp.train_csn(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
