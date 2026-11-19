"""Train Constellation Score Network (CSN) Blind Denoiser for radio-IDP."""

import argparse
import os
from pathlib import Path

# Disable JAX VRAM preallocation so real on-demand memory usage can be observed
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
from radio_idp.models import ConstellationScoreNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Constellation Score Network (CSN) Blind Denoiser.")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = args.seed

    resume_target = None
    if args.resume_dir:
        resume_target = args.resume_dir
    elif args.resume:
        resume_target = "auto"

    # 1. Instantiate Blind Constellation Score Network (CSN)
    # Uses C-FNO spectral operator + dynamic Cross-Attention Constellation Bridge
    # d_model=128, modes=48, num_cfno_layers=4, num_cross_attn_heads=4, num_refine_blocks=2
    model = ConstellationScoreNetwork(
        d_model=128,
        modes=48,
        num_cfno_layers=4,
        num_cross_attn_heads=4,
        num_refine_blocks=2,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure blind manifold training parameters with Aim experiment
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
        checkpoint_dir="checkpoints/csn_denoiser",
        log_dir="runs",
        aim_repo=".",
        experiment_name="csn_blind_denoiser",
        seed=seed,
        resume_from=resume_target,
        sigma_start=1.0,
        sigma_end=0.05,
        lambda_manifold=1.0,
        lambda_diff=0.5,
        lambda_entropy=0.05,
        lambda_power=0.05,
        lambda_anchor=0.0,  # Pure blind without pilot anchor; can set to 1.0 for single-pilot mode
    )

    print("=" * 60)
    print("Training Constellation Score Network (CSN) Blind Denoiser")
    print("Mode: Blind Manifold Denoising (Zero predetermined sequence targets)")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print("=" * 60)
    train_results = radio_idp.train_csn(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
