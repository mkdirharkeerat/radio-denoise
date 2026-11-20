"""Train Next-Gen Constellation Voronoi Denoiser (CSN-v2) for radio-IDP.

This model incorporates:
  1. 10-channel Continuous Operator Manifold (CFO diff + Wirtinger + power dev).
  2. Dual-Stream Constellation Bridge (bidirectional cross-attention).
  3. Causal Temporal Attention with ALiBi relative positional bias + Highway bypass.
  4. Decoupled Carrier Phase Derotation (BurstCFOHead + ResidualPhaseHead with cumsum).
  5. Bounded Additive Displacement Head clamped to Voronoi interior: tanh(disp) * 0.316.
  6. Gated blend factor: alpha = sigmoid(raw_blend - 2.0).
  7. Soft-min Voronoi Manifold loss (strictly non-zero at origin).
  8. Asymptotic log-ratio power barrier loss (lambda_power=2.0).
  9. Phase continuity TV penalty (lambda_phase_tv=0.1).
  10. Pilot anchor on symbol 0 (lambda_anchor=2.0) to break quadrant ambiguity.
  11. Annealed differential loss schedule: lambda_diff: 2.0 -> 0.5.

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
        default=3e-4,
        help="Peak learning rate (default: 3e-4).",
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
        default=2.0,
        help="Pilot anchor loss weight (default: 2.0). Set to 0.0 for pure blind.",
    )
    parser.add_argument(
        "--power-weight",
        type=float,
        default=2.0,
        help="Log-ratio power barrier loss weight (default: 2.0).",
    )
    parser.add_argument(
        "--phase-tv-weight",
        type=float,
        default=0.1,
        help="Phase continuity TV penalty weight (default: 0.1).",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=250,
        help="Validation interval in steps (default: 250).",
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
    model = ConstellationVoronoiDenoiser(
        d_model=128,
        modes=48,
        num_cfno_layers=4,
        num_cross_attn_heads=4,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters with dedicated Aim experiment
    train_config = radio_idp.CSNTrainConfig(
        num_steps=args.steps,
        batch_size=args.batch_size,
        sample_len=1024,
        learning_rate=args.lr,
        weight_decay=1e-4,
        warmup_steps=2000,
        val_interval=args.val_interval,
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
        sigma_end=0.01,
        lambda_manifold=1.0,
        lambda_diff=0.5,
        lambda_diff_start=2.0,
        lambda_diff_end=0.5,
        lambda_entropy=0.01,
        lambda_power=args.power_weight,
        lambda_anchor=args.anchor_weight,
        lambda_phase_tv=args.phase_tv_weight,
    )

    print("=" * 65)
    print("Training Constellation Voronoi Denoiser (CSN-v2)")
    print("Architecture: C-FNO + DualStreamBridge + CausalAttention + Voronoi Soft-Min")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print(f"Checkpoints Dir: {train_config.checkpoint_dir}")
    print(
        f"Weights: Anchor={train_config.lambda_anchor} | Power={train_config.lambda_power} | "
        f"PhaseTV={train_config.lambda_phase_tv} | Diff={train_config.lambda_diff_start}->{train_config.lambda_diff_end}"
    )
    print("=" * 65)

    train_results = radio_idp.train_csn(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
