"""Train Constellation Voronoi Denoiser v3 (CSN-v3) for radio-IDP.

Cycle 3 Architecture:
  1. 12-channel Continuous Operator Manifold (adds Re(y^4) and Im(y^4) normalized by max_power^2).
  2. Interleaved Complex Fourier Neural Operator (C-FNO) [64, 24, 64, 24] modes.
  3. Power-Conditioned Constellation Alphabet Tokenizer & DualStreamConstellationBridge.
  4. SNR-Adaptive Causal Temporal Attention with Highway Gated bypass.
  5. Decoupled Carrier Phase Derotation with FourthPowerPhaseExtractor:
     theta_total(t) = 2*pi*f_cfo*t + theta_quadrant + theta_res(t).
  6. Hard-bounded Displacement Head (0.316) & Gated Blend.
  7. Differential Transition Demapping Head (d_k = x_k * conj(x_{k-1})).
  8. Fully blind training (lambda_anchor = 0.0) with:
     - QuadrantConsistencyLoss (supervised blindly by Voronoi loss minimum).
     - DifferentialBERProxyLoss (soft-assignment confidence in differential transition space).

Experiment tracking is strictly isolated in Aim as 'csn_v3_fourth_power'
and checkpoints are saved in 'checkpoints/csn_v3_fourth_power/'.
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
from radio_idp.models import ConstellationVoronoiDenoiserV3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Constellation Voronoi Denoiser v3 (CSN-v3) with Blind 4th-Power Phase Sync."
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
        default=2e-4,
        help="Peak learning rate (default: 2e-4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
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
        default=0.05,
        help="Phase continuity TV penalty weight (default: 0.05).",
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

    # 1. Instantiate Constellation Voronoi Denoiser v3 (CSN-v3)
    model = ConstellationVoronoiDenoiserV3(
        d_model=128,
        modes=[64, 24, 64, 24],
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
        warmup_steps=3000,
        val_interval=args.val_interval,
        val_bursts=1024,
        val_file="data/validation/val_sobol_16qam_32k.nc",
        checkpoint_dir="checkpoints/csn_v3_fourth_power",
        log_dir="runs",
        aim_repo=".",
        experiment_name="csn_v3_fourth_power",
        seed=seed,
        resume_from=resume_target,
        loss_type="voronoi",
        power_loss_type="log",
        sigma_start=0.4,
        sigma_end=0.01,
        lambda_manifold=1.0,
        lambda_diff_start=2.0,
        lambda_diff_end=1.0,
        lambda_entropy=0.01,
        lambda_power=args.power_weight,
        lambda_anchor=0.0,  # Pilot anchor REMOVED: 100% blind training
        lambda_phase_tv=args.phase_tv_weight,
        lambda_quadrant_start=0.0,
        lambda_quadrant_end=1.0,
        lambda_ber_proxy_start=0.0,
        lambda_ber_proxy_end=0.5,
    )

    print("=" * 65)
    print("Training Constellation Voronoi Denoiser v3 (CSN-v3)")
    print("Architecture: 12-ch C-FNO [64,24,64,24] + Power-Conditioned DualStream + 4th-Power Sync")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print(f"Checkpoints Dir: {train_config.checkpoint_dir}")
    print(
        f"Weights: Power={train_config.lambda_power} | PhaseTV={train_config.lambda_phase_tv} | "
        f"Diff={train_config.lambda_diff_start}->{train_config.lambda_diff_end} | "
        f"Quadrant={train_config.lambda_quadrant_start}->{train_config.lambda_quadrant_end} | "
        f"BERProxy={train_config.lambda_ber_proxy_start}->{train_config.lambda_ber_proxy_end} | "
        f"Anchor={train_config.lambda_anchor} (BLIND)"
    )
    print("=" * 65)

    train_results = radio_idp.train_csn(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
