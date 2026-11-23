"""Train Physics-Inverted Differentiable Blind Receiver (PI-DBR v4).

Architecture:
  - Stage 0: Analytical Blind IQ Circularity Whitening (0 params)
  - Stage 0.5: Unrolled CMA Pre-Equalizer (mitigates multipath nulls before CFO)
  - Stage 1: Differentiable Welch Multi-Order Spectral CFO Synchronizer
  - Stage 2: Implicit Blind Context Encoder (Cumulant & Quantile FiLM)
  - Stage 3: K-Stage Unrolled Iterative Widely-Linear FIR + Phasor Phase Smoother + Volterra TCN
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
from radio_idp.models import PIDBReceiver


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Physics-Inverted Differentiable Blind Receiver (PI-DBR v4)."
    )
    parser.add_argument(
        "--modulation",
        type=str,
        default="qpsk",
        choices=["qpsk", "16apsk", "32apsk", "8psk", "16qam", "64qam"],
        help="Target modulation alphabet (default: qpsk).",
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
        "--stages",
        type=int,
        default=6,
        help="Number of unrolled iterative stages K (default: 6).",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=128,
        help="Hidden dimension of Volterra TCN (default: 128).",
    )
    parser.add_argument(
        "--d-gru",
        type=int,
        default=48,
        help="Hidden dimension of BiGRU phase smoother (default: 48).",
    )
    parser.add_argument(
        "--num-taps",
        type=int,
        default=21,
        help="Number of equalizer FIR taps (default: 21).",
    )
    parser.add_argument(
        "--cma-steps",
        type=int,
        default=16,
        help="Number of CMA pre-equalizer steps (default: 16).",
    )
    parser.add_argument(
        "--max-delay",
        type=int,
        default=4,
        help="Maximum delay search radius for C4 alignment (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=1000,
        help="Validation interval in steps (default: 1000).",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=None,
        help="Validation NetCDF file (default: data/validation/val_sobol_<mod>_32k.nc).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Aim experiment name.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Checkpoints directory.",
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
    mod = args.modulation.lower().strip()

    resume_target = None
    if args.resume_dir:
        resume_target = args.resume_dir
    elif args.resume:
        resume_target = "auto"

    val_file = args.val_file or f"data/validation/val_sobol_{mod}_32k.nc"
    exp_name = args.experiment_name or f"pi_dbr_{mod}"
    ckpt_dir = args.checkpoint_dir or f"checkpoints/pi_dbr_{mod}"

    # 1. Instantiate PIDBReceiver v4.1
    model = PIDBReceiver(
        num_stages=args.stages,
        d_model=args.d_model,
        d_context=64,
        d_gru=args.d_gru,
        num_taps=args.num_taps,
        cma_steps=args.cma_steps,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters
    train_config = radio_idp.PIDBRTrainConfig(
        num_steps=args.steps,
        batch_size=args.batch_size,
        sample_len=1024,
        learning_rate=args.lr,
        weight_decay=1e-4,
        warmup_steps=1500,
        val_interval=args.val_interval,
        val_bursts=1024,
        val_file=val_file,
        modulation=mod,
        checkpoint_dir=ckpt_dir,
        log_dir="runs",
        aim_repo=".",
        experiment_name=exp_name,
        seed=seed,
        resume_from=resume_target,
        num_stages=args.stages,
        d_model=args.d_model,
        d_context=64,
        d_gru=args.d_gru,
        num_taps=args.num_taps,
        fir_taps=args.num_taps,
        cma_steps=args.cma_steps,
        max_delay=args.max_delay,
        deep_supervision=True,
    )

    train_results = radio_idp.train_pidbr(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Best Rot-Min BER: {train_results['best_ber_rot']:.4f}")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
