"""Train Unified Radio-IDP Model with joint parameter estimation, MMSE DSP, and Flow Matching."""

import os

# Disable JAX VRAM preallocation so real on-demand memory usage can be observed
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

from flax import nnx

import radio_idp
from radio_idp.models import UnifiedRadioIDP


def main() -> None:
    seed = 42

    # 1. Instantiate Unified Model tuned for RTX 4060 Laptop (8GB VRAM)
    model = UnifiedRadioIDP(
        in_channels=5,
        d_model=64,
        num_heads=4,
        num_layers=4,
        mlp_dim=128,
        head_hidden_dim=128,
        max_seq_len=1024,
        num_taps=3,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters with new Aim experiment
    train_config = radio_idp.UnifiedTrainConfig(
        num_steps=50_000,
        batch_size=16,
        sample_len=1024,
        learning_rate=1e-3,
        weight_decay=1e-4,
        warmup_steps=500,
        val_interval=500,
        val_bursts=1024,
        val_ode_steps=5,
        val_file="data/validation/val_sobol_16qam_32k.nc",
        checkpoint_dir="checkpoints/unified_radio_idp",
        log_dir="runs",
        aim_repo=".",
        experiment_name="unified_radio_idp",
        seed=seed,
        lambda_param=1.0,
        lambda_taps=1.0,
        lambda_flow=0.5,
    )

    print("=" * 60)
    print("Training Unified End-to-End Radio-IDP Model")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print("=" * 60)
    train_results = radio_idp.train_unified(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
