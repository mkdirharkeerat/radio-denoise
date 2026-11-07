"""Train DualDomainRadioIDP Model: Spectro-Spatial CNN + 1D Dilated WaveNet Flow Engine."""

import os

# Disable JAX VRAM preallocation so real on-demand memory usage can be observed
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

from flax import nnx

import radio_idp
from radio_idp.models import DualDomainRadioIDP


def main() -> None:
    seed = 42

    # 1. Instantiate High-Capacity DualDomain Model (1024-d CNN + 256-ch WaveNet)
    model = DualDomainRadioIDP(
        num_taps=3,
        cnn_hidden_dim=1024,
        wavenet_channels=256,
        wavenet_dilations=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training with batch size 64 targeting ~5.5 to 6.5 GB VRAM utilization
    train_config = radio_idp.DualDomainTrainConfig(
        num_steps=50_000,
        batch_size=64,
        sample_len=1024,
        learning_rate=1e-3,
        weight_decay=1e-4,
        warmup_steps=500,
        val_interval=500,
        val_bursts=1024,
        val_ode_steps=5,
        val_file="data/validation/val_sobol_16qam_32k.nc",
        checkpoint_dir="checkpoints/dual_domain_radio_idp",
        log_dir="runs",
        aim_repo=".",
        experiment_name="dual_domain_radio_idp",
        seed=seed,
        lambda_param=1.0,
        lambda_taps=1.0,
        lambda_flow=0.5,
    )

    print("=" * 60)
    print("Training Dual-Domain Radio-IDP Model")
    print("Architecture: Spectro-Spatial CNN + 1D Dilated WaveNet Flow Engine")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print("=" * 60)
    train_results = radio_idp.train_dual_domain(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
