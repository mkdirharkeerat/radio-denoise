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

    # 1. Instantiate Scaled DualDomain Model (Deep STFT CNN + 1D WaveNet)
    model = DualDomainRadioIDP(
        num_taps=3,
        cnn_hidden_dim=512,
        wavenet_channels=128,
        wavenet_dilations=(1, 2, 4, 8, 16, 32, 64, 128),
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters with scaled batch size and higher VRAM allocation
    train_config = radio_idp.DualDomainTrainConfig(
        num_steps=50_000,
        batch_size=32,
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
