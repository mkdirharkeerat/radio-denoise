"""Train Continuous C-FNO Neural ODE Flow Engine for radio-IDP."""

import os

# Disable JAX VRAM preallocation so real on-demand memory usage can be observed
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

from flax import nnx

import radio_idp
from radio_idp.models import CFNONeuralODEFlowEngine


def main() -> None:
    seed = 42

    # 1. Instantiate High-Capacity Complex Fourier Neural Operator (C-FNO) + Continuous Flow Engine
    # Tuned to maximize 8 GB RTX 4060 GPU VRAM without allocator OOM:
    # d_model=256, modes=64, num_cfno_layers=6, vector_field_hidden=256 (27.3M parameters)
    model = CFNONeuralODEFlowEngine(
        d_model=256,
        modes=64,
        num_cfno_layers=6,
        vector_field_hidden=256,
        rngs=nnx.Rngs(seed),
    )

    # 2. Configure training parameters with new Aim experiment
    train_config = radio_idp.CFNOTrainConfig(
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
        checkpoint_dir="checkpoints/cfno_neural_ode",
        log_dir="runs",
        aim_repo=".",
        experiment_name="cfno_neural_ode_flow",
        seed=seed,
    )

    print("=" * 60)
    print("Training Continuous C-FNO Neural ODE Flow Engine")
    print("Architecture: Complex Fourier Neural Operator + Continuous Neural ODE")
    print(f"Aim Experiment: {train_config.experiment_name}")
    print("=" * 60)
    train_results = radio_idp.train_cfno(model, train_config)

    print("\nTraining completed successfully!")
    print(f"Best Validation EVM (dB): {train_results['best_evm_db']:.2f} dB")
    print(f"Checkpoints saved in: {train_config.checkpoint_dir}")
    print(f"Aim logs saved in: {train_results['run_dir']}")


if __name__ == "__main__":
    main()
