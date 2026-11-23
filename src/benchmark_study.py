"""Iterative Architecture Exploration and Benchmarking for PI-DBR (QPSK).

Orchestrates training and exhaustive 4,096-burst Sobol evaluation across:
  - Model configurations (stages, d_model, d_gru)
  - Records full metric profile (EVM, BER, SER, Correlation, SNR breakdown)
  - Saves comparison matrix to reports/pi_dbr_gen9/iteration_study.json
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

from flax import nnx
import jax
import numpy as np

import radio_idp
from radio_idp.dataset import load_validation_bursts
from radio_idp.models import PIDBReceiver
from radio_idp.train_pidbr import evaluate_pidbr
from radio_idp.utils.checkpoint import ModelCheckpointManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PI-DBR Architecture Iteration Study")
    parser.add_argument("--name", type=str, required=True, help="Experiment variant name")
    parser.add_argument("--stages", type=int, default=4, help="Number of unrolled stages K")
    parser.add_argument("--d-model", type=int, default=128, help="Hidden dimension of Volterra TCN")
    parser.add_argument("--d-gru", type=int, default=48, help="Hidden dimension of BiGRU")
    parser.add_argument("--steps", type=int, default=50_000, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Learning rate")
    parser.add_argument("--val-interval", type=int, default=1000, help="Validation interval")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eval-only", type=str, default=None, help="Path to checkpoint directory to evaluate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = args.seed
    mod = "qpsk"
    val_file = f"data/validation/val_sobol_{mod}_32k.nc"
    ckpt_dir = f"checkpoints/pi_dbr_qpsk/{args.name}"

    model = PIDBReceiver(
        num_stages=args.stages,
        d_model=args.d_model,
        d_context=64,
        d_gru=args.d_gru,
        fir_taps=15,
        rngs=nnx.Rngs(seed),
    )

    n_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"\n[{args.name}] Stages: {args.stages} | d_model: {args.d_model} | d_gru: {args.d_gru}")
    print(f"Total Parameters: {n_params:,} ({n_params/1e6:.3f}M)")

    if args.eval_only is None:
        train_config = radio_idp.PIDBRTrainConfig(
            num_steps=args.steps,
            batch_size=args.batch_size,
            sample_len=1024,
            learning_rate=args.lr,
            weight_decay=1e-4,
            warmup_steps=min(1500, max(100, args.steps // 10)),
            val_interval=args.val_interval,
            val_bursts=1024,
            val_file=val_file,
            modulation=mod,
            checkpoint_dir=ckpt_dir,
            log_dir="runs",
            aim_repo=".",
            experiment_name=f"pi_dbr_iter_{args.name}",
            seed=seed,
            num_stages=args.stages,
            d_model=args.d_model,
            d_context=64,
            d_gru=args.d_gru,
            lambda_c4=1.0,
            lambda_cfo=10.0,
            lambda_diff_phase=0.25,
            lambda_si_snr=0.01,
            deep_supervision=True,
        )

        t0 = time.time()
        train_results = radio_idp.train_pidbr(model, train_config)
        train_duration = time.time() - t0
        print(f"Training completed in {train_duration/60:.2f} min.")
        eval_ckpt_dir = Path(train_config.checkpoint_dir) / Path(train_results["run_dir"]).name
    else:
        eval_ckpt_dir = Path(args.eval_only)
        train_duration = 0.0

    # Exhaustive Evaluation on 4,096 Sobol validation bursts
    print(f"\n--- Loading best checkpoint from {eval_ckpt_dir} for 4,096-burst validation ---")
    ckpt_mgr = ModelCheckpointManager(eval_ckpt_dir)
    step, meta = ckpt_mgr.restore_latest(model=model)
    print(f"Restored checkpoint at step {step}")

    val_data = load_validation_bursts(val_file, max_bursts=4096)
    t_eval_start = time.time()
    val_metrics = evaluate_pidbr(model, val_data, batch_size=32, logger=None, step=step)
    eval_duration = time.time() - t_eval_start

    evm_aligned = float(val_metrics.get("evm_db_rot_aligned", val_metrics["evm_db"]))
    ber_rot = float(val_metrics.get("ber_rot_min", val_metrics.get("ber", 1.0)))
    ser_rot = float(val_metrics.get("ser_rot_min", val_metrics.get("ser", 1.0)))
    corr = float(val_metrics.get("normalized_correlation", 0.0))
    phase_var = float(val_metrics.get("phase_variance_rad2", val_metrics.get("phase/sample_to_sample_variance", 0.0)))
    cfo_err = float(val_metrics.get("cfo_rmse", 0.0))

    print("\n" + "=" * 60)
    print(f"FINAL BENCHMARK RESULTS: {args.name} (Step {step})")
    print("=" * 60)
    print(f"Parameters:              {n_params:,} ({n_params/1e6:.3f}M)")
    print(f"Rot-Aligned EVM:         {evm_aligned:.2f} dB (Raw EVM: {val_metrics['evm_db']:.2f} dB)")
    print(f"Rot-Min BER:             {ber_rot:.4f}")
    print(f"Rot-Min SER:             {ser_rot:.4f}")
    print(f"Normalized Correlation:  {corr:.4f}")
    print(f"Phase Variance:          {phase_var:.4f} rad^2")
    print(f"CFO RMSE:                {cfo_err:.6f}")
    print(f"High-SNR EVM:            {val_metrics.get('high_snr/evm_db', np.nan):.2f} dB")
    print(f"High-SNR BER:            {val_metrics.get('high_snr/ber', np.nan):.4f}")
    print(f"Mid-SNR EVM:             {val_metrics.get('mid_snr/evm_db', np.nan):.2f} dB")
    print(f"Low-SNR EVM:             {val_metrics.get('low_snr/evm_db', np.nan):.2f} dB")
    print(f"Inference Latency:       {val_metrics.get('latency_ms_per_burst', 0.0):.2f} ms/burst")
    print("=" * 60)

    # Record to report file
    report_path = Path("reports/pi_dbr_gen9/iteration_study.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    study_data = {}
    if report_path.exists():
        try:
            with open(report_path, "r") as f:
                study_data = json.load(f)
        except Exception:
            study_data = {}

    entry = {
        "name": args.name,
        "stages": args.stages,
        "d_model": args.d_model,
        "d_gru": args.d_gru,
        "num_params": n_params,
        "best_step": step,
        "train_duration_s": train_duration,
        "metrics": {
            "evm_db": float(val_metrics["evm_db"]),
            "evm_db_rot_aligned": evm_aligned,
            "evm_linear": float(val_metrics["evm_linear"]),
            "sinr_db": float(val_metrics["sinr_db"]),
            "ber_rot_min": ber_rot,
            "ser": float(val_metrics["ser"]),
            "ser_rot_min": ser_rot,
            "normalized_correlation": corr,
            "phase_variance_rad2": phase_var,
            "cfo_rmse": cfo_err,
            "high_snr_evm_db": float(val_metrics.get("high_snr/evm_db", 0.0)),
            "high_snr_ber": float(val_metrics.get("high_snr/ber", 0.0)),
            "mid_snr_evm_db": float(val_metrics.get("mid_snr/evm_db", 0.0)),
            "mid_snr_ber": float(val_metrics.get("mid_snr/ber", 0.0)),
            "low_snr_evm_db": float(val_metrics.get("low_snr/evm_db", 0.0)),
            "low_snr_ber": float(val_metrics.get("low_snr/ber", 0.0)),
            "latency_ms_per_burst": float(val_metrics.get("latency_ms_per_burst", 0.0)),
        },
    }

    study_data[args.name] = entry
    with open(report_path, "w") as f:
        json.dump(study_data, f, indent=2)
    print(f"\nSaved results to {report_path}")


if __name__ == "__main__":
    main()
