"""Tier-2 Benchmarking Suite: Publication-grade BER/SER and EVM waterfall evaluation with full Aim ML tracking."""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib
from flax import nnx

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

import radio_idp
from radio_idp.dataset import (
    LOWER_BOUNDS,
    PARAM_NAMES,
    UPPER_BOUNDS,
    invert_burst,
    load_validation_bursts,
)
from radio_idp.utils.logger import ExperimentLogger
from radio_idp.utils.metrics import (
    compute_ber,
    compute_binned_metrics,
    compute_bler,
    compute_computational_profile,
    compute_evm_db,
    compute_gmi,
    compute_param_metrics_dict,
    compute_phase_drift_and_variance,
    compute_ser,
    compute_slicing_distances,
    compute_snr_stratified_metrics,
    compute_thd_compression,
    demap_symbols,
    generate_bias_variance_figure,
    generate_constellation_figure,
    generate_nrmse_gain_figure,
    generate_snr_breakdown_figure,
)


@dataclass
class BenchmarkConfig:
    """Configuration for Tier-2 benchmark evaluation."""

    val_dir: str = "data/validation"
    modulations: list[str] = field(
        default_factory=lambda: ["qpsk", "8psk", "16qam", "64qam", "16apsk", "32apsk"]
    )
    max_bursts_per_mod: int | None = 4096
    batch_size: int = 128
    ode_steps: int = 5
    ode_solver: str = "euler"
    snr_bins: list[float] = field(
        default_factory=lambda: [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    )
    output_dir: str = "benchmark_results"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "benchmark_tier2"


def complex_to_real_channels(symbols: jax.Array) -> jax.Array:
    """Stack real and imaginary components into feature dimension."""
    return jnp.stack([symbols.real, symbols.imag], axis=-1)


def real_channels_to_complex(channels: jax.Array) -> jax.Array:
    """Convert real and imaginary feature channels back to complex symbols."""
    return channels[..., 0] + 1j * channels[..., 1]


def solve_ode(
    model: nnx.Module,
    cond: jax.Array,
    num_steps: int = 5,
    solver: str = "euler",
) -> jax.Array:
    """Integrate velocity field from t=0 to t=1 using numerical ODE integration."""
    batch_size = cond.shape[0]
    dt = 1.0 / num_steps
    x = cond

    for step in range(num_steps):
        t_val = step * dt
        t_arr = jnp.full((batch_size, 1, 1), t_val, dtype=jnp.float32)
        x_cat = jnp.concatenate([x, cond], axis=-1)
        v = model(x_cat, t_arr)

        if solver == "euler":
            x = x + dt * v
        elif solver == "heun":
            x_pred = x + dt * v
            t_next = jnp.full((batch_size, 1, 1), t_val + dt, dtype=jnp.float32)
            x_cat_next = jnp.concatenate([x_pred, cond], axis=-1)
            v_next = model(x_cat_next, t_next)
            x = x + 0.5 * dt * (v + v_next)
        else:
            x = x + dt * v

    return x


def bits_per_symbol(modulation: str) -> int:
    """Return number of bits per symbol for a given modulation order."""
    mapping = {
        "qpsk": 2,
        "8psk": 3,
        "16qam": 4,
        "64qam": 6,
        "16apsk": 4,
        "32apsk": 5,
    }
    return mapping.get(modulation.lower(), 2)


def run_benchmark(
    stage1_model: nnx.Module | None = None,
    stage2_model: nnx.Module | None = None,
    config: BenchmarkConfig | None = None,
    logger: ExperimentLogger | None = None,
) -> dict[str, Any]:
    """Run comprehensive Tier-2 benchmark across validation datasets and log everything to Aim ML.

    Args:
        stage1_model: Optional trained parameter estimator.
        stage2_model: Optional trained Flow Matching denoiser.
        config: Optional benchmark configuration.
        logger: Optional active Aim ExperimentLogger. If None, one will be created.

    Returns:
        Structured dictionary of evaluation results and curves.
    """
    if config is None:
        config = BenchmarkConfig()

    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    bin_edges = np.array(config.snr_bins, dtype=np.float32)
    taps_default = jnp.array([1.0], dtype=jnp.complex64)

    # Initialize Aim ML Logger if not provided
    close_logger_at_end = False
    if logger is None:
        logger = ExperimentLogger(
            log_dir=config.log_dir,
            experiment_name=config.experiment_name,
            aim_repo=config.aim_repo,
        )
        close_logger_at_end = True

    logger.log_params(asdict(config))

    results: dict[str, Any] = {
        "config": {
            "ode_steps": config.ode_steps,
            "ode_solver": config.ode_solver,
            "snr_bins": config.snr_bins,
        },
        "modulations": {},
    }

    val_dir = Path(config.val_dir)

    for mod in config.modulations:
        nc_file = val_dir / f"val_sobol_{mod}_32k.nc"
        if not nc_file.exists():
            print(f"Skipping {mod}: {nc_file} not found.")
            continue

        print(f"\nEvaluating Modulation: {mod.upper()} ...")
        val_data = load_validation_bursts(nc_file, max_bursts=config.max_bursts_per_mod)
        tx_all = val_data["tx"]
        rx_full_all = val_data["rx_full"]
        labels_all = val_data["labels"]
        params_all = val_data["params"]
        constellation = jnp.array(val_data["constellation"])
        num_bits = bits_per_symbol(mod)
        num_bursts = len(tx_all)

        burst_evm_list = []
        burst_ser_list = []
        burst_ber_list = []
        snr_list = []
        latencies_us = []
        all_pred_theta = []
        all_rx_recovered = []

        total_infer_start = time.perf_counter()

        for i in range(0, num_bursts, config.batch_size):
            batch_tx = jnp.array(tx_all[i : i + config.batch_size])
            batch_rx = jnp.array(rx_full_all[i : i + config.batch_size])
            batch_labels = jnp.array(labels_all[i : i + config.batch_size])
            batch_params = jnp.array(params_all[i : i + config.batch_size])
            batch_snr = np.array(batch_params[:, 0])

            start_t = time.perf_counter()

            # 1. Deterministic inversion: via Stage 1 model or ground-truth params
            if stage1_model is not None:
                x_in = jax.vmap(radio_idp.extract_features)(batch_rx)
                out = stage1_model(x_in)
                if isinstance(out, tuple):
                    pred_u, pred_taps = out
                else:
                    pred_u = out
                    pred_taps = jnp.broadcast_to(
                        jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64), (len(batch_rx), 3)
                    )
                theta_est = LOWER_BOUNDS + pred_u * (UPPER_BOUNDS - LOWER_BOUNDS)
                all_pred_theta.append(np.array(theta_est))
                # Pass the actual estimated complex channel tap vector into the equalizer
                rx_cleaned = jax.vmap(invert_burst, in_axes=(0, 0, 0))(
                    batch_rx, theta_est, pred_taps
                )
            else:
                batch_indices = np.arange(i, i + len(batch_rx))
                batch_taps = radio_idp.compute_validation_taps(batch_indices, batch_params)
                rx_cleaned = jax.vmap(invert_burst, in_axes=(0, 0, 0))(
                    batch_rx, batch_params, batch_taps
                )
                all_pred_theta.append(np.array(batch_params))

            # Apply DD-PLL / Costas loop post-inversion to eliminate residual CFO spinning
            rx_cleaned = jax.vmap(radio_idp.dd_pll_carrier_tracking, in_axes=(0, None))(
                rx_cleaned, constellation
            )

            # 2. Stage 2 flow denoising if model provided
            if stage2_model is not None:
                cond = complex_to_real_channels(rx_cleaned)
                denoised_channels = solve_ode(
                    stage2_model,
                    cond,
                    num_steps=config.ode_steps,
                    solver=config.ode_solver,
                )
                rx_recovered = real_channels_to_complex(denoised_channels)
            else:
                rx_recovered = rx_cleaned

            end_t = time.perf_counter()
            batch_latency_us = ((end_t - start_t) / len(batch_tx)) * 1e6
            latencies_us.append(batch_latency_us)
            all_rx_recovered.append(np.array(rx_recovered))

            # Demap batch symbols
            pred_labels_batch = np.array(
                jax.vmap(demap_symbols, in_axes=(0, None))(rx_recovered, constellation)
            )

            # Compute burst-level metrics
            for b in range(len(batch_tx)):
                tx_b = batch_tx[b]
                rx_b = rx_recovered[b]
                lbl_b = batch_labels[b]
                pred_lbl_b = pred_labels_batch[b]

                evm_db = float(compute_evm_db(tx_b, rx_b))
                ser = float(compute_ser(lbl_b, pred_lbl_b))
                ber = float(compute_ber(lbl_b, pred_lbl_b, num_bits=num_bits))

                burst_evm_list.append(evm_db)
                burst_ser_list.append(ser)
                burst_ber_list.append(ber)
                snr_list.append(float(batch_snr[b]))

        total_infer_end = time.perf_counter()
        total_latency_s = total_infer_end - total_infer_start

        burst_evm_arr = np.array(burst_evm_list)
        burst_ser_arr = np.array(burst_ser_list)
        burst_ber_arr = np.array(burst_ber_list)
        snr_arr = np.array(snr_list)
        all_pred_theta_arr = np.concatenate(all_pred_theta, axis=0)
        all_rx_rec_arr = np.concatenate(all_rx_recovered, axis=0)
        params_eval = params_all[: len(all_pred_theta_arr)]

        # Tier 1: Parameter Estimation Metrics (if Stage 1 evaluated)
        param_metrics = compute_param_metrics_dict(
            theta_true=params_eval,
            theta_pred=all_pred_theta_arr,
            param_names=PARAM_NAMES,
            lower_bounds=LOWER_BOUNDS,
            upper_bounds=UPPER_BOUNDS,
        )

        diff_norm = (all_pred_theta_arr - params_eval) / np.maximum(
            np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS), 1e-12
        )
        burst_nrmse_arr = np.sqrt(np.mean(diff_norm**2, axis=-1))

        # Tier 2: Physical Signal Restoration
        cfo_err = all_pred_theta_arr[:, 1] - params_eval[:, 1]
        phase_metrics = compute_phase_drift_and_variance(
            tx_all[: len(all_rx_rec_arr)], all_rx_rec_arr, cfo_err
        )
        thd_metrics = compute_thd_compression(tx_all[: len(all_rx_rec_arr)], all_rx_rec_arr)

        # Tier 3: Communications & Demodulation
        labels_eval = labels_all[: len(all_rx_rec_arr)]
        all_pred_labels = np.array(
            jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(all_rx_rec_arr), constellation)
        )
        bler = compute_bler(labels_eval, all_pred_labels)
        slicing_metrics = compute_slicing_distances(all_rx_rec_arr, constellation)
        overall_ber = float(np.mean(burst_ber_arr))
        gmi = compute_gmi(overall_ber, num_bits=num_bits)

        # Tier 4: SNR-Stratified Breakdown & Binning
        stratified = compute_snr_stratified_metrics(
            snrs=snr_arr,
            nrmse_per_burst=burst_nrmse_arr,
            evm_db_per_burst=burst_evm_arr,
            ber_per_burst=burst_ber_arr,
        )

        binned_evm = compute_binned_metrics(snr_arr, burst_evm_arr, bin_edges)
        binned_ser = compute_binned_metrics(snr_arr, burst_ser_arr, bin_edges)
        binned_ber = compute_binned_metrics(snr_arr, burst_ber_arr, bin_edges)

        # Tier 5: Computational Profile
        active_model = stage1_model if stage1_model is not None else stage2_model
        profile_metrics = compute_computational_profile(
            model=active_model,
            latency_s=total_latency_s,
            burst_len=1024,
            batch_size=num_bursts,
        )

        overall_evm_db = float(np.mean(burst_evm_arr))
        overall_ser = float(np.mean(burst_ser_arr))

        mod_summary = {
            "snr_centers": binned_ber["snr_centers"].tolist(),
            "ber_mean": binned_ber["metric_mean"].tolist(),
            "ser_mean": binned_ser["metric_mean"].tolist(),
            "evm_db_mean": binned_evm["metric_mean"].tolist(),
            "mean_latency_us": float(np.mean(latencies_us)),
            "overall_ber": overall_ber,
            "overall_ser": overall_ser,
            "overall_bler": bler,
            "overall_evm_db": overall_evm_db,
            "overall_sinr_db": float(-overall_evm_db),
            "gmi_bits_per_symbol": gmi,
        }
        results["modulations"][mod] = mod_summary

        # Log complete scalar metrics dictionary for this modulation to AIM ML
        mod_aim_metrics = {
            "overall_ber": overall_ber,
            "overall_ser": overall_ser,
            "overall_bler": bler,
            "overall_evm_db": overall_evm_db,
            "overall_sinr_db": float(-overall_evm_db),
            "gmi": gmi,
            "latency_us": float(np.mean(latencies_us)),
        }
        mod_aim_metrics.update(param_metrics)
        mod_aim_metrics.update(phase_metrics)
        mod_aim_metrics.update(thd_metrics)
        mod_aim_metrics.update(slicing_metrics)
        mod_aim_metrics.update(profile_metrics)
        for reg, r_val in stratified.items():
            for k, v in r_val.items():
                if not np.isnan(v):
                    mod_aim_metrics[f"{reg}_{k}"] = float(v)

        logger.log_metrics(0, mod_aim_metrics, prefix=f"benchmark/{mod}")

        # Generate and Log Figures to AIM ML for this modulation
        fig_const = generate_constellation_figure(
            tx=tx_all[0],
            rx_raw=rx_full_all[0],
            rx_hat=all_rx_rec_arr[0],
            constellation=constellation,
            title_suffix=f"({mod.upper()})",
        )
        logger.log_figure(f"constellation_{mod}", fig_const, step=0, prefix=f"benchmark/{mod}")
        if hasattr(fig_const, "savefig"):
            plt.close(fig_const)

        if stage1_model is not None:
            fig_gain = generate_nrmse_gain_figure(PARAM_NAMES, param_metrics, param_metrics)
            logger.log_figure(f"nrmse_gain_{mod}", fig_gain, step=0, prefix=f"benchmark/{mod}")
            if hasattr(fig_gain, "savefig"):
                plt.close(fig_gain)

            fig_bv = generate_bias_variance_figure(PARAM_NAMES, param_metrics, param_metrics)
            logger.log_figure(f"bias_var_{mod}", fig_bv, step=0, prefix=f"benchmark/{mod}")
            if hasattr(fig_bv, "savefig"):
                plt.close(fig_bv)

        fig_snr = generate_snr_breakdown_figure(stratified)
        logger.log_figure(f"snr_breakdown_{mod}", fig_snr, step=0, prefix=f"benchmark/{mod}")
        if hasattr(fig_snr, "savefig"):
            plt.close(fig_snr)

    # Generate, Save, and Log publication-grade Waterfall & EVM curves across all modulations
    fig_waterfall, fig_evm, fig_summary = plot_benchmark_curves(results, output_path)
    if fig_waterfall is not None:
        logger.log_figure("waterfall_ber_vs_snr", fig_waterfall, step=0, prefix="benchmark")
        plt.close(fig_waterfall)
    if fig_evm is not None:
        logger.log_figure("evm_vs_snr", fig_evm, step=0, prefix="benchmark")
        plt.close(fig_evm)
    if fig_summary is not None:
        logger.log_figure("multi_mod_summary", fig_summary, step=0, prefix="benchmark")
        plt.close(fig_summary)

    # Save summary JSON file
    results_file = output_path / "benchmark_summary.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.flush()
    if close_logger_at_end:
        logger.close()

    return results


def plot_benchmark_curves(
    results: dict[str, Any],
    output_path: Path,
) -> tuple[
    matplotlib.figure.Figure | None,
    matplotlib.figure.Figure | None,
    matplotlib.figure.Figure | None,
]:
    """Generate publication-ready waterfall BER vs SNR and EVM vs SNR plots with AWGN theoretical bounds."""
    modulations = results.get("modulations", {})
    if not modulations:
        return None, None, None

    # Colors palette for dark UI
    colors_map = {
        "qpsk": "#38BDF8",
        "8psk": "#A78BFA",
        "16qam": "#4ADE80",
        "64qam": "#F59E0B",
        "16apsk": "#F472B6",
        "32apsk": "#FB923C",
    }

    # 1. BER vs SNR Waterfall Figure
    fig_ber, ax_ber = plt.subplots(figsize=(9, 6.5), facecolor="#0B0F19")
    ax_ber.set_facecolor("#111827")
    ax_ber.tick_params(colors="#9CA3AF")
    for spine in ax_ber.spines.values():
        spine.set_color("#374151")
    ax_ber.grid(True, which="both", color="#1F2937", linestyle="--", alpha=0.6)

    # Overlay Theoretical AWGN Reference Bounds
    snr_grid = np.linspace(-5.0, 30.0, 150)
    snr_lin = 10.0 ** (snr_grid / 10.0)

    # Theoretical AWGN QPSK & 16-QAM
    ber_qpsk_theory = 0.5 * erfc(np.sqrt(snr_lin))
    ber_16qam_theory = 3.0 / 8.0 * erfc(np.sqrt(0.2 * snr_lin))
    ax_ber.semilogy(
        snr_grid,
        ber_qpsk_theory,
        color="#64748B",
        linestyle=":",
        linewidth=1.8,
        label="Theory QPSK (AWGN)",
    )
    ax_ber.semilogy(
        snr_grid,
        ber_16qam_theory,
        color="#94A3B8",
        linestyle="--",
        linewidth=1.8,
        label="Theory 16-QAM (AWGN)",
    )

    for mod, data in modulations.items():
        snrs = data["snr_centers"]
        bers = data["ber_mean"]
        color = colors_map.get(mod, "#38BDF8")
        valid = [(s, b) for s, b in zip(snrs, bers, strict=False) if not np.isnan(b) and b > 0]
        if valid:
            x_vals, y_vals = zip(*valid, strict=False)
            ax_ber.semilogy(
                x_vals,
                y_vals,
                marker="o",
                markersize=6,
                linewidth=2.0,
                color=color,
                label=f"Radio-IDP ({mod.upper()})",
            )

    ax_ber.set_title(
        "Tier-2 Demodulation Waterfall: Bit Error Rate (BER) vs. SNR",
        color="#F9FAFB",
        fontsize=12,
        fontweight="bold",
    )
    ax_ber.set_xlabel("Signal-to-Noise Ratio (SNR dB)", color="#D1D5DB", fontsize=11)
    ax_ber.set_ylabel("Bit Error Rate (BER)", color="#D1D5DB", fontsize=11)
    ax_ber.set_ylim(1e-5, 1.0)
    ax_ber.legend(
        facecolor="#1F2937", edgecolor="none", labelcolor="#D1D5DB", fontsize=9, loc="lower left"
    )
    fig_ber.tight_layout()
    fig_ber.savefig(output_path / "waterfall_ber_vs_snr.png", dpi=250)

    # 2. EVM vs SNR Figure
    fig_evm, ax_evm = plt.subplots(figsize=(9, 6.5), facecolor="#0B0F19")
    ax_evm.set_facecolor("#111827")
    ax_evm.tick_params(colors="#9CA3AF")
    for spine in ax_evm.spines.values():
        spine.set_color("#374151")
    ax_evm.grid(True, color="#1F2937", linestyle="--", alpha=0.6)

    for mod, data in modulations.items():
        snrs = data["snr_centers"]
        evms = data["evm_db_mean"]
        color = colors_map.get(mod, "#38BDF8")
        valid = [(s, e) for s, e in zip(snrs, evms, strict=False) if not np.isnan(e)]
        if valid:
            x_vals, y_vals = zip(*valid, strict=False)
            ax_evm.plot(
                x_vals,
                y_vals,
                marker="s",
                markersize=6,
                linewidth=2.0,
                color=color,
                label=mod.upper(),
            )

    ax_evm.set_title(
        "Physical Waveform Restoration: EVM (dB) vs. SNR",
        color="#F9FAFB",
        fontsize=12,
        fontweight="bold",
    )
    ax_evm.set_xlabel("Signal-to-Noise Ratio (SNR dB)", color="#D1D5DB", fontsize=11)
    ax_evm.set_ylabel("Error Vector Magnitude EVM (dB)", color="#D1D5DB", fontsize=11)
    ax_evm.legend(facecolor="#1F2937", edgecolor="none", labelcolor="#D1D5DB", fontsize=10)
    fig_evm.tight_layout()
    fig_evm.savefig(output_path / "evm_vs_snr.png", dpi=250)

    # 3. Multi-Modulation Summary Comparison Bar Chart
    fig_sum, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0B0F19")
    for ax in (ax_s1, ax_s2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#9CA3AF")
        for spine in ax.spines.values():
            spine.set_color("#374151")
        ax.grid(True, color="#1F2937", linestyle="--", alpha=0.6)

    mod_keys = list(modulations.keys())
    overall_bers = [modulations[m]["overall_ber"] for m in mod_keys]
    overall_evms = [modulations[m]["overall_evm_db"] for m in mod_keys]
    bar_colors = [colors_map.get(m, "#38BDF8") for m in mod_keys]

    ax_s1.bar(mod_keys, overall_bers, color=bar_colors, width=0.5, alpha=0.85)
    ax_s1.set_title(
        "Overall Mean Bit Error Rate (BER)", color="#F9FAFB", fontsize=11, fontweight="bold"
    )
    ax_s1.set_ylabel("BER", color="#D1D5DB")
    ax_s1.set_yscale("log")

    ax_s2.bar(mod_keys, overall_evms, color=bar_colors, width=0.5, alpha=0.85)
    ax_s2.set_title("Overall Mean EVM (dB)", color="#F9FAFB", fontsize=11, fontweight="bold")
    ax_s2.set_ylabel("EVM (dB)", color="#D1D5DB")

    fig_sum.suptitle(
        "Multi-Modulation Cross-Comparison Overview", color="#F9FAFB", fontsize=13, y=1.02
    )
    fig_sum.tight_layout()
    fig_sum.savefig(output_path / "multi_mod_summary.png", dpi=250)

    return fig_ber, fig_evm, fig_sum


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-2 Waterfall Benchmark Evaluation")
    parser.add_argument("--val-dir", type=str, default="data/validation")
    parser.add_argument("--output-dir", type=str, default="benchmark_results")
    parser.add_argument("--ode-steps", type=int, default=5)
    parser.add_argument("--ode-solver", type=str, default="euler", choices=["euler", "heun"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-bursts", type=int, default=4096)
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--exp-name", type=str, default="benchmark_tier2")
    args = parser.parse_args()

    config = BenchmarkConfig(
        val_dir=args.val_dir,
        output_dir=args.output_dir,
        ode_steps=args.ode_steps,
        ode_solver=args.ode_solver,
        batch_size=args.batch_size,
        max_bursts_per_mod=args.max_bursts,
        log_dir=args.log_dir,
        experiment_name=args.exp_name,
    )

    print(f"Running benchmark with baseline physics inversion on {config.val_dir}...")
    run_benchmark(config=config)
    print(f"Benchmark finished! Results saved to {args.output_dir}/ and logged to Aim ML.")


if __name__ == "__main__":
    main()
