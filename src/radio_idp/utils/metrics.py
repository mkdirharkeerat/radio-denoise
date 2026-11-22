"""Metrics and evaluation utilities for radio-IDP.

Spans three evaluation tiers:
1. Parameter-Level Metrics (Stage 1 Estimator Accuracy, NRMSE, Gain vs Guessing, CRLB Tightness, Bias/Variance)
2. Signal Restoration & Waveform Distortion (EVM, SINR, Phase Drift Variance, Spectral Flatness, Non-Linear Compression)
3. Digital Communications & Demodulation (BER/SER Waterfall, BLER/FER, Constellation Slicing Distance, GMI)
Plus SNR-stratified breakdowns, computational profiles, and Aim figure generators.
"""

from functools import partial
from typing import Any

import matplotlib

matplotlib.use("Agg")
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from radio_idp.modulation import demap_symbols

# Theoretical uniform guessing baseline standard deviation on [0, 1] interval: 1 / sqrt(12)
SIGMA_GUESS: float = 1.0 / np.sqrt(12.0)  # ~0.2886751346


# ---------------------------------------------------------------------------
# Tier 1: Parameter Estimation Accuracy Metrics
# ---------------------------------------------------------------------------


@jax.jit
def compute_param_mse(theta_true: jax.Array, theta_pred: jax.Array) -> jax.Array:
    """Compute mean squared error per parameter column of shape (P,)."""
    return jnp.mean((theta_true - theta_pred) ** 2, axis=0)


@jax.jit
def compute_param_rmse(theta_true: jax.Array, theta_pred: jax.Array) -> jax.Array:
    """Compute root mean squared error per parameter column of shape (P,)."""
    return jnp.sqrt(compute_param_mse(theta_true, theta_pred))


@jax.jit
def compute_param_nrmse(
    theta_true: jax.Array,
    theta_pred: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> jax.Array:
    """Compute Normalized Root Mean Squared Error (NRMSE) per parameter.

    Normalized by each parameter's operational range: RMSE / (upper - lower).
    """
    rmse = compute_param_rmse(theta_true, theta_pred)
    param_range = jnp.maximum(upper_bounds - lower_bounds, 1e-12)
    return rmse / param_range


def compute_relative_gain(nrmse: np.ndarray | float) -> np.ndarray | float:
    """Compute relative error reduction gain vs uniform random guessing bound.

    Formula: Gain = 1 - NRMSE / sigma_guess, where sigma_guess = 1 / sqrt(12) ~ 0.2887.
    Gain = 1.0 represents perfect estimation; Gain = 0.0 represents guessing performance.
    """
    return 1.0 - (nrmse / SIGMA_GUESS)


def compute_crlb_cfo(
    snr_db: np.ndarray | float,
    burst_len: int = 1024,
) -> np.ndarray | float:
    """Compute theoretical Cramér-Rao Lower Bound (CRLB) for normalized CFO under AWGN.

    Formula: CRLB(nu) = 6 / ((2 * pi)^2 * SNR_linear * L * (L^2 - 1)).
    """
    snr_linear = np.maximum(10.0 ** (np.asarray(snr_db) / 10.0), 1e-6)
    l_val = float(burst_len)
    denom = (2.0 * np.pi) ** 2 * snr_linear * l_val * (l_val**2 - 1.0)
    return 6.0 / denom


def compute_residual_bias_variance(
    theta_true: np.ndarray,
    theta_pred: np.ndarray,
    param_names: list[str],
) -> dict[str, float]:
    """Break down estimation errors into systemic bias E[theta_hat - theta] and variance Var(theta_hat)."""
    residuals = theta_pred - theta_true  # (N, P)
    biases = np.mean(residuals, axis=0)
    variances = np.var(residuals, axis=0)

    metrics: dict[str, float] = {}
    for i, name in enumerate(param_names):
        metrics[f"bias/{name}"] = float(biases[i])
        metrics[f"var/{name}"] = float(variances[i])

    metrics["bias/mean_abs"] = float(np.mean(np.abs(biases)))
    metrics["var/mean"] = float(np.mean(variances))
    return metrics


def compute_param_metrics_dict(
    theta_true: np.ndarray | jax.Array,
    theta_pred: np.ndarray | jax.Array,
    param_names: list[str],
    lower_bounds: np.ndarray | jax.Array | None = None,
    upper_bounds: np.ndarray | jax.Array | None = None,
) -> dict[str, float]:
    """Compute per-parameter RMSE, NRMSE, Gain vs Guessing, Bias, and Variance."""
    theta_true_np = np.asarray(theta_true)
    theta_pred_np = np.asarray(theta_pred)

    rmse = np.array(compute_param_rmse(jnp.array(theta_true_np), jnp.array(theta_pred_np)))
    metrics: dict[str, float] = {}

    for i, name in enumerate(param_names):
        metrics[f"rmse/{name}"] = float(rmse[i])
    metrics["rmse/mean"] = float(np.mean(rmse))

    if lower_bounds is not None and upper_bounds is not None:
        nrmse = np.array(
            compute_param_nrmse(
                jnp.array(theta_true_np),
                jnp.array(theta_pred_np),
                jnp.array(lower_bounds),
                jnp.array(upper_bounds),
            )
        )
        for i, name in enumerate(param_names):
            metrics[f"nrmse/{name}"] = float(nrmse[i])
            metrics[f"gain/{name}"] = float(compute_relative_gain(nrmse[i]))

        metrics["nrmse/mean"] = float(np.mean(nrmse))
        metrics["gain/mean"] = float(compute_relative_gain(metrics["nrmse/mean"]))

    bias_var = compute_residual_bias_variance(theta_true_np, theta_pred_np, param_names)
    metrics.update(bias_var)

    # Compute CRLB tightness for CFO (param index 1)
    if "cfo_norm" in param_names and "snr_db" in param_names:
        cfo_idx = param_names.index("cfo_norm")
        snr_idx = param_names.index("snr_db")
        mean_snr = float(np.mean(theta_true_np[:, snr_idx]))
        crlb_cfo = float(compute_crlb_cfo(mean_snr, burst_len=1024))
        obs_var_cfo = float(np.var(theta_pred_np[:, cfo_idx] - theta_true_np[:, cfo_idx]))
        metrics["crlb/cfo_theoretical_var"] = crlb_cfo
        metrics["crlb/cfo_tightness_ratio"] = obs_var_cfo / max(crlb_cfo, 1e-15)

    return metrics


# ---------------------------------------------------------------------------
# Tier 2: Physical Signal Restoration & Waveform Distortion Metrics
# ---------------------------------------------------------------------------


@jax.jit
def compute_evm(tx: jax.Array, rx_hat: jax.Array) -> jax.Array:
    """Compute linear Error Vector Magnitude (EVM)."""
    err_power = jnp.mean(jnp.abs(tx - rx_hat) ** 2)
    ref_power = jnp.mean(jnp.abs(tx) ** 2)
    return jnp.sqrt(err_power / jnp.maximum(ref_power, 1e-12))


@jax.jit
def compute_evm_percent(tx: jax.Array, rx_hat: jax.Array) -> jax.Array:
    """Compute EVM in percentage (%)."""
    return compute_evm(tx, rx_hat) * 100.0


@jax.jit
def compute_evm_db(tx: jax.Array, rx_hat: jax.Array) -> jax.Array:
    """Compute EVM in decibels (dB)."""
    err_power = jnp.mean(jnp.abs(tx - rx_hat) ** 2)
    ref_power = jnp.mean(jnp.abs(tx) ** 2)
    ratio = jnp.maximum(err_power / jnp.maximum(ref_power, 1e-12), 1e-12)
    return 10.0 * jnp.log10(ratio)


def compute_sinr_db(evm_db: float | np.ndarray) -> float | np.ndarray:
    """Compute effective post-inversion SINR in dB: SINR_dB = -EVM_dB."""
    return -np.asarray(evm_db)


def compute_phase_drift_and_variance(
    tx: np.ndarray,
    rx_hat: np.ndarray,
    cfo_err: np.ndarray | float,
    burst_len: int = 1024,
) -> dict[str, float]:
    """Compute residual frequency drift accumulation and Wiener sample-to-sample phase error variance.

    Args:
        tx: Complex transmitted clean bursts (N, L) or (L,).
        rx_hat: Inverted complex recovered bursts (N, L) or (L,).
        cfo_err: Estimated minus true normalized CFO.
        burst_len: Burst length L.

    Returns:
        Dictionary with residual phase slope and phase variance.
    """
    tx_arr = np.asarray(tx)
    rx_arr = np.asarray(rx_hat)
    if tx_arr.ndim == 1:
        tx_arr = tx_arr[None, :]
        rx_arr = rx_arr[None, :]

    # Product with conjugate extracts phase difference
    prod = rx_arr * np.conj(tx_arr)
    phase_errors = np.unwrap(np.angle(prod), axis=-1)  # (N, L)
    delta_phi = np.diff(phase_errors, axis=-1)  # (N, L-1)

    cfo_err_arr = np.abs(np.asarray(cfo_err))
    accumulated_phase_slope = float(np.mean(2.0 * np.pi * cfo_err_arr * burst_len))

    return {
        "phase/sample_to_sample_variance": float(np.mean(np.var(delta_phi, axis=-1))),
        "phase/accumulated_burst_slope_rad": accumulated_phase_slope,
    }


def compute_thd_compression(
    tx: np.ndarray,
    rx_hat: np.ndarray,
) -> dict[str, float]:
    """Quantify residual non-linear Rapp compression artifacts by comparing outer vs inner symbol error."""
    tx_flat = np.asarray(tx).ravel()
    rx_flat = np.asarray(rx_hat).ravel()
    amp_tx = np.abs(tx_flat)
    median_amp = float(np.median(amp_tx))

    outer_mask = amp_tx > median_amp
    inner_mask = amp_tx <= median_amp

    err_outer = (
        np.mean(np.abs(tx_flat[outer_mask] - rx_flat[outer_mask]) ** 2)
        if np.any(outer_mask)
        else 0.0
    )
    err_inner = (
        np.mean(np.abs(tx_flat[inner_mask] - rx_flat[inner_mask]) ** 2)
        if np.any(inner_mask)
        else 1e-12
    )

    compression_ratio = float(err_outer / max(err_inner, 1e-12))
    return {
        "thd/outer_inner_error_ratio": compression_ratio,
        "thd/outer_error_power": float(err_outer),
        "thd/inner_error_power": float(err_inner),
    }


# ---------------------------------------------------------------------------
# Tier 3: Digital Communications & Demodulation Metrics
# ---------------------------------------------------------------------------


@jax.jit
def compute_ser(labels: jax.Array, pred_labels: jax.Array) -> jax.Array:
    """Compute Symbol Error Rate (SER)."""
    return jnp.mean(labels != pred_labels)


@jax.jit
def demap_and_compute_ser(
    rx_hat: jax.Array,
    labels: jax.Array,
    constellation: jax.Array,
) -> jax.Array:
    """Demap recovered symbols and compute Symbol Error Rate (SER)."""
    pred_labels = demap_symbols(rx_hat, constellation)
    return compute_ser(labels, pred_labels)


@partial(jax.jit, static_argnames=("num_bits",))
def labels_to_bits(labels: jax.Array, num_bits: int) -> jax.Array:
    """Convert integer symbol indices to bit vectors."""
    bit_shifts = jnp.arange(num_bits - 1, -1, -1, dtype=jnp.int32)
    return (labels[..., None] >> bit_shifts) & 1


@partial(jax.jit, static_argnames=("num_bits",))
def compute_ber(
    labels: jax.Array,
    pred_labels: jax.Array,
    num_bits: int,
) -> jax.Array:
    """Compute Bit Error Rate (BER) between ground-truth and predicted labels."""
    true_bits = labels_to_bits(labels, num_bits=num_bits)
    pred_bits = labels_to_bits(pred_labels, num_bits=num_bits)
    return jnp.mean(true_bits != pred_bits)


@partial(jax.jit, static_argnames=("num_bits",))
def demap_and_compute_ber(
    rx_hat: jax.Array,
    labels: jax.Array,
    constellation: jax.Array,
    num_bits: int,
) -> jax.Array:
    """Demap symbols and compute Bit Error Rate (BER)."""
    pred_labels = demap_symbols(rx_hat, constellation)
    return compute_ber(labels, pred_labels, num_bits=num_bits)


def compute_bler(labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """Compute Frame / Block Error Rate (FER / BLER): fraction of bursts with >= 1 error."""
    labels_arr = np.asarray(labels)
    pred_arr = np.asarray(pred_labels)
    burst_errors = np.any(labels_arr != pred_arr, axis=-1)
    return float(np.mean(burst_errors))


def compute_slicing_distances(
    rx_hat: np.ndarray,
    constellation: np.ndarray,
) -> dict[str, float]:
    """Compute Euclidean distances from recovered samples to nearest constellation lattice points."""
    rx_flat = np.asarray(rx_hat).ravel()
    const_arr = np.asarray(constellation)
    # Compute minimum distance to any constellation point
    diffs = np.abs(rx_flat[:, None] - const_arr[None, :])
    min_dists = np.min(diffs, axis=-1)

    return {
        "slicing/mean_distance": float(np.mean(min_dists)),
        "slicing/p50_distance": float(np.percentile(min_dists, 50)),
        "slicing/p90_distance": float(np.percentile(min_dists, 90)),
        "slicing/p99_distance": float(np.percentile(min_dists, 99)),
    }


def compute_gmi(ber: float, num_bits: int) -> float:
    """Approximate Generalized Mutual Information (GMI) / achievable throughput (bits/symbol).

    Uses binary entropy h2(p) = -p*log2(p) - (1-p)*log2(1-p).
    """
    p = np.clip(ber, 1e-12, 1.0 - 1e-12)
    h2 = -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)
    return float(max(0.0, num_bits * (1.0 - h2)))


# ---------------------------------------------------------------------------
# Tier 4: SNR-Stratified Breakdown Analysis
# ---------------------------------------------------------------------------


def compute_snr_stratified_metrics(
    snrs: np.ndarray,
    nrmse_per_burst: np.ndarray,
    evm_db_per_burst: np.ndarray,
    ber_per_burst: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Stratify NRMSE, EVM, and BER into Low (<=5 dB), Mid (5-15 dB), and High (>15 dB) SNR regimes."""
    snr_arr = np.asarray(snrs)
    regimes = {
        "low_snr": (snr_arr <= 5.0),
        "mid_snr": (snr_arr > 5.0) & (snr_arr <= 15.0),
        "high_snr": (snr_arr > 15.0),
    }

    results: dict[str, dict[str, float]] = {}
    for name, mask in regimes.items():
        if np.any(mask):
            results[name] = {
                "nrmse_mean": float(np.mean(nrmse_per_burst[mask])),
                "evm_db_mean": float(np.mean(evm_db_per_burst[mask])),
                "ber_mean": float(np.mean(ber_per_burst[mask])),
                "sinr_db_mean": float(-np.mean(evm_db_per_burst[mask])),
                "count": int(np.sum(mask)),
            }
        else:
            results[name] = {
                "nrmse_mean": float("nan"),
                "evm_db_mean": float("nan"),
                "ber_mean": float("nan"),
                "sinr_db_mean": float("nan"),
                "count": 0,
            }
    return results


def compute_binned_metrics(
    snr_values: np.ndarray,
    metric_values: np.ndarray,
    bin_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Bin metric values across SNR ranges."""
    bin_indices = np.digitize(snr_values, bin_edges) - 1
    num_bins = len(bin_edges) - 1

    snr_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    metric_mean = np.zeros(num_bins, dtype=np.float32)
    counts = np.zeros(num_bins, dtype=np.int32)

    for b in range(num_bins):
        mask = bin_indices == b
        counts[b] = np.sum(mask)
        if counts[b] > 0:
            metric_mean[b] = float(np.mean(metric_values[mask]))
        else:
            metric_mean[b] = np.nan

    return {
        "snr_centers": snr_centers,
        "metric_mean": metric_mean,
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Tier 5: Computational & Deployment Profiles
# ---------------------------------------------------------------------------


def compute_computational_profile(
    model: Any,
    latency_s: float,
    burst_len: int = 1024,
    batch_size: int = 16,
) -> dict[str, float]:
    """Calculate inference throughput, parameter count, and complexity metrics."""
    # Count parameters
    param_count = 0
    try:
        from flax import nnx

        state = nnx.state(model, nnx.Param)
        param_count = sum(p.size for p in jax.tree.leaves(state))
    except Exception:
        try:
            param_count = sum(p.size for p in jax.tree.leaves(model))
        except Exception:
            param_count = 0

    model_size_mb = (param_count * 4) / (1024 * 1024)  # float32 = 4 bytes
    bursts_per_sec = batch_size / max(latency_s, 1e-9)
    msym_per_sec = (bursts_per_sec * burst_len) / 1e6
    latency_us_per_burst = (latency_s / batch_size) * 1e6

    # Estimate MACs for Transformer (Rough: 2 * L * d_model^2 * num_layers)
    d_model = getattr(model, "d_model", 64)
    num_layers = getattr(model, "num_layers", 4)
    macs_per_burst = 4 * burst_len * (d_model**2) * num_layers
    macs_per_symbol = macs_per_burst / burst_len

    return {
        "profile/param_count": float(param_count),
        "profile/model_size_mb": float(model_size_mb),
        "profile/latency_us_per_burst": float(latency_us_per_burst),
        "profile/throughput_msym_s": float(msym_per_sec),
        "profile/estimated_macs_per_symbol": float(macs_per_symbol),
    }


# ---------------------------------------------------------------------------
# Light-Themed Single-Plot Plotly Visualizers for Aim ML
# ---------------------------------------------------------------------------


def generate_constellation_figure(
    rx_hat: np.ndarray,
    constellation: np.ndarray,
    tx: np.ndarray | None = None,
    rx_raw: np.ndarray | None = None,
    title_suffix: str = "",
    max_points: int = 2048,
) -> go.Figure:
    """Generate a single-plot constellation recovery figure (Recovered symbols overlaid with grid)."""
    rx_hat_sub = np.asarray(rx_hat).ravel()[:max_points]
    const_arr = np.asarray(constellation)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rx_hat_sub.real,
            y=rx_hat_sub.imag,
            mode="markers",
            marker=dict(size=4),
            name="Recovered Symbols",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=const_arr.real,
            y=const_arr.imag,
            mode="markers",
            marker=dict(size=10, symbol="x"),
            name="Target Lattice Grid",
        )
    )
    fig.update_layout(
        title=f"Constellation Recovery {title_suffix}".strip(),
        xaxis_title="In-Phase (I)",
        yaxis_title="Quadrature (Q)",
        template="plotly_white",
    )
    return fig


def generate_slicing_distance_figure(
    rx_hat: np.ndarray,
    constellation: np.ndarray,
    max_points: int = 2048,
) -> go.Figure:
    """Generate a single-plot slicing distance histogram."""
    rx_hat_sub = np.asarray(rx_hat).ravel()[:max_points]
    const_arr = np.asarray(constellation)
    diffs = np.min(np.abs(rx_hat_sub[:, None] - const_arr[None, :]), axis=-1)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=diffs, nbinsx=40, name="Slicing Distances"))
    fig.update_layout(
        title="Constellation Slicing Distance Distribution",
        xaxis_title="Euclidean Distance",
        yaxis_title="Count",
        template="plotly_white",
    )
    return fig


def generate_nrmse_figure(
    param_names: list[str],
    nrmse_dict: dict[str, float],
) -> go.Figure:
    """Generate a single-plot parameter NRMSE bar chart."""
    nrmse_vals = [nrmse_dict.get(f"nrmse/{p}", 0.0) for p in param_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=param_names, y=nrmse_vals, name="NRMSE"))
    fig.add_hline(
        y=SIGMA_GUESS,
        line_dash="dash",
        annotation_text=f"Guessing Baseline ({SIGMA_GUESS:.4f})",
    )
    fig.update_layout(
        title="Parameter Estimation NRMSE",
        xaxis_title="Parameter",
        yaxis_title="NRMSE",
        template="plotly_white",
    )
    return fig


def generate_gain_figure(
    param_names: list[str],
    gain_dict: dict[str, float],
) -> go.Figure:
    """Generate a single-plot relative error reduction (%) bar chart."""
    gain_vals = [gain_dict.get(f"gain/{p}", 0.0) * 100.0 for p in param_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=param_names, y=gain_vals, name="Gain (%)"))
    fig.add_hline(y=0.0)
    fig.update_layout(
        title="Relative Error Reduction vs. Guessing Bound (%)",
        xaxis_title="Parameter",
        yaxis_title="Gain (%)",
        template="plotly_white",
    )
    return fig


def generate_nrmse_gain_figure(
    param_names: list[str],
    nrmse_dict: dict[str, float],
    gain_dict: dict[str, float],
) -> go.Figure:
    """Alias for parameter NRMSE single-plot figure."""
    return generate_nrmse_figure(param_names, nrmse_dict)


def generate_bias_variance_figure(
    param_names: list[str],
    bias_dict: dict[str, float],
    var_dict: dict[str, float],
) -> go.Figure:
    """Generate a grouped bar chart comparing systematic bias against variance."""
    biases = [bias_dict.get(f"bias/{p}", 0.0) for p in param_names]
    variances = [var_dict.get(f"var/{p}", 0.0) for p in param_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=param_names, y=biases, name="Systematic Bias E[θ̂ - θ]"))
    fig.add_trace(go.Bar(x=param_names, y=variances, name="Parameter Variance Var(θ̂)"))
    fig.add_hline(y=0.0)
    fig.update_layout(
        title="Parameter Estimation Residual Breakdown (Bias vs. Variance)",
        barmode="group",
        xaxis_title="Parameter",
        yaxis_title="Residual Value",
        template="plotly_white",
    )
    return fig


def generate_snr_breakdown_figures(
    regimes_data: dict[str, dict[str, float]],
) -> dict[str, go.Figure]:
    """Generate single-plot light-themed figures for SNR regimes."""
    labels = ["Low SNR (≤5 dB)", "Mid SNR (5–15 dB)", "High SNR (>15 dB)"]
    regime_names = ["low_snr", "mid_snr", "high_snr"]

    nrmse_vals = [regimes_data.get(r, {}).get("nrmse_mean", 0.0) for r in regime_names]
    evm_vals = [regimes_data.get(r, {}).get("evm_db_mean", 0.0) for r in regime_names]
    ber_vals = [regimes_data.get(r, {}).get("ber_mean", 0.0) for r in regime_names]

    fig_nrmse = go.Figure()
    fig_nrmse.add_trace(go.Bar(x=labels, y=nrmse_vals, name="NRMSE"))
    fig_nrmse.update_layout(
        title="Mean Parameter NRMSE across SNR Regimes",
        xaxis_title="SNR Regime",
        yaxis_title="NRMSE",
        template="plotly_white",
    )

    fig_evm = go.Figure()
    fig_evm.add_trace(go.Bar(x=labels, y=evm_vals, name="EVM (dB)"))
    fig_evm.update_layout(
        title="Mean Signal EVM (dB) across SNR Regimes",
        xaxis_title="SNR Regime",
        yaxis_title="EVM (dB)",
        template="plotly_white",
    )

    fig_ber = go.Figure()
    fig_ber.add_trace(go.Bar(x=labels, y=ber_vals, name="BER"))
    fig_ber.update_layout(
        title="Mean Bit Error Rate (BER) across SNR Regimes",
        xaxis_title="SNR Regime",
        yaxis_title="BER",
        yaxis_type="log",
        template="plotly_white",
    )

    return {
        "snr_nrmse": fig_nrmse,
        "snr_evm": fig_evm,
        "snr_ber": fig_ber,
    }


def generate_snr_breakdown_figure(
    regimes_data: dict[str, dict[str, float]],
) -> go.Figure:
    """Return single-plot NRMSE SNR breakdown figure for backwards compatibility."""
    return generate_snr_breakdown_figures(regimes_data)["snr_nrmse"]


# ---------------------------------------------------------------------------
# Tier 4: Blind Manifold & Rotation-Invariant Metrics
# ---------------------------------------------------------------------------


def compute_blind_manifold_metrics(
    rx_hat: np.ndarray,
    constellation: np.ndarray | jax.Array,
) -> dict[str, float]:
    """Compute unsupervised manifold distance to nearest constellation point without ground truth."""
    rx_flat = np.asarray(rx_hat).reshape(-1)
    const = np.asarray(constellation)
    # Shape: (|rx|, |const|)
    dists = np.abs(rx_flat[:, None] - const[None, :])
    min_dists = np.min(dists, axis=-1)
    return {
        "blind/manifold_distance_mean": float(np.mean(min_dists)),
        "blind/manifold_distance_p50": float(np.percentile(min_dists, 50)),
        "blind/manifold_distance_p90": float(np.percentile(min_dists, 90)),
        "blind/manifold_distance_p99": float(np.percentile(min_dists, 99)),
    }


def compute_rotated_demapping_metrics(
    rx_hat: np.ndarray,
    labels: np.ndarray,
    constellation: np.ndarray | jax.Array,
    num_bits: int = 4,
) -> dict[str, float]:
    """Evaluate demodulation performance across candidate 4-fold quadrant rotations.

    Resolves the 90-degree rotational symmetry inherent to blind QAM/PSK demodulation.
    """
    rx_arr = np.asarray(rx_hat)
    const_jnp = jnp.array(constellation)
    labels_jnp = jnp.array(labels)

    best_ber = 1.0
    best_ser = 1.0
    best_angle = 0.0
    candidate_angles = [0.0, 90.0, 180.0, 270.0]

    for ang in candidate_angles:
        phasor = float(np.cos(np.deg2rad(ang))) - 1j * float(np.sin(np.deg2rad(ang)))
        rx_rot = rx_arr * phasor
        pred_labels = np.array(
            jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(rx_rot), const_jnp)
        )
        cur_ser = float(compute_ser(labels_jnp, jnp.array(pred_labels)))
        cur_ber = float(compute_ber(labels_jnp, jnp.array(pred_labels), num_bits=num_bits))
        if cur_ber < best_ber:
            best_ber = cur_ber
            best_ser = cur_ser
            best_angle = ang

    return {
        "blind/demapped_ber_rotated_min": best_ber,
        "blind/demapped_ser_rotated_min": best_ser,
        "blind/best_rotation_deg": best_angle,
    }


def differential_demap(
    denoised_complex: jax.Array | np.ndarray,
    constellation: jax.Array | np.ndarray,
) -> jax.Array:
    """Hard-decision differential demapper mapping transition products to nearest constellation symbols.

    Args:
        denoised_complex: Denoised complex sequence of shape (B, L).
        constellation: Complex constellation points of shape (M,).

    Returns:
        Demapped transition labels of shape (B, L-1).
    """
    rx_arr = jnp.array(denoised_complex)
    d_seq = rx_arr[:, 1:] * jnp.conj(rx_arr[:, :-1])
    d_iq = jnp.stack([d_seq.real, d_seq.imag], axis=-1)
    const_arr = jnp.array(constellation)
    const_iq = jnp.stack([const_arr.real, const_arr.imag], axis=-1)

    diff = d_iq[:, :, None, :] - const_iq[None, None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)
    return jnp.argmin(dist_sq, axis=-1)


def compute_differential_metrics(
    rx_hat: np.ndarray,
    tx: np.ndarray,
    constellation: np.ndarray | jax.Array,
    num_bits: int = 4,
    labels: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute differential symbol transition error rate, invariant to constant phase rotations."""
    rx_arr = np.asarray(rx_hat)
    tx_arr = np.asarray(tx)

    # Successive transition products
    d_rx = rx_arr[:, 1:] * np.conj(rx_arr[:, :-1])
    d_tx = tx_arr[:, 1:] * np.conj(tx_arr[:, :-1])

    # Transition error power
    diff_err_power = float(np.mean(np.abs(d_rx - d_tx) ** 2))
    diff_ref_power = float(np.mean(np.abs(d_tx) ** 2) + 1e-12)
    diff_evm_db = 10.0 * np.log10(max(diff_err_power / diff_ref_power, 1e-12))

    # Differential phase error variance
    prod = d_rx * np.conj(d_tx)
    diff_phase_var = float(np.mean(np.var(np.angle(prod), axis=-1)))

    res = {
        "blind/diff_evm_db": diff_evm_db,
        "blind/diff_phase_variance": diff_phase_var,
    }

    if labels is not None:
        labels_arr = np.asarray(labels)
        diff_labels_true = labels_arr[:, 1:] ^ labels_arr[:, :-1]
        pred_diff = np.array(differential_demap(rx_arr, constellation))
        diff_ber = float(compute_ber(jnp.array(diff_labels_true), jnp.array(pred_diff), num_bits=num_bits))
        res["blind/diff_ber"] = diff_ber

    return res

