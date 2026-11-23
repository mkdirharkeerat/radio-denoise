"""Purely Mechanical Delay-Aligned Evaluation of PI-DBR v4.

Evaluates trained PI-DBR v4 checkpoint with per-burst integer delay shift alignment
(d in [-2, -1, 0, 1, 2], k in {0, 1, 2, 3}) and wrapped phase variance.

Zero model or training edits.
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
import jax.numpy as jnp
import numpy as np
import scipy.stats as stats
from scipy.stats import qmc
import xarray as xr

from radio_idp.channel import (
    add_adc_quantization,
    add_awgn,
    add_cfo,
    add_dac_quantization,
    add_dc_offset,
    add_hpa_rapp,
    add_iq_imbalance,
    add_multipath_fading,
    add_phase_noise,
    get_multipath_taps,
)
from radio_idp.dataset import LOWER_BOUNDS, UPPER_BOUNDS
from radio_idp.models import PIDBReceiver
from radio_idp.utils.checkpoint import ModelCheckpointManager


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Delay-Aligned Evaluation of PI-DBR v4."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/pi_dbr_qpsk/v4_cma_wlfir_phasor_6stages_20261123_135827/50000",
        help="Path to checkpoint directory or step folder.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports/phase1b_v4_diagnostics",
        help="Output directory for reports.",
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
        help="Hidden dimension of phase smoother (default: 48).",
    )
    parser.add_argument(
        "--num-taps",
        type=int,
        default=21,
        help="Number of equalizer FIR taps (default: 21 for v4).",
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
        help="Maximum integer delay search radius (default: 4).",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default="data/validation/val_sobol_qpsk_32k.nc",
        help="Validation NetCDF file.",
    )
    parser.add_argument(
        "--num-val-bursts",
        type=int,
        default=4096,
        help="Number of validation bursts to evaluate (default: 4096).",
    )
    return parser.parse_args()


def compute_aligned_metrics_vectorized(
    z_all: jax.Array,        # (B, L)
    tx_all: jax.Array,       # (B, L)
    labels_all: jax.Array,   # (B, L)
    constellation: jax.Array,# (4,)
    max_delay: int = 4,
) -> dict[str, jax.Array]:
    """Purely mechanical delay-aligned metric computation following exact formulas.

    1. l_valid = L - 2 * max_delay (e.g. 1016 for max_delay=4).
       tx_v = tx_all[:, max_delay : max_delay + l_valid]
       labels_v = labels_all[:, max_delay : max_delay + l_valid]
    2. Evaluate all 4*(2*max_delay+1) (d, k) candidates (d in [-max_delay..max_delay], phasors = [1.0, 1j, -1.0, -1j]):
       - Select per-burst (best_d, best_k) minimizing mean(|z_window * phasor - tx_v|^2, axis=-1).
       - Extract z_aligned: (B, l_valid) using each burst's (best_d, best_k).
    3. Compute every metric strictly on (z_aligned, tx_v, labels_v):
       - best_d
       - err_burst, ref_burst
       - Rot-Delay-Min BER & SER
       - True Wrapped Phase Var (rad^2): var(angle(z_aligned * conj(tx_v)), axis=-1)
       - Windowed-127 Cycle-Slip Decomposition
    """
    b_size, seq_len = z_all.shape
    l_valid = seq_len - 2 * max_delay  # 1016 for max_delay=4
    tx_v = tx_all[:, max_delay : max_delay + l_valid]
    labels_v = labels_all[:, max_delay : max_delay + l_valid]

    d_values = jnp.arange(-max_delay, max_delay + 1)
    phasors = jnp.array([1.0, 1j, -1.0, -1j], dtype=jnp.complex64)
    num_delays = len(d_values)
    num_cands = num_delays * 4

    def extract_cand(d, k):
        start = max_delay + d
        z_win = jax.lax.dynamic_slice_in_dim(z_all, start, l_valid, axis=1)
        return z_win * phasors[k]

    cand_grid = jax.vmap(
        lambda d: jax.vmap(lambda k: extract_cand(d, k))(jnp.arange(4))
    )(d_values)  # (num_delays, 4, B, l_valid)
    # Reshape to (B, num_cands, l_valid)
    cand_grid = jnp.transpose(cand_grid, (2, 0, 1, 3)).reshape((b_size, num_cands, l_valid))

    # Minimize mean(|cand - tx_v|^2, axis=-1)
    cand_mses = jnp.mean(jnp.abs(cand_grid - tx_v[:, None, :]) ** 2, axis=-1)  # (B, num_cands)
    best_cand_idx = jnp.argmin(cand_mses, axis=-1)  # (B,)

    best_d = d_values[best_cand_idx // 4]  # (B,)
    best_k = best_cand_idx % 4              # (B,)

    # Extract z_aligned: (B, l_valid)
    z_aligned = jnp.take_along_axis(cand_grid, best_cand_idx[:, None, None], axis=1).squeeze(1)

    # Per-burst MSE & Reference Power
    err_burst = jnp.mean(jnp.abs(z_aligned - tx_v) ** 2, axis=-1)  # (B,)
    ref_burst = jnp.mean(jnp.abs(tx_v) ** 2, axis=-1)             # (B,)

    # Hard nearest-neighbor demapping on z_aligned vs labels_v
    # constellation: (4,)
    diff_const = z_aligned[..., None] - constellation[None, None, :]  # (B, l_valid, 4)
    pred_labels = jnp.argmin(jnp.abs(diff_const) ** 2, axis=-1)       # (B, l_valid)

    ser = jnp.mean(pred_labels != labels_v, axis=-1)  # (B,)

    num_bits = int(round(np.log2(constellation.shape[0])))
    bit_shifts = jnp.arange(num_bits - 1, -1, -1)
    true_bits = (labels_v[..., None] >> bit_shifts) & 1       # (B, l_valid, num_bits)
    pred_bits = (pred_labels[..., None] >> bit_shifts) & 1   # (B, l_valid, num_bits)
    ber = jnp.mean(pred_bits != true_bits, axis=(-1, -2))    # (B,)

    # True Wrapped Phase Var (rad^2): STRICTLY wrapped angle in [-pi, pi], NO unwrap!
    phase_diff_wrapped = jnp.angle(z_aligned * jnp.conj(tx_v))  # (B, l_valid)
    wrapped_phase_var = jnp.var(phase_diff_wrapped, axis=-1)    # (B,)

    # Windowed-127 Cycle-Slip Decomposition
    # Slice first 1016 symbols of z_aligned and tx_v into 8 windows of length 127
    z_slice = z_aligned[:, :1016]
    tx_slice = tx_v[:, :1016]
    labels_slice = labels_v[:, :1016]
    true_bits_slice = true_bits[:, :1016, :]

    z_win = z_slice.reshape((b_size, 8, 127))
    tx_win = tx_slice.reshape((b_size, 8, 127))

    # For each window w=0..7, pick optimal k_w in {0..3} minimizing MSE
    z_win_cand = z_win[:, :, None, :] * phasors[None, None, :, None]  # (B, 8, 4, 127)
    tx_win_exp = tx_win[:, :, None, :]                               # (B, 8, 1, 127)
    win_mses = jnp.mean(jnp.abs(z_win_cand - tx_win_exp) ** 2, axis=-1)  # (B, 8, 4)
    best_k_w = jnp.argmin(win_mses, axis=-1)  # (B, 8)

    # Slips whenever k_w != k_{w-1}
    slips = jnp.sum(best_k_w[:, 1:] != best_k_w[:, :-1], axis=-1)  # (B,)

    # Windowed derotated burst
    z_win_derot = z_win * phasors[best_k_w, None]  # (B, 8, 127)
    z_win_flat = z_win_derot.reshape((b_size, 1016))
    tx_win_flat = tx_win.reshape((b_size, 1016))

    err_win_burst = jnp.mean(jnp.abs(z_win_flat - tx_win_flat) ** 2, axis=-1)
    ref_win_burst = jnp.mean(jnp.abs(tx_win_flat) ** 2, axis=-1)

    diff_win_const = z_win_flat[..., None] - constellation[None, None, :]
    pred_labels_win = jnp.argmin(jnp.abs(diff_win_const) ** 2, axis=-1)
    pred_bits_win = (pred_labels_win[..., None] >> bit_shifts) & 1
    ber_win_burst = jnp.mean(pred_bits_win != true_bits_slice, axis=(-1, -2))

    return {
        "best_d": best_d,
        "best_k": best_k,
        "err_burst": err_burst,
        "ref_burst": ref_burst,
        "ber": ber,
        "ser": ser,
        "wrapped_phase_var": wrapped_phase_var,
        "slips": slips,
        "err_win_burst": err_win_burst,
        "ref_win_burst": ref_win_burst,
        "ber_win_burst": ber_win_burst,
    }


def compute_summary_stats(m_dict: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    """Compute aggregate scalar metrics for a given subset/regime."""
    if mask is not None:
        err_b = m_dict["err_burst"][mask]
        ref_b = m_dict["ref_burst"][mask]
        ber_b = m_dict["ber"][mask]
        ser_b = m_dict["ser"][mask]
        pv_b = m_dict["wrapped_phase_var"][mask]
        slips_b = m_dict["slips"][mask]
        err_w_b = m_dict["err_win_burst"][mask]
        ref_w_b = m_dict["ref_win_burst"][mask]
        ber_w_b = m_dict["ber_win_burst"][mask]
        n_bursts = int(np.sum(mask))
    else:
        err_b = m_dict["err_burst"]
        ref_b = m_dict["ref_burst"]
        ber_b = m_dict["ber"]
        ser_b = m_dict["ser"]
        pv_b = m_dict["wrapped_phase_var"]
        slips_b = m_dict["slips"]
        err_w_b = m_dict["err_win_burst"]
        ref_w_b = m_dict["ref_win_burst"]
        ber_w_b = m_dict["ber_win_burst"]
        n_bursts = int(len(err_b))

    if n_bursts == 0:
        return {
            "n_bursts": 0,
            "linear_avg_evm_db": 0.0,
            "median_evm_db": 0.0,
            "ber": 0.0,
            "ser": 0.0,
            "wrapped_phase_var": 0.0,
            "cycle_slip_burst_pct": 0.0,
            "mean_slips_per_burst": 0.0,
            "windowed_ber": 0.0,
            "windowed_linear_avg_evm_db": 0.0,
        }

    # Linear-Avg EVM (dB): 10 * log10(mean(err_burst) / mean(ref_burst))
    mean_err = np.mean(err_b)
    mean_ref = np.mean(ref_b)
    lin_avg_evm = float(10.0 * np.log10(np.maximum(mean_err / np.maximum(mean_ref, 1e-12), 1e-12)))

    # Median Burst EVM (dB): median(10.0 * log10(maximum(err_burst / ref_burst, 1e-12)))
    burst_evm_db = 10.0 * np.log10(np.maximum(err_b / np.maximum(ref_b, 1e-12), 1e-12))
    med_evm = float(np.median(burst_evm_db))

    # Windowed Linear-Avg EVM (dB)
    win_mean_err = np.mean(err_w_b)
    win_mean_ref = np.mean(ref_w_b)
    win_lin_avg_evm = float(10.0 * np.log10(np.maximum(win_mean_err / np.maximum(win_mean_ref, 1e-12), 1e-12)))

    return {
        "n_bursts": n_bursts,
        "linear_avg_evm_db": lin_avg_evm,
        "median_evm_db": med_evm,
        "ber": float(np.mean(ber_b)),
        "ser": float(np.mean(ser_b)),
        "wrapped_phase_var": float(np.mean(pv_b)),
        "cycle_slip_burst_pct": float(np.mean(slips_b > 0) * 100.0),
        "mean_slips_per_burst": float(np.mean(slips_b)),
        "windowed_ber": float(np.mean(ber_w_b)),
        "windowed_linear_avg_evm_db": win_lin_avg_evm,
    }


def compute_delay_dist(best_d_arr: np.ndarray, max_delay: int = 4) -> dict[int, float]:
    """Compute percentage distribution for d in [-max_delay..max_delay]."""
    total = len(best_d_arr)
    dist = {}
    for d in range(-max_delay, max_delay + 1):
        dist[d] = float(np.sum(best_d_arr == d) / total * 100.0) if total > 0 else 0.0
    return dist


def synthesize_burst_batch(
    key: jax.Array,
    theta: jax.Array,
    constellation: jax.Array,
    apply_cfo: bool = True,
    apply_pn: bool = True,
    apply_multipath: bool = True,
    apply_rapp: bool = True,
    apply_iq: bool = True,
    apply_dc: bool = True,
    apply_quant: bool = True,
    awgn_only: bool = False,
    snr_override_db: float | None = 20.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Synthesize batch of 512 bursts with fine-grained impairment control."""
    b_size = theta.shape[0]
    sample_len = 1024
    k_data, k_taps, k_noise = jax.random.split(key, 3)

    labels = jax.random.randint(
        k_data, shape=(b_size, sample_len), minval=0, maxval=constellation.shape[0], dtype=jnp.int32
    )
    tx = constellation[labels]

    snr_val = snr_override_db if snr_override_db is not None else theta[:, 0]
    if isinstance(snr_val, float):
        snr_val = jnp.full((b_size,), snr_val, dtype=jnp.float32)

    if awgn_only:
        ideal_taps = jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64)
        tx_faded = jax.vmap(add_multipath_fading, in_axes=(0, None))(tx, ideal_taps)
        noise_keys = jax.random.split(k_noise, b_size)
        rx = jax.vmap(add_awgn)(tx_faded, snr_val, noise_keys)
        return tx, rx, labels, jnp.zeros(b_size, dtype=jnp.float32)

    if apply_multipath:
        tap_keys = jax.random.split(k_taps, b_size)
        taps = jax.vmap(get_multipath_taps, in_axes=(0, None, 0, 0))(
            tap_keys, 3, theta[:, 9], theta[:, 10]
        )
    else:
        ideal_taps = jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64)
        taps = jnp.tile(ideal_taps[None, :], (b_size, 1))

    amp_imb = 10.0 ** (theta[:, 3] / 20.0) if apply_iq else jnp.ones(b_size, dtype=jnp.float32)
    phase_imb_rad = (
        theta[:, 4] * (jnp.pi / 180.0) if apply_iq else jnp.zeros(b_size, dtype=jnp.float32)
    )
    dc_i = theta[:, 7] if apply_dc else jnp.zeros(b_size, dtype=jnp.float32)
    dc_q = theta[:, 8] if apply_dc else jnp.zeros(b_size, dtype=jnp.float32)
    v_sat = theta[:, 6] if apply_rapp else jnp.full((b_size,), 1e6, dtype=jnp.float32)
    p_rapp = theta[:, 5] if apply_rapp else jnp.full((b_size,), 2.0, dtype=jnp.float32)
    cfo = theta[:, 1] if apply_cfo else jnp.zeros(b_size, dtype=jnp.float32)
    pn_std = theta[:, 2] if apply_pn else jnp.zeros(b_size, dtype=jnp.float32)

    def single_pipeline(s, k_n, amp, ph_rad, d_i, d_q, v_s, p_r, t_p, cf, pn, snr):
        k_pn, k_aw = jax.random.split(k_n, 2)
        if apply_quant:
            s = add_dac_quantization(s, num_bits=10, v_max=1.5)
        s = add_iq_imbalance(s, amp_imb=amp, phase_imb_rad=ph_rad)
        s = add_dc_offset(s, dc_i=d_i, dc_q=d_q)
        s = add_hpa_rapp(s, v_sat=v_s, p=p_r)
        s = add_multipath_fading(s, taps=t_p)
        s = add_cfo(s, cfo_norm=cf)
        s = add_phase_noise(s, phase_noise_std=pn, key=k_pn)
        s = add_awgn(s, snr_db=snr, key=k_aw)
        if apply_quant:
            s = add_adc_quantization(s, num_bits=10, v_max=1.5)
        return s

    noise_keys = jax.random.split(k_noise, b_size)
    rx = jax.vmap(single_pipeline)(
        tx,
        noise_keys,
        amp_imb,
        phase_imb_rad,
        dc_i,
        dc_q,
        v_sat,
        p_rapp,
        taps,
        cfo,
        pn_std,
        snr_val,
    )
    return tx, rx, labels, cfo


def main() -> None:
    args = parse_args()
    val_path = Path(args.val_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PURELY MECHANICAL DELAY-ALIGNED EVALUATION OF PI-DBR V4")
    print(f"Checkpoint Target: {args.checkpoint}")
    print(f"Output Directory : {args.out_dir}")
    print(f"Architecture Config: stages={args.stages}, d_model={args.d_model}, d_gru={args.d_gru}, num_taps={args.num_taps}")
    print("=" * 80)

    model = PIDBReceiver(
        num_stages=args.stages,
        d_model=args.d_model,
        d_context=64,
        d_gru=args.d_gru,
        num_taps=args.num_taps,
        cma_steps=args.cma_steps,
        rngs=nnx.Rngs(42),
    )

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.is_dir() and ckpt_path.name.isdigit():
        step = int(ckpt_path.name)
        ckpt_mgr = ModelCheckpointManager(ckpt_path.parent)
        step, _ = ckpt_mgr.restore_step(step, model=model)
    elif ckpt_path.is_dir():
        ckpt_mgr = ModelCheckpointManager(ckpt_path)
        step = ckpt_mgr.latest_step()
        if step is not None:
            step, _ = ckpt_mgr.restore_step(step, model=model)
        else:
            raise FileNotFoundError(f"No checkpoint step folders found in {ckpt_path}")
    else:
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    print(f"-> Successfully restored checkpoint step {step}")

    @nnx.jit
    def run_inference_batch(m: nnx.Module, b_rx: jax.Array):
        out = m(b_rx)
        f_s1 = out["f_cfo_stage1"] if "f_cfo_stage1" in out else out["f_cfo_hat"]
        res = {
            "x_hat": out["x_hat"],
            "f_cfo_hat": out["f_cfo_hat"],
            "f_cfo_stage1": f_s1,
            "y_whitened": out["y_whitened"],
            "y_cfo": out["y_cfo"],
            "intermediate": out["intermediate"],
        }
        if "y_cma" in out:
            res["y_cma"] = out["y_cma"]
        return res

    dummy_rx = jnp.zeros((64, 1024), dtype=jnp.complex64)
    _ = run_inference_batch(model, dummy_rx)
    print("-> Inference JIT warmup complete.")

    jit_eval_aligned = jax.jit(lambda z, tx, lbl, const: compute_aligned_metrics_vectorized(z, tx, lbl, const, max_delay=args.max_delay))
    # Warmup metric calculation
    _ = jit_eval_aligned(dummy_rx, dummy_rx, jnp.zeros((64, 1024), dtype=jnp.int32), jnp.array([1+1j, -1+1j, -1-1j, 1-1j])/jnp.sqrt(2.0))
    print("-> Metric JIT warmup complete.")

    # =========================================================================
    # SUITE A: Validation Set (4,096 bursts)
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE A: VALIDATION SET EVALUATION (4,096 BURSTS)")
    print("=" * 80)

    n_val_bursts = args.num_val_bursts
    with xr.open_dataset(val_path, engine="h5netcdf") as ds:
        ds_slice = ds.isel(burst=slice(0, n_val_bursts))
        tx_val = np.array(ds_slice["tx"].values)
        rx_val = np.array(ds_slice["rx_full"].values)
        labels_val = np.array(ds_slice["labels"].values)
        params_val = np.array(ds_slice["params"].values)
        constellation_val = jnp.array(ds_slice["constellation"].values)

    snr_val = params_val[:, 0]
    cfo_true = params_val[:, 1]

    batch_size = 64
    all_stages: dict[str, list[np.ndarray]] = {
        "y_raw": [],
        "y_whitened": [],
        "y_cma": [],
        "y_cfo": [],
    }
    for k in range(args.stages):
        all_stages[f"stage_3_{k+1}"] = []
    all_f_cfo_hat = []
    all_f_cfo_s1 = []

    for i in range(0, n_val_bursts, batch_size):
        b_rx = jnp.array(rx_val[i : i + batch_size])
        out = run_inference_batch(model, b_rx)
        all_stages["y_raw"].append(rx_val[i : i + batch_size])
        all_stages["y_whitened"].append(np.array(out["y_whitened"]))
        all_stages["y_cma"].append(np.array(out["y_cma"]))
        all_stages["y_cfo"].append(np.array(out["y_cfo"]))
        for k in range(len(out["intermediate"])):
            all_stages[f"stage_3_{k+1}"].append(np.array(out["intermediate"][k]))
        all_f_cfo_hat.append(np.array(out["f_cfo_hat"]))
        all_f_cfo_s1.append(np.array(out["f_cfo_stage1"]))

    for k in list(all_stages.keys()):
        all_stages[k] = np.concatenate(all_stages[k], axis=0)
    f_cfo_hat = np.concatenate(all_f_cfo_hat, axis=0).squeeze(-1)
    f_cfo_s1 = np.concatenate(all_f_cfo_s1, axis=0).squeeze(-1)
    cfo_err = np.abs(f_cfo_hat - cfo_true)
    cfo_s1_err = np.abs(f_cfo_s1 - cfo_true)

    regimes = {
        "All-SNR": np.ones(n_val_bursts, dtype=bool),
        "High-SNR (>=15 dB)": snr_val >= 15.0,
        "Mid-SNR (5-15 dB)": (snr_val >= 5.0) & (snr_val < 15.0),
        "Low-SNR (<5 dB)": snr_val < 5.0,
    }

    # Evaluate aligned metrics for each stage
    stage_metrics_cache: dict[str, dict[str, np.ndarray]] = {}
    stage_stage_table: dict[str, dict[str, float]] = {}

    final_stage_key = f"stage_3_{args.stages}"

    for stage_name, stage_arr in all_stages.items():
        cache_list = []
        for i in range(0, n_val_bursts, 512):
            res = jit_eval_aligned(
                jnp.array(stage_arr[i : i + 512]),
                jnp.array(tx_val[i : i + 512]),
                jnp.array(labels_val[i : i + 512]),
                constellation_val,
            )
            cache_list.append({k: np.array(v) for k, v in res.items()})
        stage_cache = {
            m_key: np.concatenate([c[m_key] for c in cache_list], axis=0)
            for m_key in cache_list[0].keys()
        }
        stage_metrics_cache[stage_name] = stage_cache
        # For stage table in High-SNR
        stage_stage_table[stage_name] = compute_summary_stats(stage_cache, regimes["High-SNR (>=15 dB)"])

    final_cache = stage_metrics_cache[final_stage_key]

    # Best-d distribution
    best_d_all = compute_delay_dist(final_cache["best_d"], max_delay=args.max_delay)
    best_d_high = compute_delay_dist(final_cache["best_d"][regimes["High-SNR (>=15 dB)"]], max_delay=args.max_delay)

    # Summary table across regimes for final stage
    suite_a_regimes_summary = {}
    for r_name, r_mask in regimes.items():
        stats_r = compute_summary_stats(final_cache, r_mask)
        # Add CFO metrics
        err_cfo_r = cfo_err[r_mask]
        err_cfo_s1_r = cfo_s1_err[r_mask]
        stats_r["cfo_mae"] = float(np.mean(err_cfo_r))
        stats_r["cfo_fail_rate_0001"] = float(np.mean(err_cfo_r > 0.001))
        stats_r["cfo_s1_mae"] = float(np.mean(err_cfo_s1_r))
        stats_r["cfo_s1_fail_rate_0001"] = float(np.mean(err_cfo_s1_r > 0.001))
        suite_a_regimes_summary[r_name] = stats_r

    # High-SNR Conditioned on CFO Lock
    high_mask = regimes["High-SNR (>=15 dB)"]
    high_cfo_err = cfo_err[high_mask]

    locked_5e4_idx = high_cfo_err < 0.0005
    unlocked_5e4_idx = high_cfo_err >= 0.0005
    locked_1e3_idx = high_cfo_err <= 0.001
    unlocked_1e3_idx = high_cfo_err > 0.001

    # Extract high-SNR subset of final_cache
    high_cache = {k: v[high_mask] for k, v in final_cache.items()}

    high_snr_cfo_conditioned = {
        "Locked (|err| < 0.0005)": {
            **compute_summary_stats(high_cache, locked_5e4_idx),
            "fraction_pct": float(np.mean(locked_5e4_idx) * 100.0),
        },
        "Unlocked (|err| >= 0.0005)": {
            **compute_summary_stats(high_cache, unlocked_5e4_idx),
            "fraction_pct": float(np.mean(unlocked_5e4_idx) * 100.0),
        },
        "Locked (|err| <= 0.001)": {
            **compute_summary_stats(high_cache, locked_1e3_idx),
            "fraction_pct": float(np.mean(locked_1e3_idx) * 100.0),
        },
        "Unlocked (|err| > 0.001)": {
            **compute_summary_stats(high_cache, unlocked_1e3_idx),
            "fraction_pct": float(np.mean(unlocked_1e3_idx) * 100.0),
        },
    }

    # =========================================================================
    # SUITE B: Leave-One-Out (LOO) at SNR = 20 dB, N = 512
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE B: LEAVE-ONE-OUT (LOO) IMPAIRMENT ABLATION (SNR = 20 dB, N = 512)")
    print("=" * 80)

    n_ablation = 512
    sampler = qmc.Sobol(d=11, scramble=True, seed=42)
    sobol_u = sampler.random(n_ablation)
    theta_base = LOWER_BOUNDS + jnp.array(sobol_u) * (UPPER_BOUNDS - LOWER_BOUNDS)
    theta_base = theta_base.at[:, 0].set(20.0)

    key_suite = jax.random.key(12345)

    loo_configs = {
        "Full_All_Impairments": {"apply_cfo": True, "apply_pn": True, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_CFO": {"apply_cfo": False, "apply_pn": True, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_PhaseNoise": {"apply_cfo": True, "apply_pn": False, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_CFO_No_PhaseNoise": {"apply_cfo": False, "apply_pn": False, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_Multipath": {"apply_cfo": True, "apply_pn": True, "apply_multipath": False, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_Rapp": {"apply_cfo": True, "apply_pn": True, "apply_multipath": True, "apply_rapp": False, "apply_iq": True, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_IQ_Imbalance": {"apply_cfo": True, "apply_pn": True, "apply_multipath": True, "apply_rapp": True, "apply_iq": False, "apply_dc": True, "apply_quant": True, "awgn_only": False},
        "No_DC_Offset": {"apply_cfo": True, "apply_pn": True, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": False, "apply_quant": True, "awgn_only": False},
        "No_Quantization": {"apply_cfo": True, "apply_pn": True, "apply_multipath": True, "apply_rapp": True, "apply_iq": True, "apply_dc": True, "apply_quant": False, "awgn_only": False},
        "AWGN_Only_20dB": {"apply_cfo": False, "apply_pn": False, "apply_multipath": False, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": True},
    }

    suite_b_results: dict[str, dict[str, float]] = {}

    for cond_name, cfg in loo_configs.items():
        tx_b, rx_b, labels_b, cfo_true_b = synthesize_burst_batch(
            key=key_suite,
            theta=theta_base,
            constellation=constellation_val,
            apply_cfo=cfg["apply_cfo"],
            apply_pn=cfg["apply_pn"],
            apply_multipath=cfg["apply_multipath"],
            apply_rapp=cfg["apply_rapp"],
            apply_iq=cfg["apply_iq"],
            apply_dc=cfg["apply_dc"],
            apply_quant=cfg["apply_quant"],
            awgn_only=cfg["awgn_only"],
            snr_override_db=20.0,
        )

        x_hat_list, f_cfo_list = [], []
        for i in range(0, n_ablation, 64):
            out_b = run_inference_batch(model, rx_b[i : i + 64])
            x_hat_list.append(np.array(out_b["x_hat"]))
            f_cfo_list.append(np.array(out_b["f_cfo_hat"]))

        x_hat_arr = np.concatenate(x_hat_list, axis=0)
        f_cfo_arr = np.concatenate(f_cfo_list, axis=0).squeeze(-1)
        cfo_err_b = np.abs(f_cfo_arr - np.array(cfo_true_b))

        raw_m = jit_eval_aligned(
            jnp.array(x_hat_arr), tx_b, labels_b, constellation_val
        )
        m_res = {k: np.array(v) for k, v in raw_m.items()}

        stats_b = compute_summary_stats(m_res)
        stats_b["cfo_mae"] = float(np.mean(cfo_err_b))
        stats_b["cfo_fail_rate_0001"] = float(np.mean(cfo_err_b > 0.001))
        suite_b_results[cond_name] = stats_b

    # =========================================================================
    # SUITE C: Isolated Single-Impairment at SNR = 20 dB, N = 512
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE C: ISOLATED SINGLE-IMPAIRMENT STRESS TEST (SNR = 20 dB, N = 512)")
    print("=" * 80)

    iso_configs = {
        "Only_CFO": {"apply_cfo": True, "apply_pn": False, "apply_multipath": False, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_PhaseNoise": {"apply_cfo": False, "apply_pn": True, "apply_multipath": False, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_Multipath": {"apply_cfo": False, "apply_pn": False, "apply_multipath": True, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_Rapp": {"apply_cfo": False, "apply_pn": False, "apply_multipath": False, "apply_rapp": True, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_TX_IQ": {"apply_cfo": False, "apply_pn": False, "apply_multipath": False, "apply_rapp": False, "apply_iq": True, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_TX_DC": {"apply_cfo": False, "apply_pn": False, "apply_multipath": False, "apply_rapp": False, "apply_iq": False, "apply_dc": True, "apply_quant": False, "awgn_only": False},
        "Only_CFO_and_PhaseNoise": {"apply_cfo": True, "apply_pn": True, "apply_multipath": False, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
        "Only_CFO_and_Multipath": {"apply_cfo": True, "apply_pn": False, "apply_multipath": True, "apply_rapp": False, "apply_iq": False, "apply_dc": False, "apply_quant": False, "awgn_only": False},
    }

    suite_c_results: dict[str, dict[str, float]] = {}

    for cond_name, cfg in iso_configs.items():
        tx_c, rx_c, labels_c, cfo_true_c = synthesize_burst_batch(
            key=key_suite,
            theta=theta_base,
            constellation=constellation_val,
            apply_cfo=cfg["apply_cfo"],
            apply_pn=cfg["apply_pn"],
            apply_multipath=cfg["apply_multipath"],
            apply_rapp=cfg["apply_rapp"],
            apply_iq=cfg["apply_iq"],
            apply_dc=cfg["apply_dc"],
            apply_quant=cfg["apply_quant"],
            awgn_only=cfg["awgn_only"],
            snr_override_db=20.0,
        )

        x_hat_list, f_cfo_list = [], []
        for i in range(0, n_ablation, 64):
            out_c = run_inference_batch(model, rx_c[i : i + 64])
            x_hat_list.append(np.array(out_c["x_hat"]))
            f_cfo_list.append(np.array(out_c["f_cfo_hat"]))

        x_hat_arr = np.concatenate(x_hat_list, axis=0)
        f_cfo_arr = np.concatenate(f_cfo_list, axis=0).squeeze(-1)
        cfo_err_c = np.abs(f_cfo_arr - np.array(cfo_true_c))

        raw_m = jit_eval_aligned(
            jnp.array(x_hat_arr), tx_c, labels_c, constellation_val
        )
        m_res = {k: np.array(v) for k, v in raw_m.items()}

        stats_c = compute_summary_stats(m_res)
        stats_c["cfo_mae"] = float(np.mean(cfo_err_c))
        stats_c["cfo_fail_rate_0001"] = float(np.mean(cfo_err_c > 0.001))
        suite_c_results[cond_name] = stats_c

    # =========================================================================
    # SUITE D: High-SNR (>= 15 dB) Parameter Profiling (SORTED BY Rot-Delay-Min BER)
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE D: HIGH-SNR PARAMETER SENSITIVITY (SORTED BY ROT-DELAY-MIN BER)")
    print("=" * 80)

    high_bers = final_cache["ber"][high_mask]
    high_params = params_val[high_mask]

    sorted_order = np.argsort(high_bers)
    n_high = len(high_bers)
    n_tail = int(round(0.20 * n_high))

    best_20_idx = sorted_order[:n_tail]
    worst_20_idx = sorted_order[-n_tail:]

    # All 10 channel parameters:
    # 0: snr_db
    # 1: cfo_norm -> abs_cfo_norm
    # 2: phase_noise_std
    # 3: iq_amp_imbalance_db -> abs_iq_amp_db
    # 4: iq_phase_imbalance_deg -> abs_iq_phase_deg
    # 5: rapp_p
    # 6: rapp_v_sat
    # 7, 8: dc_i, dc_q -> abs_dc
    # 9: multipath_decay
    # 10: multipath_k_factor -> rician_k

    param_dict = {
        "rician_k": high_params[:, 10],
        "phase_noise_std": high_params[:, 2],
        "multipath_decay": high_params[:, 9],
        "snr_db": high_params[:, 0],
        "abs_dc": np.sqrt(high_params[:, 7] ** 2 + high_params[:, 8] ** 2),
        "abs_iq_amp_db": np.abs(high_params[:, 3]),
        "abs_iq_phase_deg": np.abs(high_params[:, 4]),
        "rapp_v_sat": high_params[:, 6],
        "rapp_p": high_params[:, 5],
        "abs_cfo_norm": np.abs(high_params[:, 1]),
    }

    suite_d_profiling: dict[str, dict[str, float]] = {}
    for p_name, p_vals in param_dict.items():
        best_vals = p_vals[best_20_idx]
        worst_vals = p_vals[worst_20_idx]

        r_p, _ = stats.pearsonr(p_vals, high_bers)
        rho_s, _ = stats.spearmanr(p_vals, high_bers)

        suite_d_profiling[p_name] = {
            "best20_mean": float(np.mean(best_vals)),
            "worst20_mean": float(np.mean(worst_vals)),
            "delta_mean": float(np.mean(worst_vals) - np.mean(best_vals)),
            "pearson_r": float(r_p),
            "spearman_rho": float(rho_s),
        }

    # =========================================================================
    # PRINT VERBATIM TABLES
    # =========================================================================

    print("\n### Suite A: Best-d Distribution")
    print("| Delay d | All-SNR % | High-SNR (>=15 dB) % |")
    print("| :---: | :---: | :---: |")
    for d in range(-args.max_delay, args.max_delay + 1):
        sign = f"{d:+d}"
        print(f"| {sign} | {best_d_all.get(d, 0.0):.2f}% | {best_d_high.get(d, 0.0):.2f}% |")

    print("\n### Suite A: Stage 1 CFO Fail % vs. Total CFO Fail % (Stage 1.5 Recovery Gain)")
    print("| Regime | Stage 1 CFO Fail (|err|>0.001) | Total CFO Fail (|err|>0.001) | Stage 1.5 Absolute Gain |")
    print("| :--- | :---: | :---: | :---: |")
    for r_name, st in suite_a_regimes_summary.items():
        s1_fail = st['cfo_s1_fail_rate_0001'] * 100.0
        tot_fail = st['cfo_fail_rate_0001'] * 100.0
        gain = s1_fail - tot_fail
        print(f"| {r_name} | {s1_fail:.2f}% | {tot_fail:.2f}% | {gain:+.2f}% |")

    print("\n### Suite A: Summary Table Across SNR Regimes")
    print("| SNR Regime | N Bursts | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | Stage 1 CFO Fail % | Total CFO Fail Rate (|err|>0.001) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r_name, st in suite_a_regimes_summary.items():
        print(f"| {r_name} | {st['n_bursts']} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_s1_fail_rate_0001']*100:.2f}% | {st['cfo_fail_rate_0001']*100:.2f}% |")

    print("\n### Suite A: Stage-by-Stage Progression (High-SNR >= 15 dB)")
    print("| Stage | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s_name, st in stage_stage_table.items():
        print(f"| {s_name} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} |")

    print("\n### Suite A: High-SNR Conditioned on CFO Lock")
    print("| Condition | Count | Fraction % | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c_name, st in high_snr_cfo_conditioned.items():
        print(f"| {c_name} | {st['n_bursts']} | {st['fraction_pct']:.2f}% | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} |")

    print("\n### Suite B: Leave-One-Out (LOO) Impairment Ablation (SNR = 20 dB, N = 512)")
    print("| Condition | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | CFO Fail Rate (|err|>0.001) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c_name, st in suite_b_results.items():
        print(f"| {c_name} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_fail_rate_0001']*100:.2f}% |")

    print("\n### Suite C: Isolated Single-Impairment Stress Test (SNR = 20 dB, N = 512)")
    print("| Isolated Condition | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | CFO Fail Rate (|err|>0.001) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c_name, st in suite_c_results.items():
        print(f"| {c_name} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_fail_rate_0001']*100:.2f}% |")

    print("\n### Suite D: High-SNR Parameter Sensitivity Profiling (Sorted by Rot-Delay-Min BER)")
    print("| Parameter | Best-20% Mean | Worst-20% Mean | Delta Mean | Pearson r | Spearman rho |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    # Sort by absolute Spearman rho descending
    sorted_d = sorted(suite_d_profiling.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), reverse=True)
    for p_name, st in sorted_d:
        print(f"| {p_name} | {st['best20_mean']:.4f} | {st['worst20_mean']:.4f} | {st['delta_mean']:+.4f} | {st['pearson_r']:+.4f} | {st['spearman_rho']:+.4f} |")

    # Save to JSON
    report_dict = {
        "metadata": {
            "checkpoint": str(args.checkpoint),
            "step": int(step),
            "stages": args.stages,
            "d_model": args.d_model,
            "d_gru": args.d_gru,
            "num_taps": args.num_taps,
            "cma_steps": args.cma_steps,
            "max_delay": args.max_delay,
            "val_file": str(val_path),
            "num_val_bursts": n_val_bursts,
        },
        "suite_a_best_d_distribution": {
            "all_snr": best_d_all,
            "high_snr": best_d_high,
        },
        "suite_a_summary_table": suite_a_regimes_summary,
        "suite_a_stage_by_stage_high_snr": stage_stage_table,
        "suite_a_high_snr_cfo_conditioned": high_snr_cfo_conditioned,
        "suite_b_leave_one_out": suite_b_results,
        "suite_c_isolated": suite_c_results,
        "suite_d_sensitivity": suite_d_profiling,
    }

    json_path = out_dir / "aligned_eval_report.json"
    with open(json_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    print(f"\n[Saved JSON Report]: {json_path}")

    # Save to Markdown
    md_path = out_dir / "ALIGNED_EVAL_REPORT.md"
    md_lines = [
        "# Purely Mechanical Delay-Aligned Evaluation Report (PI-DBR v4.1)",
        "",
        f"**Target Model**: PI-DBR v4.1 (Step {step}, Stages={args.stages}, d_model={args.d_model}, d_gru={args.d_gru}, num_taps={args.num_taps}, cma_steps={args.cma_steps}, max_delay={args.max_delay})  ",
        f"**Checkpoint**: `{args.checkpoint}`  ",
        f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Evaluation Alignment**: Mechanical integer delay shift alignment (`d in [-{args.max_delay}..+{args.max_delay}]`, `k in {{0, 1, 2, 3}}`), wrapped phase variance (`angle` in `[-pi, pi]`, no unwrap)  ",
        "",
        "---",
        "",
        "## Suite A: Best-d Distribution",
        "",
        "| Delay d | All-SNR % | High-SNR (>=15 dB) % |",
        "| :---: | :---: | :---: |",
    ]
    for d in range(-args.max_delay, args.max_delay + 1):
        md_lines.append(f"| {d:+d} | {best_d_all.get(d, 0.0):.2f}% | {best_d_high.get(d, 0.0):.2f}% |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite A: Stage 1 CFO Fail % vs. Total CFO Fail % (Stage 1.5 Recovery Gain)",
        "",
        "| Regime | Stage 1 CFO Fail (|err|>0.001) | Total CFO Fail (|err|>0.001) | Stage 1.5 Absolute Gain |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for r_name, st in suite_a_regimes_summary.items():
        s1_fail = st['cfo_s1_fail_rate_0001'] * 100.0
        tot_fail = st['cfo_fail_rate_0001'] * 100.0
        gain = s1_fail - tot_fail
        md_lines.append(f"| **{r_name}** | {s1_fail:.2f}% | {tot_fail:.2f}% | {gain:+.2f}% |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite A: Summary Table Across SNR Regimes",
        "",
        "| SNR Regime | N Bursts | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | Stage 1 CFO Fail % | Total CFO Fail Rate (|err|>0.001) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r_name, st in suite_a_regimes_summary.items():
        md_lines.append(f"| **{r_name}** | {st['n_bursts']} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_s1_fail_rate_0001']*100:.2f}% | {st['cfo_fail_rate_0001']*100:.2f}% |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite A: Stage-by-Stage Progression (High-SNR >= 15 dB)",
        "",
        "| Stage | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for s_name, st in stage_stage_table.items():
        md_lines.append(f"| `{s_name}` | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite A: High-SNR Conditioned on CFO Lock",
        "",
        "| Condition | Count | Fraction % | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for c_name, st in high_snr_cfo_conditioned.items():
        md_lines.append(f"| {c_name} | {st['n_bursts']} | {st['fraction_pct']:.2f}% | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite B: Leave-One-Out (LOO) Impairment Ablation (SNR = 20 dB, N = 512)",
        "",
        "| Condition | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | CFO Fail Rate (|err|>0.001) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for c_name, st in suite_b_results.items():
        md_lines.append(f"| {c_name} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_fail_rate_0001']*100:.2f}% |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite C: Isolated Single-Impairment Stress Test (SNR = 20 dB, N = 512)",
        "",
        "| Isolated Condition | Linear-Avg EVM (dB) | Median EVM (dB) | Rot-Delay-Min BER | SER | Wrapped Phase Var (rad^2) | Cycle-Slip % | Slips/Burst | Windowed BER | Windowed Linear-Avg EVM (dB) | CFO MAE | CFO Fail Rate (|err|>0.001) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for c_name, st in suite_c_results.items():
        md_lines.append(f"| {c_name} | {st['linear_avg_evm_db']:.2f} | {st['median_evm_db']:.2f} | {st['ber']:.4f} | {st['ser']:.4f} | {st['wrapped_phase_var']:.4f} | {st['cycle_slip_burst_pct']:.2f}% | {st['mean_slips_per_burst']:.2f} | {st['windowed_ber']:.4f} | {st['windowed_linear_avg_evm_db']:.2f} | {st['cfo_mae']:.6f} | {st['cfo_fail_rate_0001']*100:.2f}% |")

    md_lines.extend([
        "",
        "---",
        "",
        "## Suite D: High-SNR Parameter Sensitivity Profiling (Sorted by Rot-Delay-Min BER)",
        "",
        "| Parameter | Best-20% Mean | Worst-20% Mean | Delta Mean | Pearson r | Spearman rho |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for p_name, st in sorted_d:
        md_lines.append(f"| `{p_name}` | {st['best20_mean']:.4f} | {st['worst20_mean']:.4f} | {st['delta_mean']:+.4f} | {st['pearson_r']:+.4f} | {st['spearman_rho']:+.4f} |")

    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Saved Markdown Report]: {md_path}")


if __name__ == "__main__":
    main()
