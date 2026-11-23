"""PI-DBR Impairment Ablation & Forensic Diagnostic Suite.

Executes four diagnostic suites on a PI-DBR checkpoint:
- Suite A: Validation Set Stage-by-Stage & Cycle-Slip Decomposition
- Suite B: Leave-One-Out (LOO) Impairment Ablation at fixed SNR = 20 dB
- Suite C: Isolated Single-Impairment Stress Test at fixed SNR = 20 dB
- Suite D: Worst-20% vs Best-20% High-SNR Parameter Sensitivity Profiling

Outputs:
- <out_dir>/ablation_report.json
- <out_dir>/PHASE1_DIAGNOSTIC_REPORT.md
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
        description="PI-DBR Impairment Ablation & Forensic Diagnostic Suite."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/pi_dbr_qpsk/v3_deep_6stages_1.37M/pi_dbr_iter_v3_deep_6stages_1.37M_20261123_010027",
        help="Path to checkpoint directory or step folder.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports/phase1_diagnostics",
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
        default=15,
        help="Number of equalizer FIR taps (default: 15 for Gen 9.2, 21 for v4).",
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


def compute_burst_metrics_vectorized(
    z_all: jax.Array,  # (B, L)
    tx_all: jax.Array,  # (B, L)
    labels_all: jax.Array,  # (B, L)
    constellation: jax.Array,  # (4,)
) -> dict[str, np.ndarray]:
    """Compute per-burst Rot-Min BER (d=0), Rot-Delay-Min BER (d in [-2..2]), Windowed BER, EVM metrics, slips, and true phase var."""
    b_size, seq_len = z_all.shape
    phasors = jnp.array([1.0, -1j, -1.0, 1j], dtype=jnp.complex64)  # (4,)

    # 1. Global 4-rotation candidate grid (d=0)
    z_cand = z_all[:, None, :] * phasors[None, :, None]  # (B, 4, L)
    tx_exp = tx_all[:, None, :]  # (B, 1, L)
    global_mses = jnp.mean(jnp.abs(z_cand - tx_exp) ** 2, axis=-1)  # (B, 4)
    best_k_global = jnp.argmin(global_mses, axis=-1)  # (B,)

    # Global rot-aligned EVM
    z_rot = z_all * phasors[best_k_global, None]  # (B, L)
    err_rot = jnp.mean(jnp.abs(z_rot - tx_all) ** 2, axis=-1)  # (B,)
    ref_pow = jnp.mean(jnp.abs(tx_all) ** 2, axis=-1)  # (B,)
    evm_db_rot = 10.0 * jnp.log10(jnp.maximum(err_rot / jnp.maximum(ref_pow, 1e-12), 1e-12))

    # Global rot-min BER (d=0)
    diff_cand = z_cand[..., None] - constellation[None, None, None, :]  # (B, 4, L, 4)
    pred_labels_cand = jnp.argmin(jnp.abs(diff_cand) ** 2, axis=-1)  # (B, 4, L)
    true_bits = jnp.stack([(labels_all >> 1) & 1, labels_all & 1], axis=-1)  # (B, L, 2)
    pred_bits_cand = jnp.stack(
        [(pred_labels_cand >> 1) & 1, pred_labels_cand & 1], axis=-1
    )  # (B, 4, L, 2)
    ber_cand = jnp.mean(
        pred_bits_cand != true_bits[:, None, :, :], axis=(-1, -2)
    )  # (B, 4)
    rot_min_ber = jnp.take_along_axis(ber_cand, best_k_global[:, None], axis=-1).squeeze(-1)

    # Rot-Delay-Min BER: searching d in [-2..2] + k in {0..3} on valid window L - 4
    l_valid = seq_len - 4
    target_labels = labels_all[:, 2 : 2 + l_valid]
    true_bits_valid = jnp.stack([(target_labels >> 1) & 1, target_labels & 1], axis=-1)

    def eval_delay_ber(d):
        start = 2 + d
        pred_win = jax.lax.dynamic_slice_in_dim(z_all, start, l_valid, axis=1)
        pred_cand_win = pred_win[:, None, :] * phasors[None, :, None]
        diff_w = pred_cand_win[..., None] - constellation[None, None, None, :]
        cand_lbl = jnp.argmin(jnp.abs(diff_w) ** 2, axis=-1)
        cand_bits = jnp.stack([(cand_lbl >> 1) & 1, cand_lbl & 1], axis=-1)
        return jnp.mean(cand_bits != true_bits_valid[:, None, :, :], axis=(-1, -2))  # (B, 4)

    delay_bers = jax.vmap(eval_delay_ber)(jnp.arange(-2, 3))  # (5, B, 4)
    ber_rot_delay_min = jnp.min(jnp.transpose(delay_bers, (1, 0, 2)).reshape((b_size, 20)), axis=-1)  # (B,)

    # 2. Continuous phase-aligned EVM
    cross_corr = jnp.sum(tx_all * jnp.conj(z_all), axis=-1)  # (B,)
    phi_cont = jnp.angle(cross_corr)  # (B,)
    z_cont = z_all * jnp.exp(1j * phi_cont[:, None])
    err_cont = jnp.mean(jnp.abs(z_cont - tx_all) ** 2, axis=-1)
    evm_db_cont = 10.0 * jnp.log10(jnp.maximum(err_cont / jnp.maximum(ref_pow, 1e-12), 1e-12))

    # 3. Phase error variance (Wiener sample-to-sample difference) and True Phase Variance
    prod = z_all * jnp.conj(tx_all)  # (B, L)
    phase_unwrapped = jnp.unwrap(jnp.angle(prod), axis=-1)  # (B, L)
    delta_phi = jnp.diff(phase_unwrapped, axis=-1)  # (B, L-1)
    phase_var = jnp.var(delta_phi, axis=-1)  # (B,)

    # True Phase Variance: mean(var(angle(z_rot * conj(tx)), axis=-1))
    true_phase_unwrapped = jnp.unwrap(jnp.angle(z_rot * jnp.conj(tx_all)), axis=-1)
    true_phase_var = jnp.var(true_phase_unwrapped, axis=-1)

    # 4. Windowed-128 Cycle-Slip Decomposition
    num_windows = 8
    win_len = seq_len // num_windows
    z_win = z_all.reshape(b_size, num_windows, win_len)  # (B, 8, 128)
    tx_win = tx_all.reshape(b_size, num_windows, win_len)  # (B, 8, 128)
    labels_win = labels_all.reshape(b_size, num_windows, win_len)  # (B, 8, 128)

    z_win_cand = z_win[:, :, None, :] * phasors[None, None, :, None]  # (B, 8, 4, 128)
    tx_win_exp = tx_win[:, :, None, :]  # (B, 8, 1, 128)
    win_mses = jnp.mean(jnp.abs(z_win_cand - tx_win_exp) ** 2, axis=-1)  # (B, 8, 4)
    best_k_win = jnp.argmin(win_mses, axis=-1)  # (B, 8)

    # Transitions
    slips_per_burst = jnp.sum(best_k_win[:, 1:] != best_k_win[:, :-1], axis=-1)  # (B,)

    # Windowed-oracle derotated burst
    phasors_win = phasors[best_k_win]  # (B, 8)
    z_win_oracle = (z_win * phasors_win[:, :, None]).reshape(b_size, seq_len)  # (B, L)

    # Windowed EVM & BER
    err_win = jnp.mean(jnp.abs(z_win_oracle - tx_all) ** 2, axis=-1)
    evm_db_win = 10.0 * jnp.log10(jnp.maximum(err_win / jnp.maximum(ref_pow, 1e-12), 1e-12))

    diff_win = z_win_oracle[..., None] - constellation[None, None, :]  # (B, L, 4)
    pred_labels_win = jnp.argmin(jnp.abs(diff_win) ** 2, axis=-1)  # (B, L)
    pred_bits_win = jnp.stack(
        [(pred_labels_win >> 1) & 1, pred_labels_win & 1], axis=-1
    )  # (B, L, 2)
    win_ber = jnp.mean(pred_bits_win != true_bits, axis=(-1, -2))  # (B,)

    return {
        "ber_rot_min": rot_min_ber,
        "ber_rot_delay_min": ber_rot_delay_min,
        "ber_windowed": win_ber,
        "evm_db_rot": evm_db_rot,
        "err_rot": err_rot,
        "ref_pow": ref_pow,
        "evm_db_cont": evm_db_cont,
        "evm_db_windowed": evm_db_win,
        "phase_var": phase_var,
        "true_phase_var": true_phase_var,
        "cycle_slips": slips_per_burst,
        "best_k_global": best_k_global,
        "best_k_win": best_k_win,
    }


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
        k_data, shape=(b_size, sample_len), minval=0, maxval=4, dtype=jnp.int32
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

    print("=" * 80)
    print("PI-DBR FORENSIC DIAGNOSTIC & GPU IMPAIRMENT ABLATION SUITE")
    print(f"Checkpoint Target: {args.checkpoint}")
    print(f"Output Directory : {args.out_dir}")
    print(f"Architecture Config: stages={args.stages}, d_model={args.d_model}, d_gru={args.d_gru}, num_taps={args.num_taps}")
    print("=" * 80)

    val_path = Path(args.val_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Step 1] Instantiating receiver model...")
    model = PIDBReceiver(
        num_stages=args.stages,
        d_model=args.d_model,
        d_context=64,
        d_gru=args.d_gru,
        num_taps=args.num_taps,
        rngs=nnx.Rngs(42),
    )

    ckpt_path = Path(args.checkpoint)
    step = 0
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

    print(f"-> Successfully restored checkpoint from step {step}")

    @nnx.jit
    def run_inference_batch(m: nnx.Module, b_rx: jax.Array):
        out = m(b_rx)
        res = {
            "x_hat": out["x_hat"],
            "f_cfo_hat": out["f_cfo_hat"],
            "y_whitened": out["y_whitened"],
            "y_cfo": out["y_cfo"],
            "intermediate": out["intermediate"],
        }
        if "y_cma" in out:
            res["y_cma"] = out["y_cma"]
        return res

    # Warmup JIT
    print("-> Warming up JIT forward pass...")
    dummy_rx = jnp.zeros((64, 1024), dtype=jnp.complex64)
    _ = run_inference_batch(model, dummy_rx)
    print("-> Warmup complete.")

    # =========================================================================
    # SUITE A: Validation Set Stage-by-Stage & Cycle-Slip Decomposition
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE A: VALIDATION SET STAGE-BY-STAGE & CYCLE-SLIP DECOMPOSITION")
    print("=" * 80)

    n_val_bursts = args.num_val_bursts
    print(f"Loading {n_val_bursts} bursts from {val_path}...")
    with xr.open_dataset(val_path, engine="h5netcdf") as ds:
        ds_slice = ds.isel(burst=slice(0, n_val_bursts))
        tx_val = np.array(ds_slice["tx"].values)
        rx_val = np.array(ds_slice["rx_full"].values)
        labels_val = np.array(ds_slice["labels"].values)
        params_val = np.array(ds_slice["params"].values)
        constellation_val = jnp.array(ds_slice["constellation"].values)

    snr_val = params_val[:, 0]
    cfo_true = params_val[:, 1]
    dc_mag_true = np.sqrt(params_val[:, 7] ** 2 + params_val[:, 8] ** 2)

    # Batch inference
    batch_size = 64
    all_stages: dict[str, list[np.ndarray]] = {
        "y_raw": [],
        "y_whitened": [],
    }
    has_cma_stage = False
    all_stages["y_cfo"] = []
    for k in range(args.stages):
        all_stages[f"stage_3_{k+1}"] = []
    all_f_cfo_hat = []

    t0 = time.time()
    for i in range(0, n_val_bursts, batch_size):
        b_rx = jnp.array(rx_val[i : i + batch_size])
        out = run_inference_batch(model, b_rx)
        all_stages["y_raw"].append(rx_val[i : i + batch_size])
        all_stages["y_whitened"].append(np.array(out["y_whitened"]))
        if "y_cma" in out:
            has_cma_stage = True
            if "y_cma" not in all_stages:
                all_stages["y_cma"] = []
            all_stages["y_cma"].append(np.array(out["y_cma"]))
        all_stages["y_cfo"].append(np.array(out["y_cfo"]))
        for k in range(len(out["intermediate"])):
            all_stages[f"stage_3_{k+1}"].append(np.array(out["intermediate"][k]))
        all_f_cfo_hat.append(np.array(out["f_cfo_hat"]))

    val_infer_time = time.time() - t0
    print(f"-> Blind inference over {n_val_bursts} bursts finished in {val_infer_time:.2f} s")

    # Concatenate all stage outputs
    for k in list(all_stages.keys()):
        all_stages[k] = np.concatenate(all_stages[k], axis=0)
    f_cfo_hat = np.concatenate(all_f_cfo_hat, axis=0).squeeze(-1)

    regimes = {
        "All_SNR": np.ones(n_val_bursts, dtype=bool),
        "High_SNR (>=15 dB)": snr_val >= 15.0,
        "Mid_SNR (5-15 dB)": (snr_val >= 5.0) & (snr_val < 15.0),
        "Low_SNR (<5 dB)": snr_val < 5.0,
    }

    # Vectorized metrics for every stage
    stage_progression_metrics: dict[str, dict[str, dict[str, float]]] = {}
    stage_metrics_cache: dict[str, dict[str, np.ndarray]] = {}

    jit_compute_metrics = jax.jit(compute_burst_metrics_vectorized)

    for stage_name, stage_arr in all_stages.items():
        print(f"Computing metrics for {stage_name}...")
        cache_list = []
        for i in range(0, n_val_bursts, 512):
            res = jit_compute_metrics(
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

        stage_progression_metrics[stage_name] = {}
        for r_name, r_mask in regimes.items():
            r_err = stage_cache["err_rot"][r_mask]
            r_ref = stage_cache["ref_pow"][r_mask]
            evm_db_lin = float(10.0 * np.log10(np.maximum(np.mean(r_err) / np.maximum(np.mean(r_ref), 1e-12), 1e-12)))
            evm_db_med = float(np.median(stage_cache["evm_db_rot"][r_mask]))
            true_pv = float(np.mean(stage_cache["true_phase_var"][r_mask]))
            ber_rd = float(np.mean(stage_cache["ber_rot_delay_min"][r_mask]))

            stage_progression_metrics[stage_name][r_name] = {
                "n_bursts": int(np.sum(r_mask)),
                "ber_rot_min": float(np.mean(stage_cache["ber_rot_min"][r_mask])),
                "ber_rot_delay_min": ber_rd,
                "ber_windowed": float(np.mean(stage_cache["ber_windowed"][r_mask])),
                "evm_db_rot": float(np.mean(stage_cache["evm_db_rot"][r_mask])),
                "evm_db_linear_avg": evm_db_lin,
                "evm_db_median": evm_db_med,
                "evm_db_cont": float(np.mean(stage_cache["evm_db_cont"][r_mask])),
                "phase_var": float(np.mean(stage_cache["phase_var"][r_mask])),
                "true_phase_var": true_pv,
            }

    # CFO Deep Audit
    cfo_err = np.abs(f_cfo_hat - cfo_true)
    high_mask = regimes["High_SNR (>=15 dB)"]

    def audit_cfo_errors(err_arr, cfo_h, cfo_t):
        rmse = float(np.sqrt(np.mean((cfo_h - cfo_t) ** 2)))
        mae = float(np.mean(err_arr))
        p50 = float(np.percentile(err_arr, 50))
        p75 = float(np.percentile(err_arr, 75))
        p90 = float(np.percentile(err_arr, 90))
        p95 = float(np.percentile(err_arr, 95))
        p99 = float(np.percentile(err_arr, 99))
        fail_0001 = float(np.mean(err_arr > 0.001))
        fail_001 = float(np.mean(err_arr > 0.01))
        r_corr, _ = stats.pearsonr(cfo_h, cfo_t)
        mean_signed_err = float(np.mean(cfo_h - cfo_t))
        sign_flip_mae = float(np.mean(np.abs(cfo_h + cfo_t)))
        return {
            "rmse": rmse,
            "mae": mae,
            "median": p50,
            "p75": p75,
            "p90": p90,
            "p95": p95,
            "p99": p99,
            "catastrophic_fail_rate_0001": fail_0001,
            "catastrophic_fail_rate_001": fail_001,
            "pearson_corr": float(r_corr),
            "mean_signed_error": mean_signed_err,
            "sign_flip_mae": sign_flip_mae,
        }

    cfo_audit_all = audit_cfo_errors(cfo_err, f_cfo_hat, cfo_true)
    cfo_audit_high = audit_cfo_errors(
        cfo_err[high_mask], f_cfo_hat[high_mask], cfo_true[high_mask]
    )

    # Conditioned on CFO lock success
    final_stage_key = f"stage_3_{args.stages}"
    final_cache = stage_metrics_cache[final_stage_key]
    high_indices = np.where(high_mask)[0]
    high_cfo_err = cfo_err[high_mask]

    lock_succ_idx = high_indices[high_cfo_err < 0.0005]
    lock_fail_idx = high_indices[high_cfo_err >= 0.0005]

    def get_cond_metrics(idx_list):
        if len(idx_list) == 0:
            return {"n_bursts": 0, "fraction": 0.0, "ber_rot_min": 0.0, "evm_db_rot": 0.0, "evm_db_linear_avg": 0.0, "evm_db_median": 0.0, "evm_db_cont": 0.0, "phase_var": 0.0, "true_phase_var": 0.0}
        r_err = final_cache["err_rot"][idx_list]
        r_ref = final_cache["ref_pow"][idx_list]
        return {
            "n_bursts": int(len(idx_list)),
            "fraction": float(len(idx_list) / len(high_indices)),
            "ber_rot_min": float(np.mean(final_cache["ber_rot_min"][idx_list])),
            "ber_rot_delay_min": float(np.mean(final_cache["ber_rot_delay_min"][idx_list])),
            "evm_db_rot": float(np.mean(final_cache["evm_db_rot"][idx_list])),
            "evm_db_linear_avg": float(10.0 * np.log10(np.maximum(np.mean(r_err) / np.maximum(np.mean(r_ref), 1e-12), 1e-12))),
            "evm_db_median": float(np.median(final_cache["evm_db_rot"][idx_list])),
            "evm_db_cont": float(np.mean(final_cache["evm_db_cont"][idx_list])),
            "phase_var": float(np.mean(final_cache["phase_var"][idx_list])),
            "true_phase_var": float(np.mean(final_cache["true_phase_var"][idx_list])),
        }

    cfo_conditioned_metrics = {
        "locked (<0.0005)": get_cond_metrics(lock_succ_idx),
        "unlocked (>=0.0005)": get_cond_metrics(lock_fail_idx),
    }

    # Mid-Burst Cycle-Slip Detection
    slips_all = final_cache["cycle_slips"]
    slips_high = final_cache["cycle_slips"][high_mask]
    cycle_slip_audit = {
        "all_snr_pct_bursts_with_slips": float(np.mean(slips_all >= 1) * 100.0),
        "high_snr_pct_bursts_with_slips": float(np.mean(slips_high >= 1) * 100.0),
        "high_snr_mean_slips_per_burst": float(np.mean(slips_high)),
        "global_c4_ber": float(np.mean(final_cache["ber_rot_min"][high_mask])),
        "windowed_c4_ber": float(np.mean(final_cache["ber_windowed"][high_mask])),
        "delta_ber_cycle_slips": float(
            np.mean(final_cache["ber_rot_min"][high_mask])
            - np.mean(final_cache["ber_windowed"][high_mask])
        ),
        "global_c4_evm_db": float(np.mean(final_cache["evm_db_rot"][high_mask])),
        "windowed_c4_evm_db": float(np.mean(final_cache["evm_db_windowed"][high_mask])),
        "delta_evm_db_cycle_slips": float(
            np.mean(final_cache["evm_db_rot"][high_mask])
            - np.mean(final_cache["evm_db_windowed"][high_mask])
        ),
    }

    # Residual DC Bias Check
    y_cfo_burst_dc = np.abs(np.mean(all_stages["y_cfo"], axis=-1))
    x_hat_burst_dc = np.abs(np.mean(all_stages[final_stage_key], axis=-1))
    r_cfo_dc, _ = stats.pearsonr(y_cfo_burst_dc, dc_mag_true)
    r_xhat_dc, _ = stats.pearsonr(x_hat_burst_dc, dc_mag_true)
    rho_cfo_dc, _ = stats.spearmanr(y_cfo_burst_dc, dc_mag_true)
    rho_xhat_dc, _ = stats.spearmanr(x_hat_burst_dc, dc_mag_true)

    residual_dc_audit = {
        "mean_abs_dc_y_cfo": float(np.mean(y_cfo_burst_dc)),
        "mean_abs_dc_x_hat": float(np.mean(x_hat_burst_dc)),
        "mean_abs_dc_true_tx": float(np.mean(dc_mag_true)),
        "corr_y_cfo_pearson": float(r_cfo_dc),
        "corr_y_cfo_spearman": float(rho_cfo_dc),
        "corr_x_hat_pearson": float(r_xhat_dc),
        "corr_x_hat_spearman": float(rho_xhat_dc),
    }

    # =========================================================================
    # SUITE B: Leave-One-Out (LOO) Impairment Ablation at Fixed SNR = 20 dB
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
        "Full_All_Impairments": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_CFO": {
            "apply_cfo": False,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_PhaseNoise": {
            "apply_cfo": True,
            "apply_pn": False,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_CFO_No_PhaseNoise": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_Multipath": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": False,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_Rapp": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": False,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_IQ_Imbalance": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": False,
            "apply_dc": True,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_DC_Offset": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": False,
            "apply_quant": True,
            "awgn_only": False,
        },
        "No_Quantization": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": True,
            "apply_rapp": True,
            "apply_iq": True,
            "apply_dc": True,
            "apply_quant": False,
            "awgn_only": False,
        },
        "AWGN_Only_20dB": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": True,
        },
    }

    suite_b_results: dict[str, dict[str, float]] = {}

    for cond_name, cfg in loo_configs.items():
        print(f"Running LOO: {cond_name}...")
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

        raw_m = jit_compute_metrics(
            jnp.array(x_hat_arr), tx_b, labels_b, constellation_val
        )
        m_res = {k: np.array(v) for k, v in raw_m.items()}
        cfo_err_b = np.abs(f_cfo_arr - np.array(cfo_true_b))

        evm_lin = float(10.0 * np.log10(np.maximum(np.mean(m_res["err_rot"]) / np.maximum(np.mean(m_res["ref_pow"]), 1e-12), 1e-12)))
        evm_med = float(np.median(m_res["evm_db_rot"]))

        suite_b_results[cond_name] = {
            "ber_rot_min": float(np.mean(m_res["ber_rot_min"])),
            "ber_rot_delay_min": float(np.mean(m_res["ber_rot_delay_min"])),
            "ber_windowed": float(np.mean(m_res["ber_windowed"])),
            "evm_db_rot": float(np.mean(m_res["evm_db_rot"])),
            "evm_db_linear_avg": evm_lin,
            "evm_db_median": evm_med,
            "evm_db_cont": float(np.mean(m_res["evm_db_cont"])),
            "phase_var": float(np.mean(m_res["phase_var"])),
            "true_phase_var": float(np.mean(m_res["true_phase_var"])),
            "cfo_mae": float(np.mean(cfo_err_b)),
            "cfo_fail_rate_0001": float(np.mean(cfo_err_b > 0.001)),
            "cycle_slip_burst_pct": float(np.mean(m_res["cycle_slips"] >= 1) * 100.0),
        }

    # =========================================================================
    # SUITE C: Isolated Single-Impairment Stress Test at Fixed SNR = 20 dB
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE C: ISOLATED SINGLE-IMPAIRMENT STRESS TEST (SNR = 20 dB, N = 512)")
    print("=" * 80)

    iso_configs = {
        "Only_CFO": {
            "apply_cfo": True,
            "apply_pn": False,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_PhaseNoise": {
            "apply_cfo": False,
            "apply_pn": True,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_Multipath": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": True,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_Rapp": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": False,
            "apply_rapp": True,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_TX_IQ": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": True,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_TX_DC": {
            "apply_cfo": False,
            "apply_pn": False,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": True,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_CFO_and_PhaseNoise": {
            "apply_cfo": True,
            "apply_pn": True,
            "apply_multipath": False,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
        "Only_CFO_and_Multipath": {
            "apply_cfo": True,
            "apply_pn": False,
            "apply_multipath": True,
            "apply_rapp": False,
            "apply_iq": False,
            "apply_dc": False,
            "apply_quant": False,
            "awgn_only": False,
        },
    }

    suite_c_results: dict[str, dict[str, float]] = {}

    for cond_name, cfg in iso_configs.items():
        print(f"Running Isolated: {cond_name}...")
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

        raw_m = jit_compute_metrics(
            jnp.array(x_hat_arr), tx_c, labels_c, constellation_val
        )
        m_res = {k: np.array(v) for k, v in raw_m.items()}
        cfo_err_c = np.abs(f_cfo_arr - np.array(cfo_true_c))

        evm_lin = float(10.0 * np.log10(np.maximum(np.mean(m_res["err_rot"]) / np.maximum(np.mean(m_res["ref_pow"]), 1e-12), 1e-12)))
        evm_med = float(np.median(m_res["evm_db_rot"]))

        suite_c_results[cond_name] = {
            "ber_rot_min": float(np.mean(m_res["ber_rot_min"])),
            "ber_rot_delay_min": float(np.mean(m_res["ber_rot_delay_min"])),
            "ber_windowed": float(np.mean(m_res["ber_windowed"])),
            "evm_db_rot": float(np.mean(m_res["evm_db_rot"])),
            "evm_db_linear_avg": evm_lin,
            "evm_db_median": evm_med,
            "evm_db_cont": float(np.mean(m_res["evm_db_cont"])),
            "phase_var": float(np.mean(m_res["phase_var"])),
            "true_phase_var": float(np.mean(m_res["true_phase_var"])),
            "cfo_mae": float(np.mean(cfo_err_c)),
            "cfo_fail_rate_0001": float(np.mean(cfo_err_c > 0.001)),
            "cycle_slip_burst_pct": float(np.mean(m_res["cycle_slips"] >= 1) * 100.0),
        }

    # =========================================================================
    # SUITE D: Worst-20% vs Best-20% High-SNR Parameter Profiling
    # =========================================================================
    print("\n" + "=" * 80)
    print("SUITE D: WORST-20% VS BEST-20% HIGH-SNR PARAMETER PROFILING")
    print("=" * 80)

    high_snr_indices = np.where(high_mask)[0]
    high_bers = final_cache["ber_rot_min"][high_mask]
    high_params = params_val[high_mask]

    sorted_order = np.argsort(high_bers)
    n_high = len(high_bers)
    n_tail = int(round(0.20 * n_high))

    best_20_idx = sorted_order[:n_tail]
    worst_20_idx = sorted_order[-n_tail:]

    print(
        f"Total High-SNR bursts: {n_high} | Best 20% size: {len(best_20_idx)} | Worst 20% size: {len(worst_20_idx)}"
    )

    param_dict = {
        "snr_db": high_params[:, 0],
        "abs_cfo_norm": np.abs(high_params[:, 1]),
        "phase_noise_std": high_params[:, 2],
        "abs_iq_amp_db": np.abs(high_params[:, 3]),
        "abs_iq_phase_deg": np.abs(high_params[:, 4]),
        "rapp_p": high_params[:, 5],
        "rapp_v_sat": high_params[:, 6],
        "abs_dc": np.sqrt(high_params[:, 7] ** 2 + high_params[:, 8] ** 2),
        "multipath_decay": high_params[:, 9],
        "rician_k": high_params[:, 10],
    }

    suite_d_profiling: dict[str, dict[str, float]] = {}
    for p_name, p_vals in param_dict.items():
        best_vals = p_vals[best_20_idx]
        worst_vals = p_vals[worst_20_idx]

        r_p, _ = stats.pearsonr(p_vals, high_bers)
        rho_s, _ = stats.spearmanr(p_vals, high_bers)

        suite_d_profiling[p_name] = {
            "best20_mean": float(np.mean(best_vals)),
            "best20_median": float(np.median(best_vals)),
            "worst20_mean": float(np.mean(worst_vals)),
            "worst20_median": float(np.median(worst_vals)),
            "pearson_r": float(r_p),
            "spearman_rho": float(rho_s),
            "delta_mean": float(np.mean(worst_vals) - np.mean(best_vals)),
            "ratio_mean": float(
                np.mean(worst_vals) / (np.mean(best_vals) + 1e-12)
                if np.mean(best_vals) != 0
                else 1.0
            ),
        }

    # =========================================================================
    # COMPILATION & REPORT GENERATION
    # =========================================================================
    report_data = {
        "metadata": {
            "checkpoint": str(args.checkpoint),
            "step": int(step),
            "num_stages": args.stages,
            "d_model": args.d_model,
            "d_gru": args.d_gru,
            "num_taps": args.num_taps,
            "val_file": str(val_path),
            "num_val_bursts": n_val_bursts,
        },
        "suite_a_stage_progression": stage_progression_metrics,
        "suite_a_cfo_audit": {
            "all_snr": cfo_audit_all,
            "high_snr": cfo_audit_high,
            "conditioned_performance": cfo_conditioned_metrics,
        },
        "suite_a_cycle_slips": cycle_slip_audit,
        "suite_a_residual_dc": residual_dc_audit,
        "suite_b_leave_one_out": suite_b_results,
        "suite_c_isolated_stress": suite_c_results,
        "suite_d_worst_best_profiling": suite_d_profiling,
    }

    # Save JSON report
    json_path = out_dir / "ablation_report.json"
    with open(json_path, "w") as f:
        json.dump(report_data, f, indent=2)
    print(f"\n[Saved JSON Report]: {json_path}")

    # Generate Markdown Report
    md_path = out_dir / "PHASE1_DIAGNOSTIC_REPORT.md"
    generate_markdown_report(md_path, report_data)
    print(f"[Saved Markdown Report]: {md_path}")
    print("\nDiagnostic complete!")


def generate_markdown_report(path: Path, data: dict) -> None:
    sa_stage = data["suite_a_stage_progression"]
    sa_cfo = data["suite_a_cfo_audit"]
    sa_cs = data["suite_a_cycle_slips"]
    sa_dc = data["suite_a_residual_dc"]
    sb = data["suite_b_leave_one_out"]
    sc = data["suite_c_isolated_stress"]
    sd = data["suite_d_worst_best_profiling"]
    meta = data["metadata"]

    final_stage = f"stage_3_{meta['num_stages']}"
    m_high = sa_stage[final_stage]["High_SNR (>=15 dB)"]
    m_all = sa_stage[final_stage]["All_SNR"]

    lines = [
        "# Phase 1B Diagnostic & Forensic Report (PI-DBR v4)",
        "",
        f"**Target Model**: PI-DBR v4 (Step {meta['step']}, Stages={meta['num_stages']}, num_taps={meta['num_taps']})  ",
        f"**Checkpoint**: `{meta['checkpoint']}`  ",
        f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "**Evaluation Mode**: 100% Blind (`y_raw` input only — 0 pilots, 0 oracle inputs)  ",
        "",
        "---",
        "",
        "## Executive Summary: Suite A (High-SNR >= 15 dB and All-SNR)",
        "",
        "| Metric | High-SNR (>=15 dB) | All-SNR |",
        "| :--- | :---: | :---: |",
        f"| **Linear-Avg Rot-Aligned EVM (dB)** | **{m_high['evm_db_linear_avg']:.2f} dB** | **{m_all['evm_db_linear_avg']:.2f} dB** |",
        f"| **Median Burst EVM (dB)** | {m_high['evm_db_median']:.2f} dB | {m_all['evm_db_median']:.2f} dB |",
        f"| **Rot-Min BER (d=0)** | **{m_high['ber_rot_min']:.4f}** | **{m_all['ber_rot_min']:.4f}** |",
        f"| **Rot-Delay-Min BER (d in [-2..2])** | **{m_high['ber_rot_delay_min']:.4f}** | **{m_all['ber_rot_delay_min']:.4f}** |",
        f"| **Windowed-128 BER** | {m_high['ber_windowed']:.4f} | {m_all['ber_windowed']:.4f} |",
        f"| **True Phase Var (rad^2)** | {m_high['true_phase_var']:.4f} | {m_all['true_phase_var']:.4f} |",
        f"| **CFO RMSE** | {sa_cfo['high_snr']['rmse']:.6f} | {sa_cfo['all_snr']['rmse']:.6f} |",
        f"| **CFO MAE** | {sa_cfo['high_snr']['mae']:.6f} | {sa_cfo['all_snr']['mae']:.6f} |",
        f"| **CFO Fail Rate (|err|>0.001)** | **{sa_cfo['high_snr']['catastrophic_fail_rate_0001']*100:.2f}%** | **{sa_cfo['all_snr']['catastrophic_fail_rate_0001']*100:.2f}%** |",
        f"| **Cycle-Slip Burst %** | **{sa_cs['high_snr_pct_bursts_with_slips']:.2f}%** | **{sa_cs['all_snr_pct_bursts_with_slips']:.2f}%** |",
        "",
        "---",
        "",
        "## Suite A: Full Table (High-SNR >= 15 dB and All-SNR)",
        "",
        "| SNR Regime | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO RMSE | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **High-SNR (>= 15 dB)** | **{m_high['evm_db_linear_avg']:.2f}** | {m_high['evm_db_median']:.2f} | **{m_high['ber_rot_min']:.4f}** | **{m_high['ber_rot_delay_min']:.4f}** | {m_high['ber_windowed']:.4f} | {m_high['true_phase_var']:.4f} | {sa_cfo['high_snr']['rmse']:.6f} | {sa_cfo['high_snr']['mae']:.6f} | {sa_cfo['high_snr']['catastrophic_fail_rate_0001']*100:.2f}% | {sa_cs['high_snr_pct_bursts_with_slips']:.2f}% |",
        f"| **All-SNR (Overall)** | **{m_all['evm_db_linear_avg']:.2f}** | {m_all['evm_db_median']:.2f} | **{m_all['ber_rot_min']:.4f}** | **{m_all['ber_rot_delay_min']:.4f}** | {m_all['ber_windowed']:.4f} | {m_all['true_phase_var']:.4f} | {sa_cfo['all_snr']['rmse']:.6f} | {sa_cfo['all_snr']['mae']:.6f} | {sa_cfo['all_snr']['catastrophic_fail_rate_0001']*100:.2f}% | {sa_cs['all_snr_pct_bursts_with_slips']:.2f}% |",
        "",
        "---",
        "",
        "## Suite B: Leave-One-Out (LOO) Impairment Ablation (SNR = 20 dB, N = 512)",
        "",
        "| Condition | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cond_name, res in sb.items():
        bold_prefix = "**" if cond_name in ["Full_All_Impairments", "No_Multipath", "No_PhaseNoise", "No_CFO", "AWGN_Only_20dB"] else ""
        lines.append(
            f"| {bold_prefix}{cond_name}{bold_prefix} | {res['evm_db_linear_avg']:.2f} | {res['evm_db_median']:.2f} | {res['ber_rot_min']:.4f} | {res['ber_rot_delay_min']:.4f} | {res['ber_windowed']:.4f} | {res['true_phase_var']:.4f} | {res['cfo_mae']:.6f} | {res['cfo_fail_rate_0001']*100:.1f}% | {res['cycle_slip_burst_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Suite C: Isolated Single-Impairment Stress Test (SNR = 20 dB, N = 512)",
            "",
            "| Isolated Condition | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for cond_name, res in sc.items():
        bold_prefix = "**" if cond_name in ["Only_Multipath", "Only_PhaseNoise", "Only_CFO_and_Multipath"] else ""
        lines.append(
            f"| {bold_prefix}{cond_name}{bold_prefix} | {res['evm_db_linear_avg']:.2f} | {res['evm_db_median']:.2f} | {res['ber_rot_min']:.4f} | {res['ber_rot_delay_min']:.4f} | {res['ber_windowed']:.4f} | {res['true_phase_var']:.4f} | {res['cfo_mae']:.6f} | {res['cfo_fail_rate_0001']*100:.1f}% | {res['cycle_slip_burst_pct']:.1f}% |"
        )

    # Rank Suite D parameters by absolute Spearman rho
    sorted_sd = sorted(sd.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), reverse=True)

    lines.extend(
        [
            "",
            "---",
            "",
            "## Suite D: Top 5 Correlated Parameters (Worst-20% vs Best-20% High-SNR)",
            "",
            "| Rank | Parameter | Best 20% Mean | Worst 20% Mean | Mean Shift (Delta) | Pearson r | Spearman rho | Sensitivity Assessment |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for rank, (p_name, prof) in enumerate(sorted_sd[:5], start=1):
        sens = (
            "🔥 **Dominant Driver**"
            if abs(prof["spearman_rho"]) > 0.25
            else (
                "⚠️ Secondary Driver"
                if abs(prof["spearman_rho"]) > 0.10
                else "Neutral / Invariant"
            )
        )
        lines.append(
            f"| **#{rank}** | `{p_name}` | {prof['best20_mean']:.4f} | {prof['worst20_mean']:.4f} | {prof['delta_mean']:+.4f} | **{prof['pearson_r']:+.4f}** | **{prof['spearman_rho']:+.4f}** | {sens} |"
        )

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

