"""Training and Evaluation Engine for Physics-Inverted Differentiable Blind Receiver (PI-DBR v4).

Features:
  1. Symmetry-Invariant Supervised Training (consumes batch.tx with C4 alignment loss).
  2. Auxiliary Huber + Spectral Cross-Entropy supervision for Stage 1 Welch CFO Synchronizer against true CFO.
  3. Multi-Stage Deep Supervision across all K unrolled equalizer & phase smoother blocks.
  4. Multi-Scale Phase Loss, Aligned Symbol Phase Loss, SI-SNR, and CMA dispersion regularizers.
  5. 100% blind inference at deployment time (no pilots, no modulation labels required).
"""

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from tqdm import tqdm

import radio_idp
from radio_idp.dataset import (
    PARAM_NAMES,
    generate_single_burst,
    init_sobol_table,
    load_validation_bursts,
    sample_parameters_sobol,
)
from radio_idp.losses import (
    align_c4_and_delay,
    compute_aligned_symbol_phase_loss,
    compute_c4_alignment_loss,
    compute_cfo_spectral_ce_loss,
    compute_cma_aux_loss,
    compute_huber_cfo_loss,
    compute_multiscale_phase_loss,
    compute_si_snr_loss,
)
from radio_idp.models import PIDBReceiver
from radio_idp.modulation import (
    get_apsk_constellation,
    get_psk_constellation,
    get_qam_constellation,
    get_qpsk_constellation,
)
from radio_idp.utils.checkpoint import ModelCheckpointManager
from radio_idp.utils.logger import ExperimentLogger
from radio_idp.utils.metrics import (
    compute_ber,
    compute_bler,
    compute_computational_profile,
    compute_evm,
    compute_evm_db,
    compute_evm_percent,
    compute_phase_drift_and_variance,
    compute_rotated_demapping_metrics,
    compute_ser,
    compute_sinr_db,
    compute_snr_stratified_metrics,
    demap_symbols,
    generate_constellation_figure,
    generate_slicing_distance_figure,
    generate_snr_breakdown_figures,
)


@dataclass
class PIDBRTrainConfig:
    """Hyperparameters and configuration for PI-DBR v4 training."""

    num_steps: int = 50_000
    batch_size: int = 32
    sample_len: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 1500
    val_interval: int = 1000
    val_bursts: int = 1024
    val_file: str = "data/validation/val_sobol_qpsk_32k.nc"
    modulation: str = "auto"
    checkpoint_dir: str = "checkpoints/pi_dbr"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "v4_cma_wlfir_phasor_6stages"
    seed: int = 42
    sobol_points: int = 2**18
    resume_from: str | None = None

    # Architecture Hyperparameters
    num_stages: int = 6
    d_model: int = 128
    d_context: int = 64
    d_gru: int = 48
    num_taps: int = 21
    fir_taps: int = 21
    cma_steps: int = 16
    max_delay: int = 4

    # Loss Hyperparameters
    deep_supervision: bool = True


def evaluate_pidbr(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 32,
    max_delay: int = 4,
    logger: ExperimentLogger | None = None,
    step: int = 0,
) -> dict[str, float]:
    """Evaluate PI-DBR across standard communication and signal quality metrics."""
    rx_full = val_data["rx_full"]
    theta_true = val_data.get("params")
    tx_all = val_data.get("tx")
    labels_all = val_data.get("labels")
    constellation = jnp.array(val_data["constellation"]) if "constellation" in val_data else None

    if constellation is None:
        constellation = get_qpsk_constellation()

    num_samples = len(rx_full)
    all_denoised = []
    all_f_cfo = []
    all_f_cfo_s1 = []

    @nnx.jit
    def eval_batch(m: nnx.Module, b_rx: jax.Array):
        out = m(b_rx)
        f_s1 = out["f_cfo_stage1"] if "f_cfo_stage1" in out else out["f_cfo_hat"]
        return out["x_hat"], out["f_cfo_hat"], f_s1

    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        b_rx = jnp.array(rx_full[i : i + batch_size])
        denoised_batch, cfo_batch, cfo_s1_batch = eval_batch(model, b_rx)
        all_denoised.append(np.array(denoised_batch))
        all_f_cfo.append(np.array(cfo_batch))
        all_f_cfo_s1.append(np.array(cfo_s1_batch))

    total_infer_time = time.perf_counter() - start_infer
    rx_denoised_all = np.concatenate(all_denoised, axis=0)
    f_cfo_hat_all = np.concatenate(all_f_cfo, axis=0)
    f_cfo_s1_all = np.concatenate(all_f_cfo_s1, axis=0)

    # 1. Base Signal Distortion Metrics
    evm_lin = float(compute_evm(jnp.array(tx_all), jnp.array(rx_denoised_all)))
    evm_pct = float(compute_evm_percent(jnp.array(tx_all), jnp.array(rx_denoised_all)))
    evm_db_val = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_denoised_all)))
    sinr_db_val = float(compute_sinr_db(evm_db_val))

    burst_evm_db_arr = np.array(
        jax.vmap(compute_evm_db)(jnp.array(tx_all), jnp.array(rx_denoised_all))
    )
    burst_evm_db_list = burst_evm_db_arr.tolist()

    metrics: dict[str, float] = {
        "evm_linear": evm_lin,
        "evm_db": evm_db_val,
        "evm_percent": evm_pct,
        "sinr_db": sinr_db_val,
        "evm_db_median": float(np.median(burst_evm_db_arr)),
    }

    # Normalized Complex Correlation: |<x_hat, x>| / (||x_hat|| ||x||)
    cross_corr = np.abs(np.sum(rx_denoised_all * np.conj(tx_all), axis=-1))
    norm_xhat = np.sqrt(np.sum(np.abs(rx_denoised_all) ** 2, axis=-1))
    norm_tx = np.sqrt(np.sum(np.abs(tx_all) ** 2, axis=-1))
    corr_coeff = cross_corr / (norm_xhat * norm_tx + 1e-8)
    metrics["normalized_correlation"] = float(np.mean(corr_coeff))

    # Phase Drift, Variance, and CFO Outlier Audit
    cfo_err = np.zeros(len(rx_denoised_all), dtype=np.float32)
    if theta_true is not None:
        cfo_err = np.abs(f_cfo_hat_all.squeeze() - theta_true[:, 1])
        cfo_s1_err = np.abs(f_cfo_s1_all.squeeze() - theta_true[:, 1])
        cfo_rmse = np.sqrt(np.mean((f_cfo_hat_all.squeeze() - theta_true[:, 1]) ** 2))
        metrics["cfo_rmse"] = float(cfo_rmse)
        metrics["cfo_mae"] = float(np.mean(cfo_err))
        metrics["cfo_fail_rate_0001"] = float(np.mean(cfo_err > 0.001))
        metrics["cfo_stage1_fail_rate_0001"] = float(np.mean(cfo_s1_err > 0.001))

    phase_metrics = compute_phase_drift_and_variance(tx_all, rx_denoised_all, cfo_err)
    metrics.update(phase_metrics)
    metrics["phase_variance_rad2"] = float(phase_metrics.get("phase/sample_to_sample_variance", 0.0))
    metrics["phase_drift_slope_rad"] = float(phase_metrics.get("phase/accumulated_burst_slope_rad", 0.0))

    # 2. Demapping & Demodulation Metrics
    num_bits = int(round(np.log2(len(constellation))))
    pred_labels = np.array(
        jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(rx_denoised_all), constellation)
    )
    burst_ber_list = []

    if labels_all is not None:
        raw_ber = float(compute_ber(jnp.array(labels_all), jnp.array(pred_labels), num_bits=num_bits))
        metrics["ber"] = raw_ber
        metrics["ser"] = float(compute_ser(jnp.array(labels_all), jnp.array(pred_labels)))
        metrics["bler"] = float(compute_bler(labels_all, pred_labels))

        burst_ber_arr = np.array(
            jax.vmap(compute_ber, in_axes=(0, 0, None))(
                jnp.array(labels_all), jnp.array(pred_labels), num_bits
            )
        )
        burst_ber_list = burst_ber_arr.tolist()

        # Rotated constellation minimum BER (resolves global 4-fold ambiguity, d=0)
        rotated_dict = compute_rotated_demapping_metrics(
            rx_denoised_all, labels_all, constellation, num_bits=num_bits
        )
        metrics.update(rotated_dict)
        ber_rot_min_d0 = float(rotated_dict.get("blind/demapped_ber_rotated_min", raw_ber))
        metrics["ber_rot_min"] = ber_rot_min_d0
        metrics["ber_rot_min_d0"] = ber_rot_min_d0
        metrics["ser_rot_min"] = float(rotated_dict.get("blind/demapped_ser_rotated_min", metrics["ser"]))
        metrics["best_rotation_deg"] = float(rotated_dict.get("blind/best_rotation_deg", 0.0))

        # Rotation-aligned EVM
        best_rot_deg = metrics["best_rotation_deg"]
        phasor_align = np.exp(-1j * np.deg2rad(best_rot_deg))
        rx_rot_aligned = rx_denoised_all * phasor_align
        metrics["evm_db_rot_aligned"] = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_rot_aligned)))

        # Rot-Delay-Min BER: searching d in [-max_delay..max_delay] + k in {0..3} on valid window L - 2*max_delay
        seq_len = rx_denoised_all.shape[-1]
        l_valid = seq_len - 2 * max_delay
        target_labels = labels_all[:, max_delay : max_delay + l_valid]
        target_tx = tx_all[:, max_delay : max_delay + l_valid]
        true_bits = np.stack([(target_labels >> b) & 1 for b in reversed(range(num_bits))], axis=-1)
        rotations = np.array([1.0 + 0j, 0.0 + 1j, -1.0 + 0j, 0.0 - 1j], dtype=np.complex64)
        delays = np.arange(-max_delay, max_delay + 1)

        all_cand_bers = []
        all_cand_mses = []
        for d in delays:
            start = max_delay + d
            pred_win = rx_denoised_all[:, start : start + l_valid]
            for rot in rotations:
                pred_rot = pred_win * rot
                diff = pred_rot[..., None] - np.array(constellation)[None, None, :]
                cand_labels = np.argmin(np.abs(diff) ** 2, axis=-1)
                pred_bits = np.stack([(cand_labels >> b) & 1 for b in reversed(range(num_bits))], axis=-1)
                ber_cand = np.mean(pred_bits != true_bits, axis=(-1, -2))
                all_cand_bers.append(ber_cand)
                mse_cand = np.mean(np.abs(pred_rot - target_tx) ** 2, axis=-1)
                all_cand_mses.append(mse_cand)

        min_ber_per_burst = np.min(np.stack(all_cand_bers, axis=0), axis=0)
        metrics["ber_rot_delay_min"] = float(np.mean(min_ber_per_burst))

        best_cand_idx = np.argmin(np.stack(all_cand_mses, axis=0), axis=0)
        min_mse_per_burst = np.take_along_axis(np.stack(all_cand_mses, axis=0), best_cand_idx[None, :], axis=0).squeeze(0)
        ref_pow_aligned = np.mean(np.abs(target_tx) ** 2, axis=-1)
        metrics["evm_db_linear_avg"] = float(10.0 * np.log10(max(np.mean(min_mse_per_burst) / max(np.mean(ref_pow_aligned), 1e-12), 1e-12)))

        # True phase variance of rotated trajectory: mean(var(angle(z_rot * conj(tx)), axis=-1))
        phase_err_traj = np.unwrap(np.angle(rx_rot_aligned * np.conj(tx_all)), axis=-1)
        metrics["true_phase_var"] = float(np.mean(np.var(phase_err_traj, axis=-1)))

    # 3. Computational Profiling
    profile_dict = compute_computational_profile(
        model=model,
        latency_s=total_infer_time,
        burst_len=rx_full.shape[1],
        batch_size=batch_size,
    )
    metrics.update(profile_dict)

    # 4. SNR Stratified Breakdown
    if theta_true is not None:
        snrs = theta_true[:, 0]
        dummy_nrmse = np.zeros(num_samples, dtype=np.float32)
        stratified = compute_snr_stratified_metrics(
            snrs=snrs,
            nrmse_per_burst=dummy_nrmse,
            evm_db_per_burst=np.array(burst_evm_db_list),
            ber_per_burst=np.array(burst_ber_list),
        )
        for regime, r_data in stratified.items():
            for k, v in r_data.items():
                if not np.isnan(v):
                    metrics[f"{regime}/{k}"] = float(v)

        if logger is not None:
            snr_figs = generate_snr_breakdown_figures(stratified)
            for fig_name, fig in snr_figs.items():
                logger.log_figure(fig_name, fig, step=step, prefix="val")

    # 5. Aim Figures
    if logger is not None and constellation is not None and tx_all is not None:
        fig_const = generate_constellation_figure(
            tx=tx_all[0],
            rx_hat=rx_denoised_all[0],
            constellation=constellation,
            title_suffix=f"(Step {step} - PI-DBR v4)",
        )
        logger.log_figure("constellation_recovery", fig_const, step=step, prefix="val")

        fig_slicing = generate_slicing_distance_figure(
            rx_hat=rx_denoised_all[0],
            constellation=constellation,
        )
        logger.log_figure("slicing_distances", fig_slicing, step=step, prefix="val")

    return metrics


def train_pidbr(
    model: PIDBReceiver,
    config: PIDBRTrainConfig | None = None,
) -> dict[str, Any]:
    """Train Physics-Inverted Differentiable Blind Receiver v4."""
    if config is None:
        config = PIDBRTrainConfig()

    logger = ExperimentLogger(
        log_dir=config.log_dir,
        experiment_name=config.experiment_name,
        aim_repo=config.aim_repo,
    )
    logger.log_params(asdict(config))

    ckpt_dir = Path(config.checkpoint_dir) / logger.run_name
    checkpoint_mgr = ModelCheckpointManager(
        directory=ckpt_dir,
        max_to_keep=3,
    )

    start_step = 0
    if config.resume_from is not None:
        resume_arg = str(config.resume_from)
        resume_path = None
        if resume_arg.lower() in ("auto", "latest", "true"):
            ckpt_base = Path(config.checkpoint_dir)
            if ckpt_base.exists():
                runs = sorted(
                    [d for d in ckpt_base.iterdir() if d.is_dir()],
                    key=lambda d: d.stat().st_mtime,
                )
                for candidate in reversed(runs):
                    mgr_check = ModelCheckpointManager(candidate)
                    if mgr_check.latest_step() is not None:
                        resume_path = candidate
                        break
        else:
            cand = Path(resume_arg)
            if cand.exists():
                resume_path = cand

        if resume_path is not None:
            mgr_restore = ModelCheckpointManager(resume_path)
            restored_step, _ = mgr_restore.restore_latest(model=model)
            start_step = restored_step
            print(f"--> Successfully resumed model weights from {resume_path} at step {start_step}!")

    warmup = min(config.warmup_steps, max(1, config.num_steps // 10))
    decay_steps = max(config.num_steps, warmup + 1)
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-7,
        peak_value=config.learning_rate,
        warmup_steps=warmup,
        decay_steps=decay_steps,
        end_value=1e-5,
    )

    opt_transform = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr_schedule, weight_decay=config.weight_decay),
    )
    optimizer = nnx.Optimizer(model, opt_transform, wrt=nnx.Param)

    # Validation dataset
    val_data = load_validation_bursts(config.val_file, max_bursts=config.val_bursts)

    mod = config.modulation.lower().strip()
    if mod == "auto":
        if "constellation" in val_data:
            constellation = jnp.array(val_data["constellation"])
        else:
            constellation = get_qpsk_constellation()
    elif mod in ("qpsk", "4qam"):
        constellation = get_qpsk_constellation()
    elif mod == "16apsk":
        constellation = get_apsk_constellation(num_bits=4, gamma=2.75)
    elif mod == "32apsk":
        constellation = get_apsk_constellation(num_bits=5)
    elif mod == "8psk":
        constellation = get_psk_constellation(num_bits=3)
    elif mod == "16qam":
        constellation = get_qam_constellation(num_bits=4)
    elif mod == "64qam":
        constellation = get_qam_constellation(num_bits=6)
    else:
        raise ValueError(f"Unknown modulation: {config.modulation}")

    r2_nominal = float(jnp.mean(jnp.abs(constellation) ** 4) / jnp.mean(jnp.abs(constellation) ** 2))

    m_power = round(np.log2(config.sobol_points))
    sobol_table = init_sobol_table(m_power=m_power, seed=config.seed)

    graphdef, state = nnx.split((model, optimizer))

    @jax.jit
    def train_chunk(state_in, key_chunk, key_idx_in, step_num):
        def step_fn(carry, step_data):
            state_val, k_idx, cur_step = carry
            step_key, = step_data
            k_batch, k_idx_new = jax.random.split(k_idx)

            indices = jax.random.randint(
                k_batch, shape=(config.batch_size,), minval=0, maxval=config.sobol_points
            )
            k_sobol, k_bursts = jax.random.split(step_key)
            theta = sample_parameters_sobol(k_sobol, sobol_table, indices)
            cfo_true = theta[:, 1:2]

            # Synthesize impaired received bursts alongside clean transmitted symbols (tx)
            batch_keys = jax.random.split(k_bursts, config.batch_size)
            tx, _, rx_full, _, _ = jax.vmap(generate_single_burst, in_axes=(0, 0, None, None))(
                batch_keys, theta, constellation, config.sample_len
            )

            m, opt = nnx.merge(graphdef, state_val)

            def loss_fn(m_local):
                out = m_local(rx_full)
                x_hat = out["x_hat"]
                f_cfo_hat = out["f_cfo_hat"]
                f_cfo_stage1 = out["f_cfo_stage1"]
                df_cfo_stage15 = out["df_cfo_stage15"]
                cfo_logits = out["cfo_logits"]
                res_cfo_logits = out["res_cfo_logits"]
                y_cma = out["y_cma"]
                intermediates = out["intermediate"]

                # 1. Symmetry-Invariant C4 & Delay Alignment Loss on Final Output
                l_c4_final, x_hat_a, x_true_a = align_c4_and_delay(x_hat, tx, max_delay=config.max_delay)

                # 2. Multi-Stage Deep Supervision across K unrolled blocks
                num_st = len(intermediates)
                l_c4_deep = jnp.array(0.0, dtype=jnp.float32)
                if config.deep_supervision and num_st > 1:
                    for k_idx, z_k in enumerate(intermediates[:-1]):
                        weight = float(k_idx + 1) / float(num_st)
                        l_c4_deep = l_c4_deep + weight * compute_c4_alignment_loss(z_k, tx, max_delay=config.max_delay)

                # 3. Auxiliary Huber and Cross-Entropy on Stage 1 CFO
                l_cfo_ce = compute_cfo_spectral_ce_loss(
                    cfo_logits,
                    m_local.cfo_sync.cropped_freqs,
                    cfo_true,
                    temperature=m_local.cfo_sync.temperature,
                    sigma_bins=2.0,
                )
                l_cfo_huber = compute_huber_cfo_loss(f_cfo_stage1, cfo_true, delta=0.001)

                # 4. Stage 1.5 CFO Supervision
                df_cfo_raw = cfo_true.reshape((-1, 1)) - jax.lax.stop_gradient(f_cfo_stage1)
                df_cfo_wrapped = ((df_cfo_raw + 0.125) % 0.25) - 0.125
                df_cfo_target = jnp.clip(df_cfo_wrapped, -0.11, 0.11)
                l_res_cfo_ce = compute_cfo_spectral_ce_loss(
                    res_cfo_logits,
                    m_local.res_cfo_sync.cropped_freqs,
                    df_cfo_target,
                    temperature=m_local.res_cfo_sync.temperature,
                    sigma_bins=1.5,
                )
                l_res_cfo_huber = compute_huber_cfo_loss(df_cfo_stage15, df_cfo_target, delta=0.0005)

                # 5. Phase Tracking Losses
                l_ms_phase = compute_multiscale_phase_loss(x_hat_a, x_true_a, lags=(1, 4, 16, 64))
                l_sym_phase = compute_aligned_symbol_phase_loss(x_hat_a, x_true_a)

                # 6. SI-SNR and CMA Aux Losses
                l_si_snr = compute_si_snr_loss(x_hat_a, x_true_a)
                l_cma_aux = compute_cma_aux_loss(y_cma, r2=r2_nominal)

                total_loss = (
                    1.0 * (l_c4_final + 0.5 * l_c4_deep)
                    + 1.0 * l_cfo_ce
                    + 15.0 * l_cfo_huber
                    + 0.75 * l_res_cfo_ce
                    + 15.0 * l_res_cfo_huber
                    + 0.35 * l_ms_phase
                    + 0.20 * l_sym_phase
                    + 0.02 * l_si_snr
                    + 0.15 * l_cma_aux
                )

                return total_loss, (
                    l_c4_final,
                    l_c4_deep,
                    l_cfo_ce,
                    l_cfo_huber,
                    l_res_cfo_ce,
                    l_res_cfo_huber,
                    l_ms_phase,
                    l_sym_phase,
                    l_si_snr,
                    l_cma_aux,
                )

            (
                loss,
                (l_c4, l_deep, l_ce, l_huber, l_r_ce, l_r_huber, l_ms_p, l_sym_p, l_si, l_cma),
            ), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            metrics_tuple = (loss, l_c4, l_deep, l_ce, l_huber, l_r_ce, l_r_huber, l_ms_p, l_sym_p, l_si, l_cma)
            return (new_state, k_idx_new, cur_step + 1), metrics_tuple

        chunk_size = 50
        keys = jax.random.split(key_chunk, chunk_size)
        (final_state, final_k_idx, final_step), losses_matrix = jax.lax.scan(
            step_fn, (state_in, key_idx_in, step_num), (keys,)
        )
        avg_losses = tuple(jnp.mean(x) for x in losses_matrix)
        return final_state, final_k_idx, final_step, avg_losses

    best_evm_db = float("inf")
    best_ber_rot = 1.0
    best_checkpoint_path = ""
    best_step = 0
    key_train = jax.random.key(config.seed)
    key_idx = jax.random.key(config.seed + 1)

    print("=" * 65)
    print("Beginning Training: Physics-Inverted Differentiable Blind Receiver (PI-DBR v4.1)")
    print(f"Modulation: {mod.upper()} | Stages: {config.num_stages} | Taps: {config.num_taps} | Batch: {config.batch_size}")
    print(f"Aim: {config.experiment_name} | Checkpoints: {ckpt_dir}")
    print("=" * 65)

    pbar = tqdm(total=config.num_steps, initial=start_step, desc="PI-DBR v4.1 Training", unit="step")
    cur_step = start_step

    t_train_start = time.perf_counter()

    while cur_step < config.num_steps:
        key_train, key_chunk = jax.random.split(key_train)
        state, key_idx, cur_step, avg_losses = train_chunk(state, key_chunk, key_idx, cur_step)
        loss, l_c4, l_deep, l_ce, l_huber, l_r_ce, l_r_huber, l_ms_p, l_sym_p, l_si, l_cma = [float(x) for x in avg_losses]

        pbar.update(50)
        pbar.set_postfix(
            loss=f"{loss:.4f}",
            c4=f"{l_c4:.4f}",
            ce=f"{l_ce:.4f}",
            r_ce=f"{l_r_ce:.4f}",
            cfo_h=f"{l_huber:.5f}",
            r_h=f"{l_r_huber:.5f}",
            ms_p=f"{l_ms_p:.4f}",
            cma=f"{l_cma:.4f}",
        )

        logger.log_metrics(
            step=cur_step,
            metrics={
                "train/loss": loss,
                "train/loss_c4": l_c4,
                "train/loss_deep": l_deep,
                "train/loss_cfo_ce": l_ce,
                "train/loss_cfo_huber": l_huber,
                "train/loss_res_cfo_ce": l_r_ce,
                "train/loss_res_cfo_huber": l_r_huber,
                "train/loss_ms_phase": l_ms_p,
                "train/loss_sym_phase": l_sym_p,
                "train/loss_si_snr": l_si,
                "train/loss_cma_aux": l_cma,
                "train/learning_rate": float(lr_schedule(cur_step)),
            },
        )

        # Validation Step
        if cur_step % config.val_interval < 50 or cur_step >= config.num_steps:
            m_eval, _ = nnx.merge(graphdef, state)
            val_metrics = evaluate_pidbr(
                model=m_eval,
                val_data=val_data,
                batch_size=config.batch_size,
                max_delay=config.max_delay,
                logger=logger,
                step=cur_step,
            )

            # Log validation metrics
            logger.log_metrics(
                step=cur_step,
                metrics={f"val/{k}": v for k, v in val_metrics.items()},
            )

            val_evm = val_metrics.get("evm_db_rot_aligned", val_metrics.get("evm_db", float("inf")))
            val_evm_lin = val_metrics.get("evm_db_linear_avg", val_evm)
            val_ber_d0 = val_metrics.get("ber_rot_min_d0", val_metrics.get("ber_rot_min", 1.0))
            val_ber_d = val_metrics.get("ber_rot_delay_min", val_ber_d0)
            val_cfo_fail = val_metrics.get("cfo_fail_rate_0001", 1.0)
            val_cfo_s1_fail = val_metrics.get("cfo_stage1_fail_rate_0001", 1.0)

            tqdm.write(
                f"[Step {cur_step:6d}] Lin-EVM: {val_evm_lin:6.2f} dB | "
                f"Rot-Min BER (d=0): {val_ber_d0:.4f} | Rot-Delay BER: {val_ber_d:.4f} | "
                f"Stage1 CFO Fail: {val_cfo_s1_fail*100:.1f}% | Total CFO Fail: {val_cfo_fail*100:.1f}%"
            )

            # Save checkpoint if new best EVM or BER
            if val_evm_lin < best_evm_db or val_ber_d < best_ber_rot:
                if val_evm_lin < best_evm_db:
                    best_evm_db = val_evm_lin
                if val_ber_d < best_ber_rot:
                    best_ber_rot = val_ber_d
                best_step = cur_step
                checkpoint_mgr.save(
                    step=cur_step,
                    model=m_eval,
                    extra_metadata={
                        "best_evm_db": best_evm_db,
                        "best_ber_rot": best_ber_rot,
                        "best_step": best_step,
                    },
                )
                best_checkpoint_path = str(ckpt_dir / str(cur_step))
                tqdm.write(f"--> Saved new BEST checkpoint (Lin-EVM: {best_evm_db:.2f} dB, BER: {best_ber_rot:.4f}) at {best_checkpoint_path}")

    total_train_time = time.perf_counter() - t_train_start
    pbar.close()
    checkpoint_mgr.wait_until_finished()
    logger.close()

    total_steps_done = cur_step - start_step
    speed_steps_s = total_steps_done / max(total_train_time, 1e-6)

    return {
        "best_evm_db": best_evm_db,
        "best_ber_rot": best_ber_rot,
        "best_step": best_step,
        "best_checkpoint_path": best_checkpoint_path,
        "run_dir": str(logger.run_dir),
        "total_runtime_s": total_train_time,
        "speed_steps_s": speed_steps_s,
    }
