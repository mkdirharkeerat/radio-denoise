"""Training and Evaluation Engine for Physics-Inverted Differentiable Blind Receiver (PI-DBR).

Features:
  1. Symmetry-Invariant Supervised Training (consumes batch.tx with C4 alignment loss).
  2. Auxiliary Huber supervision for Stage 1 Welch CFO Synchronizer against true CFO.
  3. Multi-Stage Deep Supervision across all K unrolled equalizer & phase smoother blocks.
  4. Scale-Invariant SNR (SI-SNR) and Differential Phase Coherence regularizers.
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
    compute_c4_alignment_loss,
    compute_differential_phase_loss,
    compute_huber_cfo_loss,
    compute_phase_coherence_loss,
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
    compute_slicing_distances,
    compute_snr_stratified_metrics,
    demap_symbols,
    generate_constellation_figure,
    generate_slicing_distance_figure,
    generate_snr_breakdown_figures,
)


@dataclass
class PIDBRTrainConfig:
    """Hyperparameters and configuration for PI-DBR training."""

    num_steps: int = 50_000
    batch_size: int = 32
    sample_len: int = 1024
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 1500
    val_interval: int = 250
    val_bursts: int = 1024
    val_file: str = "data/validation/val_sobol_16qam_32k.nc"
    modulation: str = "auto"
    checkpoint_dir: str = "checkpoints/pi_dbr"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "pi_dbr_gen9"
    seed: int = 42
    sobol_points: int = 2**18
    resume_from: str | None = None

    # Architecture Hyperparameters
    num_stages: int = 4
    d_model: int = 128
    d_context: int = 64
    d_gru: int = 48
    fir_taps: int = 15

    # Loss Hyperparameters
    lambda_c4: float = 1.0
    lambda_cfo: float = 10.0
    lambda_diff_phase: float = 0.25
    lambda_si_snr: float = 0.01
    deep_supervision: bool = True


def evaluate_pidbr(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 32,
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
        constellation = get_qam_constellation(num_bits=4)

    num_samples = len(rx_full)
    all_denoised = []
    all_f_cfo = []

    @nnx.jit
    def eval_batch(m: nnx.Module, b_rx: jax.Array):
        out = m(b_rx)
        return out["x_hat"], out["f_cfo_hat"]

    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        b_rx = jnp.array(rx_full[i : i + batch_size])
        denoised_batch, cfo_batch = eval_batch(model, b_rx)
        all_denoised.append(np.array(denoised_batch))
        all_f_cfo.append(np.array(cfo_batch))

    total_infer_time = time.perf_counter() - start_infer
    rx_denoised_all = np.concatenate(all_denoised, axis=0)
    f_cfo_hat_all = np.concatenate(all_f_cfo, axis=0)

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
    }

    # Normalized Complex Correlation: |<x_hat, x>| / (||x_hat|| ||x||)
    cross_corr = np.abs(np.sum(rx_denoised_all * np.conj(tx_all), axis=-1))
    norm_xhat = np.sqrt(np.sum(np.abs(rx_denoised_all) ** 2, axis=-1))
    norm_tx = np.sqrt(np.sum(np.abs(tx_all) ** 2, axis=-1))
    corr_coeff = cross_corr / (norm_xhat * norm_tx + 1e-8)
    metrics["normalized_correlation"] = float(np.mean(corr_coeff))

    # Phase Drift and Variance
    cfo_err = np.zeros(len(rx_denoised_all), dtype=np.float32)
    if theta_true is not None:
        cfo_err = np.abs(f_cfo_hat_all.squeeze() - theta_true[:, 1])
        cfo_rmse = np.sqrt(np.mean((f_cfo_hat_all.squeeze() - theta_true[:, 1]) ** 2))
        metrics["cfo_rmse"] = float(cfo_rmse)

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

        # Rotated constellation minimum BER (resolves global 4-fold ambiguity)
        rotated_dict = compute_rotated_demapping_metrics(
            rx_denoised_all, labels_all, constellation, num_bits=num_bits
        )
        metrics.update(rotated_dict)
        metrics["ber_rot_min"] = float(rotated_dict.get("blind/demapped_ber_rotated_min", raw_ber))
        metrics["ser_rot_min"] = float(rotated_dict.get("blind/demapped_ser_rotated_min", metrics["ser"]))
        metrics["best_rotation_deg"] = float(rotated_dict.get("blind/best_rotation_deg", 0.0))

        # Rotation-aligned EVM
        best_rot_deg = metrics["best_rotation_deg"]
        phasor_align = np.exp(-1j * np.deg2rad(best_rot_deg))
        rx_rot_aligned = rx_denoised_all * phasor_align
        metrics["evm_db_rot_aligned"] = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_rot_aligned)))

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
            title_suffix=f"(Step {step} - PI-DBR)",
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
    """Train Physics-Inverted Differentiable Blind Receiver."""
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
        end_value=1e-6,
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
            constellation = get_qam_constellation(num_bits=4)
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
                intermediates = out["intermediate"]

                # 1. Symmetry-Invariant C4 Alignment Loss on Final Output
                l_c4_final = compute_c4_alignment_loss(x_hat, tx)

                # 2. Multi-Stage Deep Supervision across K unrolled blocks
                num_st = len(intermediates)
                l_deep = jnp.array(0.0, dtype=jnp.float32)
                if config.deep_supervision and num_st > 1:
                    for k_idx, z_k in enumerate(intermediates[:-1]):
                        weight = float(k_idx + 1) / float(num_st)
                        l_deep = l_deep + weight * compute_c4_alignment_loss(z_k, tx)

                # 3. Auxiliary Huber Loss on Stage 1 CFO Estimation
                l_cfo = compute_huber_cfo_loss(f_cfo_hat, cfo_true)

                # 4. Phase Tracking Consistency Losses
                l_diff_phase = compute_differential_phase_loss(x_hat, tx)

                # 5. Scale-Invariant Signal-to-Noise Ratio Loss
                l_si_snr = compute_si_snr_loss(x_hat, tx)

                total_loss = (
                    config.lambda_c4 * (l_c4_final + 0.5 * l_deep)
                    + config.lambda_cfo * l_cfo
                    + config.lambda_diff_phase * l_diff_phase
                    + config.lambda_si_snr * l_si_snr
                )

                return total_loss, (l_c4_final, l_deep, l_cfo, l_diff_phase, l_si_snr)

            (
                loss,
                (l_c4, l_deep, l_cfo, l_diff_p, l_si),
            ), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            metrics_tuple = (loss, l_c4, l_deep, l_cfo, l_diff_p, l_si)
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
    key_train = jax.random.key(config.seed)
    key_idx = jax.random.key(config.seed + 1)

    print("=" * 65)
    print("Beginning Training: Physics-Inverted Differentiable Blind Receiver (PI-DBR)")
    print(f"Modulation: {mod.upper()} | Stages: {config.num_stages} | Batch: {config.batch_size}")
    print(f"Aim: {config.experiment_name} | Checkpoints: {ckpt_dir}")
    print("=" * 65)

    pbar = tqdm(total=config.num_steps, initial=start_step, desc="PI-DBR Training", unit="step")
    cur_step = start_step

    while cur_step < config.num_steps:
        key_train, key_chunk = jax.random.split(key_train)
        state, key_idx, cur_step, avg_losses = train_chunk(state, key_chunk, key_idx, cur_step)
        loss, l_c4, l_deep, l_cfo, l_diff_p, l_si = [float(x) for x in avg_losses]

        pbar.update(50)
        pbar.set_postfix(
            loss=f"{loss:.4f}",
            c4=f"{l_c4:.4f}",
            cfo=f"{l_cfo:.5f}",
            phase=f"{l_diff_p:.4f}",
            si=f"{l_si:.2f}",
        )

        logger.log_metrics(
            step=cur_step,
            metrics={
                "train/loss": loss,
                "train/loss_c4": l_c4,
                "train/loss_deep": l_deep,
                "train/loss_cfo": l_cfo,
                "train/loss_diff_phase": l_diff_p,
                "train/loss_si_snr": l_si,
                "train/learning_rate": float(lr_schedule(cur_step)),
            },
        )

        # Validation Step
        if cur_step % config.val_interval < 5 or cur_step >= config.num_steps:
            m_eval, _ = nnx.merge(graphdef, state)
            val_metrics = evaluate_pidbr(
                model=m_eval,
                val_data=val_data,
                batch_size=config.batch_size,
                logger=logger,
                step=cur_step,
            )

            # Log validation metrics
            logger.log_metrics(
                step=cur_step,
                metrics={f"val/{k}": v for k, v in val_metrics.items()},
            )

            val_evm = val_metrics.get("evm_db_rot_aligned", val_metrics.get("evm_db", float("inf")))
            val_ber_rot = val_metrics.get("ber_rot_min", val_metrics.get("ber", 1.0))
            val_corr = val_metrics.get("normalized_correlation", 0.0)

            tqdm.write(
                f"[Step {cur_step:6d}] Rot-EVM: {val_evm:6.2f} dB | "
                f"Rot-Min BER: {val_ber_rot:.4f} | Corr: {val_corr:.4f}"
            )

            if val_evm < best_evm_db or val_ber_rot < best_ber_rot:
                if val_evm < best_evm_db:
                    best_evm_db = val_evm
                if val_ber_rot < best_ber_rot:
                    best_ber_rot = val_ber_rot
                checkpoint_mgr.save(
                    step=cur_step,
                    model=m_eval,
                    extra_metadata={"best_evm_db": best_evm_db, "best_ber_rot": best_ber_rot},
                )
                tqdm.write(f"--> Saved new BEST checkpoint (EVM: {best_evm_db:.2f} dB, BER: {best_ber_rot:.4f})")

    pbar.close()
    checkpoint_mgr.wait_until_finished()
    logger.close()

    return {
        "best_evm_db": best_evm_db,
        "best_ber_rot": best_ber_rot,
        "run_dir": str(logger.run_dir),
    }
