"""Continuous Neural ODE Training Engine: Complex Fourier Neural Operator (C-FNO) + OT-CFM."""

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
from radio_idp.models import CFNONeuralODEFlowEngine
from radio_idp.utils.checkpoint import ModelCheckpointManager
from radio_idp.utils.logger import ExperimentLogger
from radio_idp.utils.metrics import (
    compute_ber,
    compute_bler,
    compute_computational_profile,
    compute_evm,
    compute_evm_db,
    compute_evm_percent,
    compute_gmi,
    compute_phase_drift_and_variance,
    compute_ser,
    compute_sinr_db,
    compute_slicing_distances,
    compute_snr_stratified_metrics,
    compute_thd_compression,
    demap_symbols,
    generate_constellation_figure,
    generate_slicing_distance_figure,
    generate_snr_breakdown_figures,
)


@dataclass
class CFNOTrainConfig:
    """Hyperparameters and configuration for C-FNO Neural ODE Flow Engine training."""

    num_steps: int = 50_000
    batch_size: int = 32
    sample_len: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    val_interval: int = 500
    val_bursts: int = 1024
    val_file: str = "data/validation/val_sobol_16qam_32k.nc"
    checkpoint_dir: str = "checkpoints/cfno_neural_ode"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "cfno_neural_ode_flow"
    seed: int = 42
    sobol_points: int = 2**18
    val_ode_steps: int = 5


def evaluate_cfno(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 32,
    logger: ExperimentLogger | None = None,
    step: int = 0,
    num_ode_steps: int = 5,
) -> dict[str, float]:
    """Evaluate C-FNO Neural ODE Flow Engine on validation set."""
    rx_full = val_data["rx_full"]
    theta_true = val_data.get("params")
    tx_all = val_data.get("tx")
    labels_all = val_data.get("labels")
    constellation = jnp.array(val_data["constellation"]) if "constellation" in val_data else None

    num_samples = len(rx_full)
    all_flow_denoised = []

    @nnx.jit
    def eval_batch(model_eval: nnx.Module, batch_rx: jax.Array, k_prior: jax.Array):
        c = model_eval.extract_conditioning(batch_rx)
        x_flow_real = model_eval.solve_ode(c, num_steps=num_ode_steps, key_prior=k_prior)
        x_flow_complex = x_flow_real[..., 0] + 1j * x_flow_real[..., 1]
        return x_flow_complex

    eval_key = jax.random.key(1234)
    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        eval_key, subk = jax.random.split(eval_key)
        batch_rx = jnp.array(rx_full[i : i + batch_size])
        x_flow = eval_batch(model, batch_rx, subk)
        all_flow_denoised.append(np.array(x_flow))

    total_infer_time = time.perf_counter() - start_infer
    rx_flow_all = np.concatenate(all_flow_denoised, axis=0)

    metrics: dict[str, float] = {}

    # Signal Restoration Metrics
    burst_evm_db_list = []
    burst_ber_list = []
    num_bits = 2
    if constellation is not None:
        num_const = len(constellation)
        num_bits = max(1, round(np.log2(num_const)))

    if tx_all is not None:
        evm_lin = float(compute_evm(jnp.array(tx_all), jnp.array(rx_flow_all)))
        evm_pct = float(compute_evm_percent(jnp.array(tx_all), jnp.array(rx_flow_all)))
        evm_db_val = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_flow_all)))
        sinr_db_val = float(compute_sinr_db(evm_db_val))

        # Raw baseline EVM to compute restoration gain metrics
        raw_evm_db = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_full)))
        gain_evm_db = raw_evm_db - evm_db_val
        gain_evm_pct = float((1.0 - 10.0 ** (evm_db_val / 10.0) / max(10.0 ** (raw_evm_db / 10.0), 1e-12)) * 100.0)

        cfo_err = np.zeros(len(rx_flow_all), dtype=np.float32)
        phase_metrics = compute_phase_drift_and_variance(tx_all, rx_flow_all, cfo_err)
        thd_metrics = compute_thd_compression(tx_all, rx_flow_all)

        metrics["evm/linear"] = evm_lin
        metrics["evm/percent"] = evm_pct
        metrics["evm/db"] = evm_db_val
        metrics["evm/raw_baseline_db"] = raw_evm_db
        metrics["gain/evm_improvement_db"] = gain_evm_db
        metrics["gain/evm_power_reduction_pct"] = gain_evm_pct
        metrics["sinr/db"] = sinr_db_val
        metrics.update(phase_metrics)
        metrics.update(thd_metrics)

        burst_evm_db_arr = np.array(
            jax.vmap(compute_evm_db)(jnp.array(tx_all), jnp.array(rx_flow_all))
        )
        burst_evm_db_list = burst_evm_db_arr.tolist()
    else:
        burst_evm_db_list = [0.0] * num_samples

    # Demodulation Metrics
    if labels_all is not None and constellation is not None:
        pred_labels = np.array(
            jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(rx_flow_all), constellation)
        )
        ser_val = float(compute_ser(jnp.array(labels_all), jnp.array(pred_labels)))
        ber_val = float(compute_ber(jnp.array(labels_all), jnp.array(pred_labels), num_bits=num_bits))
        bler_val = compute_bler(labels_all, pred_labels)
        gmi_val = compute_gmi(ber_val, num_bits=num_bits)
        slicing_dict = compute_slicing_distances(rx_flow_all, constellation)

        metrics["ser/overall"] = ser_val
        metrics["ber/overall"] = ber_val
        metrics["bler/overall"] = bler_val
        metrics["gmi/bits_per_symbol"] = gmi_val
        metrics.update(slicing_dict)

        burst_ber_arr = np.array(
            jax.vmap(compute_ber, in_axes=(0, 0, None))(
                jnp.array(labels_all), jnp.array(pred_labels), num_bits
            )
        )
        burst_ber_list = burst_ber_arr.tolist()
    else:
        burst_ber_list = [0.0] * num_samples

    # Computational Efficiency Profiling
    profile_dict = compute_computational_profile(
        model=model,
        latency_s=total_infer_time,
        burst_len=rx_full.shape[1],
        batch_size=batch_size,
    )
    metrics.update(profile_dict)

    # SNR Stratified Breakdown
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

    # Aim Visualization Figures
    if logger is not None:
        if constellation is not None and tx_all is not None:
            fig_const = generate_constellation_figure(
                tx=tx_all[0],
                rx_hat=rx_flow_all[0],
                constellation=constellation,
                title_suffix=f"(Step {step} - C-FNO Neural ODE)",
            )
            logger.log_figure("constellation_recovery", fig_const, step=step, prefix="val")

            fig_slicing = generate_slicing_distance_figure(
                rx_hat=rx_flow_all[0],
                constellation=constellation,
            )
            logger.log_figure("slicing_distances", fig_slicing, step=step, prefix="val")

    return metrics


def train_cfno(
    model: nnx.Module,
    config: CFNOTrainConfig | None = None,
) -> dict[str, Any]:
    """Train C-FNO Neural ODE Flow Engine end-to-end with Optimal Transport loss."""
    if config is None:
        config = CFNOTrainConfig()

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

    warmup = min(config.warmup_steps, max(1, config.num_steps // 10))
    decay_steps = max(config.num_steps, warmup + 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6,
        peak_value=config.learning_rate,
        warmup_steps=warmup,
        decay_steps=decay_steps,
        end_value=1e-6,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule, weight_decay=config.weight_decay),
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    constellation = radio_idp.get_qam_constellation(4)
    m_power = int(np.log2(config.sobol_points))
    sobol_table = init_sobol_table(m_power=m_power, seed=config.seed)

    graphdef, state = nnx.split((model, optimizer))

    @jax.jit
    def train_chunk(state_in, key_chunk, key_idx_in):
        def step_fn(carry, step_key):
            state_val, k_idx = carry
            k_batch, k_idx_new = jax.random.split(k_idx)

            indices = jax.random.randint(
                k_batch, shape=(config.batch_size,), minval=0, maxval=config.sobol_points
            )
            k_sobol, k_bursts, k_flow_t, k_flow_x0 = jax.random.split(step_key, 4)
            theta = sample_parameters_sobol(k_sobol, sobol_table, indices)

            batch_keys = jax.random.split(k_bursts, config.batch_size)
            tx, _, rx_full, _, _ = jax.vmap(generate_single_burst, in_axes=(0, 0, None, None))(
                batch_keys, theta, constellation, config.sample_len
            )

            # Stationary Gaussian prior: x_0 ~ N(0, I)
            tx_real = jnp.stack([tx.real, tx.imag], axis=-1)  # Target: x_1
            x_0 = jax.random.normal(k_flow_x0, shape=tx_real.shape)  # Source: x_0
            tau = jax.random.uniform(k_flow_t, shape=(config.batch_size, 1, 1))
            x_tau = (1.0 - tau) * x_0 + tau * tx_real
            target_velocity = tx_real - x_0

            m, opt = nnx.merge(graphdef, state_val)

            def loss_fn(m_local):
                c = m_local.extract_conditioning(rx_full)
                v_pred = m_local.predict_velocity(x_tau, c, tau)
                loss_velocity = jnp.mean((v_pred - target_velocity) ** 2)
                return loss_velocity

            loss, grads = nnx.value_and_grad(loss_fn)(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            return (new_state, k_idx_new), loss

        keys = jax.random.split(key_chunk, 10)
        (final_state, final_k_idx), losses = jax.lax.scan(
            step_fn, (state_in, key_idx_in), keys
        )
        return final_state, final_k_idx, jnp.mean(losses)

    val_data = load_validation_bursts(config.val_file, max_bursts=config.val_bursts)

    best_evm_db = float("inf")
    chunk_size = 10
    pbar = tqdm(range(0, config.num_steps, chunk_size), desc="C-FNO Neural ODE Training (Chunks)")

    key = jax.random.key(config.seed)
    key_idx = jax.random.key(config.seed + 1)

    for step_start in pbar:
        key, subkey = jax.random.split(key)
        state, key_idx, avg_loss = train_chunk(state, subkey, key_idx)
        current_step = step_start + chunk_size
        current_lr = float(schedule(current_step))
        loss_val = float(avg_loss)

        logger.log_metrics(
            current_step,
            {
                "loss": loss_val,
                "loss_velocity": loss_val,
                "learning_rate": current_lr,
            },
            prefix="train",
        )
        pbar.set_postfix(
            {
                "flow_loss": f"{loss_val:.4f}",
                "lr": f"{current_lr:.1e}",
            }
        )

        if current_step % config.val_interval == 0 or current_step == config.num_steps:
            nnx.update((model, optimizer), state)
            val_metrics = evaluate_cfno(
                model=model,
                val_data=val_data,
                batch_size=max(config.batch_size, 32),
                logger=logger,
                step=current_step,
                num_ode_steps=config.val_ode_steps,
            )
            logger.log_metrics(current_step, val_metrics, prefix="val")
            val_evm = val_metrics.get("evm/db", float("inf"))

            min_save_step = int(config.num_steps * 0.15)
            if current_step >= min_save_step and val_evm < best_evm_db:
                best_evm_db = val_evm
                checkpoint_mgr.save(
                    current_step,
                    model,
                    opt_state=optimizer,
                    extra_metadata={"val_evm_db": best_evm_db},
                )
            elif val_evm < best_evm_db:
                best_evm_db = val_evm

            pbar.set_postfix(
                {
                    "flow_loss": f"{loss_val:.4f}",
                    "val_evm": f"{val_evm:.2f}dB",
                    "val_ber": f"{val_metrics.get('ber/overall', 0.5):.4f}",
                }
            )

    checkpoint_mgr.wait_until_finished()
    logger.close()

    return {
        "model": model,
        "best_evm_db": best_evm_db,
        "run_dir": str(logger.run_dir),
    }
