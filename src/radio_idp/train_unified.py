"""Unified End-to-End Training Engine: Joint Parameter Estimation, MMSE Equalization, and Flow Matching."""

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
    LOWER_BOUNDS,
    PARAM_NAMES,
    UPPER_BOUNDS,
    generate_single_burst,
    init_sobol_table,
    load_validation_bursts,
    sample_parameters_sobol,
)
from radio_idp.models import UnifiedRadioIDP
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
    compute_param_metrics_dict,
    compute_phase_drift_and_variance,
    compute_ser,
    compute_sinr_db,
    compute_slicing_distances,
    compute_snr_stratified_metrics,
    compute_thd_compression,
    demap_symbols,
    generate_bias_variance_figure,
    generate_constellation_figure,
    generate_gain_figure,
    generate_nrmse_figure,
    generate_slicing_distance_figure,
    generate_snr_breakdown_figures,
)


@dataclass
class UnifiedTrainConfig:
    """Hyperparameters and execution configuration for Unified Radio-IDP."""

    num_steps: int = 50_000
    batch_size: int = 16
    sample_len: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    val_interval: int = 500
    val_bursts: int = 1024
    val_file: str = "data/validation/val_sobol_16qam_32k.nc"
    checkpoint_dir: str = "checkpoints/unified"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "unified_radio_idp"
    seed: int = 42
    sobol_points: int = 2**18
    lambda_param: float = 1.0
    lambda_taps: float = 1.0
    lambda_flow: float = 0.5
    val_ode_steps: int = 5


def solve_flow_euler(
    model: nnx.Module,
    h_stoch: jax.Array,
    x_cleaned: jax.Array,
    num_steps: int = 5,
    key_prior: jax.Array | None = None,
) -> jax.Array:
    """Integrate velocity field from Gaussian prior x_0 ~ N(0, I) to x_1 using Euler integration."""
    b_size, seq_len, _ = x_cleaned.shape
    dt = 1.0 / num_steps
    if key_prior is not None:
        x = jax.random.normal(key_prior, shape=(b_size, seq_len, 2))
    else:
        x = jnp.zeros((b_size, seq_len, 2), dtype=jnp.float32)

    for step in range(num_steps):
        t_val = step * dt
        t_arr = jnp.full((b_size, 1, 1), t_val, dtype=jnp.float32)
        v = model.predict_velocity(x, x_cleaned, t_arr, h_stoch)
        x = x + dt * v

    return x


def evaluate_unified(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 32,
    logger: ExperimentLogger | None = None,
    step: int = 0,
    num_ode_steps: int = 5,
) -> dict[str, float]:
    """Evaluate Unified model across parameter estimation, MMSE DSP, and Flow Denoised symbols."""
    rx_full = val_data["rx_full"]
    theta_true = val_data["params"]
    tx_all = val_data.get("tx")
    labels_all = val_data.get("labels")
    constellation = jnp.array(val_data["constellation"]) if "constellation" in val_data else None

    num_samples = len(rx_full)
    all_preds = []
    all_cleaned = []
    all_flow_denoised = []

    @nnx.jit
    def eval_batch(model_eval: nnx.Module, batch_rx: jax.Array, k_prior: jax.Array):
        x_in = jax.vmap(radio_idp.extract_features)(batch_rx)
        h_det, h_stoch = model_eval.extract_representations(x_in)
        theta_norm, noise_var, pred_taps = model_eval.predict_parameters(h_det)
        x_cleaned_complex = model_eval.apply_dsp_bridge(
            batch_rx, theta_norm, noise_var, pred_taps, stop_grad_params=True
        )
        x_cleaned_real = jnp.stack([x_cleaned_complex.real, x_cleaned_complex.imag], axis=-1)

        # Integrate flow matching ODE from Gaussian prior
        x_flow_real = solve_flow_euler(
            model_eval, h_stoch, x_cleaned_real, num_steps=num_ode_steps, key_prior=k_prior
        )
        x_flow_complex = x_flow_real[..., 0] + 1j * x_flow_real[..., 1]
        pred_theta = LOWER_BOUNDS + theta_norm * (UPPER_BOUNDS - LOWER_BOUNDS)
        return pred_theta, x_cleaned_complex, x_flow_complex

    eval_key = jax.random.key(1234)
    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        eval_key, subk = jax.random.split(eval_key)
        batch_rx = jnp.array(rx_full[i : i + batch_size])
        p_theta, x_clean, x_flow = eval_batch(model, batch_rx, subk)
        all_preds.append(np.array(p_theta))
        all_cleaned.append(np.array(x_clean))
        all_flow_denoised.append(np.array(x_flow))

    total_infer_time = time.perf_counter() - start_infer

    pred_theta_all = np.concatenate(all_preds, axis=0)
    rx_cleaned_all = np.concatenate(all_cleaned, axis=0)
    rx_flow_all = np.concatenate(all_flow_denoised, axis=0)

    # 1. Parameter Estimation Metrics
    metrics = compute_param_metrics_dict(
        theta_true=theta_true,
        theta_pred=pred_theta_all,
        param_names=PARAM_NAMES,
        lower_bounds=LOWER_BOUNDS,
        upper_bounds=UPPER_BOUNDS,
    )

    diff_norm = (pred_theta_all - theta_true) / np.maximum(
        np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS), 1e-12
    )
    burst_nrmse = np.sqrt(np.mean(diff_norm**2, axis=-1))

    # 2. Signal Restoration Metrics (Evaluated on Final Flow-Denoised Symbols)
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

        cfo_err = pred_theta_all[:, 1] - theta_true[:, 1]
        phase_metrics = compute_phase_drift_and_variance(tx_all, rx_flow_all, cfo_err)
        thd_metrics = compute_thd_compression(tx_all, rx_flow_all)

        # DSP-stage EVM for comparison
        evm_dsp_db = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_cleaned_all)))

        metrics["evm/linear"] = evm_lin
        metrics["evm/percent"] = evm_pct
        metrics["evm/db"] = evm_db_val
        metrics["evm_dsp/db"] = evm_dsp_db
        metrics["sinr/db"] = sinr_db_val
        metrics.update(phase_metrics)
        metrics.update(thd_metrics)

        burst_evm_db_arr = np.array(
            jax.vmap(compute_evm_db)(jnp.array(tx_all), jnp.array(rx_flow_all))
        )
        burst_evm_db_list = burst_evm_db_arr.tolist()
    else:
        burst_evm_db_list = [0.0] * len(pred_theta_all)

    # 3. Demodulation Metrics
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
        burst_ber_list = [0.0] * len(pred_theta_all)

    # 4. Computational Efficiency Profiling
    profile_dict = compute_computational_profile(
        model=model,
        latency_s=total_infer_time,
        burst_len=1024,
        batch_size=batch_size,
    )
    metrics.update(profile_dict)

    # 5. SNR Stratified Breakdown
    snrs = theta_true[:, 0]
    stratified = compute_snr_stratified_metrics(
        snrs=snrs,
        nrmse_per_burst=burst_nrmse,
        evm_db_per_burst=np.array(burst_evm_db_list),
        ber_per_burst=np.array(burst_ber_list),
    )
    for regime, r_data in stratified.items():
        for k, v in r_data.items():
            if not np.isnan(v):
                metrics[f"{regime}/{k}"] = float(v)

    # 6. Aim Visualization Figures
    if logger is not None:
        if constellation is not None and tx_all is not None:
            fig_const = generate_constellation_figure(
                tx=tx_all[0],
                rx_hat=rx_flow_all[0],
                constellation=constellation,
                title_suffix=f"(Step {step} - Flow Denoised)",
            )
            logger.log_figure("constellation_recovery", fig_const, step=step, prefix="val")

            fig_slicing = generate_slicing_distance_figure(
                rx_hat=rx_flow_all[0],
                constellation=constellation,
            )
            logger.log_figure("slicing_distances", fig_slicing, step=step, prefix="val")

        fig_nrmse = generate_nrmse_figure(PARAM_NAMES, metrics)
        logger.log_figure("parameter_nrmse", fig_nrmse, step=step, prefix="val")

        fig_gain = generate_gain_figure(PARAM_NAMES, metrics)
        logger.log_figure("gain_vs_guessing", fig_gain, step=step, prefix="val")

        fig_bv = generate_bias_variance_figure(PARAM_NAMES, metrics, metrics)
        logger.log_figure("bias_variance_breakdown", fig_bv, step=step, prefix="val")

        snr_figs = generate_snr_breakdown_figures(stratified)
        for name, fig in snr_figs.items():
            logger.log_figure(name, fig, step=step, prefix="val")

    return metrics


def train_unified(
    model: nnx.Module,
    config: UnifiedTrainConfig | None = None,
) -> dict[str, Any]:
    """Train Unified Radio-IDP Model with Flax NNX end-to-end."""
    if config is None:
        config = UnifiedTrainConfig()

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
            tx, _, rx_full, _, taps = jax.vmap(generate_single_burst, in_axes=(0, 0, None, None))(
                batch_keys, theta, constellation, config.sample_len
            )

            # Feature extraction: (B, L, 5)
            x_in = jax.vmap(radio_idp.extract_features)(rx_full)
            target_norm = (theta - LOWER_BOUNDS) / (UPPER_BOUNDS - LOWER_BOUNDS)

            # Stationary Gaussian prior for Flow Matching: x_0 ~ N(0, I)
            tx_real = jnp.stack([tx.real, tx.imag], axis=-1)  # Target: x_1
            x_0 = jax.random.normal(k_flow_x0, shape=tx_real.shape)  # Source: x_0
            t = jax.random.uniform(k_flow_t, shape=(config.batch_size, 1, 1))
            x_t = (1.0 - t) * x_0 + t * tx_real
            target_velocity = tx_real - x_0

            m, opt = nnx.merge(graphdef, state_val)

            def loss_fn(m_local):
                # 1. Forward pass with stop-gradient to DSP bridge input
                h_det, h_stoch = m_local.extract_representations(x_in)
                pred_theta_norm, noise_var, pred_taps = m_local.predict_parameters(h_det)

                # Stop gradients from entering parameter and tap heads via DSP bridge
                x_cleaned_complex = m_local.apply_dsp_bridge(
                    rx_full, pred_theta_norm, noise_var, pred_taps, stop_grad_params=True
                )
                x_cleaned_real = jnp.stack([x_cleaned_complex.real, x_cleaned_complex.imag], axis=-1)

                # Predict velocity conditioned on h_stoch and x_cleaned_real
                v_pred = m_local.predict_velocity(x_t, x_cleaned_real, t, h_stoch)

                # Losses
                l_param = jnp.mean((pred_theta_norm - target_norm) ** 2)
                l_taps = jnp.mean(jnp.abs(pred_taps - taps) ** 2)
                l_flow = jnp.mean((v_pred - target_velocity) ** 2)

                total = (
                    config.lambda_param * l_param
                    + config.lambda_taps * l_taps
                    + config.lambda_flow * l_flow
                )
                return total, (l_param, l_taps, l_flow)

            (loss, (loss_param, loss_taps, loss_flow)), grads = nnx.value_and_grad(
                loss_fn, has_aux=True
            )(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            return (new_state, k_idx_new), (loss, loss_param, loss_taps, loss_flow)

        keys = jax.random.split(key_chunk, 50)
        (final_state, final_k_idx), (losses, losses_p, losses_t, losses_f) = jax.lax.scan(
            step_fn, (state_in, key_idx_in), keys
        )
        return (
            final_state,
            final_k_idx,
            jnp.mean(losses),
            jnp.mean(losses_p),
            jnp.mean(losses_t),
            jnp.mean(losses_f),
        )

    val_data = load_validation_bursts(config.val_file, max_bursts=config.val_bursts)

    best_evm_db = float("inf")
    pbar = tqdm(range(0, config.num_steps, 50), desc="Unified Training (Chunks)")

    key = jax.random.key(config.seed)
    key_idx = jax.random.key(config.seed + 1)

    for step_start in pbar:
        key, subkey = jax.random.split(key)
        state, key_idx, avg_loss, avg_loss_param, avg_loss_taps, avg_loss_flow = train_chunk(
            state, subkey, key_idx
        )
        current_step = step_start + 50
        current_lr = float(schedule(current_step))

        loss_val = float(avg_loss)
        loss_param_val = float(avg_loss_param)
        loss_taps_val = float(avg_loss_taps)
        loss_flow_val = float(avg_loss_flow)

        logger.log_metrics(
            current_step,
            {
                "loss": loss_val,
                "loss_param": loss_param_val,
                "loss_taps": loss_taps_val,
                "loss_flow": loss_flow_val,
                "learning_rate": current_lr,
            },
            prefix="train",
        )
        pbar.set_postfix(
            {
                "loss": f"{loss_val:.4f}",
                "flow": f"{loss_flow_val:.4f}",
                "lr": f"{current_lr:.1e}",
            }
        )

        if current_step % config.val_interval == 0 or current_step == config.num_steps:
            nnx.update((model, optimizer), state)
            val_metrics = evaluate_unified(
                model=model,
                val_data=val_data,
                batch_size=max(config.batch_size, 32),
                logger=logger,
                step=current_step,
                num_ode_steps=config.val_ode_steps,
            )
            logger.log_metrics(current_step, val_metrics, prefix="val")
            val_evm = val_metrics.get("evm/db", float("inf"))

            # Save checkpoints only after the first 15% of the run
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
                    "loss": f"{loss_val:.4f}",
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
