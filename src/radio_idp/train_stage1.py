"""Stage 1 training engine: Deterministic Parameter Estimator."""

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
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
    invert_burst,
    load_validation_bursts,
    sample_parameters_sobol,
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
class Stage1TrainConfig:
    """Hyperparameters and execution configuration for Stage 1 training."""

    num_steps: int = 10_000
    batch_size: int = 64
    sample_len: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    val_interval: int = 500
    val_bursts: int = 2048
    val_file: str = "data/validation/val_sobol_qpsk_32k.nc"
    checkpoint_dir: str = "checkpoints/stage1"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "stage1_estimator"
    seed: int = 42
    sobol_points: int = 2**18
    lambda_physics: float = 0.05
    lambda_taps: float = 1.0
    use_physics_loss: bool = True
    physics_warmup_steps: int = 2500


def stage1_loss_fn(
    model: nnx.Module,
    x_in: jax.Array,
    theta_norm_target: jax.Array,
    taps_target: jax.Array | None = None,
    tx_target: jax.Array | None = None,
    rx_full: jax.Array | None = None,
    lambda_physics: float = 1.0,
    lambda_taps: float = 1.0,
    use_physics_loss: bool = True,
) -> jax.Array:
    """Compute combined loss: parameter MSE + channel taps loss + differentiable constellation loss."""
    out = model(x_in)
    if isinstance(out, tuple):
        pred_theta_norm, pred_taps = out
    else:
        pred_theta_norm, pred_taps = out, None

    loss = jnp.mean((pred_theta_norm - theta_norm_target) ** 2)

    if pred_taps is not None and taps_target is not None:
        loss = loss + lambda_taps * jnp.mean(jnp.abs(pred_taps - taps_target) ** 2)

    if use_physics_loss and tx_target is not None and rx_full is not None:
        pred_theta = LOWER_BOUNDS + pred_theta_norm * (UPPER_BOUNDS - LOWER_BOUNDS)
        taps_for_inv = pred_taps if pred_taps is not None else taps_target
        if taps_for_inv is None:
            taps_for_inv = jnp.broadcast_to(
                jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64), (x_in.shape[0], 3)
            )
        x_hat = jax.vmap(invert_burst, in_axes=(0, 0, 0))(rx_full, pred_theta, taps_for_inv)
        loss = loss + lambda_physics * jnp.mean(jnp.abs(tx_target - x_hat) ** 2)

    return loss


@nnx.jit
def stage1_train_step(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    x_in: jax.Array,
    theta_norm_target: jax.Array,
) -> jax.Array:
    """Single JIT-compiled optimization step for Stage 1."""
    grad_fn = nnx.value_and_grad(stage1_loss_fn)
    loss, grads = grad_fn(model, x_in, theta_norm_target)
    optimizer.update(model, grads)
    return loss


def evaluate_stage1(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 16,
    logger: ExperimentLogger | None = None,
    step: int = 0,
) -> dict[str, float]:
    """Evaluate Stage 1 across Parameter Estimation, Signal Restoration, and Demodulation Tiers.

    Logs all scalar metrics and visualization figures to Aim ML when a logger is provided.
    """
    rx_full = val_data["rx_full"]
    theta_true = val_data["params"]
    tx_all = val_data.get("tx")
    labels_all = val_data.get("labels")
    constellation = jnp.array(val_data["constellation"]) if "constellation" in val_data else None

    num_samples = len(rx_full)
    all_preds = []
    all_cleaned = []

    @nnx.jit
    def predict_batch(model: nnx.Module, x_batch: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = model(x_batch)
        if isinstance(out, tuple):
            u_pred, pred_taps = out
        else:
            u_pred = out
            pred_taps = jnp.broadcast_to(
                jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64), (x_batch.shape[0], 3)
            )
        pred_theta = LOWER_BOUNDS + u_pred * (UPPER_BOUNDS - LOWER_BOUNDS)
        return pred_theta, pred_taps

    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        batch_rx = jnp.array(rx_full[i : i + batch_size])
        x_in = jax.vmap(radio_idp.extract_features)(batch_rx)
        pred_theta, pred_taps = predict_batch(model, x_in)
        all_preds.append(np.array(pred_theta))

        # Perform physical inversion using the actual estimated complex channel tap vector
        batch_cleaned = jax.vmap(invert_burst, in_axes=(0, 0, 0))(
            batch_rx, pred_theta, pred_taps
        )
        # Apply DD-PLL / Costas loop post-inversion to eliminate residual CFO spinning
        batch_cleaned = jax.vmap(radio_idp.dd_pll_carrier_tracking, in_axes=(0, None))(
            batch_cleaned, constellation
        )
        all_cleaned.append(np.array(batch_cleaned))

    end_infer = time.perf_counter()
    infer_duration_s = max(end_infer - start_infer, 1e-6)

    pred_all = np.concatenate(all_preds, axis=0)
    rx_cleaned_all = np.concatenate(all_cleaned, axis=0)
    theta_true_eval = theta_true[: len(pred_all)]

    # 1. Tier 1: Parameter Estimation Accuracy
    metrics = compute_param_metrics_dict(
        theta_true=theta_true_eval,
        theta_pred=pred_all,
        param_names=PARAM_NAMES,
        lower_bounds=LOWER_BOUNDS,
        upper_bounds=UPPER_BOUNDS,
    )

    # Compute burst-level NRMSE for stratification
    diff_norm = (pred_all - theta_true_eval) / np.maximum(
        np.array(UPPER_BOUNDS) - np.array(LOWER_BOUNDS), 1e-12
    )
    burst_nrmse = np.sqrt(np.mean(diff_norm**2, axis=-1))

    # 2. Tier 2: Physical Signal Restoration Metrics
    burst_evm_db_list = []
    burst_ber_list = []
    num_bits = 2
    if constellation is not None:
        num_const = len(constellation)
        num_bits = max(1, round(np.log2(num_const)))

    if tx_all is not None:
        tx_eval = tx_all[: len(rx_cleaned_all)]
        evm_lin = float(compute_evm(jnp.array(tx_eval), jnp.array(rx_cleaned_all)))
        evm_pct = float(compute_evm_percent(jnp.array(tx_eval), jnp.array(rx_cleaned_all)))
        evm_db = float(compute_evm_db(jnp.array(tx_eval), jnp.array(rx_cleaned_all)))
        sinr_db = float(compute_sinr_db(evm_db))

        metrics["evm/linear"] = evm_lin
        metrics["evm/percent"] = evm_pct
        metrics["evm/db"] = evm_db
        metrics["sinr/db"] = sinr_db

        # Phase drift and sample-to-sample phase error variance
        cfo_err = pred_all[:, 1] - theta_true_eval[:, 1]
        phase_metrics = compute_phase_drift_and_variance(tx_eval, rx_cleaned_all, cfo_err)
        metrics.update(phase_metrics)

        # Non-linear Rapp compression / distortion index
        thd_metrics = compute_thd_compression(tx_eval, rx_cleaned_all)
        metrics.update(thd_metrics)

        # Vectorized burst-level EVM calculation (instant GPU execution)
        burst_evm_db_arr = np.array(
            jax.vmap(compute_evm_db)(jnp.array(tx_eval), jnp.array(rx_cleaned_all))
        )
        burst_evm_db_list = burst_evm_db_arr.tolist()
    else:
        burst_evm_db_list = [0.0] * len(pred_all)

    # 3. Tier 3: Communications & Demodulation Metrics
    if labels_all is not None and constellation is not None:
        labels_eval = labels_all[: len(rx_cleaned_all)]
        pred_labels = np.array(
            jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(rx_cleaned_all), constellation)
        )
        ser = float(compute_ser(jnp.array(labels_eval), jnp.array(pred_labels)))
        ber = float(compute_ber(jnp.array(labels_eval), jnp.array(pred_labels), num_bits=num_bits))
        bler = compute_bler(labels_eval, pred_labels)
        slicing_metrics = compute_slicing_distances(rx_cleaned_all, constellation)
        gmi = compute_gmi(ber, num_bits=num_bits)

        metrics["ser/overall"] = ser
        metrics["ber/overall"] = ber
        metrics["bler/overall"] = bler
        metrics["gmi/bits_per_symbol"] = gmi
        metrics.update(slicing_metrics)

        # Vectorized burst-level BER calculation (instant GPU execution)
        burst_ber_arr = np.array(
            jax.vmap(compute_ber, in_axes=(0, 0, None))(
                jnp.array(labels_eval), jnp.array(pred_labels), num_bits
            )
        )
        burst_ber_list = burst_ber_arr.tolist()
    else:
        burst_ber_list = [0.0] * len(pred_all)

    # 4. Tier 4: SNR-Stratified Regimes Breakdown
    snrs = theta_true_eval[:, 0]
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

    # 5. Tier 5: Computational & Deployment Profiles
    profile_metrics = compute_computational_profile(
        model=model,
        latency_s=infer_duration_s,
        burst_len=1024,
        batch_size=num_samples,
    )
    metrics.update(profile_metrics)

    # 6. Generate and Log Apt Figures to AIM ML
    if logger is not None:
        if tx_all is not None and constellation is not None:
            # 1 plot: Constellation Recovery (Inverted symbols + Target grid)
            fig_const = generate_constellation_figure(
                rx_hat=rx_cleaned_all[0],
                constellation=constellation,
                title_suffix=f"(Step {step})",
            )
            logger.log_figure("constellation_recovery", fig_const, step=step, prefix="val")

            # 1 plot: Slicing Distance Histogram
            fig_slicing = generate_slicing_distance_figure(
                rx_hat=rx_cleaned_all[0],
                constellation=constellation,
            )
            logger.log_figure("slicing_distances", fig_slicing, step=step, prefix="val")

        # 1 plot: Parameter NRMSE
        fig_nrmse = generate_nrmse_figure(PARAM_NAMES, metrics)
        logger.log_figure("parameter_nrmse", fig_nrmse, step=step, prefix="val")

        # 1 plot: Relative Gain vs. Guessing (%)
        fig_gain = generate_gain_figure(PARAM_NAMES, metrics)
        logger.log_figure("gain_vs_guessing", fig_gain, step=step, prefix="val")

        # 1 plot: Parameter Bias vs. Variance Decomposition
        fig_bv = generate_bias_variance_figure(PARAM_NAMES, metrics, metrics)
        logger.log_figure("bias_variance_breakdown", fig_bv, step=step, prefix="val")

        # 1 plot per figure for SNR breakdowns
        snr_figs = generate_snr_breakdown_figures(stratified)
        for name, fig in snr_figs.items():
            logger.log_figure(name, fig, step=step, prefix="val")

    return metrics


def train_stage1(
    model: nnx.Module,
    config: Stage1TrainConfig | None = None,
) -> dict[str, Any]:
    """Train a Stage 1 Parameter Estimator model with Flax NNX.

    Args:
        model: Any nnx.Module accepting input of shape (B, L, 2) and outputting (B, 11).
        config: Optional configuration dataclass.

    Returns:
        Dictionary containing trained model, best validation NRMSE, and run directory.
    """
    if config is None:
        config = Stage1TrainConfig()

    logger = ExperimentLogger(
        log_dir=config.log_dir,
        experiment_name=config.experiment_name,
        aim_repo=config.aim_repo,
    )
    logger.log_params(asdict(config))

    # Distinct checkpoint subfolder per run (based on run_name) to prevent overwriting
    ckpt_dir = Path(config.checkpoint_dir) / logger.run_name
    checkpoint_mgr = ModelCheckpointManager(
        directory=ckpt_dir,
        max_to_keep=3,
    )

    # Optax schedule and optimizer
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

    # Setup on-the-fly streaming generator configurations
    constellation = radio_idp.get_qam_constellation(4)
    m_power = int(np.log2(config.sobol_points))
    sobol_table = init_sobol_table(m_power=m_power, seed=config.seed)

    graphdef, state = nnx.split((model, optimizer))

    @jax.jit
    def train_chunk(state, key, key_idx, current_lambda_phys):
        def step_fn(carry, step_key):
            state_val, k_idx = carry
            k_batch, k_idx_new = jax.random.split(k_idx)

            indices = jax.random.randint(
                k_batch, shape=(config.batch_size,), minval=0, maxval=config.sobol_points
            )
            k_sobol, k_bursts = jax.random.split(step_key)
            theta = sample_parameters_sobol(k_sobol, sobol_table, indices)

            batch_keys = jax.random.split(k_bursts, config.batch_size)
            tx, _, rx_full, _, taps = jax.vmap(generate_single_burst, in_axes=(0, 0, None, None))(
                batch_keys, theta, constellation, config.sample_len
            )

            x_in = jax.vmap(radio_idp.extract_features)(rx_full)
            target = (theta - LOWER_BOUNDS) / (UPPER_BOUNDS - LOWER_BOUNDS)

            m, opt = nnx.merge(graphdef, state_val)

            def loss_fn(m_local):
                out = m_local(x_in)
                if isinstance(out, tuple):
                    pred_u, pred_taps = out
                else:
                    pred_u, pred_taps = out, None

                loss_param = jnp.mean((pred_u - target) ** 2)
                loss_taps = 0.0
                if pred_taps is not None:
                    loss_taps = config.lambda_taps * jnp.mean(jnp.abs(pred_taps - taps) ** 2)

                loss_phys = 0.0
                if config.use_physics_loss:
                    pred_theta = LOWER_BOUNDS + pred_u * (UPPER_BOUNDS - LOWER_BOUNDS)
                    taps_inv = pred_taps if pred_taps is not None else taps
                    x_hat = jax.vmap(invert_burst, in_axes=(0, 0, 0))(rx_full, pred_theta, taps_inv)
                    loss_phys = current_lambda_phys * jnp.mean(jnp.abs(tx - x_hat) ** 2)

                total_loss = loss_param + loss_taps + loss_phys
                return total_loss, (loss_param, loss_taps, loss_phys)

            (loss, (loss_param, loss_taps, loss_phys)), grads = nnx.value_and_grad(
                loss_fn, has_aux=True
            )(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            return (new_state, k_idx_new), (loss, loss_param, loss_taps, loss_phys)

        keys = jax.random.split(key, 50)
        (final_state, final_k_idx), (losses, losses_param, losses_taps, losses_phys) = jax.lax.scan(
            step_fn, (state, key_idx), keys
        )
        return (
            final_state,
            final_k_idx,
            jnp.mean(losses),
            jnp.mean(losses_param),
            jnp.mean(losses_taps),
            jnp.mean(losses_phys),
        )

    # Load validation data slice
    val_data = load_validation_bursts(config.val_file, max_bursts=config.val_bursts)

    best_nrmse = float("inf")
    pbar = tqdm(range(0, config.num_steps, 50), desc="Stage 1 Training (Chunks)")

    key = jax.random.key(config.seed)
    key_idx = jax.random.key(config.seed + 1)

    for step_start in pbar:
        # Curriculum: zero physics loss during warm-up steps, then ramp up to lambda_physics
        current_step = step_start + 50
        if config.use_physics_loss:
            if current_step <= config.physics_warmup_steps:
                cur_lambda_phys = 0.0
            else:
                # Linear ramp-up over the next 2,500 steps to prevent sudden gradient shock
                ramp_steps = max(1, config.physics_warmup_steps)
                progress = min(1.0, (current_step - config.physics_warmup_steps) / ramp_steps)
                cur_lambda_phys = float(config.lambda_physics * progress)
        else:
            cur_lambda_phys = 0.0

        key, subkey = jax.random.split(key)
        (
            state,
            key_idx,
            avg_loss,
            avg_loss_param,
            avg_loss_taps,
            avg_loss_phys,
        ) = train_chunk(state, subkey, key_idx, cur_lambda_phys)
        loss_val = float(avg_loss)
        loss_param_val = float(avg_loss_param)
        loss_taps_val = float(avg_loss_taps)
        loss_phys_val = float(avg_loss_phys)

        current_lr = float(schedule(current_step))

        # Primary Aim ML dashboard tracking
        logger.log_metrics(
            current_step,
            {
                "loss": loss_val,
                "loss_param": loss_param_val,
                "loss_taps": loss_taps_val,
                "loss_physics": loss_phys_val,
                "learning_rate": current_lr,
            },
            prefix="train",
        )
        pbar.set_postfix(
            {
                "loss": f"{loss_val:.4f}",
                "phys": f"{loss_phys_val:.4f}",
                "lr": f"{current_lr:.1e}",
            }
        )

        if current_step % config.val_interval == 0 or current_step == config.num_steps:
            nnx.update((model, optimizer), state)
            val_metrics = evaluate_stage1(
                model=model,
                val_data=val_data,
                batch_size=max(config.batch_size, 64),
                logger=logger,
                step=current_step,
            )
            logger.log_metrics(current_step, val_metrics, prefix="val")
            nrmse_mean = val_metrics.get("nrmse/mean", float("inf"))

            # Only save checkpoints after the first 15% of the run has elapsed
            min_save_step = int(config.num_steps * 0.15)
            if current_step >= min_save_step and nrmse_mean < best_nrmse:
                best_nrmse = nrmse_mean
                checkpoint_mgr.save(
                    current_step,
                    model,
                    opt_state=optimizer,
                    extra_metadata={"val_nrmse": best_nrmse},
                )
            elif nrmse_mean < best_nrmse:
                best_nrmse = nrmse_mean

            pbar.set_postfix(
                {
                    "train_loss": f"{loss_val:.5f}",
                    "val_nrmse": f"{nrmse_mean:.4f}",
                }
            )

    checkpoint_mgr.wait_until_finished()
    logger.close()

    return {
        "model": model,
        "best_nrmse": best_nrmse,
        "run_dir": str(logger.run_dir),
    }
