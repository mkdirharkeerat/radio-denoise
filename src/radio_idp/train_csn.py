"""Training and Evaluation Engine for Constellation Score Network (CSN) Blind Denoiser."""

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
    compute_constellation_entropy_loss,
    compute_differential_ber_proxy_loss,
    compute_differential_manifold_loss,
    compute_log_power_regularization_loss,
    compute_phase_continuity_loss,
    compute_pilot_anchor_loss,
    compute_power_regularization_loss,
    compute_quadrant_consistency_loss,
    compute_ring_radius_loss,
    compute_soft_manifold_loss,
    compute_voronoi_differential_loss,
    compute_voronoi_manifold_loss,
    get_differential_constellation,
)
from radio_idp.models import ConstellationScoreNetwork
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
    compute_blind_manifold_metrics,
    compute_computational_profile,
    compute_differential_metrics,
    compute_evm,
    compute_evm_db,
    compute_evm_percent,
    compute_gmi,
    compute_phase_drift_and_variance,
    compute_rotated_demapping_metrics,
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
class CSNTrainConfig:
    """Hyperparameters and configuration for Constellation Score Network (CSN) training."""

    num_steps: int = 50_000
    batch_size: int = 32
    sample_len: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    val_interval: int = 500
    val_bursts: int = 1024
    val_file: str = "data/validation/val_sobol_16qam_32k.nc"
    modulation: str = "auto"  # "auto", "qpsk", "16apsk", "16qam", "8psk", etc.
    checkpoint_dir: str = "checkpoints/csn_denoiser"
    log_dir: str = "runs"
    aim_repo: str = "."
    experiment_name: str = "csn_blind_denoiser"
    seed: int = 42
    sobol_points: int = 2**18
    resume_from: str | None = None

    # Manifold Loss Hyperparameters
    sigma_start: float = 1.0
    sigma_end: float = 0.05
    lambda_manifold: float = 1.0
    lambda_diff: float = 0.5
    lambda_diff_start: float = 2.0
    lambda_diff_end: float = 0.5
    lambda_entropy: float = 0.05
    lambda_power: float = 0.05
    lambda_anchor: float = 0.0  # 0.0 for pure blind, >0.0 for single pilot anchor
    lambda_phase_tv: float = 0.1
    lambda_ring: float = 0.0    # Ring radius regularizer (e.g. 0.5 for QPSK unit circle)
    loss_type: str = "soft_centroid"  # "soft_centroid" (v1) or "voronoi" (v2)
    power_loss_type: str = "quadratic"  # "quadratic" (v1) or "log" (v2)

    # v3 Blind 4th-Power and Differential Proxy Hyperparameters
    lambda_quadrant_start: float = 0.0
    lambda_quadrant_end: float = 1.0
    lambda_ber_proxy_start: float = 0.0
    lambda_ber_proxy_end: float = 0.5


def evaluate_csn(
    model: nnx.Module,
    val_data: dict[str, np.ndarray],
    batch_size: int = 32,
    logger: ExperimentLogger | None = None,
    step: int = 0,
) -> dict[str, float]:
    """Evaluate CSN Blind Denoiser across all standard and blind metrics."""
    rx_full = val_data["rx_full"]
    theta_true = val_data.get("params")
    tx_all = val_data.get("tx")
    labels_all = val_data.get("labels")
    constellation = jnp.array(val_data["constellation"]) if "constellation" in val_data else None

    if constellation is None:
        constellation = get_qam_constellation(num_bits=4)

    const_real = jnp.stack([constellation.real, constellation.imag], axis=-1)

    num_samples = len(rx_full)
    all_denoised = []

    @nnx.jit
    def eval_batch(model_eval: nnx.Module, batch_rx: jax.Array, const_arr: jax.Array):
        out = model_eval(batch_rx, const_arr)
        return out["denoised_complex"]

    start_infer = time.perf_counter()

    for i in range(0, num_samples, batch_size):
        batch_rx = jnp.array(rx_full[i : i + batch_size])
        denoised_batch = eval_batch(model, batch_rx, const_real)
        all_denoised.append(np.array(denoised_batch))

    total_infer_time = time.perf_counter() - start_infer
    rx_denoised_all = np.concatenate(all_denoised, axis=0)

    metrics: dict[str, float] = {}

    num_bits = 2
    if constellation is not None:
        num_const = len(constellation)
        num_bits = max(1, round(np.log2(num_const)))

    # 1. Standard Signal Restoration Metrics
    burst_evm_db_list = []
    burst_ber_list = []

    if tx_all is not None:
        evm_lin = float(compute_evm(jnp.array(tx_all), jnp.array(rx_denoised_all)))
        evm_pct = float(compute_evm_percent(jnp.array(tx_all), jnp.array(rx_denoised_all)))
        evm_db_val = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_denoised_all)))
        sinr_db_val = float(compute_sinr_db(evm_db_val))

        raw_evm_db = float(compute_evm_db(jnp.array(tx_all), jnp.array(rx_full)))
        gain_evm_db = raw_evm_db - evm_db_val
        gain_evm_pct = float(
            (1.0 - 10.0 ** (evm_db_val / 10.0) / max(10.0 ** (raw_evm_db / 10.0), 1e-12)) * 100.0
        )

        cfo_err = np.zeros(len(rx_denoised_all), dtype=np.float32)
        phase_metrics = compute_phase_drift_and_variance(tx_all, rx_denoised_all, cfo_err)
        thd_metrics = compute_thd_compression(tx_all, rx_denoised_all)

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
            jax.vmap(compute_evm_db)(jnp.array(tx_all), jnp.array(rx_denoised_all))
        )
        burst_evm_db_list = burst_evm_db_arr.tolist()
    else:
        burst_evm_db_list = [0.0] * num_samples

    # 2. Standard Demodulation Metrics
    if labels_all is not None and constellation is not None:
        pred_labels = np.array(
            jax.vmap(demap_symbols, in_axes=(0, None))(jnp.array(rx_denoised_all), constellation)
        )
        ser_val = float(compute_ser(jnp.array(labels_all), jnp.array(pred_labels)))
        ber_val = float(
            compute_ber(jnp.array(labels_all), jnp.array(pred_labels), num_bits=num_bits)
        )
        bler_val = compute_bler(labels_all, pred_labels)
        gmi_val = compute_gmi(ber_val, num_bits=num_bits)
        slicing_dict = compute_slicing_distances(rx_denoised_all, constellation)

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

    # 3. Blind & Rotation-Invariant Metrics
    if constellation is not None:
        blind_manifold_dict = compute_blind_manifold_metrics(rx_denoised_all, constellation)
        metrics.update(blind_manifold_dict)

    if labels_all is not None and constellation is not None:
        rotated_dict = compute_rotated_demapping_metrics(
            rx_denoised_all, labels_all, constellation, num_bits=num_bits
        )
        metrics.update(rotated_dict)

    if tx_all is not None and constellation is not None:
        diff_dict = compute_differential_metrics(
            rx_denoised_all, tx_all, constellation, num_bits=num_bits, labels=labels_all
        )
        metrics.update(diff_dict)

    # 4. Computational Efficiency Profiling
    profile_dict = compute_computational_profile(
        model=model,
        latency_s=total_infer_time,
        burst_len=rx_full.shape[1],
        batch_size=batch_size,
    )
    metrics.update(profile_dict)

    # 5. SNR Stratified Breakdown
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

    # 6. Aim Visualization Figures
    if logger is not None and constellation is not None and tx_all is not None:
        fig_const = generate_constellation_figure(
            tx=tx_all[0],
            rx_hat=rx_denoised_all[0],
            constellation=constellation,
            title_suffix=f"(Step {step} - CSN Blind Denoiser)",
        )
        logger.log_figure("constellation_recovery", fig_const, step=step, prefix="val")

        fig_slicing = generate_slicing_distance_figure(
            rx_hat=rx_denoised_all[0],
            constellation=constellation,
        )
        logger.log_figure("slicing_distances", fig_slicing, step=step, prefix="val")

    return metrics


def train_csn(
    model: nnx.Module,
    config: CSNTrainConfig | None = None,
) -> dict[str, Any]:
    """Train Constellation Score Network (CSN) blindly without predetermined target sequences."""
    if config is None:
        config = CSNTrainConfig()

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
        else:
            print(f"--> Warning: Could not find checkpoint to resume from '{config.resume_from}'. Starting from scratch.")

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

    # Precompute target constellation and transition dictionary dynamically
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

    const_iq = jnp.stack([constellation.real, constellation.imag], axis=-1)
    diff_const_iq = get_differential_constellation(const_iq)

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

            # Synthesize impaired received bursts from random transmitted data
            # Notice: tx is discarded for loss computation! Model NEVER sees ground truth sequence!
            batch_keys = jax.random.split(k_bursts, config.batch_size)
            _, _, rx_full, _, _ = jax.vmap(generate_single_burst, in_axes=(0, 0, None, None))(
                batch_keys, theta, constellation, config.sample_len
            )

            # Compute annealed sigma and lambda_diff
            progress = jnp.clip(cur_step / float(config.num_steps), 0.0, 1.0)
            sigma_val = config.sigma_end + 0.5 * (config.sigma_start - config.sigma_end) * (
                1.0 + jnp.cos(jnp.pi * progress)
            )
            lambda_diff_val = config.lambda_diff_start * (1.0 - progress) + config.lambda_diff_end * progress
            lambda_quadrant_val = config.lambda_quadrant_start * (1.0 - progress) + config.lambda_quadrant_end * progress
            lambda_ber_proxy_val = config.lambda_ber_proxy_start * (1.0 - progress) + config.lambda_ber_proxy_end * progress

            m, opt = nnx.merge(graphdef, state_val)

            def loss_fn(m_local):
                out = m_local(rx_full, const_iq)
                denoised_iq = out["denoised_iq"]
                denoised_complex = out["denoised_complex"]

                # 1. Manifold Attraction Loss (Voronoi soft-min or v1 soft-centroid)
                if config.loss_type == "voronoi":
                    l_manifold, weights = compute_voronoi_manifold_loss(
                        denoised_iq, const_iq, sigma=sigma_val
                    )
                    l_diff = compute_voronoi_differential_loss(
                        denoised_complex, diff_const_iq, sigma=sigma_val
                    )
                else:
                    l_manifold, weights = compute_soft_manifold_loss(
                        denoised_iq, const_iq, sigma=sigma_val
                    )
                    l_diff = compute_differential_manifold_loss(
                        denoised_complex, diff_const_iq, sigma=sigma_val
                    )

                # 3. Constellation Utilization / Anti-Collapse Entropy Regularizer
                l_entropy = compute_constellation_entropy_loss(weights)

                # 4. Waveform Unit Power Constraint
                if config.power_loss_type == "log":
                    l_power = compute_log_power_regularization_loss(denoised_iq)
                else:
                    l_power = compute_power_regularization_loss(denoised_iq)

                total_loss = (
                    config.lambda_manifold * l_manifold
                    + lambda_diff_val * l_diff
                    + config.lambda_entropy * l_entropy
                    + config.lambda_power * l_power
                )

                # 5. Pilot Anchor Loss on symbol 0 (DEPRECATED: 0.0 for v3)
                l_anchor = jnp.array(0.0, dtype=jnp.float32)
                if config.lambda_anchor > 0.0:
                    l_anchor = compute_pilot_anchor_loss(denoised_iq, const_iq[0], pilot_idx=0)
                    total_loss = total_loss + config.lambda_anchor * l_anchor

                # 6. Phase Continuity TV Regularization Loss
                l_phase_tv = jnp.array(0.0, dtype=jnp.float32)
                if "theta_res" in out and config.lambda_phase_tv > 0.0:
                    l_phase_tv = compute_phase_continuity_loss(out["theta_res"])
                    total_loss = total_loss + config.lambda_phase_tv * l_phase_tv

                # 7. Quadrant Consistency Loss (Blind 4th-power supervision)
                l_quadrant = jnp.array(0.0, dtype=jnp.float32)
                if "quadrant_logits" in out:
                    l_quadrant = compute_quadrant_consistency_loss(
                        denoised_complex,
                        out["quadrant_logits"],
                        const_iq,
                        sigma=sigma_val,
                        phi_base=out.get("phi4_estimate"),
                        theta_quadrant=out.get("theta_quadrant"),
                    )
                    total_loss = total_loss + lambda_quadrant_val * l_quadrant

                # 8. Differential BER Proxy Loss (Max confidence in transition space)
                l_ber_proxy = compute_differential_ber_proxy_loss(
                    denoised_complex, diff_const_iq, sigma=sigma_val
                )
                total_loss = total_loss + lambda_ber_proxy_val * l_ber_proxy

                # 9. Ring Radius Regularization Loss (for constant-modulus or ring-based constellations)
                l_ring = jnp.array(0.0, dtype=jnp.float32)
                if config.lambda_ring > 0.0:
                    l_ring = compute_ring_radius_loss(denoised_iq, target_radius=1.0)
                    total_loss = total_loss + config.lambda_ring * l_ring

                return total_loss, (
                    l_manifold,
                    l_diff,
                    l_entropy,
                    l_power,
                    l_phase_tv,
                    l_anchor,
                    l_quadrant,
                    l_ber_proxy,
                    l_ring,
                )

            (
                loss,
                (
                    loss_man,
                    loss_df,
                    loss_ent,
                    loss_pow,
                    loss_ptv,
                    loss_anc,
                    loss_quad,
                    loss_ber,
                    loss_rng,
                ),
            ), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
            opt.update(m, grads)

            _, new_state = nnx.split((m, opt))
            metrics_tuple = (
                loss,
                loss_man,
                loss_df,
                loss_ent,
                loss_pow,
                loss_ptv,
                loss_anc,
                loss_quad,
                loss_ber,
                loss_rng,
                sigma_val,
                lambda_diff_val,
                lambda_quadrant_val,
                lambda_ber_proxy_val,
            )
            return (new_state, k_idx_new, cur_step + 1), metrics_tuple

        chunk_size = 5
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
    chunk_size = 5
    total_chunks = config.num_steps // chunk_size

    pbar = tqdm(
        range(start_step, config.num_steps, chunk_size),
        initial=start_step // chunk_size,
        total=config.num_steps // chunk_size,
        desc="Training Blind CSN",
    )
    global_step = start_step

    for _ in pbar:
        key_train, subkey = jax.random.split(key_train)
        state, key_idx, global_step, avg_losses = train_chunk(
            state, subkey, key_idx, jnp.int32(global_step)
        )
        global_step = int(global_step)
        (
            l_tot,
            l_man,
            l_df,
            l_ent,
            l_pow,
            l_ptv,
            l_anc,
            l_quad,
            l_ber,
            l_rng,
            sig_cur,
            lam_diff_cur,
            lam_quad_cur,
            lam_ber_cur,
        ) = (float(v) for v in avg_losses)

        cur_lr = float(lr_schedule(global_step))
        logger.log_metrics(
            step=global_step,
            metrics={
                "loss": l_tot,
                "loss_manifold": l_man,
                "loss_diff": l_df,
                "loss_entropy": l_ent,
                "loss_power": l_pow,
                "loss_phase_tv": l_ptv,
                "loss_anchor": l_anc,
                "loss_quadrant": l_quad,
                "loss_ber_proxy": l_ber,
                "loss_ring": l_rng,
                "sigma_anneal": sig_cur,
                "lambda_diff": lam_diff_cur,
                "lambda_quadrant": lam_quad_cur,
                "lambda_ber_proxy": lam_ber_cur,
                "learning_rate": cur_lr,
            },
            prefix="train",
        )

        pbar.set_postfix(
            {
                "loss": f"{l_tot:.4f}",
                "man": f"{l_man:.4f}",
                "quad": f"{l_quad:.4f}",
                "ber_p": f"{l_ber:.4f}",
                "sig": f"{sig_cur:.3f}",
            }
        )

        if global_step % config.val_interval == 0 or global_step >= config.num_steps:
            m_eval, _ = nnx.merge(graphdef, state)
            val_metrics = evaluate_csn(
                model=m_eval,
                val_data=val_data,
                batch_size=config.batch_size,
                logger=logger,
                step=global_step,
            )
            logger.log_metrics(step=global_step, metrics=val_metrics, prefix="val")

            cur_evm_db = val_metrics.get("evm/db", float("inf"))
            cur_ber_rot = val_metrics.get("blind/demapped_ber_rotated_min", 1.0)
            cur_diff_ber = val_metrics.get("blind/diff_ber", float("nan"))

            if cur_evm_db < best_evm_db:
                best_evm_db = cur_evm_db
                checkpoint_mgr.save(
                    step=global_step,
                    model=m_eval,
                    extra_metadata={"val_evm_db": cur_evm_db, "ber_rotated_min": cur_ber_rot},
                )

            diff_ber_str = f" | Diff BER: {cur_diff_ber:.4f}" if not np.isnan(cur_diff_ber) else ""
            pbar.write(
                f"Step {global_step:05d} | Val EVM: {cur_evm_db:.2f} dB | "
                f"Rot-Min BER: {cur_ber_rot:.4f} | Diff EVM: {val_metrics.get('blind/diff_evm_db', 0.0):.2f} dB"
                f"{diff_ber_str}"
            )

    checkpoint_mgr.wait_until_finished()
    logger.close()
    return {
        "best_evm_db": best_evm_db,
        "run_dir": str(logger.run_dir),
    }
