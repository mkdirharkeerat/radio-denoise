"""Blind Constellation Score and Manifold Loss Functions for radio-IDP.

These loss functions operate completely blindly without requiring ground-truth
transmitted sequences (tx) during training.
"""

import jax
import jax.numpy as jnp


def compute_soft_manifold_loss(
    denoised_iq: jax.Array,
    constellation_iq: jax.Array,
    sigma: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute soft-assignment constellation manifold attraction loss (v1 soft-centroid)."""
    # (B, L, 1, 2) - (1, 1, M, 2) -> (B, L, M, 2)
    diff = denoised_iq[:, :, None, :] - constellation_iq[None, None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)  # (B, L, M)

    sigma_safe = jnp.maximum(sigma, 0.01)
    weights = jax.nn.softmax(-dist_sq / (2.0 * (sigma_safe**2)), axis=-1)  # (B, L, M)

    # Soft centroid on the constellation manifold
    # einsum: (B, L, M) x (M, 2) -> (B, L, 2)
    soft_centroid = jnp.einsum("blm,md->bld", weights, constellation_iq)

    loss = jnp.mean(jnp.sum((denoised_iq - soft_centroid) ** 2, axis=-1))
    return loss, weights


def compute_voronoi_manifold_loss(
    denoised_iq: jax.Array,
    constellation_iq: jax.Array,
    sigma: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute soft-min Voronoi constellation manifold distance loss (v2).

    Unlike soft-centroid loss (which evaluates to 0 at the origin due to constellation symmetry),
    soft-min Voronoi loss computes the expected squared distance from each denoised point to the
    constellation alphabet:
        L = mean_{b,l} [ sum_m w_{b,l,m} * ||y_{b,l} - c_m||^2 ]

    At the origin (0, 0), this evaluates to the mean constellation symbol power (~1.0 or ~0.2
    for normalized alphabets), providing a persistent repulsive gradient that propels predictions
    outward toward actual constellation clusters.
    """
    diff = denoised_iq[:, :, None, :] - constellation_iq[None, None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)  # (B, L, M)

    sigma_safe = jnp.maximum(sigma, 0.01)
    weights = jax.nn.softmax(-dist_sq / (2.0 * (sigma_safe**2)), axis=-1)  # (B, L, M)

    # Expected distance to nearest constellation symbols
    soft_min_dist = jnp.sum(weights * dist_sq, axis=-1)  # (B, L)
    loss = jnp.mean(soft_min_dist)
    return loss, weights


def get_differential_constellation(constellation_iq: jax.Array) -> jax.Array:
    """Precompute unique pairwise transition products for differential constellation loss.

    Args:
        constellation_iq: Real IQ constellation coordinates of shape (M, 2).

    Returns:
        Array of shape (K, 2) containing unique transition products c_i * conj(c_j).
    """
    import numpy as np

    c_complex = np.array(constellation_iq[:, 0] + 1j * constellation_iq[:, 1])
    diff_matrix = c_complex[:, None] * np.conj(c_complex[None, :])
    diff_flat = diff_matrix.ravel()
    unique_pts = np.unique(np.round(diff_flat, 4))
    return jnp.stack([jnp.array(unique_pts.real), jnp.array(unique_pts.imag)], axis=-1)


def compute_differential_manifold_loss(
    denoised_complex: jax.Array,
    diff_constellation_iq: jax.Array,
    sigma: float | jax.Array,
) -> jax.Array:
    """Compute soft-assignment loss on differential symbol transitions.

    Invariant to global constant phase rotations:
    d_k = x_k * conj(x_{k-1}).

    Args:
        denoised_complex: Denoised complex burst of shape (B, L).
        diff_constellation_iq: Real IQ coordinates of transition alphabet of shape (K, 2).
        sigma: Kernel bandwidth.

    Returns:
        Scalar differential manifold loss.
    """
    # Successive transition products: (B, L-1)
    d_seq = denoised_complex[:, 1:] * jnp.conj(denoised_complex[:, :-1])
    d_iq = jnp.stack([d_seq.real, d_seq.imag], axis=-1)  # (B, L-1, 2)

    loss, _ = compute_soft_manifold_loss(d_iq, diff_constellation_iq, sigma=sigma)
    return loss


def compute_voronoi_differential_loss(
    denoised_complex: jax.Array,
    diff_constellation_iq: jax.Array,
    sigma: float | jax.Array,
) -> jax.Array:
    """Compute soft-min Voronoi loss on differential symbol transitions.

    Invariant to global constant phase rotations:
        d_k = x_k * conj(x_{k-1}).
    """
    d_seq = denoised_complex[:, 1:] * jnp.conj(denoised_complex[:, :-1])
    d_iq = jnp.stack([d_seq.real, d_seq.imag], axis=-1)  # (B, L-1, 2)

    loss, _ = compute_voronoi_manifold_loss(d_iq, diff_constellation_iq, sigma=sigma)
    return loss


def compute_constellation_entropy_loss(weights: jax.Array) -> jax.Array:
    """Penalize constellation collapse by encouraging uniform utilization of all M symbols.

    Computes KL divergence from empirical symbol assignment distribution to uniform distribution.

    Args:
        weights: Soft assignment weights of shape (B, L, M).

    Returns:
        Scalar KL divergence loss. D_KL >= 0, equals 0 when all symbols are equally used.
    """
    m_classes = weights.shape[-1]
    # Average assignment across the batch and sequence: (M,)
    mean_weights = jnp.mean(weights, axis=(0, 1))

    # KL(p || uniform) = sum p_m * log(p_m * M)
    kl_div = jnp.sum(mean_weights * jnp.log(m_classes * mean_weights + 1e-12))
    return kl_div


def compute_power_regularization_loss(denoised_iq: jax.Array, target_power: float = 1.0) -> jax.Array:
    """Penalize average power drift from nominal unit power (quadratic penalty)."""
    power = jnp.mean(denoised_iq[..., 0] ** 2 + denoised_iq[..., 1] ** 2)
    return (power - target_power) ** 2


def compute_log_power_regularization_loss(
    denoised_iq: jax.Array,
    target_power: float = 1.0,
) -> jax.Array:
    """Penalize power deviations using symmetric log-space penalty: (log(P / target_power))^2.

    As P -> 0, log(P) -> -inf, creating an asymptotically steep barrier that
    strictly prevents amplitude collapse into the origin.
    """
    power = jnp.mean(denoised_iq[..., 0] ** 2 + denoised_iq[..., 1] ** 2)
    power_safe = jnp.maximum(power, 1e-6)
    log_ratio = jnp.log(power_safe / target_power)
    return log_ratio ** 2


def compute_pilot_anchor_loss(
    denoised_iq: jax.Array,
    anchor_iq: jax.Array,
    pilot_idx: int = 0,
) -> jax.Array:
    """Anchor a single pilot symbol to break rotational quadrant ambiguity.

    Args:
        denoised_iq: Denoised sequence (B, L, 2).
        anchor_iq: Known pilot coordinate (2,).
        pilot_idx: Index of pilot symbol (default: 0).

    Returns:
        Scalar MSE between denoised symbol at pilot_idx and anchor coordinate.
    """
    return jnp.mean((denoised_iq[:, pilot_idx, :] - anchor_iq[None, :]) ** 2)


def compute_phase_continuity_loss(theta_res: jax.Array) -> jax.Array:
    """Compute total variation penalty on residual phase increments to enforce temporal smoothness.

    Computes the mean squared second-order difference (acceleration / jerk penalty):
        vel = diff(theta_res, axis=1)
        acc = diff(vel, axis=1)
        loss = mean(acc^2)

    Args:
        theta_res: Cumulative residual phase array of shape (B, L, 1) or (B, L) in radians.

    Returns:
        Scalar mean squared acceleration loss.
    """
    vel = jnp.diff(theta_res, axis=1)
    acc = jnp.diff(vel, axis=1)
    return jnp.mean(acc**2)


def compute_quadrant_consistency_loss(
    denoised_complex: jax.Array,
    logits: jax.Array,
    constellation_iq: jax.Array,
    sigma: float | jax.Array,
    phi_base: jax.Array | None = None,
    theta_quadrant: jax.Array | None = None,
) -> jax.Array:
    """Find which quadrant rotation minimizes Voronoi loss, supervise classifier.

    Blind loss: evaluates candidate quadrant rotations, finds the one that minimizes
    the soft-min Voronoi distance to the constellation manifold, and uses that
    as the stop-gradient target for cross-entropy on the quadrant logits.

    Args:
        denoised_complex: Denoised complex burst of shape (B, L).
        logits: Quadrant classification logits of shape (B, 4).
        constellation_iq: Real IQ coordinates of constellation of shape (M, 2).
        sigma: Kernel bandwidth parameter.
        phi_base: Optional principal 4th-power angle of shape (B,).
        theta_quadrant: Optional soft-selected quadrant angle of shape (B,).

    Returns:
        Scalar cross-entropy loss.
    """
    rotations = jnp.array([0.0, jnp.pi / 2.0, jnp.pi, 3.0 * jnp.pi / 2.0])

    if phi_base is not None and theta_quadrant is not None:
        cand_angles = phi_base[:, None, None] + rotations[None, :, None] - theta_quadrant[:, None, None]
        cand_complex = denoised_complex[:, None, :] * jnp.exp(1j * cand_angles)
    else:
        cand_complex = denoised_complex[:, None, :] * jnp.exp(1j * rotations[None, :, None])

    cand_iq = jnp.stack([cand_complex.real, cand_complex.imag], axis=-1)  # (B, 4, L, 2)
    diff = cand_iq[:, :, :, None, :] - constellation_iq[None, None, None, :, :]  # (B, 4, L, M, 2)
    dist_sq = jnp.sum(diff**2, axis=-1)  # (B, 4, L, M)

    sigma_safe = jnp.maximum(sigma, 0.01)
    weights = jax.nn.softmax(-dist_sq / (2.0 * (sigma_safe**2)), axis=-1)
    soft_min_dist = jnp.sum(weights * dist_sq, axis=-1)  # (B, 4, L)
    burst_losses = jnp.mean(soft_min_dist, axis=-1)       # (B, 4)

    k_target = jnp.argmin(jax.lax.stop_gradient(burst_losses), axis=-1)  # (B,)
    target_one_hot = jax.nn.one_hot(k_target, 4)                        # (B, 4)
    return -jnp.mean(
        jnp.sum(target_one_hot * jax.nn.log_softmax(logits, axis=-1), axis=-1)
    )


def compute_differential_ber_proxy_loss(
    denoised_complex: jax.Array,
    diff_constellation_iq: jax.Array,
    sigma: float | jax.Array,
) -> jax.Array:
    """Soft BER proxy: maximize soft-assignment confidence on differential transition space.

    Args:
        denoised_complex: Denoised complex burst of shape (B, L).
        diff_constellation_iq: Real IQ coordinates of transition alphabet of shape (K, 2).
        sigma: Kernel bandwidth parameter.

    Returns:
        Scalar confidence loss (negative mean maximum log-probability).
    """
    d_seq = denoised_complex[:, 1:] * jnp.conj(denoised_complex[:, :-1])
    d_iq = jnp.stack([d_seq.real, d_seq.imag], axis=-1)  # (B, L-1, 2)

    diff = d_iq[:, :, None, :] - diff_constellation_iq[None, None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)  # (B, L-1, K)

    sigma_sq = jnp.maximum(sigma, 0.01) ** 2
    log_w = jax.nn.log_softmax(-dist_sq / (2.0 * sigma_sq), axis=-1)  # (B, L-1, K)
    max_log_w = jnp.max(log_w, axis=-1)  # (B, L-1)
    return -jnp.mean(max_log_w)


def compute_ring_radius_loss(denoised_iq: jax.Array, target_radius: float = 1.0) -> jax.Array:
    """Penalize deviation from target ring radius (e.g. 1.0 for QPSK unit circle).

    Args:
        denoised_iq: Real IQ tensor of shape (B, L, 2).
        target_radius: Expected radius of the constellation ring.

    Returns:
        Mean squared error between symbol radii and target radius.
    """
    r = jnp.sqrt(jnp.sum(denoised_iq**2, axis=-1) + 1e-8)
    return jnp.mean((r - target_radius) ** 2)


# ===========================================================================
# PI-DBR Symmetry-Invariant Supervised Losses
# ===========================================================================


def align_c4_and_delay(
    x_hat: jax.Array,
    x_true: jax.Array,
    max_delay: int = 4,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Align x_hat to x_true over integer delays and discrete C4 rotations."""
    b_size, seq_len = x_hat.shape
    d_range = jnp.arange(-max_delay, max_delay + 1)
    rotations = jnp.array([1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=jnp.complex64)
    l_valid = seq_len - 2 * max_delay
    target_window = x_true[:, max_delay : max_delay + l_valid]  # (B, L')

    def eval_delay_candidate(d):
        start = max_delay + d
        pred_window = jax.lax.dynamic_slice_in_dim(x_hat, start, l_valid, axis=1)  # (B, L')
        pred_rot = pred_window[:, None, :] * rotations[None, :, None]  # (B, 4, L')
        mse = jnp.mean(jnp.abs(pred_rot - target_window[:, None, :]) ** 2, axis=-1)  # (B, 4)
        return mse, pred_rot

    delay_losses, delay_preds = jax.vmap(eval_delay_candidate)(d_range)
    delay_penalty = (1e-4 * (d_range.astype(jnp.float32) ** 2))[None, :, None]  # (1, num_delays, 1)
    selection_scores = (jnp.transpose(delay_losses, (1, 0, 2)) + delay_penalty).reshape((b_size, -1))
    flat_preds = jnp.transpose(delay_preds, (1, 0, 2, 3)).reshape((b_size, -1, l_valid))
    best_idx = jax.lax.stop_gradient(jnp.argmin(selection_scores, axis=-1))
    x_hat_aligned = flat_preds[jnp.arange(b_size), best_idx]
    c4_loss = jnp.mean(jnp.abs(x_hat_aligned - target_window) ** 2)
    return c4_loss, x_hat_aligned, target_window


def compute_c4_alignment_loss(
    x_hat: jax.Array,
    x_true: jax.Array,
    max_delay: int = 4,
) -> jax.Array:
    """Discrete C4 rotation & integer delay symmetry-invariant loss."""
    c4_loss, _, _ = align_c4_and_delay(x_hat, x_true, max_delay=max_delay)
    return c4_loss


def compute_continuous_alignment_loss(
    x_hat: jax.Array,
    x_true: jax.Array,
    max_delay: int = 2,
) -> jax.Array:
    """Continuous phase and integer delay invariant loss (Tier 1 bootstrap).

    Analytically removes optimal continuous carrier phase rotation phi_d* for each delay d.
    Ideal for Tier 1 bootstrap to escape initial symmetry traps before phase tracking is active.

    Args:
        x_hat: Estimated complex symbols of shape (B, L).
        x_true: Ground truth complex symbols of shape (B, L).
        max_delay: Maximum integer symbol delay search radius.

    Returns:
        Scalar continuous alignment loss.
    """
    b_size, seq_len = x_hat.shape
    d_range = jnp.arange(-max_delay, max_delay + 1)
    l_valid = seq_len - 2 * max_delay
    target_window = x_true[:, max_delay : max_delay + l_valid]

    def eval_delay_continuous(d):
        start = max_delay + d
        pred_window = jax.lax.dynamic_slice_in_dim(x_hat, start, l_valid, axis=1)
        # Optimal continuous phase alignment
        cross_corr = jnp.sum(target_window * jnp.conj(pred_window), axis=-1)  # (B,)
        phi_star = jnp.angle(cross_corr)  # (B,)
        aligned_pred = pred_window * jnp.exp(1j * phi_star[:, None])
        return jnp.mean(jnp.abs(aligned_pred - target_window) ** 2, axis=-1)  # (B,)

    delay_losses = jax.vmap(eval_delay_continuous)(d_range)  # (num_delays, B)
    best_loss = jnp.min(delay_losses, axis=0)  # (B,)
    return jnp.mean(best_loss)


def compute_phase_coherence_loss(
    x_hat: jax.Array,
    x_true: jax.Array,
) -> jax.Array:
    """Direct phase tracking supervision loss: penalize symbol-by-symbol phase errors.

    Evaluates: mean_{b, l} [ 1 - cos(angle(x_hat) - angle(x_true)) ].
    Sensitive to Wiener phase noise and residual CFO errors.
    """
    phase_err = jnp.angle(x_hat) - jnp.angle(x_true)
    return jnp.mean(1.0 - jnp.cos(phase_err))


def compute_differential_phase_loss(
    x_hat: jax.Array,
    x_true: jax.Array,
) -> jax.Array:
    """Differential phase consistency loss: compares successive transition phase increments.

    d_hat[n] = x_hat[n] * conj(x_hat[n-1])
    Invariant to any static global phase offset phi_0, but provides dense gradients
    for tracking dynamic Wiener phase random walks and frequency drift.
    """
    d_hat = x_hat[:, 1:] * jnp.conj(x_hat[:, :-1])
    d_true = x_true[:, 1:] * jnp.conj(x_true[:, :-1])
    diff_phase_err = jnp.angle(d_hat) - jnp.angle(d_true)
    return jnp.mean(1.0 - jnp.cos(diff_phase_err))


def compute_si_snr_loss(
    x_hat: jax.Array,
    x_true: jax.Array,
    eps: float = 1e-7,
) -> jax.Array:
    """Complex Scale-Invariant Signal-to-Noise Ratio (SI-SNR) loss.

    Penalizes waveform distortion independent of global amplitude scaling.
    Prevents the amplitude-shrinkage cheat (E[|x|^2] -> 0) observed in Gen 2-3.
    """
    # Real inner product in 2D vector space
    dot_target = jnp.sum(x_hat.real * x_true.real + x_hat.imag * x_true.imag, axis=-1, keepdims=True)
    power_true = jnp.sum(jnp.abs(x_true) ** 2, axis=-1, keepdims=True) + eps
    alpha = dot_target / power_true  # (B, 1)

    s_target = alpha * x_true
    e_noise = x_hat - s_target

    p_target = jnp.sum(jnp.abs(s_target) ** 2, axis=-1) + eps
    p_noise = jnp.sum(jnp.abs(e_noise) ** 2, axis=-1) + eps

    si_snr = 10.0 * jnp.log10(p_target / p_noise)
    # Negative SI-SNR as minimization objective
    return -jnp.mean(si_snr)


def compute_huber_cfo_loss(
    f_cfo_hat: jax.Array,
    f_cfo_true: jax.Array,
    delta: float = 0.002,
) -> jax.Array:
    """Huber loss for Stage 1 CFO synchronizer estimation.

    Robust to outlier initialization while providing quadratic convergence near zero.
    """
    err = jnp.abs(f_cfo_hat.squeeze() - f_cfo_true.squeeze())
    is_small = err <= delta
    small_loss = 0.5 * (err**2)
    large_loss = delta * (err - 0.5 * delta)
    return jnp.mean(jnp.where(is_small, small_loss, large_loss))


def compute_multiscale_phase_loss(
    x_hat_aligned: jax.Array,
    x_true_aligned: jax.Array,
    lags: tuple[int, ...] = (1, 4, 16, 64),
) -> jax.Array:
    """Compute multi-scale differential phase consistency loss across multiple lag horizons."""
    losses = []
    for lag in lags:
        d_hat = x_hat_aligned[:, lag:] * jnp.conj(x_hat_aligned[:, :-lag])
        d_true = x_true_aligned[:, lag:] * jnp.conj(x_true_aligned[:, :-lag])
        num = d_hat.real * d_true.real + d_hat.imag * d_true.imag
        den = jnp.sqrt((jnp.abs(d_hat) ** 2 + 1e-8) * (jnp.abs(d_true) ** 2 + 1e-8))
        losses.append(jnp.mean(1.0 - num / den))
    return sum(losses) / len(losses)


def compute_aligned_symbol_phase_loss(x_hat_aligned: jax.Array, x_true_aligned: jax.Array) -> jax.Array:
    """Compute aligned symbol-level phase cosine loss."""
    num = x_hat_aligned.real * x_true_aligned.real + x_hat_aligned.imag * x_true_aligned.imag
    den = jnp.sqrt((jnp.abs(x_hat_aligned) ** 2 + 1e-8) * (jnp.abs(x_true_aligned) ** 2 + 1e-8))
    return jnp.mean(1.0 - num / den)


def compute_cfo_spectral_ce_loss(
    cfo_logits: jax.Array,
    cropped_freqs: jax.Array,
    f_cfo_true: jax.Array,
    temperature: float = 0.1,
    sigma_bins: float = 2.0,
) -> jax.Array:
    """Compute cross-entropy loss between CFO spectral logits and Gaussian-smoothed true CFO peak."""
    df = cropped_freqs[1] - cropped_freqs[0]
    target_f = 4.0 * f_cfo_true.reshape((-1, 1))
    sigma = sigma_bins * df
    target_probs = jax.nn.softmax(-0.5 * ((cropped_freqs[None, :] - target_f) / sigma) ** 2, axis=-1)
    log_probs = jax.nn.log_softmax(cfo_logits / temperature, axis=-1)
    return -jnp.mean(jnp.sum(target_probs * log_probs, axis=-1))


def compute_cma_aux_loss(y_cma: jax.Array, r2: float = 1.0) -> jax.Array:
    """Compute auxiliary CMA dispersion loss: mean((|y_cma|^2 - r2)^2)."""
    return jnp.mean((jnp.abs(y_cma) ** 2 - r2) ** 2)




