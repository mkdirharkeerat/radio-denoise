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


