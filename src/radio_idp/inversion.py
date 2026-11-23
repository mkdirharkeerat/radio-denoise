"""Differentiable physical impairment inversion modules and parallel phase tracking for radio-IDP."""

import jax
import jax.numpy as jnp
from flax import nnx


def invert_dc_offset(
    symbols: jax.Array, dc_i: float | jax.Array, dc_q: float | jax.Array
) -> jax.Array:
    """Invert DC carrier offset."""
    return symbols - (dc_i + 1j * dc_q)


def invert_cfo(symbols: jax.Array, cfo_norm: float | jax.Array) -> jax.Array:
    """Invert coarse normalized carrier frequency offset."""
    theta = 2.0 * jnp.pi * cfo_norm * jnp.arange(symbols.shape[0])
    return symbols * jnp.exp(-1j * theta)


def invert_iq_imbalance(
    symbols: jax.Array,
    amp_imb: float | jax.Array,
    phase_imb_rad: float | jax.Array,
) -> jax.Array:
    """Invert IQ amplitude and phase imbalance."""
    i_comp = symbols.real
    q_comp = symbols.imag
    cos_p = jnp.cos(phase_imb_rad)
    cos_p_safe = jnp.where(jnp.abs(cos_p) < 1e-4, jnp.sign(cos_p) * 1e-4, cos_p)
    amp_safe = jnp.maximum(amp_imb, 1e-3)
    q_clean = (q_comp / amp_safe - i_comp * jnp.sin(phase_imb_rad)) / cos_p_safe
    return i_comp + 1j * q_clean


def invert_hpa_rapp_surrogate(
    symbols: jax.Array,
    v_sat: float | jax.Array = 1.0,
    p: float | jax.Array = 2.0,
) -> jax.Array:
    """Differentiable bounded Taylor series expansion for Rapp PA inverse.

    Inverts g(r) = r / (1 + (r/v_sat)^(2p))^(1/(2p)) without singular 0/0 derivatives:
    Expansion: (1 - u)^(-1/(2p)) ≈ 1 + u/(2p) + (2p + 1)*u^2 / (8p^2)
    where u = (|y| / v_sat)^(2p).
    """
    v_sat_safe = jnp.maximum(v_sat, 0.1)
    p_safe = jnp.maximum(p, 0.5)
    r = jnp.abs(symbols)
    # Clip normalized amplitude to avoid non-physical expansion divergence
    u = jnp.clip((r / v_sat_safe) ** (2.0 * p_safe), 0.0, 0.95)
    gain_expansion = 1.0 + u / (2.0 * p_safe) + (2.0 * p_safe + 1.0) * (u**2) / (8.0 * (p_safe**2))
    return symbols * gain_expansion


def invert_multipath_mmse(
    symbols: jax.Array,
    taps: jax.Array,
    noise_var: float | jax.Array = 1e-3,
) -> jax.Array:
    """Frequency-domain MMSE multipath channel equalizer: W = H^* / (|H|^2 + sigma^2).

    Prevents thermal noise amplification in deep channel nulls compared to Zero-Forcing.
    """
    n = symbols.shape[0]
    delay = (taps.shape[0] - 1) // 2
    shift = jnp.exp(1j * 2.0 * jnp.pi * delay * jnp.arange(n) / n)
    H = jnp.fft.fft(taps, n=n) * shift
    sigma2 = jnp.clip(noise_var, 1e-5, 1.0)
    denom = jnp.abs(H) ** 2 + sigma2
    X_hat = (jnp.fft.fft(symbols) * jnp.conj(H)) / denom
    return jnp.fft.ifft(X_hat)


def parallel_viterbi_phase_tracking(
    symbols: jax.Array,
    m_order: int = 4,
    smoothing_alpha: float = 0.05,
) -> jax.Array:
    """Parallel differentiable carrier phase estimator using jax.lax.associative_scan.

    Eliminates sequential scan bottlenecks while remaining 100% differentiable.
    Uses M-th power non-linearity to strip M-QPSK modulation, followed by an O(log L)
    parallel first-order IIR smoother across time.
    """
    seq_len = symbols.shape[0]
    # Raise to M-th power to eliminate modulation phase (e.g. 4 for QPSK/16QAM)
    z_m = symbols**m_order

    # Parallel IIR prefix filter: y_t = (1 - alpha) * y_{t-1} + alpha * u_t
    a = jnp.full(seq_len, 1.0 - smoothing_alpha, dtype=jnp.complex64)
    b = (smoothing_alpha * z_m).astype(jnp.complex64)

    def scan_op(elem1, elem2):
        a1, b1 = elem1
        a2, b2 = elem2
        return (a1 * a2, a2 * b1 + b2)

    _, y_smoothed = jax.lax.associative_scan(scan_op, (a, b))
    # Estimated carrier phase profile along the burst
    est_phase = jnp.angle(y_smoothed) / float(m_order)
    # De-rotate symbols
    return symbols * jnp.exp(-1j * est_phase)


def differentiable_denoise_pipeline(
    symbols: jax.Array,
    cfo_norm: float | jax.Array = 0.0,
    taps: jax.Array = jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64),
    v_sat: float | jax.Array = 1.2,
    p: float | jax.Array = 2.0,
    dc_i: float | jax.Array = 0.0,
    dc_q: float | jax.Array = 0.0,
    amp_imb: float | jax.Array = 1.0,
    phase_imb_rad: float | jax.Array = 0.0,
    noise_var: float | jax.Array = 1e-3,
    track_carrier: bool = True,
    m_order: int = 4,
) -> jax.Array:
    """End-to-end differentiable physical impairment removal pipeline.

    Inversion order strictly reverses the physical TX and channel chain:
    TX Chain: DAC -> IQ -> DC -> Rapp -> Multipath -> CFO -> PN -> AWGN -> ADC
    Inversion Order: CFO^-1 -> Multipath^-1 -> Rapp^-1 -> DC^-1 -> IQ^-1 -> Carrier Phase
    """
    # 1. Coarse CFO de-rotation
    s = invert_cfo(symbols, cfo_norm=cfo_norm)
    # 2. MMSE Multipath equalization
    s = invert_multipath_mmse(s, taps=taps, noise_var=noise_var)
    # 3. Differentiable bounded Rapp surrogate inversion
    s = invert_hpa_rapp_surrogate(s, v_sat=v_sat, p=p)
    # 4. DC offset correction
    s = invert_dc_offset(s, dc_i=dc_i, dc_q=dc_q)
    # 5. IQ imbalance correction
    s = invert_iq_imbalance(s, amp_imb=amp_imb, phase_imb_rad=phase_imb_rad)
    # 6. Parallel differentiable carrier phase tracking
    if track_carrier:
        s = parallel_viterbi_phase_tracking(s, m_order=m_order)
    return s


def invert_hpa_rapp(
    symbols: jax.Array,
    v_sat: float | jax.Array = 1.0,
    p: float | jax.Array = 2.0,
) -> jax.Array:
    """Wrapper mapping to differentiable bounded Rapp surrogate."""
    return invert_hpa_rapp_surrogate(symbols, v_sat=v_sat, p=p)


def invert_multipath_fading(
    symbols: jax.Array,
    taps: jax.Array,
    reg: float | jax.Array = 1e-3,
) -> jax.Array:
    """Wrapper mapping to MMSE multipath channel equalizer."""
    return invert_multipath_mmse(symbols, taps=taps, noise_var=reg)


def dd_pll_carrier_tracking(
    symbols: jax.Array,
    constellation: jax.Array | None = None,
    alpha: float | jax.Array = 0.04,
    beta: float | jax.Array = 0.002,
    two_pass: bool = True,
) -> jax.Array:
    """Parallel differentiable carrier phase estimator replacing serial DD-PLL."""
    return parallel_viterbi_phase_tracking(symbols, m_order=4)


class LearnableCostasLoop(nnx.Module):
    """Parallel differentiable phase estimator module."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, symbols: jax.Array, constellation: jax.Array | None = None) -> jax.Array:
        return parallel_viterbi_phase_tracking(symbols, m_order=4)


def deterministic_denoise_pipeline(
    symbols: jax.Array,
    cfo_norm: float | jax.Array = 0.0,
    taps: jax.Array = jnp.array([1.0, 0.0, 0.0], dtype=jnp.complex64),
    v_sat: float | jax.Array = 1.2,
    p: float | jax.Array = 2.0,
    dc_i: float | jax.Array = 0.0,
    dc_q: float | jax.Array = 0.0,
    amp_imb: float | jax.Array = 1.0,
    phase_imb_rad: float | jax.Array = 0.0,
    track_carrier: bool = False,
    constellation: jax.Array | None = None,
) -> jax.Array:
    """Legacy wrapper forwarding to differentiable_denoise_pipeline."""
    return differentiable_denoise_pipeline(
        symbols=symbols,
        cfo_norm=cfo_norm,
        taps=taps,
        v_sat=v_sat,
        p=p,
        dc_i=dc_i,
        dc_q=dc_q,
        amp_imb=amp_imb,
        phase_imb_rad=phase_imb_rad,
        track_carrier=track_carrier,
    )
