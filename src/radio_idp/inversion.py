import jax
import jax.numpy as jnp
from flax import nnx


def invert_dc_offset(
    symbols: jax.Array, dc_i: float | jax.Array, dc_q: float | jax.Array
) -> jax.Array:
    return symbols - (dc_i + 1j * dc_q)


def invert_cfo(symbols: jax.Array, cfo_norm: float | jax.Array) -> jax.Array:
    theta = 2.0 * jnp.pi * cfo_norm * jnp.arange(symbols.shape[0])
    return symbols * jnp.exp(-1j * theta)


def invert_iq_imbalance(
    symbols: jax.Array,
    amp_imb: float | jax.Array,
    phase_imb_rad: float | jax.Array,
) -> jax.Array:
    i_comp = symbols.real
    q_comp = symbols.imag
    q_clean = (q_comp / amp_imb - i_comp * jnp.sin(phase_imb_rad)) / jnp.cos(phase_imb_rad)
    return i_comp + 1j * q_clean


def invert_hpa_rapp(
    symbols: jax.Array,
    v_sat: float | jax.Array = 0.9,
    p: float | jax.Array = 2.0,
) -> jax.Array:
    ratio = jnp.minimum(jnp.abs(symbols) / v_sat, 0.9999)
    gain_expansion = (1.0 - ratio ** (2.0 * p)) ** (1.0 / (2.0 * p))
    return symbols / gain_expansion


def invert_multipath_fading(
    symbols: jax.Array, taps: jax.Array, reg: float | jax.Array = 1e-4
) -> jax.Array:
    n = symbols.shape[0]
    delay = (taps.shape[0] - 1) // 2
    shift = jnp.exp(1j * 2.0 * jnp.pi * delay * jnp.arange(n) / n)
    H = jnp.fft.fft(taps, n=n) * shift
    X_hat = (jnp.fft.fft(symbols) * jnp.conj(H)) / (jnp.abs(H) ** 2 + reg)
    return jnp.fft.ifft(X_hat)


def dd_pll_carrier_tracking(
    symbols: jax.Array,
    constellation: jax.Array | None = None,
    alpha: float | jax.Array = 0.04,
    beta: float | jax.Array = 0.002,
    two_pass: bool = True,
) -> jax.Array:
    """Decision-Directed Phase-Locked Loop (DD-PLL) / Costas Loop for residual CFO tracking.

    Eliminates residual phase rotation and carrier frequency offsets (Delta f_err -> 0).

    Args:
        symbols: Complex symbol array of shape (L,).
        constellation: Optional complex constellation grid of shape (M,). If None, defaults
            to standard QPSK slicer.
        alpha: Proportional loop filter gain (Kp).
        beta: Integral loop filter gain (Ki).
        two_pass: If True, executes a second pass initialized with the converged frequency
            offset, eliminating acquisition lock transients on early symbols.

    Returns:
        Phase-corrected complex symbols of shape (L,).
    """

    def step_fn(state: tuple[jax.Array, jax.Array], y: jax.Array) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        phi, omega = state
        z = y * jnp.exp(-1j * phi)

        if constellation is not None:
            # Universal decision slicing against arbitrary constellation
            dists = jnp.abs(z - constellation)
            a_hat = constellation[jnp.argmin(dists)]
        else:
            # Normalized QPSK decision slicer
            a_hat = (jnp.sign(jnp.real(z)) + 1j * jnp.sign(jnp.imag(z))) / jnp.sqrt(2.0)

        # Decision-directed phase error detector
        e = jnp.angle(z * jnp.conj(a_hat))

        # 2nd-order proportional-integral loop filter
        omega_next = omega + beta * e
        phi_next = phi + omega_next + alpha * e
        return (phi_next, omega_next), z

    (phi_end, omega_end), z_first = jax.lax.scan(step_fn, (0.0, 0.0), symbols)

    if two_pass:
        # Rewind estimated steady-state frequency to symbol 0 to eliminate initial lock transient
        phi_0 = phi_end - symbols.shape[0] * omega_end
        phi_0 = (phi_0 + jnp.pi) % (2 * jnp.pi) - jnp.pi
        _, z_final = jax.lax.scan(step_fn, (phi_0, omega_end), symbols)
        return z_final

    return z_first


class LearnableCostasLoop(nnx.Module):
    """Learnable 2nd-order Costas Loop / Decision-Directed PLL module."""

    def __init__(
        self,
        init_alpha: float = 0.04,
        init_beta: float = 0.002,
        two_pass: bool = True,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        self.two_pass = two_pass
        self.log_alpha = nnx.Param(jnp.array(jnp.log(init_alpha), dtype=jnp.float32))
        self.log_beta = nnx.Param(jnp.array(jnp.log(init_beta), dtype=jnp.float32))

    def __call__(
        self,
        symbols: jax.Array,
        constellation: jax.Array | None = None,
    ) -> jax.Array:
        alpha = jnp.exp(self.log_alpha[...])
        beta = jnp.exp(self.log_beta[...])
        return dd_pll_carrier_tracking(
            symbols,
            constellation=constellation,
            alpha=alpha,
            beta=beta,
            two_pass=self.two_pass,
        )


def deterministic_denoise_pipeline(
    symbols: jax.Array,
    cfo_norm: float | jax.Array = 0.0,
    taps: jax.Array = jnp.array([1.0], dtype=jnp.complex64),
    v_sat: float | jax.Array = 13.0,
    p: float | jax.Array = 2.0,
    dc_i: float | jax.Array = 0.0,
    dc_q: float | jax.Array = 0.0,
    amp_imb: float | jax.Array = 1.0,
    phase_imb_rad: float | jax.Array = 0.0,
    track_carrier: bool = False,
    constellation: jax.Array | None = None,
) -> jax.Array:
    symbols = invert_cfo(symbols, cfo_norm=cfo_norm)
    symbols = invert_multipath_fading(symbols, taps=taps)
    symbols = invert_hpa_rapp(symbols, v_sat=v_sat, p=p)
    symbols = invert_dc_offset(symbols, dc_i=dc_i, dc_q=dc_q)
    symbols = invert_iq_imbalance(symbols, amp_imb=amp_imb, phase_imb_rad=phase_imb_rad)
    if track_carrier:
        symbols = dd_pll_carrier_tracking(symbols, constellation=constellation)
    return symbols
