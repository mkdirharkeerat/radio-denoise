"""Physics-Inverted Differentiable Blind Receiver (PI-DBR v4).

Stage 0: Analytical Blind IQ Whitening (0 params, closed-form covariance whitening).
Stage 0.5: Unrolled CMA Pre-Equalizer (mitigates multipath nulls before CFO).
Stage 1: Differentiable Welch Multi-Order Spectral CFO Synchronizer (soft-argmax).
Stage 2: Implicit Blind Context Encoder (Modulation-Agnostic Cumulant/Quantile FiLM).
Stage 3: K-Stage Unrolled Iterative Widely-Linear FIR + Phasor Phase Smoother + Volterra TCN:
  - 3A: Dynamic Full-Bandwidth Widely-Linear Complex FIR Multipath Equalizer (w_lin, w_conj)
  - 3B: Bidirectional SSM Associative Phasor Phase Smoother (branch-cut-free 2D unit circle)
  - 3C: Odd-order Volterra Complex TCN Residual (unclamped Rapp HPA + AWGN cleanup)
"""

from typing import Any
import jax
import jax.numpy as jnp
from flax import nnx


# ===========================================================================
# MODULE-LEVEL LINEAR CONVOLUTION & CMA GRADIENT HELPERS
# ===========================================================================


def complex_linear_conv1d(z: jax.Array, w: jax.Array) -> jax.Array:
    """Exact linear 1D complex convolution center-sliced back to (B, L)."""
    seq_len = z.shape[-1]
    num_taps = w.shape[-1]
    center_idx = num_taps // 2
    n_fft = 1 << (seq_len + num_taps - 2).bit_length()
    Z = jnp.fft.fft(z, n=n_fft, axis=-1)
    W = jnp.fft.fft(w, n=n_fft, axis=-1)
    conv_full = jnp.fft.ifft(Z * W, axis=-1)
    return conv_full[:, center_idx : center_idx + seq_len]


def compute_cma_gradient(
    y: jax.Array, z: jax.Array, num_taps: int, r2: jax.Array | float = 1.0
) -> jax.Array:
    """Exact Wirtinger gradient of 0.25 * mean((|z|^2 - r2)^2) w.r.t. w = u + jv -> df/du + j df/dv."""
    seq_len = y.shape[-1]
    c = num_taps // 2
    err = z * (jnp.abs(z) ** 2 - r2)  # (B, L)
    y_pad = jnp.pad(y, ((0, 0), (c, c)))  # (B, L + 2*c)

    def tap_grad(m):
        y_shifted = jax.lax.dynamic_slice_in_dim(y_pad, 2 * c - m, seq_len, axis=1)
        return jnp.mean(err * jnp.conj(y_shifted), axis=-1)  # (B,)

    return jax.vmap(tap_grad)(jnp.arange(num_taps)).T  # (B, num_taps)


# ===========================================================================
# STAGE 0: Closed-Form Blind Analog Front-End (0 params)
# ===========================================================================


def iq_circularity_whitening(
    symbols: jax.Array,
    eps: float = 1e-5,
) -> jax.Array:
    """Closed-form symmetric IQ circularity whitening.

    Inverts RX IQ amplitude and phase imbalance for ANY circular constellation
    (PSK, QAM, APSK) by whitening the 2x2 empirical covariance matrix of [I, Q].
    Normalizes average burst power to 1.0 with zero learned parameters.

    Args:
        symbols: Complex received burst of shape (B, L).
        eps: Diagonal regularization constant to ensure positive definiteness.

    Returns:
        Whitened complex symbols of shape (B, L) with unit average power.
    """
    b_size, seq_len = symbols.shape
    i_comp = symbols.real  # (B, L)
    q_comp = symbols.imag  # (B, L)

    # Center I and Q for covariance computation
    i_mean = jnp.mean(i_comp, axis=-1, keepdims=True)
    q_mean = jnp.mean(q_comp, axis=-1, keepdims=True)
    i_centered = i_comp - i_mean
    q_centered = q_comp - q_mean

    # Compute empirical covariance matrix components
    cov_ii = jnp.mean(i_centered**2, axis=-1) + eps  # (B,)
    cov_qq = jnp.mean(q_centered**2, axis=-1) + eps  # (B,)
    cov_iq = jnp.mean(i_centered * q_centered, axis=-1)  # (B,)

    # Construct symmetric 2x2 covariance matrices
    cov = jnp.stack(
        [
            jnp.stack([cov_ii, cov_iq], axis=-1),
            jnp.stack([cov_iq, cov_qq], axis=-1),
        ],
        axis=-2,
    )  # (B, 2, 2)

    # Eigen-decomposition for symmetric 2x2 matrix: Cov = V @ diag(lambda) @ V^T
    evals, evecs = jnp.linalg.eigh(cov)  # (B, 2), (B, 2, 2)
    evals_safe = jnp.maximum(evals, eps)
    inv_sqrt_evals = 1.0 / jnp.sqrt(evals_safe)  # (B, 2)

    # Cov^(-1/2) = V @ diag(lambda^(-1/2)) @ V^T
    inv_sqrt_cov = jnp.einsum("bij,bj,bkj->bik", evecs, inv_sqrt_evals, evecs)  # (B, 2, 2)

    # Stack [I, Q]^T of shape (B, 2, L)
    iq_vec = jnp.stack([i_comp, q_comp], axis=1)  # (B, 2, L)

    # Apply whitening: [I_w, Q_w]^T = inv_sqrt_cov @ [I, Q]^T / sqrt(2)
    # Scaling by 1/sqrt(2) sets E[I^2] = 0.5, E[Q^2] = 0.5 -> E[|y|^2] = 1.0
    iq_whitened = jnp.einsum("bij,bjl->bil", inv_sqrt_cov, iq_vec) / jnp.sqrt(2.0)

    return iq_whitened[:, 0, :] + 1j * iq_whitened[:, 1, :]


# ===========================================================================
# STAGE 0.5: Unrolled CMA Pre-Equalizer (Runs BEFORE Stage 1 CFO)
# ===========================================================================


class UnrolledCMAPreEqualizer(nnx.Module):
    """Unrolled Constant Modulus Algorithm (CMA) blind pre-equalizer.

    Mitigates multipath nulls before Stage 1 spectral CFO synchronization.
    """

    def __init__(
        self,
        num_taps: int = 15,
        num_steps: int = 6,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__()
        self.num_taps = num_taps
        self.center_idx = num_taps // 2
        self.num_steps = num_steps
        self.mu_logit = nnx.Param(jnp.full((num_steps,), -0.85, dtype=jnp.float32))
        self.reg_logit = nnx.Param(jnp.full((num_steps,), -2.2, dtype=jnp.float32))
        self.r2_param = nnx.Param(jnp.ones((num_steps,), dtype=jnp.float32))

    def __call__(self, y_w: jax.Array) -> tuple[jax.Array, jax.Array]:
        b_size = y_w.shape[0]
        w_id = jnp.zeros((b_size, self.num_taps), dtype=jnp.complex64).at[:, self.center_idx].set(1.0 + 0.0j)
        w = w_id
        for t in range(self.num_steps):
            z = complex_linear_conv1d(y_w, w)
            r2_t = jnp.clip(self.r2_param[...][t], 0.5, 2.5)
            grad_w = compute_cma_gradient(y_w, z, self.num_taps, r2=r2_t)
            grad_norm = jnp.sqrt(jnp.sum(jnp.abs(grad_w) ** 2, axis=-1, keepdims=True) + 1e-6)
            step_dir = grad_w / jnp.maximum(grad_norm, 1.0)
            mu_t = 0.5 * jax.nn.sigmoid(self.mu_logit[...][t])
            reg_t = 0.1 * jax.nn.sigmoid(self.reg_logit[...][t])
            w = w - mu_t * step_dir - reg_t * (w - w_id)
            w_norm = jnp.sqrt(jnp.sum(jnp.abs(w) ** 2, axis=-1, keepdims=True) + 1e-6)
            w = w * jnp.minimum(1.0, 4.0 / w_norm)

        y_cma = complex_linear_conv1d(y_w, w)
        p = jnp.mean(jnp.abs(y_cma) ** 2, axis=-1, keepdims=True) + 1e-8
        y_cma = y_cma / jnp.sqrt(p)
        return y_cma, w


# ===========================================================================
# STAGE 1: Differentiable Welch Multi-Order Spectral CFO Synchronizer
# ===========================================================================


class WelchCFOSynchronizer(nnx.Module):
    """Differentiable segmented Welch periodogram CFO estimator.

    Computes incoherent Welch spectra of y^2 and y^4 across raw and CMA signals,
    and resolves CFO via 1D ConvNet soft-argmax with exact stop-gradient on derotation.
    """

    def __init__(
        self,
        n_fft: int = 2048,
        f_max: float = 0.35,
        temperature: float = 0.1,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.n_fft = n_fft
        self.f_max = f_max
        self.temperature = temperature

        # Precompute two normalized Hann windows
        n_grid128 = jnp.arange(128, dtype=jnp.float32)
        hann128 = 0.5 - 0.5 * jnp.cos(2.0 * jnp.pi * n_grid128 / (128 - 1))
        self.hann_128 = hann128 / jnp.sqrt(jnp.sum(hann128**2))

        n_grid64 = jnp.arange(64, dtype=jnp.float32)
        hann64 = 0.5 - 0.5 * jnp.cos(2.0 * jnp.pi * n_grid64 / (64 - 1))
        self.hann_64 = hann64 / jnp.sqrt(jnp.sum(hann64**2))

        # Frequency bin grid for cropped spectral range [-f_max, f_max]
        freqs_full = jnp.fft.fftshift(jnp.fft.fftfreq(n_fft))
        crop_mask = (freqs_full >= -f_max) & (freqs_full <= f_max)
        self.crop_indices = jnp.where(crop_mask)[0]
        self.cropped_freqs = freqs_full[self.crop_indices]
        n_crop = len(self.cropped_freqs)

        # 1D Spectral ConvNet for robust peak localization under multipath & noise
        self.conv1 = nnx.Conv(6, 32, kernel_size=(7,), padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(32, 32, kernel_size=(5,), padding="SAME", rngs=rngs)
        self.conv3 = nnx.Conv(32, 16, kernel_size=(5,), padding="SAME", rngs=rngs)
        self.conv4 = nnx.Conv(16, 1, kernel_size=(3,), padding="SAME", rngs=rngs)

    def compute_welch_log_spectrum(
        self,
        x: jax.Array,
        window_size: int,
        hop_size: int,
        hann_window: jax.Array,
    ) -> jax.Array:
        b_size, seq_len = x.shape
        num_windows = (seq_len - window_size) // hop_size + 1

        def slice_window(i):
            start = i * hop_size
            segment = jax.lax.dynamic_slice_in_dim(x, start, window_size, axis=1)
            windowed = segment * hann_window[None, :]
            spec = jnp.fft.fftshift(jnp.fft.fft(windowed, n=self.n_fft, axis=-1), axes=-1)
            return jnp.abs(spec) ** 2

        specs = jax.vmap(slice_window)(jnp.arange(num_windows))
        psd = jnp.mean(specs, axis=0)  # (B, n_fft)
        med = jnp.median(psd, axis=-1, keepdims=True) + 1e-8
        log_psd = jnp.log1p(10.0 * psd / med)
        return log_psd / (jnp.max(log_psd, axis=-1, keepdims=True) + 1e-8)

    def __call__(
        self, y_w: jax.Array, y_cma: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        b_size, seq_len = y_w.shape

        psd4_cma_128 = self.compute_welch_log_spectrum(y_cma**4, 128, 64, self.hann_128)[:, self.crop_indices]
        psd4_cma_64 = self.compute_welch_log_spectrum(y_cma**4, 64, 32, self.hann_64)[:, self.crop_indices]
        psd2_cma_128 = self.compute_welch_log_spectrum(y_cma**2, 128, 64, self.hann_128)[:, self.crop_indices]
        psd4_raw_128 = self.compute_welch_log_spectrum(y_w**4, 128, 64, self.hann_128)[:, self.crop_indices]
        psd4_raw_64 = self.compute_welch_log_spectrum(y_w**4, 64, 32, self.hann_64)[:, self.crop_indices]
        psd2_raw_128 = self.compute_welch_log_spectrum(y_w**2, 128, 64, self.hann_128)[:, self.crop_indices]

        spec_feats = jnp.stack(
            [psd4_cma_128, psd4_cma_64, psd2_cma_128, psd4_raw_128, psd4_raw_64, psd2_raw_128],
            axis=-1,
        )

        h = jax.nn.gelu(self.conv1(spec_feats))
        h = jax.nn.gelu(self.conv2(h))
        h = jax.nn.gelu(self.conv3(h))
        logits = self.conv4(h).squeeze(-1)  # (B, n_crop)

        probs = jax.nn.softmax(logits / self.temperature, axis=-1)
        f_4th_peak = jnp.sum(probs * self.cropped_freqs[None, :], axis=-1, keepdims=True)
        f_cfo_hat = f_4th_peak / 4.0

        f_cfo_derot = jax.lax.stop_gradient(f_cfo_hat)
        n_grid = jnp.arange(seq_len, dtype=jnp.float32)[None, :]
        phase_cfo = 2.0 * jnp.pi * f_cfo_derot * n_grid
        y_derot = y_cma * jnp.exp(-1j * phase_cfo)

        return y_derot, f_cfo_hat, logits


# ===========================================================================
# STAGE 2: Implicit Blind Context Encoder (Modulation-Agnostic FiLM)
# ===========================================================================


class BlindContextEncoder(nnx.Module):
    """Computes modulation-agnostic global summary features and FiLM projections."""

    def __init__(self, d_context: int = 64, rngs: nnx.Rngs | None = None):
        super().__init__()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.d_context = d_context

        # Features: 12 cumulant terms + 5 radial quantiles + envelope stats = 20 dims
        self.mlp = nnx.Sequential(
            nnx.Linear(20, 64, rngs=rngs),
            nnx.gelu,
            nnx.Linear(64, d_context, rngs=rngs),
            nnx.gelu,
        )

    def extract_summary_features(self, y: jax.Array) -> jax.Array:
        """Extract higher-order cumulants, quantiles, and envelope dispersion."""
        b_size, seq_len = y.shape
        power = jnp.mean(jnp.abs(y) ** 2, axis=-1, keepdims=True) + 1e-8
        y_norm = y / jnp.sqrt(power)

        # Moments
        m20 = jnp.mean(y_norm**2, axis=-1)
        m40 = jnp.mean(y_norm**4, axis=-1)
        m42 = jnp.mean(jnp.abs(y_norm) ** 4, axis=-1)
        m60 = jnp.mean(y_norm**6, axis=-1)

        # Higher-Order Cumulants
        c20 = m20
        c40 = m40 - 3.0 * (m20**2)
        c42 = m42 - jnp.abs(m20) ** 2 - 2.0
        c60 = m60 - 15.0 * m40 * m20 + 30.0 * (m20**3)

        # Amplitudes
        r = jnp.abs(y_norm)
        # Approximate quantiles via sorted interpolation
        r_sorted = jnp.sort(r, axis=-1)
        q10 = r_sorted[:, int(seq_len * 0.10)]
        q25 = r_sorted[:, int(seq_len * 0.25)]
        q50 = r_sorted[:, int(seq_len * 0.50)]
        q75 = r_sorted[:, int(seq_len * 0.75)]
        q90 = r_sorted[:, int(seq_len * 0.90)]

        # Dispersion & Peak-to-Average Power Ratio (PAPR)
        r_var = jnp.var(r, axis=-1)
        papr = jnp.max(r**2, axis=-1)

        features = jnp.stack(
            [
                c20.real,
                c20.imag,
                jnp.abs(c20),
                c40.real,
                c40.imag,
                jnp.abs(c40),
                c42.real,
                jnp.abs(c42),
                c60.real,
                c60.imag,
                jnp.abs(c60),
                q10,
                q25,
                q50,
                q75,
                q90,
                r_var,
                papr,
                jnp.log10(power.squeeze(-1) + 1e-6),
                jnp.mean(r, axis=-1),
            ],
            axis=-1,
        )  # (B, 20)

        return features

    def __call__(self, y: jax.Array) -> jax.Array:
        feats = self.extract_summary_features(y)
        return self.mlp(feats)  # (B, d_context)


# ===========================================================================
# STAGE 3: Unrolled Iterative Widely-Linear FIR & Phase Smoother Block
# ===========================================================================


def compute_autocorrelation_lags(z: jax.Array, max_lag: int = 8) -> jax.Array:
    """Extract sample autocorrelation lags R_z[0..max_lag-1].

    Sufficient statistic for linear MMSE channel deconvolution.
    """
    p = jnp.mean(jnp.abs(z) ** 2, axis=-1, keepdims=True) + 1e-8
    z_norm = z / jnp.sqrt(p)
    lags = []
    for m in range(max_lag):
        if m == 0:
            r_m = jnp.mean(jnp.abs(z_norm) ** 2, axis=-1)
            lags.extend([r_m, jnp.zeros_like(r_m)])
        else:
            r_m = jnp.mean(z_norm[:, m:] * jnp.conj(z_norm[:, :-m]), axis=-1)
            lags.extend([r_m.real, r_m.imag])
    return jnp.stack(lags, axis=-1)  # (B, 2 * max_lag)


def compute_fourth_order_cumulant_lags(z: jax.Array, max_lag: int = 8) -> jax.Array:
    """Extract sample fourth-order cumulant lags c4_m = m4_m - 2*r_m."""
    z_norm = z / jnp.sqrt(jnp.mean(jnp.abs(z) ** 2, axis=-1, keepdims=True) + 1e-8)
    lags = []
    for m in range(1, max_lag):
        r_m = jnp.mean(z_norm[:, m:] * jnp.conj(z_norm[:, :-m]), axis=-1)
        m4_m = jnp.mean((jnp.abs(z_norm[:, m:]) ** 2) * z_norm[:, m:] * jnp.conj(z_norm[:, :-m]), axis=-1)
        c4_m = m4_m - 2.0 * r_m
        lags.extend([c4_m.real, c4_m.imag])
    return jnp.stack(lags, axis=-1)  # (B, 14)


class DynamicComplexFIREqualizer(nnx.Module):
    """Burst-adaptive full-bandwidth widely-linear complex FIR multipath equalizer.

    Synthesizes complex filter weights from context c_mod, sequence autocorrelation,
    fourth-order cumulant lags, and normalized CMA gradient.
    """

    def __init__(self, d_context: int = 64, num_taps: int = 21, rngs: nnx.Rngs | None = None):
        super().__init__()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.num_taps = num_taps
        self.center_idx = num_taps // 2
        self.dc_gate_logit = nnx.Param(jnp.array(0.0, dtype=jnp.float32))

        # 16 dims autocorr + 14 dims c4 + 2 * num_taps cma_grad + d_context
        in_dim = d_context + 16 + 14 + 2 * num_taps
        self.tap_predictor = nnx.Sequential(
            nnx.Linear(in_dim, 128, rngs=rngs),
            nnx.gelu,
            nnx.Linear(128, 64, rngs=rngs),
            nnx.gelu,
            nnx.Linear(
                64,
                4 * num_taps,
                kernel_init=nnx.initializers.zeros,
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            ),
        )

    def __call__(self, z: jax.Array, c_mod: jax.Array) -> jax.Array:
        b_size, seq_len = z.shape

        # Post-CFO DC gate
        z = z - jax.nn.sigmoid(self.dc_gate_logit[...]) * jnp.mean(z, axis=-1, keepdims=True)

        r_lags = compute_autocorrelation_lags(z, max_lag=8)  # (B, 16)
        c4_lags = compute_fourth_order_cumulant_lags(z, max_lag=8)  # (B, 14)
        g = compute_cma_gradient(z, z, num_taps=self.num_taps, r2=1.0)
        g_norm = g / jnp.sqrt(jnp.sum(jnp.abs(g) ** 2, axis=-1, keepdims=True) + 1e-6)
        g_cma = jnp.concatenate([g_norm.real, g_norm.imag], axis=-1)  # (B, 2 * num_taps)

        in_feats = jnp.concatenate([c_mod, r_lags, c4_lags, g_cma], axis=-1)
        raw_taps = self.tap_predictor(in_feats)  # (B, 4 * num_taps)

        w_lin_r = raw_taps[:, : self.num_taps]
        w_lin_i = raw_taps[:, self.num_taps : 2 * self.num_taps]
        w_conj_r = raw_taps[:, 2 * self.num_taps : 3 * self.num_taps]
        w_conj_i = raw_taps[:, 3 * self.num_taps :]

        identity_taps = jnp.zeros((b_size, self.num_taps)).at[:, self.center_idx].set(1.0)
        w_lin = (identity_taps + w_lin_r) + 1j * w_lin_i
        w_conj = w_conj_r + 1j * w_conj_i

        return complex_linear_conv1d(z, w_lin) + complex_linear_conv1d(jnp.conj(z), w_conj)


class NeuralPhaseSmoother(nnx.Module):
    """Bidirectional parallel associative linear phase smoother with global temporal memory.

    Evaluates the full burst in O(log L) parallel depth with branch-cut-free 2D unit-circle phasor head.
    """

    def __init__(self, d_hidden: int = 48, rngs: nnx.Rngs | None = None):
        super().__init__()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.d_hidden = d_hidden

        # 7-dim modulation-stripped input features
        self.in_proj = nnx.Linear(7, d_hidden, rngs=rngs)

        # Multi-scale geometric timescale bank: timescales 2..2048 symbols
        self.decay_proj = nnx.Linear(
            d_hidden,
            d_hidden,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        timescales = jnp.geomspace(2.0, 2048.0, d_hidden)
        decay = jnp.exp(-1.0 / timescales)
        decay_init = jnp.log(decay) - jnp.log1p(-decay)
        self.decay_logit = nnx.Param(decay_init)

        # Branch-cut-free 2D unit-circle complex phasor head (replacing tanh(.) * pi)
        self.phase_head = nnx.Sequential(
            nnx.Linear(2 * d_hidden, d_hidden, rngs=rngs),
            nnx.gelu,
            nnx.Linear(
                d_hidden,
                2,
                kernel_init=nnx.initializers.zeros,
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            ),
        )

    def __call__(self, z: jax.Array) -> jax.Array:
        """Estimate symbol-level carrier phase and derotate via branch-cut-free complex phasor."""
        mag = jnp.abs(z)
        z_unit = z / (mag + 1e-6)
        z4 = z_unit**4
        z4_prev = jnp.concatenate([z4[:, :1], z4[:, :-1]], axis=1)
        d4 = z4 * jnp.conj(z4_prev)
        feats = jnp.stack([z.real, z.imag, mag, z4.real, z4.imag, d4.real, d4.imag], axis=-1)  # (B, L, 7)
        x = jax.nn.gelu(self.in_proj(feats))  # (B, L, d_hidden)

        a = jax.nn.sigmoid(self.decay_logit[...] + 0.1 * self.decay_proj(x))
        b = (1.0 - a) * x

        def combine(left, right):
            a_left, b_left = left
            a_right, b_right = right
            return a_left * a_right, a_right * b_left + b_right

        _, out_fwd = jax.lax.associative_scan(combine, (a, b), axis=1)
        _, out_bwd = jax.lax.associative_scan(
            combine, (jnp.flip(a, axis=1), jnp.flip(b, axis=1)), axis=1
        )
        out_bwd = jnp.flip(out_bwd, axis=1)

        h_bi = jnp.concatenate([out_fwd, out_bwd], axis=-1)  # (B, L, 2*d_hidden)

        du = self.phase_head(h_bi)  # (B, L, 2), exact 0 at init
        u_r = 1.0 + du[..., 0]
        u_i = du[..., 1]
        u_norm = jnp.sqrt(u_r**2 + u_i**2 + 1e-6)
        phasor = (u_r / u_norm) + 1j * (u_i / u_norm)
        return z * jnp.conj(phasor)


class VolterraComplexTCNResidual(nnx.Module):
    """Full-bandwidth odd-order Volterra polynomial residual with standard dilated convolutions."""

    def __init__(self, d_model: int = 128, d_context: int = 64, rngs: nnx.Rngs | None = None):
        super().__init__()
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.d_model = d_model

        # Odd-order polynomial basis lift: [z.real, z.imag, |z|, |z|^3/10, |z|^5/50] -> 5 dims
        self.lift_proj = nnx.Linear(5, d_model, rngs=rngs)

        # FiLM generation from context
        self.film_gen1 = nnx.Linear(d_context, 2 * d_model, rngs=rngs)
        self.film_gen2 = nnx.Linear(d_context, 2 * d_model, rngs=rngs)
        self.film_gen3 = nnx.Linear(d_context, 2 * d_model, rngs=rngs)

        # Standard dilated convolutions (cuDNN GEMM fast path, dilation 1, 2, 4)
        self.conv1 = nnx.Conv(d_model, d_model, kernel_size=(3,), padding="SAME", kernel_dilation=(1,), rngs=rngs)
        self.conv2 = nnx.Conv(d_model, d_model, kernel_size=(3,), padding="SAME", kernel_dilation=(2,), rngs=rngs)
        self.conv3 = nnx.Conv(d_model, d_model, kernel_size=(3,), padding="SAME", kernel_dilation=(4,), rngs=rngs)

        # Output projection zero-initialized so initial residual displacement is exactly 0.0 (identity mapping)
        self.out_proj = nnx.Linear(
            d_model,
            2,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )

    def _block(self, h, conv, film_gen, c_mod):
        film = film_gen(c_mod)[:, None, :]
        gamma, beta = jnp.split(film, 2, axis=-1)
        h = conv(h)
        return jax.nn.gelu(h * (1.0 + gamma) + beta)

    def __call__(self, z: jax.Array, c_mod: jax.Array) -> jax.Array:
        """Compute unclamped complex displacement update."""
        r = jnp.clip(jnp.abs(z), 0.0, 3.0)
        poly_basis = jnp.stack(
            [
                z.real,
                z.imag,
                r,
                (r**3) / 10.0,
                (r**5) / 50.0,
            ],
            axis=-1,
        )  # (B, L, 5)

        h = jax.nn.gelu(self.lift_proj(poly_basis))  # (B, L, d_model)
        h = self._block(h, self.conv1, self.film_gen1, c_mod)
        h = self._block(h, self.conv2, self.film_gen2, c_mod)
        h = self._block(h, self.conv3, self.film_gen3, c_mod)

        # Residual update
        delta = self.out_proj(h)  # (B, L, 2)
        delta_complex = delta[..., 0] + 1j * delta[..., 1]

        return z + delta_complex


class PIDBRBlock(nnx.Module):
    """Single unrolled iteration block of PI-DBR."""

    def __init__(
        self,
        d_model: int = 128,
        d_context: int = 64,
        d_gru: int = 48,
        num_taps: int = 21,
        fir_taps: int | None = None,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__()
        if fir_taps is not None:
            num_taps = fir_taps
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.fir = DynamicComplexFIREqualizer(d_context=d_context, num_taps=num_taps, rngs=rngs)
        self.phase_smoother = NeuralPhaseSmoother(d_hidden=d_gru, rngs=rngs)
        self.volterra_tcn = VolterraComplexTCNResidual(
            d_model=d_model, d_context=d_context, rngs=rngs
        )

    def __call__(self, z: jax.Array, c_mod: jax.Array) -> jax.Array:
        # 3A: Multipath Equalization
        z_eq = self.fir(z, c_mod)
        # 3B: Phase Tracking & Derotation
        z_ph = self.phase_smoother(z_eq)
        # 3C: Volterra TCN Residual
        z_out = self.volterra_tcn(z_ph, c_mod)
        return z_out


# ===========================================================================
# Top-Level PI-DBR Architecture
# ===========================================================================


class PIDBReceiver(nnx.Module):
    """Physics-Inverted Differentiable Blind Receiver (PI-DBR v4).

    Combines:
      - Stage 0: Closed-Form Blind IQ Circularity Whitening (0 params)
      - Stage 0.5: Unrolled CMA Pre-Equalizer (mitigates multipath nulls before CFO)
      - Stage 1: Differentiable Welch Multi-Order Spectral CFO Synchronizer
      - Stage 2: Implicit Blind Context Encoder (Cumulant/Quantile FiLM)
      - Stage 3: K Unrolled Iterative Widely-Linear FIR + Phasor Phase Smoother + Volterra TCN
    """

    def __init__(
        self,
        num_stages: int = 6,
        d_model: int = 128,
        d_context: int = 64,
        d_gru: int = 48,
        num_taps: int = 21,
        stages: int | None = None,
        fir_taps: int | None = None,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__()
        if stages is not None:
            num_stages = stages
        if fir_taps is not None:
            num_taps = fir_taps
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.num_stages = num_stages

        # Stage 0.5: CMA Pre-Equalizer
        self.cma_pre_eq = UnrolledCMAPreEqualizer(num_taps=15, num_steps=6, rngs=rngs)

        # Stage 1: CFO Synchronizer
        self.cfo_sync = WelchCFOSynchronizer(
            n_fft=2048, f_max=0.35, temperature=0.1, rngs=rngs
        )

        # Stage 2: Context Encoder
        self.context_encoder = BlindContextEncoder(d_context=d_context, rngs=rngs)
        self.context_enc = self.context_encoder

        # Stage 3: Unrolled Blocks
        self.stages = nnx.List(
            [
                PIDBRBlock(
                    d_model=d_model,
                    d_context=d_context,
                    d_gru=d_gru,
                    num_taps=num_taps,
                    rngs=rngs,
                )
                for _ in range(num_stages)
            ]
        )
        self.blocks = self.stages

    def __call__(self, y_raw: jax.Array) -> dict[str, Any]:
        """Process raw complex burst blindly.

        Args:
            y_raw: Raw complex baseband burst of shape (B, L).

        Returns:
            Dictionary containing:
              - 'x_hat': Final denoised complex burst of shape (B, L)
              - 'f_cfo_hat': Estimated normalized CFO of shape (B, 1)
              - 'y_whitened': Stage 0 output of shape (B, L)
              - 'y_cma': Stage 0.5 output of shape (B, L)
              - 'y_cfo': Stage 1 output of shape (B, L)
              - 'cfo_logits': Raw spectral CNN logits of shape (B, n_crop)
              - 'c_mod': Stage 2 context vector of shape (B, d_context)
              - 'intermediate': List of complex outputs from each unrolled block k=1..K
        """
        # STAGE 0: Closed-Form Blind IQ Whitening (0 params)
        y_w = iq_circularity_whitening(y_raw)

        # STAGE 0.5: CMA Pre-Equalization
        y_cma, w_cma = self.cma_pre_eq(y_w)

        # STAGE 1: Differentiable Welch CFO Synchronizer
        y_cfo, f_cfo_hat, cfo_logits = self.cfo_sync(y_w, y_cma)

        # STAGE 2: Implicit Context Encoder
        c_mod = self.context_enc(y_cfo)

        # STAGE 3: K-Stage Unrolled Iterative Equalization & Phase Smoothing
        z = y_cfo
        intermediates = []
        for stage in self.blocks:
            z = stage(z, c_mod)
            intermediates.append(z)

        return {
            "x_hat": z,
            "f_cfo_hat": f_cfo_hat,
            "y_whitened": y_w,
            "y_cma": y_cma,
            "y_cfo": y_cfo,
            "cfo_logits": cfo_logits,
            "c_mod": c_mod,
            "intermediate": intermediates,
        }
