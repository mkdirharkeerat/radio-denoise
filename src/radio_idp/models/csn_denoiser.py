"""Constellation Score Network (CSN) / Blind C-FNO Denoiser for radio-IDP.

Implements a blind neural denoiser anchored to the constellation manifold.
Operates WITHOUT any predetermined transmitted sequences during training.
Supports both modulation-wise training and dynamic modulation-independent alphabets.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from radio_idp.models.cfno_flow_engine import (
    ComplexFourierNeuralOperator,
    PointwiseLift,
    build_continuous_operator_manifold,
)


def build_enhanced_operator_manifold(rx_burst: jax.Array) -> jax.Array:
    """Construct 10-channel continuous operator manifold in real representation.

    Channels:
    [0]: Timestamp coordinate t_i = i / L in [0, 1] (Continuous resolution invariance)
    [1]: In-Phase Re(y(t_i))
    [2]: Quadrature Im(y(t_i))
    [3]: Conjugate In-Phase Re(y*(t_i)) = Re(y(t_i))
    [4]: Conjugate Quadrature Im(y*(t_i)) = -Im(y(t_i)) (Wirtinger non-circular geometry for IQ imbalance)
    [5]: Instantaneous Power P(t_i) = |y(t_i)|^2 (Rapp HPA non-linear saturation domain)
    [6]: Power deviation P(t_i) - mean(P(t_i)) (Zero-mean HPA saturation signature)
    [7]: Instantaneous CFO phase diff: angle(y[t] * conj(y[t-1]))
    [8]: Differential I-product: Re(y[t] * conj(y[t-1]))
    [9]: Differential Q-product: Im(y[t] * conj(y[t-1]))

    Args:
        rx_burst: Complex received signal of shape (B, L).

    Returns:
        Tensor of shape (B, L, 10).
    """
    b_size, seq_len = rx_burst.shape
    t_grid = jnp.broadcast_to(
        jnp.linspace(0.0, 1.0, seq_len, dtype=jnp.float32)[None, :, None],
        (b_size, seq_len, 1),
    )
    re_y = rx_burst.real[:, :, None]
    im_y = rx_burst.imag[:, :, None]
    re_conj = re_y
    im_conj = -im_y
    power = re_y**2 + im_y**2
    power_dev = power - jnp.mean(power, axis=1, keepdims=True)

    y_prev = jnp.roll(rx_burst, 1, axis=1).at[:, 0].set(0.0)
    diff_prod = rx_burst * jnp.conj(y_prev)
    delta_phi = jnp.angle(diff_prod)[:, :, None]
    diff_re = diff_prod.real[:, :, None]
    diff_im = diff_prod.imag[:, :, None]

    return jnp.concatenate(
        [t_grid, re_y, im_y, re_conj, im_conj, power, power_dev, delta_phi, diff_re, diff_im],
        axis=-1,
    )


def build_enhanced_operator_manifold_v3(rx_burst: jax.Array) -> jax.Array:
    """Construct 12-channel continuous operator manifold in real representation.

    Channels:
    [0]: Timestamp coordinate t_i = i / L in [0, 1] (Continuous resolution invariance)
    [1]: In-Phase Re(y(t_i))
    [2]: Quadrature Im(y(t_i))
    [3]: Conjugate In-Phase Re(y*(t_i)) = Re(y(t_i))
    [4]: Conjugate Quadrature Im(y*(t_i)) = -Im(y(t_i)) (Wirtinger non-circular geometry for IQ imbalance)
    [5]: Instantaneous Power P(t_i) = |y(t_i)|^2 (Rapp HPA non-linear saturation domain)
    [6]: Power deviation P(t_i) - mean(P(t_i)) (Zero-mean HPA saturation signature)
    [7]: Instantaneous CFO phase diff: angle(y[t] * conj(y[t-1]))
    [8]: Differential I-product: Re(y[t] * conj(y[t-1]))
    [9]: Differential Q-product: Im(y[t] * conj(y[t-1]))
    [10]: Re(y^4) / (max_power^2 + 1e-8) (4th-power quadrant carrier statistic)
    [11]: Im(y^4) / (max_power^2 + 1e-8) (4th-power quadrant carrier statistic)

    Args:
        rx_burst: Complex received signal of shape (B, L).

    Returns:
        Tensor of shape (B, L, 12).
    """
    b_size, seq_len = rx_burst.shape
    t_grid = jnp.broadcast_to(
        jnp.linspace(0.0, 1.0, seq_len, dtype=jnp.float32)[None, :, None],
        (b_size, seq_len, 1),
    )
    re_y = rx_burst.real[:, :, None]
    im_y = rx_burst.imag[:, :, None]
    re_conj = re_y
    im_conj = -im_y
    power = re_y**2 + im_y**2
    power_dev = power - jnp.mean(power, axis=1, keepdims=True)

    y_prev = jnp.roll(rx_burst, 1, axis=1).at[:, 0].set(0.0)
    diff_prod = rx_burst * jnp.conj(y_prev)
    delta_phi = jnp.angle(diff_prod)[:, :, None]
    diff_re = diff_prod.real[:, :, None]
    diff_im = diff_prod.imag[:, :, None]

    y4 = rx_burst**4
    max_p_sq = jnp.max(power, axis=1, keepdims=True) ** 2 + 1e-8
    y4_norm_re = y4.real[:, :, None] / max_p_sq
    y4_norm_im = y4.imag[:, :, None] / max_p_sq

    return jnp.concatenate(
        [
            t_grid,
            re_y,
            im_y,
            re_conj,
            im_conj,
            power,
            power_dev,
            delta_phi,
            diff_re,
            diff_im,
            y4_norm_re,
            y4_norm_im,
        ],
        axis=-1,
    )



class ConstellationEmbedding(nnx.Module):
    """Embeds an M-ary 2D complex constellation manifold into d_model dimension.

    Maps (M, 2) IQ points -> (M, d_model) semantic alphabet tokens.
    """

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(2, d_model, rngs=rngs)
        self.fc2 = nnx.Linear(d_model, d_model, rngs=rngs)
        self.norm = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, constellation_iq: jax.Array) -> jax.Array:
        # constellation_iq shape: (M, 2)
        h = nnx.gelu(self.fc1(constellation_iq))
        h = self.fc2(h)
        return self.norm(h)


class CrossAttentionBridge(nnx.Module):
    """Cross-Attention Bridge allowing continuous received burst sequence to query alphabet tokens.

    Queries: Sequence tokens of shape (B, L, d_model).
    Keys/Values: Constellation alphabet tokens of shape (B, M, d_model).
    Output: Constellation-informed sequence representations of shape (B, L, d_model).
    """

    def __init__(self, d_model: int, num_heads: int = 4, *, rngs: nnx.Rngs):
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=d_model,
            decode=False,
            rngs=rngs,
        )
        self.norm = nnx.LayerNorm(d_model, rngs=rngs)
        self.mlp_fc1 = nnx.Linear(d_model, d_model * 2, rngs=rngs)
        self.mlp_fc2 = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.norm_mlp = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, seq_tokens: jax.Array, const_tokens: jax.Array) -> jax.Array:
        # seq_tokens: (B, L, D)
        # const_tokens: (B, M, D)
        attended = self.attn(inputs_q=seq_tokens, inputs_k=const_tokens, inputs_v=const_tokens)
        h = self.norm(seq_tokens + attended)
        # Position-wise feed-forward
        h_ff = self.mlp_fc2(nnx.gelu(self.mlp_fc1(h)))
        return self.norm_mlp(h + h_ff)


class TemporalRefinementBlock(nnx.Module):
    """1D Convolutional Refinement block preserving temporal phase coherence."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(d_model, d_model, kernel_size=(5,), padding="SAME", rngs=rngs)
        self.norm1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.conv2 = nnx.Conv(d_model, d_model, kernel_size=(3,), padding="SAME", rngs=rngs)
        self.norm2 = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        res = x
        h = nnx.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return nnx.gelu(res + h)


class ConstellationScoreNetwork(nnx.Module):
    """Complete Blind C-FNO Constellation Score Network (CSN) Denoiser.

    Restores corrupted RF bursts blindly by learning attraction to the constellation manifold.
    Zero predetermined sequences needed during training.
    """

    def __init__(
        self,
        d_model: int = 128,
        modes: int = 48,
        num_cfno_layers: int = 4,
        num_cross_attn_heads: int = 4,
        num_refine_blocks: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model

        # 1. Continuous Operator Manifold Lift
        self.lift = PointwiseLift(in_channels=6, d_model=d_model, rngs=rngs)

        # 2. Complex Fourier Neural Operator (C-FNO)
        self.cfno = ComplexFourierNeuralOperator(
            d_model=d_model, modes=modes, num_layers=num_cfno_layers, rngs=rngs
        )

        # 3. Projection to real representation
        self.seq_proj = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.seq_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 4. Constellation Alphabet Tokenizer & Cross-Attention Bridge
        self.const_embed = ConstellationEmbedding(d_model=d_model, rngs=rngs)
        self.cross_attn = CrossAttentionBridge(
            d_model=d_model, num_heads=num_cross_attn_heads, rngs=rngs
        )

        # 5. Temporal Coherence & Smoothing Layers
        self.refine_blocks = nnx.List(
            [TemporalRefinementBlock(d_model=d_model, rngs=rngs) for _ in range(num_refine_blocks)]
        )

        # 6. Denoising Heads: Residual displacement + Carrier phase correction
        self.head_displacement = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_model // 2, 2, rngs=rngs),
        )

        # Unit-phasor carrier tracking head [cos(theta), sin(theta)]
        self.head_phasor = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_model // 2, 2, rngs=rngs),
        )

    def __call__(
        self,
        rx_burst: jax.Array,
        constellation_iq: jax.Array,
    ) -> dict[str, jax.Array]:
        """Denoise an arbitrary received RF burst using constellation manifold conditioning.

        Args:
            rx_burst: Complex received signal of shape (B, L).
            constellation_iq: Complex or Real constellation coordinates of shape (M, 2) or (M,).

        Returns:
            Dictionary with:
              'denoised_complex': Recovered symbols in C of shape (B, L)
              'denoised_iq': Recovered symbols in R of shape (B, L, 2)
              'phasor': Carrier tracking unit phasor of shape (B, L, 2)
              'displacement': Residual symbol shift of shape (B, L, 2)
        """
        b_size, seq_len = rx_burst.shape

        # Ensure constellation_iq has shape (M, 2) real
        if jnp.iscomplexobj(constellation_iq):
            const_real = jnp.stack([constellation_iq.real, constellation_iq.imag], axis=-1)
        else:
            const_real = constellation_iq

        # 1. Build continuous operator manifold (B, L, 6)
        manifold = build_continuous_operator_manifold(rx_burst)

        # 2. Lift to complex latent function and apply C-FNO spectral layers
        v = self.lift(manifold)
        c_complex = self.cfno(v)  # (B, L, d_model) in C

        # 3. Concatenate real and imaginary parts and project to d_model
        c_real = jnp.concatenate([c_complex.real, c_complex.imag], axis=-1)
        seq_h = self.seq_norm(nnx.gelu(self.seq_proj(c_real)))  # (B, L, d_model)

        # 4. Embed constellation alphabet tokens: (M, 2) -> (M, d_model)
        const_tokens = self.const_embed(const_real)  # (M, d_model)
        const_tokens_batch = jnp.broadcast_to(
            const_tokens[None, :, :], (b_size, const_tokens.shape[0], self.d_model)
        )

        # 5. Cross-attention: sequence queries constellation manifold
        fused = self.cross_attn(seq_h, const_tokens_batch)  # (B, L, d_model)

        # 6. Temporal refinement convolutions
        h = fused
        for block in self.refine_blocks:
            h = block(h)

        # 7. Predict residual symbol displacement and carrier phasor
        disp = self.head_displacement(h)  # (B, L, 2)
        raw_phasor = self.head_phasor(h)  # (B, L, 2)

        # Normalize phasor to unit circle for pure phase rotation (prevents scaling collapse)
        phasor_norm = jnp.sqrt(jnp.sum(raw_phasor**2, axis=-1, keepdims=True) + 1e-12)
        unit_phasor = raw_phasor / phasor_norm  # [cos(phi), sin(phi)]

        # Raw received baseband coordinates
        rx_iq = jnp.stack([rx_burst.real, rx_burst.imag], axis=-1)

        # Apply carrier derotation: (I + jQ) * (cos(phi) - j*sin(phi))
        # Re = I*cos + Q*sin
        # Im = Q*cos - I*sin
        cos_p = unit_phasor[..., 0]
        sin_p = unit_phasor[..., 1]

        # Derotate the received signal
        derot_r = rx_iq[..., 0] * cos_p + rx_iq[..., 1] * sin_p
        derot_i = rx_iq[..., 1] * cos_p - rx_iq[..., 0] * sin_p
        derot_iq = jnp.stack([derot_r, derot_i], axis=-1)

        # Add learned residual displacement
        denoised_iq = derot_iq + disp
        denoised_complex = denoised_iq[..., 0] + 1j * denoised_iq[..., 1]

        return {
            "denoised_complex": denoised_complex,
            "denoised_iq": denoised_iq,
            "phasor": unit_phasor,
            "displacement": disp,
            "derotated_iq": derot_iq,
        }


class DualStreamConstellationBridge(nnx.Module):
    """Bidirectional cross-attention: sequence tokens <-> constellation alphabet prior."""

    def __init__(self, d_model: int, num_heads: int = 4, *, rngs: nnx.Rngs):
        # Forward: sequence queries constellation alphabet tokens
        self.fwd_attn = CrossAttentionBridge(d_model, num_heads, rngs=rngs)
        # Reverse: constellation tokens query sequence to gather empirical cluster statistics
        self.rev_attn = CrossAttentionBridge(d_model, num_heads, rngs=rngs)
        # Gate: fuse sequence and updated constellation context
        self.gate_proj = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.gate_norm = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(self, seq_h: jax.Array, const_tokens: jax.Array) -> jax.Array:
        # seq_h: (B, L, D)
        # const_tokens: (B, M, D)
        fwd_out = self.fwd_attn(seq_h, const_tokens)
        rev_const = self.rev_attn(const_tokens, seq_h)
        const_ctx = jnp.mean(rev_const, axis=1, keepdims=True)  # (B, 1, D)
        concat = jnp.concatenate(
            [fwd_out, jnp.broadcast_to(const_ctx, fwd_out.shape)], axis=-1
        )
        return self.gate_norm(nnx.gelu(self.gate_proj(concat)))


class CausalTemporalAttention(nnx.Module):
    """Causal MHSA with ALiBi relative positional bias for phase-coherent temporal modeling."""

    def __init__(self, d_model: int, num_heads: int = 4, *, rngs: nnx.Rngs):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nnx.Linear(d_model, d_model, rngs=rngs)
        self.k_proj = nnx.Linear(d_model, d_model, rngs=rngs)
        self.v_proj = nnx.Linear(d_model, d_model, rngs=rngs)
        self.out_proj = nnx.Linear(d_model, d_model, rngs=rngs)

        self.norm = nnx.LayerNorm(d_model, rngs=rngs)
        self.ff_1 = nnx.Linear(d_model, d_model * 2, rngs=rngs)
        self.ff_2 = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.norm2 = nnx.LayerNorm(d_model, rngs=rngs)

    def _alibi_bias(self, L: int) -> jax.Array:
        """ALiBi slopes: head h gets slope 2^(-(h+1)*8/H)."""
        slopes = jnp.array([2.0 ** (-(i + 1) * 8.0 / self.num_heads) for i in range(self.num_heads)])
        positions = jnp.arange(L)
        rel = positions[None, :] - positions[:, None]  # (L, L), rel[i, j] = j - i
        # For j <= i (causal), signed distance is i - j = -rel >= 0
        bias = -slopes[:, None, None] * jnp.maximum(-rel[None, :, :], 0)
        # Causal mask: future positions (j > i, rel > 0) get large negative
        bias = jnp.where(rel[None, :, :] > 0, -1e9, bias)
        return bias

    def __call__(self, x: jax.Array, temperature: jax.Array | None = None) -> jax.Array:
        # x: (B, L, D)
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_proj(x).reshape(B, L, self.num_heads, self.head_dim).swapaxes(1, 2)
        v = self.v_proj(x).reshape(B, L, self.num_heads, self.head_dim).swapaxes(1, 2)

        scale = 1.0 / jnp.sqrt(self.head_dim)
        if temperature is not None:
            # temperature shape (B, 1) or scalar: reshape to (B, 1, 1, 1) for (B, num_heads, L, L)
            temp_broad = temperature.reshape(B, 1, 1, 1)
            scale = scale / (temp_broad + 1e-6)
        scores = jnp.matmul(q, k.swapaxes(-1, -2)) * scale
        bias = self._alibi_bias(L)
        scores = scores + bias[None, :, :, :]

        weights = jax.nn.softmax(scores, axis=-1)
        context = jnp.matmul(weights, v).swapaxes(1, 2).reshape(B, L, D)
        attended = self.out_proj(context)

        h = self.norm(x + attended)
        h2 = self.ff_2(nnx.gelu(self.ff_1(h)))
        return self.norm2(h + h2)


class HighwayGatedBlock(nnx.Module):
    """Highway Network bypass with -1.0 bias initialization (~73% passthrough at init)."""

    def __init__(self, inner_block: nnx.Module, d_model: int, *, rngs: nnx.Rngs):
        self.block = inner_block
        self.gate_proj = nnx.Linear(
            d_model,
            d_model,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.constant(-1.0),
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *args, **kwargs) -> jax.Array:
        T = jax.nn.sigmoid(self.gate_proj(x))
        Fx = self.block(x, *args, **kwargs)
        return T * Fx + (1.0 - T) * x


class BurstCFOHead(nnx.Module):
    """Estimates a single normalized CFO scalar per burst from global average pool."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.pool_proj = nnx.Linear(d_model, d_model // 2, rngs=rngs)
        self.cfo_proj = nnx.Linear(
            d_model // 2,
            1,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, h: jax.Array) -> jax.Array:
        h_pool = jnp.mean(h, axis=1)  # (B, D)
        h_cfo = nnx.gelu(self.pool_proj(h_pool))
        return jnp.tanh(self.cfo_proj(h_cfo))  # (B, 1)


class ResidualPhaseHead(nnx.Module):
    """Per-symbol phase increment prediction with cumulative integration: theta_res(t) = cumsum(delta_theta)."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.proj = nnx.Linear(d_model, d_model // 2, rngs=rngs)
        self.d_proj = nnx.Linear(
            d_model // 2,
            1,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, h: jax.Array) -> jax.Array:
        h2 = nnx.gelu(self.proj(h))
        delta_theta = (jnp.pi / 4.0) * jnp.tanh(self.d_proj(h2))  # (B, L, 1)
        theta_res = jnp.cumsum(delta_theta, axis=1)  # (B, L, 1)
        return theta_res


class ConstellationVoronoiDenoiser(nnx.Module):
    """Next-Gen Constellation Voronoi Denoiser (CSN-v2) for radio-IDP.

    Features:
      1. 10-channel Continuous Operator Manifold (build_enhanced_operator_manifold).
      2. Complex Fourier Neural Operator (C-FNO) Spectral Core.
      3. DualStreamConstellationBridge (bidirectional seq <-> alphabet cross-attention).
      4. CausalTemporalAttention with ALiBi relative positional bias.
      5. HighwayGatedBlock with -1.0 bias initialization (~73% passthrough at init).
      6. Decoupled Carrier Phase Derotation:
         - BurstCFOHead: Single normalized CFO scalar per burst from global average pool.
         - ResidualPhaseHead: Per-symbol phase increment with cumulative integration (cumsum).
         - Total derotation: theta(t) = 2*pi*f_cfo*t + theta_res(t).
      7. Bounded Additive Displacement Head: tanh(disp) * 0.316 (hard clamp to Voronoi interior).
      8. Gated blend factor: alpha = sigmoid(raw_blend - 2.0).
      9. No forward-pass global RMS scaling (log-ratio power barrier loss handles power conservation).
    """

    def __init__(
        self,
        d_model: int = 128,
        modes: int = 48,
        num_cfno_layers: int = 4,
        num_cross_attn_heads: int = 4,
        num_refine_blocks: int = 1,
        *,
        rngs: nnx.Rngs,
        **kwargs,
    ):
        self.d_model = d_model

        # 1. Continuous Operator Manifold Lift (10 channels)
        self.lift = PointwiseLift(in_channels=10, d_model=d_model, rngs=rngs)

        # 2. Complex Fourier Neural Operator (C-FNO)
        self.cfno = ComplexFourierNeuralOperator(
            d_model=d_model, modes=modes, num_layers=num_cfno_layers, rngs=rngs
        )

        # 3. Projection to real representation
        self.seq_proj = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.seq_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 4. Constellation Alphabet Tokenizer & Dual-Stream Bridge
        self.const_embed = ConstellationEmbedding(d_model=d_model, rngs=rngs)
        self.dual_bridge = DualStreamConstellationBridge(
            d_model=d_model, num_heads=num_cross_attn_heads, rngs=rngs
        )

        # 5. Causal Temporal Attention with Highway Gated bypass
        temporal_attn = CausalTemporalAttention(
            d_model=d_model, num_heads=num_cross_attn_heads, rngs=rngs
        )
        self.temporal = HighwayGatedBlock(temporal_attn, d_model=d_model, rngs=rngs)

        # 6. Decoupled Carrier Phase Derotation Heads
        self.cfo_head = BurstCFOHead(d_model=d_model, rngs=rngs)
        self.phase_head = ResidualPhaseHead(d_model=d_model, rngs=rngs)

        # 7. Gated Blend & Bounded Displacement Heads
        self.head_blend = nnx.Linear(d_model, 1, rngs=rngs)
        self.head_displacement = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(
                d_model // 2,
                2,
                kernel_init=nnx.initializers.uniform(0.01),
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            ),
        )

        # min decision distance for normalized 16-QAM is ~0.632; half is 0.316
        self.max_disp = 0.316

    def __call__(
        self,
        rx_burst: jax.Array,
        constellation_iq: jax.Array,
    ) -> dict[str, jax.Array]:
        b_size, seq_len = rx_burst.shape

        if jnp.iscomplexobj(constellation_iq):
            const_real = jnp.stack([constellation_iq.real, constellation_iq.imag], axis=-1)
        else:
            const_real = constellation_iq

        # 1. Build continuous 10-channel operator manifold
        manifold = build_enhanced_operator_manifold(rx_burst)

        # 2. Lift to complex latent function and apply C-FNO spectral layers
        v = self.lift(manifold)
        c_complex = self.cfno(v)

        # 3. Concatenate real/imag parts and project to d_model
        c_real = jnp.concatenate([c_complex.real, c_complex.imag], axis=-1)
        seq_h = self.seq_norm(nnx.gelu(self.seq_proj(c_real)))

        # 4. Embed constellation alphabet tokens & Dual-Stream Cross-Attention
        const_tokens = self.const_embed(const_real)
        const_tokens_batch = jnp.broadcast_to(
            const_tokens[None, :, :], (b_size, const_tokens.shape[0], self.d_model)
        )
        fused = self.dual_bridge(seq_h, const_tokens_batch)

        # 5. Causal Temporal Attention with Highway Network bypass
        h = self.temporal(fused)

        # 6. Decoupled Carrier Phase Derotation
        t_grid = jnp.linspace(0.0, 1.0, seq_len, dtype=jnp.float32)
        f_cfo = self.cfo_head(h)  # (B, 1)
        theta_cfo = 2.0 * jnp.pi * f_cfo[:, :, None] * t_grid[None, :, None]  # (B, L, 1)
        theta_res = self.phase_head(h)  # (B, L, 1)
        theta_total = theta_cfo + theta_res  # (B, L, 1)
        theta = theta_total[..., 0]  # (B, L)

        cos_p = jnp.cos(theta)
        sin_p = jnp.sin(theta)

        # Raw received coordinates
        rx_iq = jnp.stack([rx_burst.real, rx_burst.imag], axis=-1)

        # Apply carrier derotation: (I + jQ) * (cos(theta) - j*sin(theta))
        derot_r = rx_iq[..., 0] * cos_p + rx_iq[..., 1] * sin_p
        derot_i = rx_iq[..., 1] * cos_p - rx_iq[..., 0] * sin_p
        derot_iq = jnp.stack([derot_r, derot_i], axis=-1)

        # 7. Bounded Additive Displacement & Gated Blend
        alpha = jax.nn.sigmoid(self.head_blend(h) - 2.0)  # (B, L, 1)
        disp_raw = self.head_displacement(h)  # (B, L, 2)
        disp = jnp.tanh(disp_raw) * self.max_disp

        # Do NOT apply forward-pass global RMS scaling
        denoised_iq = derot_iq + alpha * disp
        denoised_complex = denoised_iq[..., 0] + 1j * denoised_iq[..., 1]

        return {
            "denoised_complex": denoised_complex,
            "denoised_iq": denoised_iq,
            "theta_cfo": theta_cfo[..., 0],
            "theta_res": theta_res[..., 0],
            "theta": theta,
            "blend_alpha": alpha,
            "displacement": disp,
            "derotated_iq": derot_iq,
            "phasor": jnp.stack([cos_p, sin_p], axis=-1),
        }


class SNRAdaptiveTemperature(nnx.Module):
    """Estimates per-burst log-SNR from power statistics -> attention temperature."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.proj = nnx.Linear(d_model, 1, rngs=rngs)

    def __call__(self, h: jax.Array) -> jax.Array:
        """Returns temperature scalar tau per burst (B, 1)."""
        h_pool = jnp.mean(h, axis=1)  # (B, D)
        # tau in [0.5, 2.0]: low SNR -> tau=2.0 (broad), high SNR -> tau=0.5 (sharp)
        log_tau = 0.7 * jnp.tanh(self.proj(h_pool))  # in [-0.7, 0.7]
        return jnp.exp(log_tau)  # (B, 1)


class PowerConditionedConstellationEmbedding(nnx.Module):
    """Embeds constellation IQ + per-burst mean power into d_model tokens."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(3, d_model, rngs=rngs)  # (I, Q, power_estimate)
        self.fc2 = nnx.Linear(d_model, d_model, rngs=rngs)
        self.norm = nnx.LayerNorm(d_model, rngs=rngs)

    def __call__(
        self,
        constellation_iq: jax.Array,  # (M, 2)
        mean_power: jax.Array,        # (B,) scalar per burst
    ) -> jax.Array:                   # (B, M, d_model)
        b = mean_power.shape[0]
        m = constellation_iq.shape[0]
        power_feat = jnp.broadcast_to(mean_power[:, None, None], (b, m, 1))
        const_feat = jnp.broadcast_to(constellation_iq[None, :, :], (b, m, 2))
        inp = jnp.concatenate([const_feat, power_feat], axis=-1)  # (B, M, 3)
        h = nnx.gelu(self.fc1(inp))
        return self.norm(self.fc2(h))  # (B, M, d_model)


def compute_differential_output(denoised_complex: jax.Array) -> jax.Array:
    """Compute differential transition sequence: d_k = x_k * conj(x_{k-1}) of shape (B, L-1)."""
    return denoised_complex[:, 1:] * jnp.conj(denoised_complex[:, :-1])


class FourthPowerPhaseExtractor(nnx.Module):
    """Blind absolute phase extractor using 4th-power statistic + residual correction."""

    def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        # Global quadrant logits (k=0,1,2,3 -> rotation 0, pi/2, pi, 3*pi/2)
        self.quadrant_pool = nnx.Linear(d_model, d_model // 2, rngs=rngs)
        self.quadrant_logits = nnx.Linear(d_model // 2, 4, rngs=rngs)

        # Per-symbol residual phase increment (small correction bounded to +/- pi/8 via tanh)
        self.res_proj = nnx.Linear(d_model, d_model // 2, rngs=rngs)
        self.res_delta = nnx.Linear(
            d_model // 2,
            1,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, h: jax.Array, rx_burst: jax.Array) -> dict[str, jax.Array]:
        # 1. Closed-form 4th-power estimate of base carrier phase
        # Note: For symmetric square/star constellations (QPSK, 16-QAM, APSK), E[s^4] is negative real (angle pi).
        # Therefore, E[y^4] = E[s^4] e^{j4*theta} = -|E[s^4]| e^{j4*theta} = |E[s^4]| e^{j(4*theta + pi)}.
        # To recover 4*theta cleanly, we take angle(-y4_mean) = angle(e^{j4*theta}) = 4*theta.
        y4 = rx_burst**4                              # (B, L)
        y4_mean = jnp.mean(y4, axis=1)                # (B,) complex
        phi4 = jnp.angle(-y4_mean)                    # (B,) in (-pi, pi]
        phi_base = phi4 / 4.0                         # (B,) principal 4th-power angle

        # 2. Learned quadrant logits from global pooled features
        h_pool = jnp.mean(h, axis=1)                  # (B, D)
        h_q = nnx.gelu(self.quadrant_pool(h_pool))
        logits = self.quadrant_logits(h_q)             # (B, 4)

        # 3. Soft quadrant rotation (circular mean for differentiability)
        candidates = phi_base[:, None] + jnp.array([0.0, jnp.pi / 2.0, jnp.pi, 3.0 * jnp.pi / 2.0])
        soft_weights = jax.nn.softmax(logits, axis=-1)  # (B, 4)
        sin_mean = jnp.sum(soft_weights * jnp.sin(candidates), axis=-1)  # (B,)
        cos_mean = jnp.sum(soft_weights * jnp.cos(candidates), axis=-1)  # (B,)
        theta_quadrant = jnp.arctan2(sin_mean, cos_mean)                # (B,)

        # 4. Per-symbol residual phase increment (small, constrained to +/- pi/8)
        h2 = nnx.gelu(self.res_proj(h))
        delta_theta = (jnp.pi / 8.0) * jnp.tanh(self.res_delta(h2))    # (B, L, 1)
        theta_res = jnp.cumsum(delta_theta[..., 0], axis=1)             # (B, L)

        # 5. Total phase: broadcast global quadrant + per-symbol residual
        theta_total = theta_quadrant[:, None] + theta_res               # (B, L)

        return {
            "theta": theta_total,
            "theta_quadrant": theta_quadrant,
            "theta_res": theta_res,
            "quadrant_logits": logits,
            "phi4_estimate": phi_base,
        }


class ConstellationVoronoiDenoiserV3(nnx.Module):
    """Constellation Voronoi Denoiser v3 (CSN-v3) with Blind 4th-Power Phase Sync and Differential Demapping.

    Features:
      1. 12-channel Continuous Operator Manifold (adds Re(y^4) and Im(y^4) normalized by max_power^2).
      2. Complex Fourier Neural Operator (C-FNO) with interleaved mode patterns [64, 24, 64, 24].
      3. Power-Conditioned Constellation Alphabet Tokenizer & DualStreamConstellationBridge.
      4. SNR-Adaptive Causal Temporal Attention with Highway Gated bypass.
      5. Decoupled Carrier Phase Derotation with FourthPowerPhaseExtractor & BurstCFOHead:
         theta_total(t) = 2*pi*f_cfo*t + theta_quadrant + theta_res(t).
      6. Bounded Additive Displacement Head clamped to Voronoi interior: tanh(disp) * 0.316.
      7. Gated blend factor: alpha = sigmoid(raw_blend - 2.0).
      8. Differential Demapping Output Head: d_k = x_k * conj(x_{k-1}).
    """

    def __init__(
        self,
        d_model: int = 128,
        modes: int | list[int] | tuple[int, ...] = (64, 24, 64, 24),
        num_cfno_layers: int = 4,
        num_cross_attn_heads: int = 4,
        num_refine_blocks: int = 1,
        *,
        rngs: nnx.Rngs,
        **kwargs,
    ):
        self.d_model = d_model

        # 1. Continuous Operator Manifold Lift (12 channels)
        self.lift = PointwiseLift(in_channels=12, d_model=d_model, rngs=rngs)

        # 2. Complex Fourier Neural Operator (C-FNO)
        self.cfno = ComplexFourierNeuralOperator(
            d_model=d_model, modes=modes, num_layers=num_cfno_layers, rngs=rngs
        )

        # 3. Projection to real representation
        self.seq_proj = nnx.Linear(d_model * 2, d_model, rngs=rngs)
        self.seq_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 4. Power-Conditioned Constellation Alphabet Tokenizer & Dual-Stream Bridge
        self.const_embed = PowerConditionedConstellationEmbedding(d_model=d_model, rngs=rngs)
        self.dual_bridge = DualStreamConstellationBridge(
            d_model=d_model, num_heads=num_cross_attn_heads, rngs=rngs
        )

        # 5. SNR-Adaptive Causal Temporal Attention with Highway Gated bypass
        temporal_attn = CausalTemporalAttention(
            d_model=d_model, num_heads=num_cross_attn_heads, rngs=rngs
        )
        self.temporal = HighwayGatedBlock(temporal_attn, d_model=d_model, rngs=rngs)
        self.snr_temp = SNRAdaptiveTemperature(d_model=d_model, rngs=rngs)

        # 6. Decoupled Carrier Phase Derotation Heads (CFO + 4th-Power Extractor)
        self.cfo_head = BurstCFOHead(d_model=d_model, rngs=rngs)
        self.phase_extractor = FourthPowerPhaseExtractor(d_model=d_model, rngs=rngs)

        # 7. Gated Blend & Bounded Displacement Heads
        self.head_blend = nnx.Linear(d_model, 1, rngs=rngs)
        self.head_displacement = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(
                d_model // 2,
                2,
                kernel_init=nnx.initializers.uniform(0.01),
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            ),
        )

        self.max_disp = 0.316

    def __call__(
        self,
        rx_burst: jax.Array,
        constellation_iq: jax.Array,
    ) -> dict[str, jax.Array]:
        b_size, seq_len = rx_burst.shape

        if jnp.iscomplexobj(constellation_iq):
            const_real = jnp.stack([constellation_iq.real, constellation_iq.imag], axis=-1)
        else:
            const_real = constellation_iq

        # Compute mean power per burst for conditioning
        mean_power = jnp.mean(rx_burst.real**2 + rx_burst.imag**2, axis=1)  # (B,)

        # 1. Build continuous 12-channel operator manifold
        manifold = build_enhanced_operator_manifold_v3(rx_burst)

        # 2. Lift to complex latent function and apply C-FNO spectral layers
        v = self.lift(manifold)
        c_complex = self.cfno(v)

        # 3. Concatenate real/imag parts and project to d_model
        c_real = jnp.concatenate([c_complex.real, c_complex.imag], axis=-1)
        seq_h = self.seq_norm(nnx.gelu(self.seq_proj(c_real)))

        # 4. Power-conditioned constellation alphabet tokens & Dual-Stream Cross-Attention
        const_tokens = self.const_embed(const_real, mean_power)  # (B, M, D)
        fused = self.dual_bridge(seq_h, const_tokens)

        # 5. SNR-Adaptive Causal Temporal Attention with Highway Network bypass
        tau = self.snr_temp(fused)  # (B, 1)
        h = self.temporal(fused, temperature=tau)

        # 6. Decoupled Carrier Phase Derotation
        t_grid = jnp.linspace(0.0, 1.0, seq_len, dtype=jnp.float32)
        f_cfo = self.cfo_head(h)  # (B, 1)
        theta_cfo = 2.0 * jnp.pi * f_cfo[:, :, None] * t_grid[None, :, None]  # (B, L, 1)

        phase_out = self.phase_extractor(h, rx_burst)
        # Combined phase: theta_total(t) = 2*pi*f_cfo*t + theta_quadrant + theta_res(t)
        theta_total = theta_cfo[..., 0] + phase_out["theta"]  # (B, L)

        cos_p = jnp.cos(theta_total)
        sin_p = jnp.sin(theta_total)

        # Raw received coordinates
        rx_iq = jnp.stack([rx_burst.real, rx_burst.imag], axis=-1)

        # Apply carrier derotation: (I + jQ) * (cos(theta) - j*sin(theta))
        derot_r = rx_iq[..., 0] * cos_p + rx_iq[..., 1] * sin_p
        derot_i = rx_iq[..., 1] * cos_p - rx_iq[..., 0] * sin_p
        derot_iq = jnp.stack([derot_r, derot_i], axis=-1)

        # 7. Bounded Additive Displacement & Gated Blend
        alpha = jax.nn.sigmoid(self.head_blend(h) - 2.0)  # (B, L, 1)
        disp_raw = self.head_displacement(h)  # (B, L, 2)
        disp = jnp.tanh(disp_raw) * self.max_disp

        denoised_iq = derot_iq + alpha * disp
        denoised_complex = denoised_iq[..., 0] + 1j * denoised_iq[..., 1]

        # 8. Differential transition output: d_k = x_k * conj(x_{k-1})
        diff_output = compute_differential_output(denoised_complex)

        return {
            "denoised_complex": denoised_complex,
            "denoised_iq": denoised_iq,
            "diff_output": diff_output,
            "theta": theta_total,
            "theta_total": theta_total,
            "theta_cfo": theta_cfo[..., 0],
            "theta_res": phase_out["theta_res"],
            "theta_quadrant": phase_out["theta_quadrant"],
            "quadrant_logits": phase_out["quadrant_logits"],
            "phi4_estimate": phase_out["phi4_estimate"],
            "blend_alpha": alpha,
            "displacement": disp,
            "derotated_iq": derot_iq,
            "phasor": jnp.stack([cos_p, sin_p], axis=-1),
            "snr_temperature": tau,
        }

