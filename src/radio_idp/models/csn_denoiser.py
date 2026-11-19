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


class ConstellationVoronoiDenoiser(nnx.Module):
    """Next-Gen Constellation Voronoi Denoiser (CSN-v2) for radio-IDP.

    Features:
      1. Continuous 6D Operator Manifold + C-FNO Spectral Core.
      2. Cross-Attention Constellation Alphabet Tokenizer.
      3. Gated Residual Head with learnable blend factor alpha to prevent signal cancellation.
      4. Burst-level RMS power stabilization to strictly prevent origin collapse.
      5. Full carrier phasor derotation head.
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

        # 5. Temporal refinement convolutions
        self.refine_blocks = nnx.List(
            [TemporalRefinementBlock(d_model=d_model, rngs=rngs) for _ in range(num_refine_blocks)]
        )

        # 6. Denoising Heads: Residual displacement + Carrier phase correction + Gated blend
        self.head_displacement = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_model // 2, 2, rngs=rngs),
        )

        self.head_phasor = nnx.Sequential(
            nnx.Linear(d_model, d_model // 2, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_model // 2, 2, rngs=rngs),
        )

        # Learnable blend gating to prevent unconstrained cancellation of rx signal
        self.head_blend = nnx.Linear(d_model, 1, rngs=rngs)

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

        # 1. Build continuous operator manifold (B, L, 6)
        manifold = build_continuous_operator_manifold(rx_burst)

        # 2. Lift to complex latent function and apply C-FNO spectral layers
        v = self.lift(manifold)
        c_complex = self.cfno(v)

        # 3. Concatenate real/imag parts and project to d_model
        c_real = jnp.concatenate([c_complex.real, c_complex.imag], axis=-1)
        seq_h = self.seq_norm(nnx.gelu(self.seq_proj(c_real)))

        # 4. Embed constellation alphabet tokens
        const_tokens = self.const_embed(const_real)
        const_tokens_batch = jnp.broadcast_to(
            const_tokens[None, :, :], (b_size, const_tokens.shape[0], self.d_model)
        )

        # 5. Cross-attention
        fused = self.cross_attn(seq_h, const_tokens_batch)

        # 6. Temporal refinement convolutions
        h = fused
        for block in self.refine_blocks:
            h = block(h)

        # 7. Predict residual symbol displacement, carrier phasor, and blend gate
        disp = self.head_displacement(h)  # (B, L, 2)
        raw_phasor = self.head_phasor(h)  # (B, L, 2)
        raw_blend = self.head_blend(h)  # (B, L, 1)

        # Normalize phasor to unit circle for pure phase derotation
        phasor_norm = jnp.sqrt(jnp.sum(raw_phasor**2, axis=-1, keepdims=True) + 1e-12)
        unit_phasor = raw_phasor / phasor_norm  # [cos(phi), sin(phi)]

        # Sigmoid gate with -2.0 bias offset: starts at alpha ~ 0.12 so signal power is preserved
        alpha = jax.nn.sigmoid(raw_blend - 2.0)  # (B, L, 1)

        # Raw received coordinates
        rx_iq = jnp.stack([rx_burst.real, rx_burst.imag], axis=-1)

        # Apply carrier derotation
        cos_p = unit_phasor[..., 0]
        sin_p = unit_phasor[..., 1]
        derot_r = rx_iq[..., 0] * cos_p + rx_iq[..., 1] * sin_p
        derot_i = rx_iq[..., 1] * cos_p - rx_iq[..., 0] * sin_p
        derot_iq = jnp.stack([derot_r, derot_i], axis=-1)

        # Gated additive displacement
        unnorm_iq = derot_iq + alpha * disp

        # Burst-level RMS power stabilizer: prevents power collapsing toward origin
        burst_rms = jnp.sqrt(
            jnp.mean(jnp.sum(unnorm_iq**2, axis=-1, keepdims=True), axis=1, keepdims=True) + 1e-8
        )
        norm_scale = 0.5 * (1.0 / burst_rms) + 0.5
        denoised_iq = unnorm_iq * norm_scale
        denoised_complex = denoised_iq[..., 0] + 1j * denoised_iq[..., 1]

        return {
            "denoised_complex": denoised_complex,
            "denoised_iq": denoised_iq,
            "phasor": unit_phasor,
            "displacement": disp,
            "derotated_iq": derot_iq,
            "blend_alpha": alpha,
            "norm_scale": norm_scale,
        }
