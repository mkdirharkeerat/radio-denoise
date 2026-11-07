"""Unified End-to-End Radio-IDP Model: Shared Transformer, Differentiable DSP, and Flow Denoiser."""

import jax
import jax.numpy as jnp
from flax import nnx

from radio_idp.dataset import LOWER_BOUNDS, UPPER_BOUNDS
from radio_idp.inversion import differentiable_denoise_pipeline


def get_sinusoidal_positional_encoding(seq_len: int, d_model: int) -> jax.Array:
    """Generate standard sinusoidal 1D positional encodings."""
    positions = jnp.arange(seq_len, dtype=jnp.float32)[:, None]
    dim_indices = jnp.arange(0, d_model, 2, dtype=jnp.float32)[None, :]
    frequencies = jnp.exp(-dim_indices * (jnp.log(10000.0) / d_model))
    angles = positions * frequencies

    pe = jnp.zeros((seq_len, d_model), dtype=jnp.float32)
    pe = pe.at[:, 0::2].set(jnp.sin(angles))
    pe = pe.at[:, 1::2].set(jnp.cos(angles))
    return pe


class TransformerBlock(nnx.Module):
    """Pre-LayerNorm Transformer Encoder Block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.ln1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=d_model,
            decode=False,
            rngs=rngs,
        )
        self.ln2 = nnx.LayerNorm(d_model, rngs=rngs)
        self.mlp_fc1 = nnx.Linear(d_model, mlp_dim, rngs=rngs)
        self.mlp_fc2 = nnx.Linear(mlp_dim, d_model, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        norm_x = self.ln1(x)
        attn_out = self.attn(norm_x)
        x = x + attn_out
        norm_x2 = self.ln2(x)
        mlp_out = self.mlp_fc2(nnx.gelu(self.mlp_fc1(norm_x2)))
        return x + mlp_out


class SinusoidalTimeEmbedding(nnx.Module):
    """Sinusoidal time embedding module for continuous flow matching time t in [0, 1]."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs):
        self.dim = dim
        self.fc1 = nnx.Linear(dim, dim, rngs=rngs)
        self.fc2 = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, t: jax.Array) -> jax.Array:
        # t shape: (B, 1, 1) or (B, 1)
        half_dim = self.dim // 2
        freqs = jnp.exp(-jnp.arange(half_dim, dtype=jnp.float32) * (jnp.log(10000.0) / (half_dim - 1)))
        args = t[..., 0] * freqs[None, :]
        emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)  # (B, dim)
        emb = nnx.gelu(self.fc1(emb))
        return self.fc2(emb)[:, None, :]  # (B, 1, dim)


class UnifiedRadioIDP(nnx.Module):
    """Unified End-to-End Radio Model.

    Combines:
    1. Shared 4-layer Pre-LN Transformer trunk (d=64).
    2. Late-stage Task Decoupling:
       - Deterministic branch: 1-layer task attention on [CLS] token -> Parameter & Tap heads.
       - Stochastic branch: 1-layer task attention on sequence tokens -> Flow Velocity head.
    3. Differentiable MMSE & parallel associative phase tracking bridge.
    4. Stationary Gaussian Prior Optimal Transport Flow Matching.
    """

    def __init__(
        self,
        in_channels: int = 5,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_dim: int = 128,
        head_hidden_dim: int = 128,
        max_seq_len: int = 1024,
        num_taps: int = 3,
        *,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.num_taps = num_taps
        self.max_seq_len = max_seq_len

        # 1. Input projection & [CLS] Token
        self.input_proj = nnx.Linear(in_channels, d_model, rngs=rngs)
        self.cls_token = nnx.Param(
            jax.random.normal(rngs.params(), shape=(1, 1, d_model)) * 0.02
        )
        self.pos_emb = nnx.Param(
            jax.random.normal(rngs.params(), shape=(max_seq_len + 1, d_model)) * 0.02
        )

        # 2. Shared Transformer Trunk (4 layers)
        self.trunk_blocks = nnx.List([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                rngs=rngs,
            )
            for _ in range(num_layers)
        ])
        self.trunk_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 3. Late-stage Task Decoupling
        # Global Deterministic Attention Block for [CLS] token
        self.det_block = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            rngs=rngs,
        )
        self.det_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # Local Stochastic Attention Block for sequence tokens
        self.stoch_block = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            rngs=rngs,
        )
        self.stoch_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 4. Deterministic Heads
        # Parameter Head: predicts 11 physical parameters + 1 noise variance sigma^2
        self.param_fc1 = nnx.Linear(d_model, head_hidden_dim, rngs=rngs)
        self.param_fc2 = nnx.Linear(head_hidden_dim, 12, rngs=rngs)

        # Complex Channel Tap Head: predicts normalized unit-energy taps in C^num_taps
        self.tap_fc1 = nnx.Linear(d_model, head_hidden_dim, rngs=rngs)
        self.tap_fc2 = nnx.Linear(head_hidden_dim, num_taps * 2, rngs=rngs)

        # 5. Stochastic Flow Matching Heads
        self.time_emb = SinusoidalTimeEmbedding(d_model, rngs=rngs)
        # Condition + Flow state projection: 2 (x_t) + 2 (x_cleaned) = 4 channels -> d_model
        self.flow_input_proj = nnx.Linear(4, d_model, rngs=rngs)
        self.flow_cross_attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=d_model,
            decode=False,
            rngs=rngs,
        )
        self.flow_cross_ln = nnx.LayerNorm(d_model, rngs=rngs)
        self.flow_mlp1 = nnx.Linear(d_model, head_hidden_dim, rngs=rngs)
        self.flow_mlp2 = nnx.Linear(head_hidden_dim, 2, rngs=rngs)

    def extract_representations(self, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Pass input through shared backbone and late-stage task decouplers.

        Args:
            x_in: Feature tensor of shape (B, L, C).

        Returns:
            tuple of (h_det, h_stoch)
            - h_det: Global representation of shape (B, d_model).
            - h_stoch: Sequence representation of shape (B, L, d_model).
        """
        b_size, seq_len, _ = x_in.shape
        tokens = self.input_proj(x_in)
        cls_tokens = jnp.broadcast_to(self.cls_token[...], (b_size, 1, self.d_model))
        tokens = jnp.concatenate([cls_tokens, tokens], axis=1)  # (B, L+1, d)

        pe = self.pos_emb[: seq_len + 1]
        h = tokens + pe[None, :, :]

        for block in self.trunk_blocks:
            h = block(h)
        h = self.trunk_norm(h)

        # Split CLS token (index 0) and sequence tokens (indices 1:L+1)
        h_cls = h[:, 0:1, :]
        h_seq = h[:, 1:, :]

        # Route through decoupled task-specific attention blocks
        h_det = self.det_norm(self.det_block(h_cls))[:, 0, :]
        h_stoch = self.stoch_norm(self.stoch_block(h_seq))
        return h_det, h_stoch

    def predict_parameters(self, h_det: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute physical parameters, noise variance, and complex taps from h_det."""
        b_size = h_det.shape[0]
        # Parameter prediction: [0, 1] bounded
        out_param = nnx.sigmoid(self.param_fc2(nnx.gelu(self.param_fc1(h_det))))
        theta_norm = out_param[:, :11]
        # Estimated noise variance: scaled logarithmically or sigmoid (1e-4 to 1.0)
        noise_var = 1e-4 + out_param[:, 11] * 0.9999

        # Complex Channel Tap Estimation
        tap_raw = self.tap_fc2(nnx.gelu(self.tap_fc1(h_det)))
        tap_ri = jnp.reshape(tap_raw, (b_size, self.num_taps, 2))
        pred_taps = tap_ri[:, :, 0] + 1j * tap_ri[:, :, 1]
        tap_energy = jnp.sqrt(jnp.sum(jnp.abs(pred_taps) ** 2, axis=-1, keepdims=True) + 1e-6)
        pred_taps = pred_taps / tap_energy

        return theta_norm, noise_var, pred_taps

    def apply_dsp_bridge(
        self,
        rx_burst: jax.Array,
        theta_norm: jax.Array,
        noise_var: jax.Array,
        pred_taps: jax.Array,
        stop_grad_params: bool = True,
    ) -> jax.Array:
        """Execute differentiable DSP bridge.

        Optionally stops gradients to theta and taps to prevent flow loss from corrupting
        physical parameter estimators.
        """
        if stop_grad_params:
            theta_norm_bridge = jax.lax.stop_gradient(theta_norm)
            pred_taps_bridge = jax.lax.stop_gradient(pred_taps)
            noise_var_bridge = jax.lax.stop_gradient(noise_var)
        else:
            theta_norm_bridge = theta_norm
            pred_taps_bridge = pred_taps
            noise_var_bridge = noise_var

        theta_phys = LOWER_BOUNDS + theta_norm_bridge * (UPPER_BOUNDS - LOWER_BOUNDS)

        def single_invert(rx_b, th, n_var, taps):
            amp_imb = 10.0 ** (th[3] / 20.0)
            phase_imb_rad = th[4] * (jnp.pi / 180.0)
            return differentiable_denoise_pipeline(
                rx_b,
                cfo_norm=th[1],
                taps=taps,
                v_sat=th[6],
                p=th[5],
                dc_i=th[7],
                dc_q=th[8],
                amp_imb=amp_imb,
                phase_imb_rad=phase_imb_rad,
                noise_var=n_var,
                track_carrier=True,
            )

        return jax.vmap(single_invert)(rx_burst, theta_phys, noise_var_bridge, pred_taps_bridge)

    def predict_velocity(
        self,
        x_t: jax.Array,
        x_cleaned: jax.Array,
        t: jax.Array,
        h_stoch: jax.Array,
    ) -> jax.Array:
        """Predict flow matching velocity field v_t(x_t, x_cleaned, t).

        Args:
            x_t: Intermediate flow state of shape (B, L, 2).
            x_cleaned: Conditioning deterministic DSP output of shape (B, L, 2).
            t: Flow time array of shape (B, 1, 1).
            h_stoch: Sequence features from transformer of shape (B, L, d_model).

        Returns:
            Predicted velocity of shape (B, L, 2).
        """
        # 1. Project input state + condition
        x_cat = jnp.concatenate([x_t, x_cleaned], axis=-1)  # (B, L, 4)
        flow_tokens = self.flow_input_proj(x_cat)  # (B, L, d_model)

        # 2. Add continuous sinusoidal time embedding
        t_emb = self.time_emb(t)  # (B, 1, d_model)
        flow_tokens = flow_tokens + t_emb

        # 3. Cross-attention with stochastic sequence features h_stoch
        norm_tokens = self.flow_cross_ln(flow_tokens)
        cross_out = self.flow_cross_attn(inputs_q=norm_tokens, inputs_k=h_stoch, inputs_v=h_stoch)
        fused = flow_tokens + cross_out

        # 4. Output projection to 2D velocity vector (Re, Im)
        v = self.flow_mlp2(nnx.gelu(self.flow_mlp1(fused)))
        return v

    def __call__(
        self,
        x_in: jax.Array,
        rx_burst: jax.Array,
        x_t: jax.Array | None = None,
        t: jax.Array | None = None,
        stop_grad_dsp: bool = True,
    ) -> dict[str, jax.Array]:
        """Unified forward pass.

        Returns dictionary containing theta_norm, noise_var, pred_taps, x_cleaned,
        and optionally predicted velocity v_t when x_t and t are provided.
        """
        h_det, h_stoch = self.extract_representations(x_in)
        theta_norm, noise_var, pred_taps = self.predict_parameters(h_det)
        x_cleaned_complex = self.apply_dsp_bridge(
            rx_burst, theta_norm, noise_var, pred_taps, stop_grad_params=stop_grad_dsp
        )
        x_cleaned_real = jnp.stack([x_cleaned_complex.real, x_cleaned_complex.imag], axis=-1)

        result = {
            "theta_norm": theta_norm,
            "noise_var": noise_var,
            "pred_taps": pred_taps,
            "x_cleaned_complex": x_cleaned_complex,
            "x_cleaned_real": x_cleaned_real,
        }

        if x_t is not None and t is not None:
            v_pred = self.predict_velocity(x_t, x_cleaned_real, t, h_stoch)
            result["v_pred"] = v_pred

        return result
