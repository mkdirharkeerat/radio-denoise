"""Transformer + MLP Stage 1 Parameter Estimator model for radio-IDP."""

import jax
import jax.numpy as jnp
from flax import nnx


def get_sinusoidal_positional_encoding(
    seq_len: int,
    d_model: int,
) -> jax.Array:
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
        # Pre-LN Self-Attention
        norm_x = self.ln1(x)
        attn_out = self.attn(norm_x)
        x = x + attn_out

        # Pre-LN Feed-Forward MLP
        norm_x2 = self.ln2(x)
        mlp_out = self.mlp_fc2(nnx.gelu(self.mlp_fc1(norm_x2)))
        x = x + mlp_out
        return x


class TransformerStage1Estimator(nnx.Module):
    """Transformer + MLP Parameter & Channel Tap Estimator for Stage 1.

    Maps received physical features (B, L, C) to:
    1. Normalized impairment parameters theta in [0, 1] of shape (B, 11).
    2. Estimated complex multipath channel tap vector in C^{num_taps} of shape (B, num_taps).

    Uses a learnable [CLS] token to preserve temporal phase variations and avoid
    the low-pass filtering effects of uniform global average pooling.
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_params: int = 11,
        num_taps: int = 3,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_dim: int = 128,
        head_hidden_dim: int = 128,
        max_seq_len: int = 1024,
        use_learnable_pe: bool = True,
        *,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.use_learnable_pe = use_learnable_pe
        self.max_seq_len = max_seq_len
        self.num_taps = num_taps

        # 1. Project input physical features -> d_model tokens
        self.input_proj = nnx.Linear(in_channels, d_model, rngs=rngs)

        # 2. Learnable [CLS] sequence aggregation token
        self.cls_token = nnx.Param(
            jax.random.normal(rngs.params(), (1, 1, d_model)) * 0.02
        )

        # 3. Positional Encodings sized for sequence + [CLS] token (max_seq_len + 1)
        total_tokens = max_seq_len + 1
        if use_learnable_pe:
            self.pos_emb: nnx.Param[jax.Array] = nnx.Param(
                jax.random.normal(rngs.params(), (total_tokens, d_model)) * 0.02
            )
        else:
            self.sin_pe = get_sinusoidal_positional_encoding(total_tokens, d_model)

        # 4. Stacked Transformer Encoder Blocks
        self.blocks = nnx.List(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    rngs=rngs,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nnx.LayerNorm(d_model, rngs=rngs)

        # 5. Parameter Regression MLP Head: d_model -> head_hidden_dim -> out_params (11)
        self.head_fc1 = nnx.Linear(d_model, head_hidden_dim, rngs=rngs)
        self.head_fc2 = nnx.Linear(head_hidden_dim, out_params, rngs=rngs)

        # 6. Channel Tap Estimator MLP Head: d_model -> head_hidden_dim -> num_taps * 2 (Re, Im)
        self.tap_fc1 = nnx.Linear(d_model, head_hidden_dim, rngs=rngs)
        self.tap_fc2 = nnx.Linear(head_hidden_dim, num_taps * 2, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        return_taps: bool = True,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Forward pass.

        Args:
            x: Input burst feature tensor of shape (B, L, C).
            return_taps: Whether to return predicted channel taps alongside theta.

        Returns:
            If return_taps is True:
                tuple of (theta_norm, pred_taps)
                - theta_norm: shape (B, 11) in normalized [0, 1] interval.
                - pred_taps: complex channel tap vector of shape (B, num_taps) normalized to unit energy.
            If return_taps is False:
                theta_norm: shape (B, 11)
        """
        b_size = x.shape[0]
        seq_len = x.shape[1]

        # Project features: (B, L, C) -> (B, L, d_model)
        tokens = self.input_proj(x)

        # Prepend learnable [CLS] token: (B, 1, d_model) + (B, L, d_model) -> (B, L + 1, d_model)
        cls_tokens = jnp.broadcast_to(self.cls_token[...], (b_size, 1, self.d_model))
        tokens = jnp.concatenate([cls_tokens, tokens], axis=1)

        # Add positional encodings for sequence length L + 1
        if self.use_learnable_pe:
            pe = self.pos_emb[: seq_len + 1]
        else:
            pe = self.sin_pe[: seq_len + 1]

        h = tokens + pe[None, :, :]

        # Pass through Transformer encoder blocks
        for block in self.blocks:
            h = block(h)

        h = self.final_norm(h)

        # Sequence Aggregation: extract [CLS] token representation at index 0
        h_cls = h[:, 0, :]

        # 1. Parameter Estimation (Sigmoid bounds parameters to [0, 1])
        theta_norm = nnx.sigmoid(self.head_fc2(nnx.gelu(self.head_fc1(h_cls))))

        if not return_taps:
            return theta_norm

        # 2. Complex Channel Tap Estimation
        tap_raw = self.tap_fc2(nnx.gelu(self.tap_fc1(h_cls)))
        tap_ri = jnp.reshape(tap_raw, (b_size, self.num_taps, 2))
        pred_taps = tap_ri[:, :, 0] + 1j * tap_ri[:, :, 1]
        tap_energy = jnp.sqrt(jnp.sum(jnp.abs(pred_taps) ** 2, axis=-1, keepdims=True) + 1e-6)
        pred_taps = pred_taps / tap_energy

        return theta_norm, pred_taps
