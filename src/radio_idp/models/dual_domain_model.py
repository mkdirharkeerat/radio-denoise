"""Dual-Domain End-to-End Radio-IDP Model: Spectro-Spatial CNN + 1D WaveNet Flow Engine."""

import jax
import jax.numpy as jnp
import jax.scipy.signal as jss
from flax import nnx

from radio_idp.dataset import LOWER_BOUNDS, UPPER_BOUNDS
from radio_idp.inversion import differentiable_denoise_pipeline


def compute_stft_representation(
    rx_burst: jax.Array,
    nperseg: int = 64,
    noverlap: int = 32,
) -> jax.Array:
    """Extract a 2-channel 2D Spectrogram (Magnitude, Phase) from complex burst.

    Args:
        rx_burst: Complex received signal of shape (B, L).
        nperseg: Length of each segment for STFT.
        noverlap: Number of points of overlap between segments.

    Returns:
        Spectrogram tensor of shape (B, F, T, 2).
    """
    def single_stft(sig):
        _, _, zxx = jss.stft(sig, nperseg=nperseg, noverlap=noverlap, return_onesided=False)
        mag = jnp.abs(zxx)
        phase = jnp.angle(zxx)
        # Normalize magnitude on log/power scale
        log_mag = jnp.log1p(mag)
        return jnp.stack([log_mag, phase], axis=-1)

    return jax.vmap(single_stft)(rx_burst)


class SpectroSpatialCNNBlock(nnx.Module):
    """2D Convolutional Block with LayerNorm, ReLU, and 2x2 Average Pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(3, 3),
            padding="SAME",
            rngs=rngs,
        )
        self.norm = nnx.LayerNorm(num_features=out_channels, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = nnx.relu(self.norm(self.conv(x)))
        return nnx.avg_pool(h, window_shape=(2, 2), strides=(2, 2))


class SpectroSpatialCNN(nnx.Module):
    """4-Block Deep 2D CNN extracting macroscopic physical parameters theta and multipath taps h."""

    def __init__(
        self,
        in_channels: int = 2,
        num_taps: int = 3,
        hidden_dim: int = 512,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_taps = num_taps
        self.b1 = SpectroSpatialCNNBlock(in_channels, 64, rngs=rngs)
        self.b2 = SpectroSpatialCNNBlock(64, 128, rngs=rngs)
        self.b3 = SpectroSpatialCNNBlock(128, 256, rngs=rngs)
        self.b4 = SpectroSpatialCNNBlock(256, 512, rngs=rngs)

        # Dense projection: flattened spatial dimension (4 * 2 * 512 = 4096) -> hidden_dim
        self.fc_shared = nnx.Linear(4 * 2 * 512, hidden_dim, rngs=rngs)
        self.norm_shared = nnx.LayerNorm(hidden_dim, rngs=rngs)

        # Head 1: 11 Physical Parameters + 1 Noise Variance sigma^2
        self.param_fc = nnx.Linear(hidden_dim, 12, rngs=rngs)

        # Head 2: Complex Multipath Taps in C^num_taps (Re, Im)
        self.tap_fc = nnx.Linear(hidden_dim, num_taps * 2, rngs=rngs)

    def __call__(self, stft_in: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # stft_in shape: (B, 64, 33, 2) -> slice to 32 time bins: (B, 64, 32, 2)
        x = stft_in[:, :, :32, :]
        h = self.b4(self.b3(self.b2(self.b1(x))))  # (B, 4, 2, 512)
        b_size = h.shape[0]
        h_flat = jnp.reshape(h, (b_size, -1))
        h_feat = nnx.gelu(self.norm_shared(self.fc_shared(h_flat)))

        # 1. Parameter prediction (Sigmoid bounded)
        out_param = nnx.sigmoid(self.param_fc(h_feat))
        theta_norm = out_param[:, :11]
        noise_var = 1e-4 + out_param[:, 11] * 0.9999

        # 2. Channel Tap prediction (Unit energy normalized)
        tap_raw = self.tap_fc(h_feat)
        tap_ri = jnp.reshape(tap_raw, (b_size, self.num_taps, 2))
        pred_taps = tap_ri[:, :, 0] + 1j * tap_ri[:, :, 1]
        tap_energy = jnp.sqrt(jnp.sum(jnp.abs(pred_taps) ** 2, axis=-1, keepdims=True) + 1e-6)
        pred_taps = pred_taps / tap_energy

        return theta_norm, noise_var, pred_taps


class WaveNetBlock(nnx.Module):
    """1D Dilated Convolutional Block with Gated Tanh Units and Residual Skip."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.conv = nnx.Conv(
            in_features=channels,
            out_features=channels * 2,
            kernel_size=(3,),
            kernel_dilation=(dilation,),
            padding="SAME",
            rngs=rngs,
        )
        self.proj = nnx.Conv(channels, channels, kernel_size=(1,), rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = self.conv(x)
        h_tanh, h_sig = jnp.split(h, 2, axis=-1)
        gated = jnp.tanh(h_tanh) * nnx.sigmoid(h_sig)
        return x + self.proj(gated)


class WaveNetFlowEngine(nnx.Module):
    """1D Dilated Convolutional WaveNet learning Optimal Transport velocity field v_theta."""

    def __init__(
        self,
        in_channels: int = 4,  # x_t (2) + x_dsp (2)
        hidden_channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_channels = hidden_channels
        self.in_proj = nnx.Linear(in_channels, hidden_channels, rngs=rngs)

        # Sinusoidal time embedding module for continuous flow time t in [0, 1]
        self.time_fc1 = nnx.Linear(hidden_channels, hidden_channels, rngs=rngs)
        self.time_fc2 = nnx.Linear(hidden_channels, hidden_channels, rngs=rngs)

        # Stack of dilated convolutional blocks (receptive field spans the entire burst)
        self.blocks = nnx.List([
            WaveNetBlock(hidden_channels, dilation=d, rngs=rngs)
            for d in dilations
        ])

        self.out_norm = nnx.LayerNorm(hidden_channels, rngs=rngs)
        self.out_proj1 = nnx.Linear(hidden_channels, hidden_channels, rngs=rngs)
        self.out_proj2 = nnx.Linear(hidden_channels, 2, rngs=rngs)

    def compute_time_embedding(self, t: jax.Array) -> jax.Array:
        # t shape: (B, 1, 1)
        half_dim = self.hidden_channels // 2
        freqs = jnp.exp(-jnp.arange(half_dim, dtype=jnp.float32) * (jnp.log(10000.0) / (half_dim - 1)))
        args = t[..., 0] * freqs[None, :]
        emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)  # (B, hidden_channels)
        emb = nnx.gelu(self.time_fc1(emb))
        return self.time_fc2(emb)[:, None, :]  # (B, 1, hidden_channels)

    def __call__(
        self,
        x_t: jax.Array,
        x_dsp: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Predict 2D velocity vector v_theta(x_t, x_dsp, t).

        Args:
            x_t: Noisy flow state of shape (B, L, 2).
            x_dsp: Conditioning deterministic MMSE DSP signal of shape (B, L, 2).
            t: Continuous flow time of shape (B, 1, 1).

        Returns:
            Predicted velocity of shape (B, L, 2).
        """
        # Concatenate flow state and conditioning DSP signal
        x_cat = jnp.concatenate([x_t, x_dsp], axis=-1)  # (B, L, 4)
        h = self.in_proj(x_cat)  # (B, L, hidden_channels)

        # Broadcast continuous flow time embedding across sequence length L
        t_emb = self.compute_time_embedding(t)  # (B, 1, hidden_channels)
        h = h + t_emb

        for block in self.blocks:
            h = block(h)

        h = nnx.gelu(self.out_proj1(self.out_norm(h)))
        v = self.out_proj2(h)  # (B, L, 2)
        return v


class DualDomainRadioIDP(nnx.Module):
    """Dual-Domain End-to-End Radio Architecture.

    1. Spectro-Spatial CNN: 2D CNN over JAX STFT spectrogram -> (theta_hat, noise_var, h_hat).
    2. Differentiable MMSE Bridge: Stop-gradient on parameters -> (invert_dc, cfo, mmse, rapp, associative_scan).
    3. WaveNet Flow Engine: 1D Dilated Convolutional U-Net -> Optimal Transport velocity v_theta.
    """

    def __init__(
        self,
        num_taps: int = 3,
        cnn_hidden_dim: int = 1024,
        wavenet_channels: int = 256,
        wavenet_dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        *,
        rngs: nnx.Rngs,
    ):
        self.num_taps = num_taps
        self.macro_cnn = SpectroSpatialCNN(
            in_channels=2,
            num_taps=num_taps,
            hidden_dim=cnn_hidden_dim,
            rngs=rngs,
        )
        self.micro_wavenet = WaveNetFlowEngine(
            in_channels=4,
            hidden_channels=wavenet_channels,
            dilations=wavenet_dilations,
            rngs=rngs,
        )

    def extract_macro_parameters(self, rx_burst: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Compute STFT spectrogram natively in JAX and predict macro parameters."""
        stft_matrix = compute_stft_representation(rx_burst)
        return self.macro_cnn(stft_matrix)

    def apply_dsp_bridge(
        self,
        rx_burst: jax.Array,
        theta_norm: jax.Array,
        noise_var: jax.Array,
        pred_taps: jax.Array,
        stop_grad_params: bool = True,
    ) -> jax.Array:
        """Differentiable MMSE equalization & parallel associative phase tracking bridge."""
        if stop_grad_params:
            theta_norm_b = jax.lax.stop_gradient(theta_norm)
            pred_taps_b = jax.lax.stop_gradient(pred_taps)
            noise_var_b = jax.lax.stop_gradient(noise_var)
        else:
            theta_norm_b = theta_norm
            pred_taps_b = pred_taps
            noise_var_b = noise_var

        theta_phys = LOWER_BOUNDS + theta_norm_b * (UPPER_BOUNDS - LOWER_BOUNDS)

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

        return jax.vmap(single_invert)(rx_burst, theta_phys, noise_var_b, pred_taps_b)

    def predict_velocity(
        self,
        x_t: jax.Array,
        x_dsp: jax.Array,
        t: jax.Array,
    ) -> jax.Array:
        """Delegate to 1D Dilated WaveNet."""
        return self.micro_wavenet(x_t, x_dsp, t)

    def __call__(
        self,
        rx_burst: jax.Array,
        x_t: jax.Array | None = None,
        t: jax.Array | None = None,
        stop_grad_dsp: bool = True,
    ) -> dict[str, jax.Array]:
        """Dual-Domain forward pass."""
        theta_norm, noise_var, pred_taps = self.extract_macro_parameters(rx_burst)
        x_dsp_complex = self.apply_dsp_bridge(
            rx_burst, theta_norm, noise_var, pred_taps, stop_grad_params=stop_grad_dsp
        )
        x_dsp_real = jnp.stack([x_dsp_complex.real, x_dsp_complex.imag], axis=-1)

        result = {
            "theta_norm": theta_norm,
            "noise_var": noise_var,
            "pred_taps": pred_taps,
            "x_dsp_complex": x_dsp_complex,
            "x_dsp_real": x_dsp_real,
        }

        if x_t is not None and t is not None:
            v_pred = self.predict_velocity(x_t, x_dsp_real, t)
            result["v_pred"] = v_pred

        return result
