"""Complex Fourier Neural Operator (C-FNO) + Continuous Neural ODE Flow Engine for radio-IDP."""

import jax
import jax.numpy as jnp
from flax import nnx


def build_continuous_operator_manifold(rx_burst: jax.Array) -> jax.Array:
    """Construct continuous operator manifold tensor of shape (B, L, 6) in real representation.

    Channels:
    [0]: Timestamp coordinate t_i = i / L in [0, 1] (Continuous resolution invariance)
    [1]: In-Phase Re(y(t_i))
    [2]: Quadrature Im(y(t_i))
    [3]: Conjugate In-Phase Re(y*(t_i)) = Re(y(t_i))
    [4]: Conjugate Quadrature Im(y*(t_i)) = -Im(y(t_i)) (Wirtinger non-circular geometry for IQ imbalance)
    [5]: Instantaneous Power P(t_i) = |y(t_i)|^2 (Rapp HPA non-linear saturation domain)

    Args:
        rx_burst: Complex received signal of shape (B, L).

    Returns:
        Tensor of shape (B, L, 6).
    """
    b_size, seq_len = rx_burst.shape
    # Coordinate grid t_i in [0, 1]
    t_grid = jnp.broadcast_to(
        jnp.linspace(0.0, 1.0, seq_len, dtype=jnp.float32)[None, :, None],
        (b_size, seq_len, 1),
    )
    re_y = rx_burst.real[:, :, None]
    im_y = rx_burst.imag[:, :, None]
    re_conj = re_y
    im_conj = -im_y
    power = (re_y**2 + im_y**2)

    return jnp.concatenate([t_grid, re_y, im_y, re_conj, im_conj, power], axis=-1)


def complex_gelu(z: jax.Array) -> jax.Array:
    """Complex GeLU activation applying GeLU independently to real and imaginary parts."""
    return nnx.gelu(z.real) + 1j * nnx.gelu(z.imag)


class ComplexLinear(nnx.Module):
    """1x1 Complex Linear Dense Layer (Pointwise Complex MLP).

    Implements: W * z = (W_r * z_r - W_i * z_i) + j * (W_r * z_i + W_i * z_r).
    """

    def __init__(self, in_features: int, out_features: int, *, rngs: nnx.Rngs):
        self.in_features = in_features
        self.out_features = out_features
        scale = 1.0 / jnp.sqrt(in_features)
        self.w_real = nnx.Param(jax.random.normal(rngs.params(), (in_features, out_features)) * scale)
        self.w_imag = nnx.Param(jax.random.normal(rngs.params(), (in_features, out_features)) * scale)
        self.b_real = nnx.Param(jnp.zeros((out_features,), dtype=jnp.float32))
        self.b_imag = nnx.Param(jnp.zeros((out_features,), dtype=jnp.float32))

    def __call__(self, z: jax.Array) -> jax.Array:
        zr, zi = z.real, z.imag
        wr, wi = self.w_real[...], self.w_imag[...]
        out_r = jnp.matmul(zr, wr) - jnp.matmul(zi, wi) + self.b_real[...]
        out_i = jnp.matmul(zr, wi) + jnp.matmul(zi, wr) + self.b_imag[...]
        return out_r + 1j * out_i


class PointwiseLift(nnx.Module):
    """Stage 1: Pointwise Lift disentangling memory-less physics (Rapp clipping and IQ skew).

    Maps continuous operator manifold (B, L, 6) -> Complex latent continuous function (B, L, d).
    """

    def __init__(self, in_channels: int = 6, d_model: int = 128, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(in_channels, d_model * 2, rngs=rngs)
        self.fc2 = nnx.Linear(d_model * 2, d_model * 2, rngs=rngs)
        self.d_model = d_model

    def __call__(self, manifold: jax.Array) -> jax.Array:
        h = nnx.gelu(self.fc1(manifold))
        h = self.fc2(h)
        # Form complex latent function v(t_i)
        v_real = h[:, :, : self.d_model]
        v_imag = h[:, :, self.d_model :]
        return v_real + 1j * v_imag


class SpectralConvolution1D(nnx.Module):
    """Stage 2A: Continuous Spectral Convolution in Fourier Domain.

    Multiplies lowest K Fourier modes by learnable complex weight tensor R_phi,
    learning the continuous Green's function transfer function for Multipath and CFO.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int, *, rngs: nnx.Rngs):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / jnp.sqrt(in_channels * out_channels)
        self.weights = nnx.Param(
            (jax.random.normal(rngs.params(), (in_channels, out_channels, modes))
             + 1j * jax.random.normal(rngs.params(), (in_channels, out_channels, modes)))
            * scale
        )

    def __call__(self, v: jax.Array) -> jax.Array:
        b_size, seq_len, _ = v.shape
        # Fast Fourier Transform along sequence coordinate
        v_ft = jnp.fft.fft(v, axis=1)

        out_ft = jnp.zeros((b_size, seq_len, self.out_channels), dtype=jnp.complex64)

        # Truncate and multiply lowest K positive and negative modes
        k = min(self.modes, seq_len // 2)
        v_ft_pos = v_ft[:, :k, :]
        modes_pos = jnp.einsum("bmi,iom->bmo", v_ft_pos, self.weights[..., :k])
        out_ft = out_ft.at[:, :k, :].set(modes_pos)

        v_ft_neg = v_ft[:, -k:, :]
        modes_neg = jnp.einsum("bmi,iom->bmo", v_ft_neg, self.weights[..., :k])
        out_ft = out_ft.at[:, -k:, :].set(modes_neg)

        # Inverse FFT returning to continuous coordinate domain
        return jnp.fft.ifft(out_ft, axis=1)


class CFNOBlock(nnx.Module):
    """Complete Complex Fourier Neural Operator Block with Spectral Conv + Skip + Complex GeLU."""

    def __init__(self, d_model: int, modes: int, *, rngs: nnx.Rngs):
        self.spectral_conv = SpectralConvolution1D(d_model, d_model, modes=modes, rngs=rngs)
        self.skip = ComplexLinear(d_model, d_model, rngs=rngs)

    def __call__(self, v: jax.Array) -> jax.Array:
        return complex_gelu(self.spectral_conv(v) + self.skip(v))


class ComplexFourierNeuralOperator(nnx.Module):
    """Full C-FNO solving continuous integral PDEs of LTI dispersive physics."""

    def __init__(
        self,
        d_model: int = 128,
        modes: int | list[int] | tuple[int, ...] = 48,
        num_layers: int = 4,
        *,
        rngs: nnx.Rngs,
    ):
        if isinstance(modes, int):
            modes_list = [modes] * num_layers
        else:
            modes_list = list(modes)
        self.blocks = nnx.List([
            CFNOBlock(d_model=d_model, modes=m, rngs=rngs)
            for m in modes_list
        ])

    def __call__(self, v: jax.Array) -> jax.Array:
        for block in self.blocks:
            v = block(v)
        return v  # Equalized Conditioning Function c(t_i)


class VectorFieldNetwork(nnx.Module):
    """Stage 3: Vector Field Network V_theta(x_tau, tau, c) predicting instantaneous velocity."""

    def __init__(
        self,
        d_condition: int = 128,
        hidden_dim: int = 128,
        *,
        rngs: nnx.Rngs,
    ):
        self.hidden_dim = hidden_dim
        # Inputs: x_tau (2: Re, Im) + c (2*d_condition: Re, Im) = 2 + 256 = 258 channels
        in_channels = 2 + d_condition * 2
        self.in_proj = nnx.Linear(in_channels, hidden_dim, rngs=rngs)

        # Sinusoidal time embedding module for continuous flow time tau in [0, 1]
        self.time_fc1 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        self.time_fc2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)

        # Local Depthwise Separable 1D Convolutions to smooth stochastic noise
        self.conv1 = nnx.Conv(hidden_dim, hidden_dim, kernel_size=(5,), padding="SAME", rngs=rngs)
        self.norm1 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.conv2 = nnx.Conv(hidden_dim, hidden_dim, kernel_size=(5,), padding="SAME", rngs=rngs)
        self.norm2 = nnx.LayerNorm(hidden_dim, rngs=rngs)
        self.conv3 = nnx.Conv(hidden_dim, hidden_dim, kernel_size=(3,), padding="SAME", rngs=rngs)
        self.norm3 = nnx.LayerNorm(hidden_dim, rngs=rngs)

        # Output projection to 2D velocity vector (Re, Im)
        self.out_fc = nnx.Linear(hidden_dim, 2, rngs=rngs)

    def compute_time_embedding(self, tau: jax.Array) -> jax.Array:
        # tau shape: (B, 1, 1)
        half_dim = self.hidden_dim // 2
        freqs = jnp.exp(-jnp.arange(half_dim, dtype=jnp.float32) * (jnp.log(10000.0) / (half_dim - 1)))
        args = tau[..., 0] * freqs[None, :]
        emb = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        return self.time_fc2(nnx.gelu(self.time_fc1(emb)))[:, None, :]

    def __call__(
        self,
        x_tau: jax.Array,
        c_complex: jax.Array,
        tau: jax.Array,
    ) -> jax.Array:
        """Compute instantaneous velocity vector field dx/dtau.

        Args:
            x_tau: Noisy trajectory state of shape (B, L, 2).
            c_complex: Deeply equalized C-FNO conditioning function of shape (B, L, d_model).
            tau: Continuous flow time of shape (B, 1, 1).

        Returns:
            Velocity vector of shape (B, L, 2).
        """
        c_real = jnp.concatenate([c_complex.real, c_complex.imag], axis=-1)  # (B, L, 2*d)
        inp = jnp.concatenate([x_tau, c_real], axis=-1)  # (B, L, 2 + 2*d)

        h = self.in_proj(inp) + self.compute_time_embedding(tau)

        # Local smoothing convolutions
        h = h + nnx.gelu(self.norm1(self.conv1(h)))
        h = h + nnx.gelu(self.norm2(self.conv2(h)))
        h = h + nnx.gelu(self.norm3(self.conv3(h)))

        v = self.out_fc(h)  # (B, L, 2)
        return v


class CFNONeuralODEFlowEngine(nnx.Module):
    """Complete Continuous Complex Fourier Neural Operator + Neural ODE Flow Engine."""

    def __init__(
        self,
        d_model: int = 128,
        modes: int = 48,
        num_cfno_layers: int = 4,
        vector_field_hidden: int = 128,
        *,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        # 1. Pointwise Lift
        self.lift = PointwiseLift(in_channels=6, d_model=d_model, rngs=rngs)
        # 2. Complex Fourier Neural Operator
        self.cfno = ComplexFourierNeuralOperator(
            d_model=d_model, modes=modes, num_layers=num_cfno_layers, rngs=rngs
        )
        # 3. Vector Field Network
        self.vector_field = VectorFieldNetwork(
            d_condition=d_model, hidden_dim=vector_field_hidden, rngs=rngs
        )

    def extract_conditioning(self, rx_burst: jax.Array) -> jax.Array:
        """Process continuous operator manifold through Pointwise Lift and C-FNO."""
        manifold = build_continuous_operator_manifold(rx_burst)
        v = self.lift(manifold)
        c = self.cfno(v)
        return c  # (B, L, d_model) in C

    def predict_velocity(
        self,
        x_tau: jax.Array,
        c_complex: jax.Array,
        tau: jax.Array,
    ) -> jax.Array:
        """Compute velocity field V_theta(x_tau, tau, c)."""
        return self.vector_field(x_tau, c_complex, tau)

    def solve_ode(
        self,
        c_complex: jax.Array,
        num_steps: int = 5,
        key_prior: jax.Array | None = None,
    ) -> jax.Array:
        """Solve Continuous Normalizing Flow initial value problem from x_0 ~ N(0, I) to clean x_1."""
        b_size, seq_len, _ = c_complex.shape
        dt = 1.0 / num_steps

        if key_prior is not None:
            x = jax.random.normal(key_prior, shape=(b_size, seq_len, 2))
        else:
            x = jnp.zeros((b_size, seq_len, 2), dtype=jnp.float32)

        for step in range(num_steps):
            tau_val = step * dt
            tau_arr = jnp.full((b_size, 1, 1), tau_val, dtype=jnp.float32)
            # Runge-Kutta 2nd-order (Heun's method) for accurate continuous integration
            k1 = self.predict_velocity(x, c_complex, tau_arr)
            tau_next = jnp.full((b_size, 1, 1), tau_val + dt, dtype=jnp.float32)
            k2 = self.predict_velocity(x + dt * k1, c_complex, tau_next)
            x = x + 0.5 * dt * (k1 + k2)

        return x  # (B, L, 2) in R

    def __call__(
        self,
        rx_burst: jax.Array,
        x_tau: jax.Array | None = None,
        tau: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Forward pass for training and inference."""
        c = self.extract_conditioning(rx_burst)
        result = {"c_complex": c}

        if x_tau is not None and tau is not None:
            v_pred = self.predict_velocity(x_tau, c, tau)
            result["v_pred"] = v_pred

        return result
