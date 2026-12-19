"""Initialize the six-stage QPSK receiver and its spectral buffers."""

from .receiver import N, mx


def initialize():
    weights, fixed = {}, {}

    def layer(name, shape, zero=False):
        fan_in = shape[0] if len(shape) == 2 else shape[0] * shape[1]
        weights[name + "/kernel"] = (
            mx.zeros(shape) if zero else mx.random.normal(shape) * fan_in**-0.5
        )
        weights[name + "/bias"] = mx.zeros((shape[-1],))

    p = "cma_pre_eq/"
    weights[p + "mu_logit"] = mx.full((16,), -0.85)
    weights[p + "beta_logit"] = mx.linspace(0.85, -1.7, 16)
    weights[p + "reg_logit"] = mx.full((16,), -2.2)
    weights[p + "r2_param"] = mx.ones((16,))

    for name, channels, widths, cutoff in (
        ("cfo_sync", (10, 32, 32, 16, 1), (7, 5, 5, 3), 0.35),
        ("res_cfo_sync", (6, 24, 24, 12, 1), (7, 5, 5, 3), 0.45),
    ):
        half = int(N * cutoff)
        fixed[name + "/cropped_freqs"] = mx.arange(-half, half + 1, dtype=mx.float32) / N
        for size in (64, 128, 256, 512):
            window = 0.5 - 0.5 * mx.cos(2 * mx.pi * mx.arange(size) / (size - 1))
            fixed[f"{name}/hann_{size}"] = window / mx.sqrt(mx.sum(window**2))
        for i, width in enumerate(widths):
            layer(f"{name}/conv{i + 1}", (width, channels[i], channels[i + 1]))

    layer("context_enc/mlp/layers/0", (20, 64))
    layer("context_enc/mlp/layers/2", (64, 64))
    decay = mx.exp(-mx.exp(-mx.linspace(mx.log(2.0), mx.log(2048.0), 48)))
    for i in range(6):
        p = f"blocks/{i}/"
        weights[p + "fir/dc_gate_logit"] = mx.array(0.0)
        weights[p + "phase_smoother/decay_logit"] = mx.log(decay) - mx.log1p(-decay)
        for suffix, shape, zero in (
            ("fir/tap_predictor/layers/0", (136, 128), False),
            ("fir/tap_predictor/layers/2", (128, 64), False),
            ("fir/tap_predictor/layers/4", (64, 84), True),
            ("phase_smoother/in_proj", (7, 48), False),
            ("phase_smoother/decay_proj", (48, 48), True),
            ("phase_smoother/phase_head/layers/0", (96, 48), False),
            ("phase_smoother/phase_head/layers/2", (48, 2), True),
            ("volterra_tcn/lift_proj", (5, 128), False),
            ("volterra_tcn/out_proj", (128, 2), True),
        ):
            layer(p + suffix, shape, zero)
        for stage in range(1, 4):
            layer(p + f"volterra_tcn/conv{stage}", (3, 128, 128))
            layer(p + f"volterra_tcn/film_gen{stage}", (64, 256))
    return weights, fixed
