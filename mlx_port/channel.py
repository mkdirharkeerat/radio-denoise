"""Generate synthetic QPSK bursts with the upstream channel's impairment ranges."""

from .receiver import mx, power

LOW = (-5, -0.08, 0.001, -2, -10, 1.5, 0.75, -0.2, -0.2, 0.15, 0)
HIGH = (32, 0.08, 0.05, 2, 10, 4, 1.8, 0.2, 0.2, 0.8, 10)


def quantize(x):
    step = 3 / 1023
    real = mx.clip(mx.round(x.real / step) * step, -1.5, 1.5)
    imag = mx.clip(mx.round(x.imag / step) * step, -1.5, 1.5)
    return real + 1j * imag


def simulate(batch_size):
    """Return received bursts, clean symbols and normalized carrier offsets."""
    low, high = mx.array(LOW), mx.array(HIGH)
    theta = low + mx.random.uniform(shape=(batch_size, len(LOW))) * (high - low)
    snr, cfo, phase_std, gain_db, phase_deg, p, saturation, dc_i, dc_q, decay, k = mx.split(
        theta, len(LOW), axis=1
    )

    labels = mx.random.randint(0, 4, shape=(batch_size, 1024))
    scale = 2**-0.5
    constellation = mx.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) * scale
    tx = constellation[labels]
    rx = quantize(tx)
    phase = phase_deg * (mx.pi / 180)
    q = 10 ** (gain_db / 20) * (rx.imag * mx.cos(phase) + rx.real * mx.sin(phase))
    rx = rx.real + dc_i + 1j * (q + dc_q)
    rx = rx / (1 + (mx.abs(rx) / saturation) ** (2 * p)) ** (1 / (2 * p))

    diffuse = (mx.random.normal((batch_size, 3)) + 1j * mx.random.normal((batch_size, 3))) * scale
    tap_power = mx.exp(-decay * mx.arange(3))
    taps = (mx.sqrt(k) * mx.array([1, 0, 0]) + diffuse) * mx.sqrt(tap_power)
    taps = taps * mx.rsqrt(mx.sum(power(taps), axis=1, keepdims=True))
    padded = mx.pad(rx, ((0, 0), (1, 1)))
    rx = sum(taps[:, i : i + 1] * padded[:, 2 - i : 1026 - i] for i in range(3))

    phase = 2 * mx.pi * cfo * mx.arange(1024)
    phase = phase + mx.cumsum(phase_std * mx.random.normal(rx.shape), axis=1)
    rx = rx * (mx.cos(phase) + 1j * mx.sin(phase))
    noise_std = mx.sqrt(mx.mean(power(rx), axis=1, keepdims=True) / (2 * 10 ** (snr / 10)))
    noise = mx.random.normal(rx.shape) + 1j * mx.random.normal(rx.shape)
    return quantize(rx + noise_std * noise), tx, cfo
