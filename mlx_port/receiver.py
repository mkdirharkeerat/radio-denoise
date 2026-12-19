"""Native MLX PI-DBR v4.1 for the 1024-symbol QPSK checkpoint."""

import math
import os
from pathlib import Path

# Reduced-precision matmuls perturb the frequency estimate over a 1024-symbol burst.
os.environ["MLX_ENABLE_TF32"] = "0"
import mlx.core as mx

N = 2048


def load_weights(path: Path):
    arrays = mx.load(str(path))
    trainable, fixed = {}, {}
    for key, value in arrays.items():
        if key.endswith("crop_indices"):
            continue
        (fixed if "hann_" in key or "cropped_freqs" in key else trainable)[key] = value
    mx.eval(trainable, fixed)
    return trainable, fixed


def gelu(x):
    return 0.5 * x * (1 + mx.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def power(x):
    return x.real * x.real + x.imag * x.imag


def normalize(x):
    return x * mx.rsqrt(mx.mean(power(x), axis=-1, keepdims=True) + 1e-8)


def dense(w, p, x):
    return x @ w[p + "/kernel"] + w[p + "/bias"]


def conv(w, p, x, d):
    k = w[p + "/kernel"]
    r = d * (k.shape[0] // 2)
    padded = mx.pad(x, [(0, 0), (r, r), (0, 0)])
    patches = mx.concatenate(
        [padded[:, t * d : t * d + x.shape[1]] for t in range(k.shape[0])], axis=-1
    )
    return patches @ k.reshape(-1, k.shape[-1]) + w[p + "/bias"]


def whiten(x):
    # Closed-form inverse square root of the positive definite 2x2 covariance.
    u = x.real - mx.mean(x.real, axis=1, keepdims=True)
    v = x.imag - mx.mean(x.imag, axis=1, keepdims=True)
    a = mx.mean(u * u, axis=1, keepdims=True) + 1e-5
    b = mx.mean(u * v, axis=1, keepdims=True)
    c = mx.mean(v * v, axis=1, keepdims=True) + 1e-5
    s = mx.sqrt(mx.maximum(a * c - b * b, 1e-10))
    scale = mx.rsqrt(2 * (a + c + 2 * s)) / s
    return (((c + s) * x.real - b * x.imag) + 1j * ((a + s) * x.imag - b * x.real)) * scale


def fft(x):
    return mx.fft.fft(x, n=N, axis=-1)


def corr(err, conj_spectrum, radius):
    # Zero-padding makes this linear correlation. Extract lags -radius..radius.
    cc = mx.fft.ifft(fft(err) * conj_spectrum, axis=-1)
    return mx.concatenate([cc[:, -radius:], cc[:, : radius + 1]], axis=1) / err.shape[1]


def cma(w, y):
    p = "cma_pre_eq/"
    beta = 0.9 * mx.sigmoid(w[p + "beta_logit"])
    mu = 0.8 * mx.sigmoid(w[p + "mu_logit"])
    reg = 0.1 * mx.sigmoid(w[p + "reg_logit"])
    r2 = mx.clip(w[p + "r2_param"], 0.5, 2.5)
    ident = (mx.arange(15) == 7).astype(mx.complex64)[None, :]
    taps = ident
    v = mx.zeros_like(taps)
    spectrum = fft(y)
    conj = mx.conjugate(spectrum)

    def apply(t):
        return mx.fft.ifft(spectrum * fft(t), axis=-1)[:, 7:1031]

    for i in range(16):
        look = taps + beta[i] * v
        z = apply(look)
        g = corr(z * (power(z) - r2[i]), conj, 7)
        norm = mx.sqrt(mx.sum(power(g), axis=1, keepdims=True) + 1e-6)
        v = beta[i] * v - mu[i] * (g / mx.maximum(norm, 1.0)) - reg[i] * (look - ident)
        taps = taps + v
        taps = taps * mx.minimum(
            1.0, 4 * mx.rsqrt(mx.sum(power(taps), axis=1, keepdims=True) + 1e-6)
        )
    return normalize(apply(taps))


def sync(w, z, raw=None):
    p = "cfo_sync/" if raw is not None else "res_cfo_sync/"
    freqs = w[p + "cropped_freqs"]
    offset = (N - freqs.size + 1) // 2

    def welch(x, size):
        frames = mx.as_strided(
            mx.contiguous(x),
            shape=(x.shape[0], 2048 // size - 1, size),
            strides=(1024, size // 2, 1),
        )
        psd = mx.mean(power(fft(frames * w[p + "hann_" + str(size)])), axis=1)
        med = mx.mean(mx.sort(psd, axis=1)[:, 1023:1025], axis=1, keepdims=True) + 1e-8
        log = mx.log1p(10 * psd / med)
        log = log / (mx.max(log, axis=1, keepdims=True) + 1e-8)
        return mx.roll(log, 1024, axis=1)[:, offset : offset + freqs.size]

    def square(x):
        u = x * mx.rsqrt(power(x) + 0.1)
        return u * u

    u = square(z)
    channels = [welch(u * u, k) for k in (64, 128, 256, 512)] + [welch(u, k) for k in (128, 256)]
    if raw is not None:
        v = square(raw)
        channels.extend(welch(v * v, k) for k in (64, 128, 256, 512))
    h = mx.stack(channels, axis=-1)
    for n, d in enumerate((1, 2, 4), 1):
        h = gelu(conv(w, p + f"conv{n}", h, d))
    logits = conv(w, p + "conv4", h, 1)[:, :, 0]
    f = mx.sum(mx.softmax(logits / 0.1, axis=1, precise=True) * freqs, axis=1, keepdims=True) / 4
    phase = -2 * math.pi * mx.stop_gradient(f) * mx.arange(1024, dtype=mx.float32)
    return z * (mx.cos(phase) + 1j * mx.sin(phase)), f, logits


def context(w, y):
    p = "context_enc/mlp/layers/"
    avg = mx.mean(power(y), axis=1) + 1e-8
    z = y * mx.rsqrt(avg[:, None])
    z2 = z * z
    m2 = mx.mean(z2, axis=1)
    m4 = mx.mean(z2 * z2, axis=1)
    c4 = m4 - 3 * m2 * m2
    c42 = mx.mean(power(z2), axis=1) - power(m2) - 2.0
    c6 = mx.mean(z2 * z2 * z2, axis=1) - 15 * m4 * m2 + 30 * m2 * m2 * m2
    r = mx.abs(z)
    sorted_r = mx.sort(r, axis=1)
    feats = [
        m2.real,
        m2.imag,
        mx.abs(m2),
        c4.real,
        c4.imag,
        mx.abs(c4),
        c42,
        mx.abs(c42),
        c6.real,
        c6.imag,
        mx.abs(c6),
    ]
    feats.extend(sorted_r[:, i] for i in (102, 256, 512, 768, 921))
    feats.extend(
        [mx.var(r, axis=1), mx.max(r * r, axis=1), mx.log10(avg + 1e-6), mx.mean(r, axis=1)]
    )
    return gelu(dense(w, p + "2", gelu(dense(w, p + "0", mx.stack(feats, axis=-1)))))


def equalize(w, p, z, c):
    z = z - mx.sigmoid(w[p + "dc_gate_logit"]) * mx.mean(z, axis=1, keepdims=True)
    u = normalize(z)
    lags = [mx.mean(power(u), axis=1), mx.zeros((z.shape[0],))]
    fourth = []
    for k in range(1, 8):
        prod = u[:, k:] * mx.conjugate(u[:, :-k])
        r = mx.mean(prod, axis=1)
        cumulant = mx.mean(power(u[:, k:]) * prod, axis=1) - 2 * r
        lags.extend([r.real, r.imag])
        fourth.extend([cumulant.real, cumulant.imag])
    spectrum = fft(z)
    g = corr(z * (power(z) - 1), mx.conjugate(spectrum), 10)
    g = g * mx.rsqrt(mx.sum(power(g), axis=1, keepdims=True) + 1e-6)
    h = mx.concatenate([c, mx.stack(lags + fourth, axis=1), g.real, g.imag], axis=1)
    for i in (0, 2, 4):
        h = dense(w, p + f"tap_predictor/layers/{i}", h)
        if i != 4:
            h = gelu(h)
    a, b, d, e = mx.split(h, 4, axis=1)
    linear = (mx.arange(21) == 10).astype(mx.float32) + a + 1j * b
    total = spectrum * fft(linear) + fft(mx.conjugate(z)) * fft(d + 1j * e)
    return mx.fft.ifft(total, axis=-1)[:, 10:1034]


def smooth(a, b):
    # Parallel prefix composition of the learned linear recurrence.
    n = a.shape[0]
    a = mx.concatenate([a, a[:, ::-1]])
    b = mx.concatenate([b, b[:, ::-1]])
    stride = 1
    while stride < a.shape[1]:
        padding = [(0, 0), (stride, 0), (0, 0)]
        b = b + a * mx.pad(b[:, :-stride], padding)
        if stride * 2 < a.shape[1]:
            a = a * mx.pad(a[:, :-stride], padding, constant_values=1.0)
        stride *= 2
    return mx.concatenate([b[:n], b[n:, ::-1]], axis=2)


def phase(w, p, z):
    r = mx.abs(z)
    u = z / (r + 1e-6)
    v = (u * u) * (u * u)
    diff = v * mx.conjugate(mx.concatenate([v[:, :1], v[:, :-1]], axis=1))
    feats = mx.stack([z.real, z.imag, r, v.real, v.imag, diff.real, diff.imag], axis=-1)
    x = gelu(dense(w, p + "in_proj", feats))
    a = mx.sigmoid(w[p + "decay_logit"] + 0.1 * dense(w, p + "decay_proj", x))
    h = smooth(a, (1.0 - a) * x)
    delta = dense(w, p + "phase_head/layers/2", gelu(dense(w, p + "phase_head/layers/0", h)))
    rot = 1.0 + delta[:, :, 0] - 1j * delta[:, :, 1]
    return z * rot * mx.rsqrt(power(rot) + 1e-6)


def residual(w, p, z, c):
    r = mx.clip(mx.abs(z), 0, 3)
    r3 = r * r * r
    feats = mx.stack([z.real, z.imag, r, r3 / 10, r3 * r * r / 50], axis=-1)
    h = gelu(dense(w, p + "lift_proj", feats))
    for n, d in enumerate((1, 2, 4), 1):
        a, b = mx.split(dense(w, p + f"film_gen{n}", c)[:, None, :], 2, axis=-1)
        h = gelu(conv(w, p + f"conv{n}", h, d) * (1 + a) + b)
    out = dense(w, p + "out_proj", h)
    return z + (out[:, :, 0] + 1j * out[:, :, 1])


def receive(w, x, trace=False):
    if x.shape[1:] != (1024,) or x.dtype != mx.complex64:
        raise ValueError("Expected complex64 bursts of shape (batch, 1024)")
    white = whiten(x)
    pre = cma(w, white)
    y, f, logits = sync(w, pre, white)
    c = context(w, y)
    z = y
    inter = []
    for i in range(6):
        p = f"blocks/{i}/"
        z = equalize(w, p + "fir/", z, c)
        z = phase(w, p + "phase_smoother/", z)
        z = residual(w, p + "volterra_tcn/", z, c)
        inter.append(z)
        if i == 1:
            z, df, refine = sync(w, z)
    if not trace:
        return z
    return dict(
        y_whitened=white,
        y_cma=pre,
        y_cfo=y,
        c_mod=c,
        intermediate=mx.stack(inter),
        x_hat=z,
        cfo_logits=logits,
        res_cfo_logits=refine,
        f_cfo_stage1=f,
        df_cfo_stage15=df,
        f_cfo_hat=f + df,
    )
