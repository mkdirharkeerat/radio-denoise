"""Train or resume the native MLX receiver on synthetic QPSK bursts."""

import argparse
import math
import time
from pathlib import Path

from .channel import simulate
from .initialize import initialize
from .receiver import load_weights, mx, power, receive


def align(z, target):
    length = z.shape[1] - 8
    rot = mx.array([1 + 0j, 1j, -1 + 0j, -1j], dtype=mx.complex64)
    windows = mx.stack([z[:, i : i + length] for i in range(9)], axis=1)
    cross = mx.mean(windows * mx.conjugate(target[:, None, :]), axis=2)
    costs = mx.mean(power(windows), axis=2)[:, :, None] - 2 * (cross[:, :, None] * rot).real
    costs = costs + 1e-4 * (mx.arange(9, dtype=mx.float32) - 4)[None, :, None] ** 2
    best = mx.stop_gradient(mx.argmin(costs.reshape(z.shape[0], -1), axis=1))
    chosen = mx.take_along_axis(z, (best // 4)[:, None] + mx.arange(length)[None, :], axis=1)
    return chosen * rot[best % 4][:, None]


def phase_loss(x, y):
    return mx.mean(1 - (x * mx.conjugate(y)).real * mx.rsqrt((power(x) + 1e-8) * (power(y) + 1e-8)))


def loss(params, fixed, x, tx, f):
    w = {**params, **fixed}
    out = receive(w, x, True)
    target = tx[:, 4:-4]
    pred = align(out["x_hat"], target)
    total = mx.mean(power(pred - target))
    for k in range(5):
        z = align(out["intermediate"][k], target)
        total = total + 0.5 * (k + 1) / 6 * mx.mean(power(z - target))

    def supervise(key, freqs, est, truth, sigma, delta, weight):
        df = freqs[1] - freqs[0]
        p = mx.softmax(-0.5 * ((freqs - 4 * truth) / (sigma * df)) ** 2, axis=1)
        logits = out[key] / 0.1
        ce = mx.mean(mx.logsumexp(logits, axis=1) - mx.sum(p * logits, axis=1))
        e = mx.abs(est - truth)
        return weight * ce + 15 * mx.mean(
            mx.where(e <= delta, 0.5 * e * e, delta * (e - 0.5 * delta))
        )

    total = total + supervise(
        "cfo_logits", w["cfo_sync/cropped_freqs"], out["f_cfo_stage1"], f, 2.0, 0.001, 1.0
    )
    residual = f - mx.stop_gradient(out["f_cfo_stage1"])
    residual = mx.clip(residual - 0.25 * mx.floor((residual + 0.125) / 0.25), -0.11, 0.11)
    total = total + supervise(
        "res_cfo_logits",
        w["res_cfo_sync/cropped_freqs"],
        out["df_cfo_stage15"],
        residual,
        1.5,
        0.0005,
        0.75,
    )
    for lag in (1, 4, 16, 64):

        def diff(v, lag=lag):
            return v[:, lag:] * mx.conjugate(v[:, :-lag])

        total = total + 0.35 / 4 * phase_loss(diff(pred), diff(target))
    total = total + 0.2 * phase_loss(pred, target)
    scale = mx.sum((pred * mx.conjugate(target)).real, axis=1, keepdims=True) / (
        mx.sum(power(target), axis=1, keepdims=True) + 1e-7
    )
    proj = scale * target
    ratio = (mx.sum(power(proj), axis=1) + 1e-7) / (mx.sum(power(pred - proj), axis=1) + 1e-7)
    return total - 0.2 * mx.mean(mx.log10(ratio)) + 0.15 * mx.mean((power(out["y_cma"]) - 1.0) ** 2)


def step(params, fixed, m, v, x, tx, f, t, lr):
    value, g = mx.value_and_grad(loss)(params, fixed, x, tx, f)
    norm = mx.sqrt(mx.sum(mx.stack([mx.sum(a * a) for a in g.values()])))
    scale = 1.0 / mx.maximum(1.0, norm)
    new = {}
    mm = {}
    vv = {}
    for key, a in g.items():
        a = a * scale
        mm[key] = 0.9 * m[key] + 0.1 * a
        vv[key] = 0.999 * v[key] + 0.001 * a * a
        update = (mm[key] / (1 - 0.9**t)) / (mx.sqrt(vv[key] / (1 - 0.999**t)) + 1e-8)
        new[key] = params[key] - lr * (update + 1e-4 * params[key])
    return new, mm, vv, value, norm


def save(path, arrays):
    temp = path.with_suffix(".tmp.npz")
    mx.savez(str(temp), **arrays)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200, help="Total updates for this run")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weights", type=Path, help="Initial weights in the receiver NPZ format")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/mlx"))
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true", help="Resume the latest saved update")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every) < 1:
        parser.error("Steps, batch size and save interval must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite")
    if args.resume and args.weights:
        parser.error("Choose either --resume or --weights")

    mx.set_default_device(mx.gpu)
    mx.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "latest.npz"
    start = 0
    if args.resume:
        if not checkpoint.exists():
            parser.error(f"No checkpoint at {checkpoint}")
        saved = mx.load(str(checkpoint))
        start = int(saved.pop("step").item())
        args.seed = int(saved.pop("seed").item())
        args.batch_size = int(saved.pop("batch_size").item())
        args.learning_rate = float(saved.pop("learning_rate").item())
        params, fixed, m, v = (
            {k.split("/", 1)[1]: a for k, a in saved.items() if k.startswith(prefix + "/")}
            for prefix in ("params", "fixed", "m", "v")
        )
    else:
        if checkpoint.exists():
            parser.error(f"{checkpoint} exists. Use --resume or choose a new --output directory.")
        params, fixed = load_weights(args.weights) if args.weights else initialize()
        m = {k: mx.zeros_like(a) for k, a in params.items()}
        v = {k: mx.zeros_like(a) for k, a in params.items()}

    if start >= args.steps:
        parser.error(f"Checkpoint is already at step {start}. Increase --steps to continue.")
    update = mx.compile(step)
    learning_rate = mx.array(args.learning_rate)
    started = time.perf_counter()
    for index in range(start + 1, args.steps + 1):
        mx.random.seed((args.seed + index) % 2**32)
        x, tx, f = simulate(args.batch_size)
        params, m, v, value, norm = update(
            params, fixed, m, v, x, tx, f, mx.array(float(index)), learning_rate
        )
        mx.eval(params, m, v, value, norm)
        loss_value, grad_norm = value.item(), norm.item()
        if not math.isfinite(loss_value + grad_norm):
            raise FloatingPointError(f"Nonfinite loss or gradient at step {index}")
        if index == start + 1 or index % 25 == 0 or index == args.steps:
            print(
                f"Step {index}/{args.steps}  loss {loss_value:.5f}  {time.perf_counter() - started:.1f}s",
                flush=True,
            )
        if index == start + 1 or index % args.save_every == 0 or index == args.steps:
            arrays = {
                "step": mx.array(index),
                "seed": mx.array(args.seed, dtype=mx.int64),
                "batch_size": mx.array(args.batch_size),
                "learning_rate": learning_rate,
            }
            for prefix, group in (("params", params), ("fixed", fixed), ("m", m), ("v", v)):
                arrays.update({f"{prefix}/{k}": a for k, a in group.items()})
            save(checkpoint, arrays)
    save(args.output / "weights.npz", {**params, **fixed})
    print(f"Saved {args.output / 'weights.npz'}", flush=True)


if __name__ == "__main__":
    main()
