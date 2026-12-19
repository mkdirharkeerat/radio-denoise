"""Run an MLX checkpoint on a NumPy array of complex QPSK bursts."""

import argparse
from pathlib import Path

import numpy as np

from .receiver import load_weights, mx, receive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("input", type=Path, help="Complex NumPy array of shape (bursts, 1024)")
    parser.add_argument("output", type=Path, help="Output .npy file")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    rx = np.load(args.input, allow_pickle=False)
    if rx.ndim != 2 or rx.shape[0] == 0 or rx.shape[1] != 1024 or not np.iscomplexobj(rx):
        parser.error("Expected a nonempty complex array of shape (bursts, 1024)")
    mx.set_default_device(mx.gpu)
    params, fixed = load_weights(args.weights)
    weights = {**params, **fixed}
    predict = mx.compile(receive)
    result = np.empty(rx.shape, dtype=np.complex64)
    for start in range(0, len(rx), args.batch_size):
        batch = slice(start, start + args.batch_size)
        result[batch] = np.asarray(predict(weights, mx.array(rx[batch], dtype=mx.complex64)))
    np.save(args.output, result, allow_pickle=False)


if __name__ == "__main__":
    main()
