# radio-denoise

## Apple silicon with MLX

The native MLX port runs the six-stage PI-DBR receiver for 1,024-symbol QPSK bursts.
It supports training, resuming a run, and inference. The port uses MLX for the
receiver, gradients, optimizer updates, and synthetic training data.

Use Python 3.12 on an Apple silicon Mac.

```bash
python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -r mlx_port/requirements.txt
.venv-mlx/bin/python -m mlx_port.train --steps 200 --output checkpoints/mlx
```

Training starts with fresh weights by default. Pass `--weights path/to/weights.npz`
to start from a compatible six-stage checkpoint exported as a flat NPZ. The port
accepts MLX weights and flat JAX exports with the same parameter names and shapes.
The original checkpoint and datasets are kept outside Git.

The simulator uses the upstream channel's impairment ranges with uniform draws.
The upstream trainer uses Sobol sampling, so the generated bursts and training
curves differ. The MLX trainer defaults to four bursts per update and saves the
optimizer state in `latest.npz` and inference weights in `weights.npz`.

Continue the same run by setting a higher total step count.

```bash
.venv-mlx/bin/python -m mlx_port.train --steps 50000 --output checkpoints/mlx --resume
```

For inference, supply a complex NumPy array with shape `(bursts, 1024)`.
The output is a complex NumPy array of the same shape.

```bash
.venv-mlx/bin/python -m mlx_port.infer checkpoints/mlx/weights.npz bursts.npy recovered.npy
```
