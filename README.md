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

## Performance comparisons

These measurements come from the Mac experiments that preceded this port. The
Mac was a base M5 with a 10-core GPU and 16 GB unified memory.

### Inference on the M5

Median latency per batch after warm-up. The backends used the same six-stage
checkpoint and 128 simulated QPSK bursts.

| Bursts per batch | JAX CPU | Hybrid JAX Metal | AppleJAX GPU | Native MLX GPU |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 28.03 ms | 31.35 ms | 29.43 ms | **13.30 ms** |
| 16 | 92.36 ms | 92.00 ms | 106.74 ms | **61.98 ms** |
| 32 | 157.58 ms | 157.66 ms | 220.70 ms | **139.10 ms** |

At batch size 4, MLX processed about 301 bursts per second and took about half
the JAX CPU time. MLX and JAX CPU agreed on 131,003 of 131,072 symbol decisions.
Both scored about 22.66% bit error rate after timing and phase alignment using
the transmitted reference.

### Training and the RTX 4060 Laptop GPU

| Backend | Bursts per update | Updates per second | Timing basis |
| --- | ---: | ---: | --- |
| M5 AppleJAX GPU | 4 | 6.1 | 4,250 updates in 11m 35s |
| M5 JAX CPU | 4 | 10.4 | 45,750 resumed updates in 73m 03s |
| M5 native MLX GPU | 4 | 16.2 | Warm portion of a 200-update fine-tune |
| M5 native MLX GPU | 32 | 1.92 | Warm portion of a separate 12-update trial |
| RTX 4060 Laptop GPU, JAX/CUDA | Unconfirmed | 18.5 | Published result for the earlier six-stage Gen 9.2 model |

The two measured JAX phases on the M5 totaled 1h 24m 38s for 50,000 updates,
excluding any gap between phases. At the short MLX run's batch-4 rate, 50,000
updates would take about 52 minutes including the measured initial compilation
time. That run used prepared training data and did not include data generation,
validation, or periodic checkpoint writes. The current trainer generates its
own bursts, and its full-run time remains unmeasured.

The 4060 report uses an earlier model revision and does not confirm the batch size
used. The upstream benchmark script defaults to 32. At that size an update
processes eight times as many bursts as a batch-4 update, so comparing update
rates alone can give the wrong impression. The report lacks a comparable
six-stage inference timing. [Upstream optimization report](reports/pi_dbr_gen9/FINAL_OPTIMIZATION_REPORT.md)
· [Benchmark script](src/benchmark_study.py)

### General GPU benchmarks

Notebookcheck measured the base M5 GPU at 12,059 versus 19,186 for a 115 W RTX
4060 Laptop GPU in 3DMark Wild Life Extreme, and 74.9 versus 106.4 fps in
GFXBench Aztec Ruins 4K offscreen. The 4060 scored roughly 1.4–1.6 times higher
in these graphics tests. The results describe those laptop configurations and
do not predict training throughput. [Notebookcheck comparison](https://www.notebookcheck.net/Analysis-of-the-Apple-M5-SoC-Apple-silicon-extends-its-lead-over-AMD-Intel-and-Qualcomm.1144213.0.html)
