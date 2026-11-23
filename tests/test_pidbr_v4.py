"""Mandatory 6-Test Pre-Training Unit Suite for PI-DBR v4.

Verifies:
1. Identity Init Test: PIDBReceiver runs with zero NaNs/Infs, NeuralPhaseSmoother identity init error < 1e-5.
2. Exact Linear Convolution Test: complex_linear_conv1d matches np.convolve(mode="same") within < 1e-5.
3. Exact CMA Gradient Check: compute_cma_gradient matches jax.grad of CMA loss within < 1e-4.
4. Stage 1 Stop-Gradient Isolation Test: grad of c4 loss w.r.t CFO conv params is EXACTLY 0.0, while cfo loss grad > 0.
5. Aligned Loss Delay/Rotation Consistency Test: 1-sample delay + 90 deg rotation yields < 1e-5 alignment loss.
6. Zero-Leakage Blind Signature Test: inspect.signature(PIDBReceiver.__call__) parameters strictly ["self", "y_raw"].
"""

import inspect
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

from radio_idp.models import (
    PIDBReceiver,
    NeuralPhaseSmoother,
    WelchCFOSynchronizer,
    complex_linear_conv1d,
    compute_cma_gradient,
)
from radio_idp.losses import (
    align_c4_and_delay,
    compute_c4_alignment_loss,
    compute_multiscale_phase_loss,
    compute_aligned_symbol_phase_loss,
    compute_si_snr_loss,
    compute_cfo_spectral_ce_loss,
    compute_huber_cfo_loss,
)
from radio_idp.modulation import get_qpsk_constellation


def test_1_identity_init():
    """1. Identity Init Test: Model runs on random input without NaNs/Infs, smoother has identity init."""
    print("Running Test 1: Identity Init Test...")
    model = PIDBReceiver(stages=6, d_model=128, d_gru=48, num_taps=21, rngs=nnx.Rngs(0))
    key = jax.random.key(101)
    k1, k2 = jax.random.split(key)
    y = jax.random.normal(k1, (4, 1024)) + 1j * jax.random.normal(k2, (4, 1024))

    out = model(y)
    x_hat = out["x_hat"]
    assert not jnp.any(jnp.isnan(x_hat)), "NaNs detected in model output x_hat"
    assert not jnp.any(jnp.isinf(x_hat)), "Infs detected in model output x_hat"
    assert x_hat.shape == (4, 1024), f"Expected shape (4, 1024), got {x_hat.shape}"

    smoother = NeuralPhaseSmoother(d_hidden=48, rngs=nnx.Rngs(0))
    z = y
    z_out = smoother(z)
    max_err = float(jnp.max(jnp.abs(z_out - z)))
    print(f"  NeuralPhaseSmoother max |out - z|: {max_err:.3e}")
    assert max_err < 1e-5, f"Smoother init error {max_err} exceeds 1e-5"
    print("  [PASS] Test 1: Identity Init Test passed.\n")


def test_2_exact_linear_conv():
    """2. Exact Linear Convolution Test: Compare complex_linear_conv1d against np.convolve."""
    print("Running Test 2: Exact Linear Convolution Test...")
    key = jax.random.key(202)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    z = jax.random.normal(k1, (2, 1024)) + 1j * jax.random.normal(k2, (2, 1024))
    w = jax.random.normal(k3, (2, 21)) + 1j * jax.random.normal(k4, (2, 21))

    conv_jax = np.array(complex_linear_conv1d(z, w)[0])
    conv_np = np.convolve(np.array(z[0]), np.array(w[0]), mode="same")

    max_abs_err = float(np.max(np.abs(conv_jax - conv_np)))
    print(f"  Max absolute convolution error vs np.convolve: {max_abs_err:.3e}")
    assert max_abs_err < 1e-5, f"Convolution error {max_abs_err} exceeds 1e-5"
    print("  [PASS] Test 2: Exact Linear Convolution Test passed.\n")


def test_3_exact_cma_gradient():
    """3. Exact CMA Gradient Check: Verify compute_cma_gradient matches jax.grad of 0.25*((|z|^2 - 1)^2)."""
    print("Running Test 3: Exact CMA Gradient Check...")
    key = jax.random.key(303)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    y = jax.random.normal(k1, (1, 256)) + 1j * jax.random.normal(k2, (1, 256))
    num_taps = 15
    wr = jax.random.normal(k3, (1, num_taps)) * 0.1
    wi = jax.random.normal(k4, (1, num_taps)) * 0.1

    def loss_fn(r, i):
        w = r + 1j * i
        z = complex_linear_conv1d(y, w)
        return 0.25 * jnp.mean((jnp.abs(z)**2 - 1.0)**2)

    gr, gi = jax.grad(loss_fn, argnums=(0, 1))(wr, wi)
    w = wr + 1j * wi
    z = complex_linear_conv1d(y, w)
    cma_grad = compute_cma_gradient(y, z, num_taps=num_taps, r2=1.0)

    max_diff = float(jnp.max(jnp.abs((gr + 1j * gi) - cma_grad)))
    print(f"  Max absolute difference |jax.grad - compute_cma_gradient|: {max_diff:.3e}")
    assert max_diff < 1e-4, f"CMA gradient error {max_diff} exceeds 1e-4"
    print("  [PASS] Test 3: Exact CMA Gradient Check passed.\n")


def test_4_stage1_stop_gradient_isolation():
    """4. Stage 1 Stop-Gradient Isolation Test: Derotation grad is EXACTLY 0.0, loss grad is > 0."""
    print("Running Test 4: Stage 1 Stop-Gradient Isolation Test...")
    cfo_sync = WelchCFOSynchronizer(n_fft=2048, f_max=0.35, temperature=0.1, rngs=nnx.Rngs(0))
    constellation = get_qpsk_constellation()
    key = jax.random.key(404)
    k1, k2, k3 = jax.random.split(key, 3)

    labels = jax.random.randint(k1, (2, 1024), 0, 4)
    tx = constellation[labels]
    y_w = tx + 0.1 * (jax.random.normal(k2, (2, 1024)) + 1j * jax.random.normal(k3, (2, 1024)))
    y_cma = y_w
    f_cfo_true = jnp.array([[0.05], [-0.02]], dtype=jnp.float32)

    def loss_c4(m):
        y_derot, _, _ = m(y_w, y_cma)
        return compute_c4_alignment_loss(y_derot, tx)

    grads_c4 = nnx.grad(loss_c4)(cfo_sync)
    grad_c4_leaves = jax.tree_util.tree_leaves(nnx.state(grads_c4))
    max_abs_c4 = max(float(jnp.max(jnp.abs(g))) for g in grad_c4_leaves)
    print(f"  Max abs gradient of compute_c4_alignment_loss w.r.t CFO conv params: {max_abs_c4}")
    assert max_abs_c4 == 0.0, f"Expected exactly 0.0, got {max_abs_c4}"

    def loss_cfo(m):
        _, f_cfo_hat, logits = m(y_w, y_cma)
        l_ce = compute_cfo_spectral_ce_loss(logits, m.cropped_freqs, f_cfo_true, temperature=m.temperature)
        l_huber = compute_huber_cfo_loss(f_cfo_hat, f_cfo_true)
        return l_ce + l_huber

    grads_cfo = nnx.grad(loss_cfo)(cfo_sync)
    grad_cfo_leaves = jax.tree_util.tree_leaves(nnx.state(grads_cfo))
    max_abs_cfo = max(float(jnp.max(jnp.abs(g))) for g in grad_cfo_leaves)
    print(f"  Max abs gradient of (cfo_ce + cfo_huber) w.r.t CFO conv params: {max_abs_cfo:.3e}")
    assert max_abs_cfo > 0.0, "CFO supervisory gradient must be strictly positive"
    assert np.isfinite(max_abs_cfo), "CFO supervisory gradient must be finite"
    print("  [PASS] Test 4: Stage 1 Stop-Gradient Isolation Test passed.\n")


def test_5_aligned_loss_consistency():
    """5. Aligned Loss Delay/Rotation Consistency Test: Roll shift=1 * 1j gives < 1e-5 loss, SI-SNR < -40 dB."""
    print("Running Test 5: Aligned Loss Delay/Rotation Consistency Test...")
    key = jax.random.key(505)
    constellation = get_qpsk_constellation()
    labels = jax.random.randint(key, (4, 1024), 0, 4)
    tx = constellation[labels]

    # Shift by 1 symbol delay and 90 degree phase rotation (1j)
    x_hat = jnp.roll(tx, shift=1, axis=-1) * 1j

    c4_loss, x_hat_a, x_true_a = align_c4_and_delay(x_hat, tx, max_delay=2)
    ms_phase_loss = compute_multiscale_phase_loss(x_hat_a, x_true_a)
    sym_phase_loss = compute_aligned_symbol_phase_loss(x_hat_a, x_true_a)
    si_snr_loss = compute_si_snr_loss(x_hat_a, x_true_a)

    print(f"  c4_loss: {float(c4_loss):.3e}")
    print(f"  ms_phase_loss: {float(ms_phase_loss):.3e}")
    print(f"  sym_phase_loss: {float(sym_phase_loss):.3e}")
    print(f"  si_snr_loss: {float(si_snr_loss):.2f} dB")

    assert c4_loss < 1e-5, f"c4_loss {c4_loss} >= 1e-5"
    assert ms_phase_loss < 1e-5, f"ms_phase_loss {ms_phase_loss} >= 1e-5"
    assert sym_phase_loss < 1e-5, f"sym_phase_loss {sym_phase_loss} >= 1e-5"
    assert si_snr_loss < -40.0, f"si_snr_loss {si_snr_loss} >= -40.0"
    print("  [PASS] Test 5: Aligned Loss Delay/Rotation Consistency Test passed.\n")


def test_6_zero_leakage_blind_signature():
    """6. Zero-Leakage Blind Signature Test: PIDBReceiver.__call__ signature parameters strictly ['self', 'y_raw']."""
    print("Running Test 6: Zero-Leakage Blind Signature Test...")
    sig = inspect.signature(PIDBReceiver.__call__)
    params = list(sig.parameters.keys())
    print(f"  PIDBReceiver.__call__ parameter signature: {params}")
    assert params == ["self", "y_raw"], f"Expected ['self', 'y_raw'], got {params}"
    print("  [PASS] Test 6: Zero-Leakage Blind Signature Test passed.\n")


def run_all_tests():
    print("=" * 70)
    print("RUNNING MANDATORY 6-TEST PRE-TRAINING UNIT SUITE (tests/test_pidbr_v4.py)")
    print("=" * 70)
    test_1_identity_init()
    test_2_exact_linear_conv()
    test_3_exact_cma_gradient()
    test_4_stage1_stop_gradient_isolation()
    test_5_aligned_loss_consistency()
    test_6_zero_leakage_blind_signature()
    print("=" * 70)
    print("ALL 6 PRE-TRAINING UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
