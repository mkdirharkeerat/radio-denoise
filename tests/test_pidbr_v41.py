"""Mandatory 7-Test Unit Suite for PI-DBR v4.1 (Phase 1C).

Tests:
1. Identity Init & Shape Test
2. Soft-Unit-Norm Bounds Test
3. 16-Step Momentum CMA Convergence Test
4. Stage 1 & Stage 1.5 Stop-Gradient Isolation Test
5. Expanded max_delay=4 Alignment Test
6. Center-Delay Tie-Breaker Neutrality Test
7. Zero-Leakage Blind Signature Test
"""

import inspect
import os
import sys

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from radio_idp.channel import add_awgn, add_cfo, add_multipath_fading
from radio_idp.losses import (
    align_c4_and_delay,
    compute_c4_alignment_loss,
    compute_cfo_spectral_ce_loss,
    compute_cma_aux_loss,
    compute_huber_cfo_loss,
    compute_multiscale_phase_loss,
    compute_si_snr_loss,
)
from radio_idp.models import (
    PIDBReceiver,
    UnrolledCMAPreEqualizer,
    iq_circularity_whitening,
    soft_unit_norm,
)


def test_1_identity_init_and_shape():
    """1. Identity Init & Shape Test."""
    model = PIDBReceiver(
        stages=6,
        d_model=128,
        d_gru=48,
        num_taps=21,
        cma_steps=16,
        rngs=nnx.Rngs(0),
    )
    b_size, seq_len = 4, 1024
    key = jax.random.key(42)
    y_raw = jax.random.normal(key, (b_size, seq_len)) + 1j * jax.random.normal(key, (b_size, seq_len))
    y_raw = y_raw.astype(jnp.complex64)

    out = model(y_raw)

    assert "x_hat" in out, "Missing x_hat in output"
    assert "f_cfo_hat" in out, "Missing f_cfo_hat in output"
    assert "f_cfo_stage1" in out, "Missing f_cfo_stage1 in output"
    assert "df_cfo_stage15" in out, "Missing df_cfo_stage15 in output"
    assert "cfo_logits" in out, "Missing cfo_logits in output"
    assert "res_cfo_logits" in out, "Missing res_cfo_logits in output"

    assert out["x_hat"].shape == (b_size, seq_len)
    assert out["f_cfo_hat"].shape == (b_size, 1)
    assert out["f_cfo_stage1"].shape == (b_size, 1)
    assert out["df_cfo_stage15"].shape == (b_size, 1)
    assert out["cfo_logits"].ndim == 2 and out["cfo_logits"].shape[0] == b_size
    assert out["res_cfo_logits"].ndim == 2 and out["res_cfo_logits"].shape[0] == b_size

    # Check for NaNs/Infs
    for k in ["x_hat", "f_cfo_hat", "f_cfo_stage1", "df_cfo_stage15", "cfo_logits", "res_cfo_logits"]:
        val = out[k]
        assert not jnp.any(jnp.isnan(val)), f"NaN detected in {k}"
        assert not jnp.any(jnp.isinf(val)), f"Inf detected in {k}"

    print("PASS: Test 1 - Identity Init & Shape Test")


def test_2_soft_unit_norm_bounds():
    """2. Soft-Unit-Norm Bounds Test."""
    # Extreme outlier |y| = 10.0
    y_large = jnp.array([10.0 + 0.0j, 0.0 + 10.0j, -7.071 + 7.071j], dtype=jnp.complex64)
    out_large = soft_unit_norm(y_large, eps=0.1)
    mag_large = jnp.abs(out_large)
    assert jnp.all(mag_large <= 1.0), f"Extreme outlier bound violated: {mag_large} > 1.0"

    # Near-zero |y| = 0.01
    y_small = jnp.array([0.01 + 0.0j, 0.0 + 0.01j], dtype=jnp.complex64)
    out_small = soft_unit_norm(y_small, eps=0.1)
    mag_small = jnp.abs(out_small)
    assert jnp.all(mag_small < 0.05), f"Near-zero damping bound violated: {mag_small} >= 0.05"

    print("PASS: Test 2 - Soft-Unit-Norm Bounds Test")


def test_3_cma_convergence():
    """3. 16-Step Momentum CMA Convergence Test."""
    key = jax.random.key(101)
    b_size, seq_len = 16, 1024
    k1, k2, k3 = jax.random.split(key, 3)

    labels = jax.random.randint(k1, shape=(b_size, seq_len), minval=0, maxval=4)
    constellation = jnp.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=jnp.complex64) / jnp.sqrt(2.0)
    tx = constellation[labels]

    # 3-tap diffuse non-minimum-phase channel
    h = jnp.array([0.45, 0.75 * 1j, -0.48], dtype=jnp.complex64)
    rx_faded = jax.vmap(add_multipath_fading, in_axes=(0, None))(tx, h)
    rx_cfo = jax.vmap(add_cfo, in_axes=(0, None))(rx_faded, 0.05)
    noise_keys = jax.random.split(k2, b_size)
    rx = jax.vmap(add_awgn, in_axes=(0, None, 0))(rx_cfo, 25.0, noise_keys)

    y_w = iq_circularity_whitening(rx)
    cma = UnrolledCMAPreEqualizer(num_taps=15, num_steps=16)
    y_cma, _ = cma(y_w)

    loss_w = float(compute_cma_aux_loss(y_w, r2=1.0))
    loss_cma = float(compute_cma_aux_loss(y_cma, r2=1.0))

    assert loss_cma < loss_w, f"CMA dispersion not reduced: loss_w={loss_w:.5f}, loss_cma={loss_cma:.5f}"
    print(f"PASS: Test 3 - 16-Step Momentum CMA Convergence Test (loss_w: {loss_w:.4f} -> loss_cma: {loss_cma:.4f})")


def test_4_stop_gradient_isolation():
    """4. Stage 1 & Stage 1.5 Stop-Gradient Isolation Test."""
    model = PIDBReceiver(
        stages=6,
        d_model=128,
        d_gru=48,
        num_taps=21,
        cma_steps=16,
        rngs=nnx.Rngs(123),
    )
    b_size, seq_len = 4, 1024
    key = jax.random.key(77)
    k1, k2 = jax.random.split(key)
    y_raw = (jax.random.normal(k1, (b_size, seq_len)) + 1j * jax.random.normal(k2, (b_size, seq_len))).astype(jnp.complex64)
    tx = y_raw

    # Part A: verify grad of align_c4_and_delay w.r.t cfo_sync and res_cfo_sync is exactly 0.0
    def align_loss(m):
        out = m(y_raw)
        return compute_c4_alignment_loss(out["x_hat"], tx, max_delay=4)

    grads_align = nnx.grad(align_loss)(model)

    cfo_conv_grads = jax.tree_util.tree_leaves(nnx.state(grads_align.cfo_sync, nnx.Param))
    res_cfo_conv_grads = jax.tree_util.tree_leaves(nnx.state(grads_align.res_cfo_sync, nnx.Param))

    for g in cfo_conv_grads:
        max_abs = float(jnp.max(jnp.abs(g)))
        assert max_abs == 0.0, f"Leaked gradient in cfo_sync: max_abs={max_abs}"

    for g in res_cfo_conv_grads:
        max_abs = float(jnp.max(jnp.abs(g)))
        assert max_abs == 0.0, f"Leaked gradient in res_cfo_sync: max_abs={max_abs}"

    # Part B: verify respective supervision losses produce strictly > 0.0 gradients
    f_cfo_true = jnp.full((b_size, 1), 0.05, dtype=jnp.float32)

    def s1_loss(m):
        out = m(y_raw)
        l_ce = compute_cfo_spectral_ce_loss(
            out["cfo_logits"], m.cfo_sync.cropped_freqs, f_cfo_true, temperature=m.cfo_sync.temperature
        )
        l_huber = compute_huber_cfo_loss(out["f_cfo_stage1"], f_cfo_true)
        return l_ce + l_huber

    grads_s1 = nnx.grad(s1_loss)(model)
    max_cfo_grad = max(float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(nnx.state(grads_s1.cfo_sync, nnx.Param)))
    assert max_cfo_grad > 0.0, f"Stage 1 CFO synchronizer grad is zero: {max_cfo_grad}"

    def s15_loss(m):
        out = m(y_raw)
        df_target = jnp.full((b_size, 1), 0.02, dtype=jnp.float32)
        l_ce = compute_cfo_spectral_ce_loss(
            out["res_cfo_logits"], m.res_cfo_sync.cropped_freqs, df_target, temperature=m.res_cfo_sync.temperature
        )
        l_huber = compute_huber_cfo_loss(out["df_cfo_stage15"], df_target)
        return l_ce + l_huber

    grads_s15 = nnx.grad(s15_loss)(model)
    max_res_grad = max(float(jnp.max(jnp.abs(g))) for g in jax.tree_util.tree_leaves(nnx.state(grads_s15.res_cfo_sync, nnx.Param)))
    assert max_res_grad > 0.0, f"Stage 1.5 Residual CFO synchronizer grad is zero: {max_res_grad}"

    print("PASS: Test 4 - Stage 1 & Stage 1.5 Stop-Gradient Isolation Test (Strictly 0.0 backprop, >0.0 direct)")


def test_5_expanded_max_delay_alignment():
    """5. Expanded max_delay=4 Alignment Test."""
    key = jax.random.key(99)
    b_size, seq_len = 4, 1024
    labels = jax.random.randint(key, shape=(b_size, seq_len), minval=0, maxval=4)
    constellation = jnp.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=jnp.complex64) / jnp.sqrt(2.0)
    tx = constellation[labels]

    # Construct x_hat shifted by d = -3 and rotated by -1j
    x_hat = jnp.roll(tx, shift=-3, axis=-1) * (-1j)

    c4_loss, x_hat_aligned, target_window = align_c4_and_delay(x_hat, tx, max_delay=4)
    ms_phase_loss = float(compute_multiscale_phase_loss(x_hat_aligned, target_window))
    si_snr_loss = float(compute_si_snr_loss(x_hat_aligned, target_window))

    assert float(c4_loss) < 1e-5, f"c4_loss {c4_loss} not < 1e-5"
    assert ms_phase_loss < 1e-5, f"ms_phase_loss {ms_phase_loss} not < 1e-5"
    assert si_snr_loss < -40.0, f"si_snr_loss {si_snr_loss} not < -40.0"

    print(f"PASS: Test 5 - Expanded max_delay=4 Alignment Test (c4_loss: {float(c4_loss):.2e}, ms_p: {ms_phase_loss:.2e}, si_snr: {si_snr_loss:.1f} dB)")


def test_6_center_delay_tie_breaker_neutrality():
    """6. Center-Delay Tie-Breaker Neutrality Test."""
    key = jax.random.key(55)
    b_size, seq_len = 4, 1024
    labels = jax.random.randint(key, shape=(b_size, seq_len), minval=0, maxval=4)
    constellation = jnp.array([1+1j, -1+1j, -1-1j, 1-1j], dtype=jnp.complex64) / jnp.sqrt(2.0)
    tx = constellation[labels]

    # Zero shift, exact identity: x_hat = tx
    x_hat = tx
    c4_loss, x_hat_aligned, target_window = align_c4_and_delay(x_hat, tx, max_delay=4)

    assert float(c4_loss) < 1e-10, f"Center delay tie-breaker polluted c4_loss: {c4_loss}"
    mse = float(jnp.mean(jnp.abs(x_hat_aligned - target_window) ** 2))
    assert mse < 1e-10, f"Aligned error not zero: {mse}"

    print(f"PASS: Test 6 - Center-Delay Tie-Breaker Neutrality Test (c4_loss: {float(c4_loss):.2e})")


def test_7_zero_leakage_blind_signature():
    """7. Zero-Leakage Blind Signature Test."""
    sig = inspect.signature(PIDBReceiver.__call__)
    param_names = list(sig.parameters.keys())
    assert param_names == ["self", "y_raw"], f"Blind invariant violated! Found parameters: {param_names}"
    print(f"PASS: Test 7 - Zero-Leakage Blind Signature Test ({param_names})")


def run_all_tests():
    print("=" * 70)
    print("RUNNING MANDATORY 7-TEST SUITE FOR PI-DBR v4.1 (Phase 1C)")
    print("=" * 70)
    test_1_identity_init_and_shape()
    test_2_soft_unit_norm_bounds()
    test_3_cma_convergence()
    test_4_stop_gradient_isolation()
    test_5_expanded_max_delay_alignment()
    test_6_center_delay_tie_breaker_neutrality()
    test_7_zero_leakage_blind_signature()
    print("=" * 70)
    print("ALL 7 UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
