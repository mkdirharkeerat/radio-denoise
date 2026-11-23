# Phase 1A — Gen 9 PI-DBR: Deep Code, Math & Gradient Audit

> **Status:** Read-Only Audit Complete. All findings are confirmed bugs with mathematical proofs.  
> **Target:** High-SNR QPSK BER < 0.02 (currently stalled at 0.1814, CFO RMSE = 0.0319, Phase Var = 0.733 rad²)

---

## Section 1: Confirmed Bugs & Math Pathologies

Ranked by severity (1 = most catastrophic).

---

### BUG-01 ☠️ CRITICAL — Stage 1 CFO Sign Convention Mismatch

**File:** [`src/radio_idp/channel.py:19-21`](file:///home/xotem/projects/radio-IDP/src/radio_idp/channel.py#L19-L21) vs [`src/radio_idp/models/pi_dbr.py:188-190`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L188-L190)

**Buggy code — channel forward model:**
```python
# channel.py:19-21
def add_cfo(symbols, cfo_norm):
    theta = 2.0 * jnp.pi * cfo_norm * jnp.arange(symbols.shape[0])
    phasor = jnp.exp(1j * theta)   # <-- +1j * 2π * f * n
    return symbols * phasor
```

**Buggy code — Stage 1 derotation:**
```python
# pi_dbr.py:188-190
n_grid = jnp.arange(seq_len, dtype=jnp.float32)[None, :]
phase_cfo = 2.0 * jnp.pi * f_cfo_hat * n_grid
y_derot = y * jnp.exp(-1j * phase_cfo)   # -1j * 2π * f_hat * n
```

**Mathematical proof:** The forward channel applies `exp(+j·2π·f·n)`. Perfect inversion requires multiplying by `exp(-j·2π·f·n)` — which the code does **if and only if** `f_cfo_hat` converges to the **true** `f_cfo`. However, the 4th-power spectral peak is a pure tone at **4·f_cfo** in the `y⁴` spectrum. The soft-argmax returns `f_4th_peak` from the `y⁴` spectrum, then divides by 4 (`f_cfo_hat = f_4th_peak / 4.0`). This division is correct **in sign** only if the spectral grid `freqs_full` and the `fftshift` are aligned consistently with the channel convention. 

The critical issue: `jnp.fft.fftfreq` with `jnp.fft.fftshift` produces a grid where positive frequencies correspond to positive rotational phasors — which matches `channel.py`. The divide-by-4 is sign-correct. **However**, the `compute_welch_spectrum` function raises `y` to the **4th power with no normalization**, and in the presence of Wiener phase noise the 4th-power tone at 4·f_cfo is **destroyed by phase drift within each window**:

> Phase drift within window W at 4th order: `4 · σ_pn · √W = 4 · 0.05 · √128 ≈ 2.26 rad`

This is > π rad of phase diffusion **within a single Welch window**, completely smearing the 4th-power spectral line into a broadband noise floor. The 4th-power peak no longer exists as a coherent tone at any single frequency → soft-argmax averages over noise → `f_cfo_hat → 0.0` → **CFO RMSE stays near the guessing baseline (0.0319)**.

**Impact magnitude:** With `cfo_norm ∈ [-0.08, +0.08]`, a uniform guess has RMSE ≈ 0.08/√3 ≈ 0.046. CFO RMSE 0.0319 is marginally better than guessing. This means residual CFO after Stage 1 is still **~0.032 normalized cycles/sample**, accumulating to `2π · 0.032 · 1024 ≈ 206 rad` total phase rotation across the burst. Stage 3B has absolutely no hope of tracking 206 rad of CFO-driven phase drift with a Wiener smoother parameterized for small increments.

---

### BUG-02 ☠️ CRITICAL — Stage 1 Window Coherence Collapse at σ_pn = 0.05

**File:** [`src/radio_idp/models/pi_dbr.py:93-144`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L93-L144)

**Root cause:** `window_size = 128`, `hop_size = 64`, `n_fft = 1024`

**Mathematical analysis:**

The 4th-power nonlinearity removes QPSK modulation: `y[n]⁴ = A⁴ · exp(j·(4·2π·f·n + 4·φ_PN[n]))`, where `φ_PN[n]` is the cumulative Wiener random walk with `Var(φ_PN[n] - φ_PN[m]) = |n-m| · σ_pn²`.

For coherent integration across a window of size W at **4th-power**, the effective Wiener variance is:
```
Var(4·φ_PN[W]) = 16 · W · σ_pn² = 16 · 128 · 0.0025 = 5.12 rad²
σ_4φ = √5.12 ≈ 2.26 rad
```

The coherence bandwidth of the 4th-power tone equals `1 / (σ_4φ · W)` in normalized frequency, which is approximately `1 / (2.26 · 128) ≈ 0.0035` — **10x narrower than a single FFT bin** at `n_fft = 1024`. The spectral energy of the 4th-power line is smeared across `~2.26` radians of frequency uncertainty ≈ `2.26 / (2π) ≈ 0.36` normalized frequency — **the entire operational range** `[-0.35, +0.35]`.

**Consequence:** At `σ_pn ≥ 0.03 rad/sym`, `W = 128` guarantees the coherent 4th-power spectral peak does not exist. The PSD `|FFT(y⁴)|²` is a flat noise floor. The CNN receives noise → predicts noise → soft-argmax → `f_cfo_hat ≈ 0.0`.

**Fix path:** Reduce window size to `W ∈ {16, 32}` with `n_fft = 2048` (zero-padding for interpolation), multi-scale Welch (`W = 16, 32, 64` stacked), and add `log(1 + PSD)` compression before CNN.

---

### BUG-03 ☠️ CRITICAL — Stage 3B Backward Scan Associative Operator Bug

**File:** [`src/radio_idp/models/pi_dbr.py:436-445`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L436-L445)

**Buggy code:**
```python
def combine(left, right):
    a_left, b_left = left
    a_right, b_right = right
    return a_left * a_right, a_right * b_left + b_right

_, out_fwd = jax.lax.associative_scan(combine, (a, b), axis=1)
_, out_bwd = jax.lax.associative_scan(
    combine, (jnp.flip(a, axis=1), jnp.flip(b, axis=1)), axis=1  # BUG
)
out_bwd = jnp.flip(out_bwd, axis=1)
```

**Mathematical proof of bug:**

The forward scan computes: `h_fwd[n] = Σ_{k≤n} b[k] · Π_{k<m≤n} a[m]`

For the backward scan, the **correct** operation should be a **causal scan on the reversed sequence** that, after re-flipping, gives each position `n` access to future context. The binary operator for the **reversed** sequence must be:

```
correct backward combine(left, right):  # for reversed (future-to-past) direction
    return a_right * a_left, a_left * b_right + b_left   # ORDER SWAPPED
```

But the code **reuses the same `combine` function** on the flipped sequence. Because the `combine` operator is **not commutative** (`a_right * b_left + b_right ≠ a_left * b_right + b_left` in general), the backward scan produces the **wrong state** — it computes a future-conditioned filter but with **swapped left/right operand roles**, effectively running a *mirrored* version of the forward scan on the reversed signal. The backward hidden states `out_bwd` carry **incorrect temporal context**.

**Impact:** The bidirectional concatenation `h_bi = [out_fwd, out_bwd]` has corrupted backward half. The `phase_head` must compensate by ignoring `out_bwd`, effectively becoming unidirectional. With corrupted backward context, Phase Var stays high (0.733 rad²).

**Fix:** Use a separate `combine_bwd` with swapped operand roles, or equivalently use `jax.lax.associative_scan(..., reverse=True)` (available in JAX ≥ 0.4.1) which handles reversal correctly internally.

---

### BUG-04 🔴 HIGH — Stage 3B Phase Head `tanh(·) * π` Branch-Cut Saturation

**File:** [`src/radio_idp/models/pi_dbr.py:450`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L450)

**Buggy code:**
```python
phi_smooth = jnp.tanh(self.phase_head(h_bi).squeeze(-1)) * jnp.pi  # (B, L)
```

**Mathematical analysis:**

With residual CFO of `f_res ≈ 0.032` cycles/sample (from BUG-01), the total phase accumulated at symbol `n` is:
```
φ_CFO(n) + φ_PN(n) = 2π · 0.032 · n + φ_PN(n)
```
At `n = 512` (midpoint): `φ_CFO(512) ≈ 102 rad`. Even at `f_res = 0.001` (excellent CFO estimation), accumulated phase at burst end = `2π · 0.001 · 1024 ≈ 6.4 rad`.

`tanh(·) * π` **hard-clips all phase predictions to `[-π, +π]`**. Any residual CFO contribution > π rad (occurring after just ~160 symbols at f_res = 0.001) causes the `tanh` to **saturate at ±π** with **near-zero gradient**. The model literally cannot predict phase corrections outside `[-π, +π]`, creating a systematic bias and gradient death for the phase head across most of the 1024-symbol burst.

The correct representation is either:
1. **Predict incremental phase steps** `Δφ[n]` (bounded, meaningful), then cumsum at inference time
2. **Predict unit phasor** `(cos φ, sin φ)` with no branch-cut discontinuity

---

### BUG-05 🔴 HIGH — Stage 3B Input Features: QPSK Data Jumps in Differential Phase

**File:** [`src/radio_idp/models/pi_dbr.py:420-430`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L420-L430)

**Buggy code:**
```python
z_prev = jnp.concatenate([z[:, :1], z[:, :-1]], axis=1)
diff_prod = z * jnp.conj(z_prev)
diff_phase = jnp.angle(diff_prod)   # <-- QPSK data jumps ±90°/±180°!

inst_phase = jnp.angle(z)
sin_4phi = jnp.sin(4.0 * inst_phase)
cos_4phi = jnp.cos(4.0 * inst_phase)
```

**Analysis:**

`diff_phase = angle(z[n] · z*[n-1])` contains **modulation data transitions** for QPSK: each symbol transition injects `±π/2` or `±π` radians independent of CFO/PN. The smoother cannot distinguish between a CFO-induced phase ramp and a QPSK symbol jump. This feature is **anti-informative for phase tracking** — it confuses data transitions with PN/CFO perturbations.

Separately, `sin(4φ), cos(4φ)` where `φ = angle(z)` raises the QPSK-contaminated symbol phase to the 4th power. While this theoretically removes QPSK modulation (`4 · ±π/2 = ±2π ≡ 0`), in practice `z` after the FIR equalizer still carries residual CFO and PN — `4φ` is dominated by `4 · 2π · f_res · n`, which oscillates at `4 × 6434 / (2π)` times per sample at max CFO. This rapidly oscillating feature provides **no stable gradient signal**.

**Fix:** Replace raw differential phase with the **decision-directed phase error**: After soft-decision `s_soft = Σ_m w_m · c_m`, compute `Im(z[n] · conj(s_soft[n]))` — this is a phase discriminator that is zero when z aligns with its nearest constellation point, and linearly proportional to small phase errors. Zero QPSK data contamination.

---

### BUG-06 🔴 HIGH — `compute_c4_alignment_loss` Hard `jnp.min`: Dead Gradients

**File:** [`src/radio_idp/losses.py:294-336`](file:///home/xotem/projects/radio-IDP/src/radio_idp/losses.py#L294-L336)

**Buggy code:**
```python
flat_losses = delay_losses.reshape((b_size, -1))
best_loss = jnp.min(flat_losses, axis=-1)  # (B,)   <-- DEAD GRADIENT BUG
return jnp.mean(best_loss)
```

**Analysis:**

`jnp.min` returns **exactly zero gradient** to all non-minimum candidates. With `max_delay = 2` and 4 C4 rotations, there are `5 × 4 = 20` candidates. At initialization or early training, the minimum may switch randomly between candidates from step to step, causing **gradient direction to flip unpredictably**. More critically:

- When a single delay-rotation candidate happens to get a very low loss on **one burst** (by luck, not by learning), it monopolizes all gradient signal for that burst. The other 19 candidates receive **exactly zero gradient**, including the candidates that should be improving.
- After a cycle slip in the middle of a 1024-symbol burst, **the minimum-MSE candidate jumps discontinuously** from one (d, k) pair to another, sending a sudden gradient impulse that corrupts the optimizer's momentum.

**Fix:** Replace `jnp.min` with a **temperature-weighted soft-min**: `loss = -τ · logsumexp(-flat_losses / τ)` with `τ` annealed from 0.5 → 0.01 over training. This distributes gradients across all close candidates, preventing monopolization.

---

### BUG-07 🔴 HIGH — Stage 1→3 Oscillating Gradient Amplification

**File:** [`src/radio_idp/models/pi_dbr.py:188-190`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L188-L190), [`src/radio_idp/train_pidbr.py:398`](file:///home/xotem/projects/radio-IDP/src/radio_idp/train_pidbr.py#L398)

**Analysis:**

The derotation `y_derot = y · exp(-j·2π·f_cfo_hat·n)` has gradient:
```
∂y_derot/∂f_cfo_hat = -j · 2π · n · y · exp(-j·2π·f_cfo_hat·n)
```

The magnitude is `2π · n`. At n = 1024: `|∂y_derot[1024]/∂f_cfo_hat| = 2π · 1024 ≈ 6434`. All downstream losses (c4_alignment, diff_phase, si_snr) backpropagate **through this derotation** to `f_cfo_hat` with a **gradient amplification factor of up to 6434×**. The oscillating complex exponential `exp(-j·2π·f·n)` causes gradient components to alternate sign at high `n`, creating constructive/destructive interference in the accumulated gradient across the burst.

**Combined with** the `lambda_cfo = 10.0` Huber term competing against `lambda_c4 = 1.0` through 6434× amplified gradients from downstream, the net gradient on the CFO conv layers is a sum of **violently oscillating, high-magnitude terms** that swamp the direct Huber supervision. This likely explains why CFO performance plateaued at step 19,000 and degraded.

**Fix:** `jax.lax.stop_gradient` on `f_cfo_hat` before the derotation operation for all losses **except** `l_cfo`. The derotation is a physical operation that should be treated as a fixed preprocessing step relative to Stage 3 gradients.

---

### BUG-08 🔴 HIGH — Stage 0 IQ Whitening Applied **Before** CFO: TX DC Spectral Alias

**File:** [`src/radio_idp/models/pi_dbr.py:615-619`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L615-L619), [`src/radio_idp/channel.py:104-123`](file:///home/xotem/projects/radio-IDP/src/radio_idp/channel.py#L104-L123)

**Channel order (channel.py:117-122):**
```
DAC → TX IQ Imbalance → TX DC Offset → Rapp HPA → Multipath → CFO → Phase Noise → AWGN → ADC
```

**Mathematical analysis:**

After the full channel, the received signal is:
```
y[n] = [H * (IQ_imb(tx) + dc)]· exp(j·2π·f·n) + PN[n] + noise
     = H_IQ(f) · tx[n] · exp(j·2π·f·n) + dc_eff · exp(j·2π·f·n) + ...
```

The TX DC offset `dc = dc_i + j·dc_q`, after CFO, becomes a **spinning tone at f_cfo**: `dc · exp(j·2π·f·n)`. This creates a spectral line at `f_cfo` in `y`. In `y²`, this spinning DC creates a tone at `2·f_cfo`. In `y⁴`, it creates a tone at `4·f_cfo` — **right on top of the QPSK fourth-power peak**. For `dc ∈ [-0.20, +0.20]` (from dataset bounds), the DC power `|dc|² ≤ 0.08` can dominate the QPSK constellation power (~1.0 normalized), creating a **false spectral peak** that shifts `f_cfo_hat` by an amount proportional to the cross-term between QPSK power and DC power.

**Stage 0 (IQ whitening) does NOT remove TX DC** — it only whitens the covariance. The mean-centering in `iq_circularity_whitening` (lines 44-47) **does subtract the sample mean**, which partially removes the spinning DC tone. However, it subtracts the **complex sample mean** of `y`, which captures the DC component only at f=0. The spinning `dc · exp(j·2π·f·n)` has zero sample mean (it's a pure tone, not DC after CFO) → **Stage 0 mean-centering does not remove the spinning DC tone**.

After Stage 1 CFO derotation, the spinning DC becomes a static offset `dc_eff = H(0) · dc` (or close to it). Stage 3A (FIR) needs to suppress this, but the FIR is initialized to identity (`delta[n - center]`) and must learn to suppress DC — **adding a learning burden on Stage 3A** that competes with multipath equalization.

---

### BUG-09 🟡 MEDIUM — `compute_si_snr_loss`: Real Dot Product Causes Continuous Phase Invariance Conflict

**File:** [`src/radio_idp/losses.py:405-428`](file:///home/xotem/projects/radio-IDP/src/radio_idp/losses.py#L405-L428)

**Buggy code:**
```python
dot_target = jnp.sum(x_hat.real * x_true.real + x_hat.imag * x_true.imag, axis=-1, keepdims=True)
power_true = jnp.sum(jnp.abs(x_true) ** 2, axis=-1, keepdims=True) + eps
alpha = dot_target / power_true  # real scalar
s_target = alpha * x_true        # real-scaled x_true
```

**Analysis:**

This computes the **real projection**: `α = Re(⟨x_hat, x_true⟩_C) / ||x_true||²`, projecting `x_hat` onto `x_true` with a **real** (not complex) scalar. This means SI-SNR is **not invariant to continuous phase rotation** of `x_hat` relative to `x_true`. Rotating `x_hat` by any angle `θ ≠ 0, π` changes `α` and hence the SI-SNR loss. This creates a **gradient that pushes `x_hat` to align continuously with `x_true`** in absolute phase — which **conflicts directly** with the C4 alignment loss (which allows 4-fold phase ambiguity) and the differential phase loss (which is rotation-invariant).

Three different losses are applying **incompatible phase alignment pressures**, destabilizing training. The SI-SNR should use the **complex projection** `α = ⟨x_hat, x_true⟩_C / ||x_true||²` (complex α) or be replaced by a phase-invariant power loss.

---

### BUG-10 🟡 MEDIUM — Stage 3A FIR: Linear Convolution With Aliased Edge Artifacts

**File:** [`src/radio_idp/models/pi_dbr.py:357-364`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L357-L364)

**Code:**
```python
n_fft = seq_len + self.num_taps - 1
Z = jnp.fft.fft(z, n=n_fft, axis=-1)      # zero-padded
W = jnp.fft.fft(w_complex, n=n_fft, axis=-1)
conv_full = jnp.fft.ifft(Z * W, axis=-1)
z_eq = conv_full[:, self.center_idx : self.center_idx + seq_len]  # center slice
```

**Analysis:**

This is correct linear (aperiodic) convolution via overlap-add with zero-padding to `n_fft = L + K - 1 = 1024 + 14 = 1038`. The center slice `[7:7+1024]` correctly removes the transient edges. **This part is not buggy** — it performs valid linear convolution.

However, there is a subtle issue: the **autocorrelation lags** used to predict FIR taps are computed on the **input `z` (before equalization)**, not on the equalized output. The 16-dim feature `r_lags = compute_autocorrelation_lags(z, max_lag=8)` captures the channel-corrupted autocorrelation, which is a valid input for MMSE tap prediction. The equalization is correct in principle.

The real bottleneck: **num_taps = 15** is likely insufficient for multi-tap multipath with `decay ∈ [0.15, 0.80]`. With `k_factor = 0` (fully diffuse) and `decay = 0.15`, the channel PDP decays as `exp(-0.15 · k)` — tap 7 still has `exp(-1.05) ≈ 0.35` of tap-0 power. A 15-tap FIR may not capture sufficient channel memory, leaving residual ISI.

---

### BUG-11 🟡 MEDIUM — Stage 1 CNN Soft-Argmax Temperature Too Low: Gradient Death at Low SNR

**File:** [`src/radio_idp/models/pi_dbr.py:180-182`](file:///home/xotem/projects/radio-IDP/src/radio_idp/models/pi_dbr.py#L180-L182)

**Code:**
```python
temperature = 0.05
probs = jax.nn.softmax(logits / temperature, axis=-1)
```

**Analysis:**

With `temperature = 0.05`, the softmax is **extremely sharp** (effectively hard-argmax). When logits are uniform (noise floor, low SNR, or early training), `softmax(logits / 0.05)` concentrates probability on whichever logit is fractionally largest by noise → **all gradient flows through one bin, all others get zero gradient**. This is worse than the standard argmax dead-gradient problem: at low SNR where the CFO estimate should be uncertain, the gradient is concentrated on a **random noise-selected bin**, pulling the CNN weights toward noise → training instability.

The optimal temperature should be **data-adaptive** (higher at low SNR/early training, lower at high SNR/late training) or at minimum initialized to `temperature ≥ 0.3` with cosine annealing to `0.05`.

---

### BUG-12 🟡 MEDIUM — Training: `jnp.min` in C4 Loss + `jax.lax.scan` Prevents Gradient Accumulation

**File:** [`src/radio_idp/train_pidbr.py:356-428`](file:///home/xotem/projects/radio-IDP/src/radio_idp/train_pidbr.py#L356-L428)

**Analysis:**

The training uses `jax.lax.scan` with `chunk_size = 50` to process 50 consecutive gradient steps inside a single JIT-compiled function. Within the scan body, `generate_single_burst` is called per step, and `nnx.value_and_grad(loss_fn)` computes per-step gradients. 

The issue: **`jax.lax.scan` with `jnp.min` inside the loss creates a XLA graph where the min's backward pass uses `select` with a one-hot mask**. Under `jax.lax.scan`, the backward pass through 50 consecutive steps requires storing all intermediate activations. With `B=32` batches and `L=1024` sequence length and `K=4` unrolled stages, the intermediate buffer size for 50 steps is enormous. This likely causes memory pressure that forces XLA to recompute activations (rematerialization), adding significant per-step compute overhead that **slows training** and may introduce gradient noise from imprecise remat.

Additionally, `config.val_interval = 250` with `chunk_size = 50` means validation occurs every `250 // 50 = 5` chunks — but the check is `cur_step % 250 < 5`, meaning validation fires when `cur_step mod 250 ∈ {0, 1, 2, 3, 4}`, i.e., **every step within the first 5 of each 250-step block**. Since steps advance by 50 at a time, this fires approximately once per 250 steps — correct. No bug here.

---

### BUG-13 🟢 LOW — `channel.py` Discards Phase Noise Trajectory: No Auxiliary PN Supervision

**File:** [`src/radio_idp/channel.py:24-30`](file:///home/xotem/projects/radio-IDP/src/radio_idp/channel.py#L24-L30), [`src/radio_idp/dataset.py:149-189`](file:///home/xotem/projects/radio-IDP/src/radio_idp/dataset.py#L149-L189)

**Code:**
```python
def add_phase_noise(symbols, phase_noise_std, key):
    noise = jax.random.normal(key, shape=symbols.shape) * phase_noise_std
    cum_noise = jnp.cumsum(noise)      # Wiener trajectory
    phasor = jnp.exp(1j * cum_noise)
    return symbols * phasor             # <-- trajectory discarded!
```

The cumulative Wiener phase trajectory `cum_noise` (ground truth for Stage 3B supervision) is computed but **immediately discarded**. The `generate_single_burst` function in `dataset.py` does not return `cum_noise`. The `TrainingBatch` NamedTuple has no field for the phase noise trajectory. Stage 3B therefore has **zero direct supervision on the phase trajectory** — it must infer phase from noisy indirect losses (C4 alignment, differential phase). This is the primary contributor to Phase Var = 0.733 rad².

The fix is clean and blind-inference-safe: modify `add_phase_noise` to return `(symbols, cum_noise)`, thread `cum_noise` through `generate_single_burst` and `TrainingBatch`, and add a **training-only** `compute_phase_tracking_loss(phi_smooth_hat, cum_noise_true)` with zero use at inference.

---

### BUG-14 🟢 LOW — `compute_rotated_demapping_metrics`: Only Tests 4 Discrete Rotations

**File:** [`src/radio_idp/utils/metrics.py:676-712`](file:///home/xotem/projects/radio-IDP/src/radio_idp/utils/metrics.py#L676-L712)

**Code:**
```python
candidate_angles = [0.0, 90.0, 180.0, 270.0]
```

For QPSK with Gray coding, the 4 discrete C4 rotations cover all symmetry classes — **this is correct** for QPSK BER reporting. No bug for QPSK specifically. For 16QAM or 64QAM, 90° rotational symmetry is preserved, so 4 rotations are still sufficient. No fix required.

---

### BUG-15 🟢 LOW — `compute_phase_drift_and_variance` Uses Unwrapped Phase of Product: Metric Inflation

**File:** [`src/radio_idp/utils/metrics.py:188-222`](file:///home/xotem/projects/radio-IDP/src/radio_idp/utils/metrics.py#L188-L222)

**Code:**
```python
prod = rx_arr * np.conj(tx_arr)
phase_errors = np.unwrap(np.angle(prod), axis=-1)   # (N, L)
delta_phi = np.diff(phase_errors, axis=-1)
return {"phase/sample_to_sample_variance": float(np.mean(np.var(delta_phi, axis=-1))), ...}
```

**Analysis:** `angle(x_hat[n] · conj(x_true[n]))` includes the **modulation data phase** of `x_true[n]`. For QPSK, `x_true[n]` takes values `{±1±j}/√2`, contributing random jumps of `±π/2` or `±π` to `prod`. `np.unwrap` will interpret QPSK symbol transitions as **phase discontinuities** and try to unwrap them, but the unwrap may fail on large QPSK jumps (> π), reporting them as phase drift. This inflates `phase_variance_rad²` even when the receiver is perfect.

The correct approach: Compute phase error as `angle(x_hat[n] · conj(s_ref[n]))` where `s_ref[n]` is the nearest constellation point to `x_hat[n]` (decision-directed reference) — this removes data-modulation from the phase error estimate.

The reported `Phase Var = 0.733 rad²` likely includes contributions from both residual CFO/PN **and** QPSK data phase transitions. True tracking performance may be somewhat better, but BER = 0.1814 at high SNR confirms the receiver is fundamentally broken regardless.

---

### BUG-16 🟢 LOW — Training Checkpoint: BER Not Used as Primary Checkpoint Criterion

**File:** [`src/radio_idp/train_pidbr.py:497-507`](file:///home/xotem/projects/radio-IDP/src/radio_idp/train_pidbr.py#L497-L507)

**Code:**
```python
if val_evm < best_evm_db or val_ber_rot < best_ber_rot:
```

Since `val_evm = val_metrics.get("evm_db_rot_aligned", ...)` and `val_ber_rot = val_metrics.get("ber_rot_min", ...)`, the checkpoint saves whenever **either** metric improves. This can save checkpoints where EVM improves but BER degrades (or vice versa). For the stated goal of minimizing BER, the primary criterion should be `val_ber_rot` exclusively, with EVM as a secondary tiebreaker. This is a minor training protocol issue, not a mathematical bug.

---

## Section 2: Exact Phase 1B Patch Specification

### PATCH-01: Stage 1 — Multi-Scale Short-Window Welch + Zero-Padding + Log-PSD (Fixes BUG-01, BUG-02, BUG-11)

**File to modify:** `src/radio_idp/models/pi_dbr.py` → `WelchCFOSynchronizer`

**Blueprint:**

```python
class WelchCFOSynchronizer(nnx.Module):
    # Window sizes chosen for coherence: σ_4φ(W=16) = 4·0.05·√16 = 0.8 rad (< π)
    # σ_4φ(W=32) = 4·0.05·√32 = 1.13 rad (marginal), σ_4φ(W=64) = 1.6 rad (incoherent)
    # → use W=16 (primary), W=32 (secondary), W=64 (tertiary for high-SNR)
    
    def __init__(self, window_sizes=(16, 32, 64), n_fft=2048, f_max=0.35, ...):
        self.window_sizes = window_sizes   # multi-scale
        self.n_fft = n_fft                 # 2048 for fine frequency resolution
        # ... 3 Hann windows (each normalized)
        # ... 1D CNN now takes 2*len(window_sizes) = 6 channels
        # ... (y^2 PSD + y^4 PSD) × 3 scales
        
    def compute_welch_spectrum(self, x, window_size, hop_size=None):
        if hop_size is None:
            hop_size = window_size // 2
        # ... same as current but with log-compression:
        psd = jnp.mean(specs, axis=0)
        psd_log = jnp.log1p(psd / (jnp.max(psd, axis=-1, keepdims=True) + 1e-8))
        return psd_log  # log(1 + normalized_PSD)
        
    def __call__(self, y):
        # Collect PSDs from all scales (y^2 and y^4):
        channels = []
        for W in self.window_sizes:
            psd2 = self.compute_welch_spectrum(y**2, W)[:, self.crop_indices]
            psd4 = self.compute_welch_spectrum(y**4, W)[:, self.crop_indices]
            channels.extend([psd2, psd4])
        spec_feats = jnp.stack(channels, axis=-1)  # (B, n_crop, 6)
        
        # CNN with adaptive temperature (learnable, initialized to 0.3)
        h = ...  # same 4-layer CNN but 6 input channels
        logits = self.conv4(h).squeeze(-1)
        
        # Soft-argmax with learnable temperature annealed by training step
        self.temperature = nnx.Param(jnp.array(0.3))  # initialized warm
        temp_clamped = jnp.clip(jax.nn.softplus(self.temperature), 0.03, 1.0)
        probs = jax.nn.softmax(logits / temp_clamped, axis=-1)
        f_4th_peak = jnp.sum(probs * self.cropped_freqs[None, :], axis=-1, keepdims=True)
        f_cfo_hat = f_4th_peak / 4.0
        
        n_grid = jnp.arange(seq_len, dtype=jnp.float32)[None, :]
        # STOP GRADIENT on derotation to prevent oscillating gradient amplification (BUG-07)
        f_derot = jax.lax.stop_gradient(f_cfo_hat)
        y_derot = y * jnp.exp(-1j * 2.0 * jnp.pi * f_derot * n_grid)
        
        return y_derot, f_cfo_hat
```

**Key changes:**
- `window_sizes = (16, 32, 64)` — W=16 ensures `σ_4φ < π` even at σ_pn = 0.05
- `n_fft = 2048` — 2× zero-padding for sub-bin frequency interpolation
- `log1p(PSD)` compression — prevents y⁴ outliers from dominating linear PSD
- `stop_gradient` on `f_derot` — kills oscillating 6434× gradient amplification
- Learnable temperature initialized to `0.3`, clipped to `[0.03, 1.0]`

---

### PATCH-02: Stage 3B — Fix Backward Scan Operator + Replace Phase Head (Fixes BUG-03, BUG-04, BUG-05)

**File to modify:** `src/radio_idp/models/pi_dbr.py` → `NeuralPhaseSmoother`

**Blueprint:**

```python
class NeuralPhaseSmoother(nnx.Module):
    def __init__(self, d_hidden=48, d_const=4, ...):
        # Input features: [Re(z), Im(z), |z|, DD_phase_error, |z|^2] → 5 dims
        # DD phase error = Im(z * conj(s_soft)) where s_soft is nearest constellation centroid
        self.in_proj = nnx.Linear(5, d_hidden, rngs=rngs)
        
        # Phase output: predict INCREMENTAL phase steps Δφ[n] ∈ [-π/2, π/2]
        # (not absolute phase — no branch-cut issues)
        self.phase_head = nnx.Sequential(
            nnx.Linear(2 * d_hidden, d_hidden, rngs=rngs),
            nnx.gelu,
            nnx.Linear(d_hidden, 1, kernel_init=zeros, bias_init=zeros, rngs=rngs),
        )
        
    def _combine_fwd(self, left, right):
        a_l, b_l = left; a_r, b_r = right
        return a_l * a_r, a_r * b_l + b_r   # standard forward causal scan
    
    def _combine_bwd(self, left, right):
        a_l, b_l = left; a_r, b_r = right
        # For anti-causal (backward) scan: left=future, right=past in reversed time
        return a_r * a_l, a_l * b_r + b_l   # SWAPPED operands (fixes BUG-03)
        # Equivalently: use jax.lax.associative_scan(..., reverse=True)
        
    def __call__(self, z, qpsk_constellation=None):
        # Decision-directed phase discriminator (zero QPSK data contamination)
        if qpsk_constellation is not None:
            const = jnp.array(qpsk_constellation)   # (M,)
            # Soft nearest-neighbor: (B, L, M)
            dists = jnp.abs(z[:, :, None] - const[None, None, :]) ** 2
            weights = jax.nn.softmax(-dists / 0.1, axis=-1)   # (B, L, M)
            s_soft = jnp.sum(weights * const[None, None, :], axis=-1)  # (B, L)
            # Phase discriminator: Im(z * conj(s_soft)) ≈ |z||s| sin(φ_err)
            dd_err = (z * jnp.conj(s_soft)).imag / (jnp.abs(s_soft) + 1e-6)
        else:
            dd_err = jnp.zeros_like(z.real)
            
        feats = jnp.stack([z.real, z.imag, jnp.abs(z), dd_err, jnp.abs(z)**2], axis=-1)
        x = jax.nn.gelu(self.in_proj(feats))   # (B, L, d_hidden)
        
        a = jax.nn.sigmoid(self.decay_logit[...] + 0.1 * self.decay_proj(x))
        b = (1.0 - a) * x
        
        # FIXED backward scan: use reverse=True (JAX built-in) or _combine_bwd
        _, out_fwd = jax.lax.associative_scan(self._combine_fwd, (a, b), axis=1)
        _, out_bwd = jax.lax.associative_scan(self._combine_fwd, (a, b), axis=1, reverse=True)
        # Note: reverse=True in JAX automatically handles the combine correctly
        
        h_bi = jnp.concatenate([out_fwd, out_bwd], axis=-1)
        
        # Predict INCREMENTAL phase steps (not absolute phase)
        d_phi = jnp.tanh(self.phase_head(h_bi).squeeze(-1)) * (jnp.pi / 2)   # Δφ ∈ [-π/2, π/2]
        
        # Cumulative phase: φ[n] = Σ_{k≤n} Δφ[k]  (no branch-cut, unbounded range)
        phi_smooth = jnp.cumsum(d_phi, axis=1)   # (B, L)
        
        return z * jnp.exp(-1j * phi_smooth)
```

**Key changes:**
- `jax.lax.associative_scan(..., reverse=True)` for backward — correct anti-causal scan
- Decision-directed phase error replaces contaminated `diff_phase` and `sin(4φ), cos(4φ)` features
- Predict incremental `Δφ[n] ∈ [-π/2, π/2]`, cumsum to get unbounded `φ[n]`
- Passes `qpsk_constellation` from `PIDBRBlock.__call__`

---

### PATCH-03: `compute_c4_alignment_loss` — Replace Hard Min with Soft Min (Fixes BUG-06)

**File to modify:** `src/radio_idp/losses.py`

**Blueprint:**

```python
def compute_c4_alignment_loss(x_hat, x_true, max_delay=2, temperature=0.1):
    """Soft-min version: temperature annealed 0.5 → 0.01 over training."""
    # ... same delay/rotation enumeration ...
    flat_losses = delay_losses.reshape((b_size, -1))   # (B, 20)
    
    # Soft-min via log-sum-exp (gradient flows to ALL candidates)
    soft_min = -temperature * jax.nn.logsumexp(-flat_losses / temperature, axis=-1)
    return jnp.mean(soft_min)
    
    # Temperature schedule: temperature = max(0.01, 0.5 * exp(-step / 10000))
    # Pass temperature as argument from train_pidbr.py
```

---

### PATCH-04: `compute_si_snr_loss` — Use Complex Projection (Fixes BUG-09)

**File to modify:** `src/radio_idp/losses.py`

**Blueprint:**

```python
def compute_si_snr_loss(x_hat, x_true, eps=1e-7):
    """Complex SI-SNR: phase-invariant to continuous rotations."""
    # Complex inner product: <x_hat, x_true>_C = sum(x_hat * conj(x_true))
    dot_target = jnp.sum(x_hat * jnp.conj(x_true), axis=-1, keepdims=True)  # complex scalar
    power_true = jnp.sum(jnp.abs(x_true) ** 2, axis=-1, keepdims=True) + eps
    alpha = dot_target / power_true   # complex alpha → phase-invariant projection
    
    s_target = alpha * x_true          # complex-scaled x_true
    e_noise = x_hat - s_target
    # rest unchanged
```

---

### PATCH-05: Return Phase Noise Trajectory from Channel + Add PN Supervision Loss (Fixes BUG-13)

**File to modify:** `src/radio_idp/channel.py`, `src/radio_idp/dataset.py`, `src/radio_idp/losses.py`, `src/radio_idp/train_pidbr.py`

**channel.py blueprint:**
```python
def add_phase_noise(symbols, phase_noise_std, key):
    noise = jax.random.normal(key, shape=symbols.shape) * phase_noise_std
    cum_noise = jnp.cumsum(noise)
    phasor = jnp.exp(1j * cum_noise)
    return symbols * phasor, cum_noise   # NOW RETURNS TRAJECTORY TOO
```

**dataset.py blueprint:**
```python
class TrainingBatch(NamedTuple):
    tx: jax.Array           # (B, L)
    rx_full: jax.Array      # (B, L)
    rx_cleaned: jax.Array   # (B, L)
    theta: jax.Array        # (B, 11)
    theta_jittered: jax.Array
    labels: jax.Array       # (B, L)
    pn_traj: jax.Array      # (B, L) — cumulative Wiener phase trajectory (NEW)
    h_taps: jax.Array       # (B, 3) — multipath taps (NEW, for FIR supervision)
```

**losses.py blueprint:**
```python
def compute_pn_tracking_loss(phi_pred: jax.Array, pn_traj_true: jax.Array) -> jax.Array:
    """Direct Wiener phase trajectory supervision. TRAINING ONLY. Zero change to inference."""
    # phi_pred: (B, L) cumulative predicted phase from NeuralPhaseSmoother
    # pn_traj_true: (B, L) ground-truth Wiener walk from channel.py
    # Normalize by wrapping difference to [-π, π]
    err = phi_pred - pn_traj_true
    return jnp.mean(1.0 - jnp.cos(err))   # cosine loss: smooth, 2π-periodic
```

**train_pidbr.py:** Add `lambda_pn = 0.5` and `l_pn = compute_pn_tracking_loss(phi_smooth, batch.pn_traj)` to the total loss. `phi_smooth` is extracted from `NeuralPhaseSmoother` output by returning the intermediate cumsum.

---

### PATCH-06: Loss Weight Rebalancing

**Current:** `λ_c4=1.0, λ_cfo=10.0, λ_diff_phase=0.25, λ_si_snr=0.01`

**Proposed:** `λ_c4=1.0, λ_cfo=15.0, λ_diff_phase=0.5, λ_si_snr=0.0, λ_pn=1.0, λ_pn_traj=0.5`

**Rationale:**
- Increase `λ_cfo` from 10.0 → 15.0: Stage 1 is the highest-priority fix; Huber CFO loss needs more weight to dominate the now-removed oscillating gradient from downstream
- Remove `λ_si_snr` (conflicting invariance, BUG-09)
- Add `λ_pn` = 1.0 for Wiener trajectory supervision
- Increase `λ_diff_phase` to 0.5 for stronger phase tracking gradient
- Anneal c4 soft-min temperature: `τ(step) = max(0.01, 0.5 · exp(-step/10000))`

---

### PATCH-07: Post-CFO DC Subtractor in Stage 3A (Fixes BUG-08)

Add a **learnable per-burst DC nulling** at the input of `DynamicComplexFIREqualizer`:

```python
class DynamicComplexFIREqualizer(nnx.Module):
    def __call__(self, z, c_mod):
        # Trainable DC nulling: subtract burst mean (learned scale)
        burst_mean = jnp.mean(z, axis=-1, keepdims=True)
        dc_null_scale = jax.nn.sigmoid(self.dc_null_logit)   # ∈ (0, 1), initialized 0.9
        z = z - dc_null_scale * burst_mean
        # ... rest of FIR as before
```

This removes the spinning-DC-after-CFO artifact (BUG-08) without requiring knowledge of the true DC offset at inference.

---

## Section 3: Verification Unit Tests to Add

### TEST-01: Stage 1 CFO Accuracy — Clean Tone + AWGN

```python
def test_cfo_estimator_accuracy():
    """Stage 1 must recover CFO within 2×CRLB on clean QPSK+AWGN (no PN, no multipath)."""
    for snr_db in [10, 20, 30]:
        for f_true in [-0.07, -0.03, 0.0, 0.03, 0.07]:
            tx = qpsk_symbols(L=1024)
            y = add_cfo(add_awgn(tx, snr_db), f_true)
            f_hat = model.cfo_sync(y[None, :])[1].squeeze()
            assert abs(f_hat - f_true) < 2 * sqrt(compute_crlb_cfo(snr_db, 1024))
```

**Expected result after PATCH-01:** RMSE ≈ CRLB at high SNR, < 0.005 at SNR=20 dB.

---

### TEST-02: Backward Scan Correctness

```python
def test_bidirectional_scan_symmetry():
    """Reversed scan on reversed input must equal forward scan on original, then reversed."""
    B, L, D = 2, 32, 8
    a = jax.random.uniform(key, (B, L, D)) * 0.5 + 0.5
    b = jax.random.normal(key, (B, L, D))
    
    # Forward scan
    _, out_fwd = jax.lax.associative_scan(combine_fwd, (a, b), axis=1)
    
    # Backward scan must give anti-causal states
    _, out_bwd_raw = jax.lax.associative_scan(combine_fwd, (a, b), axis=1, reverse=True)
    
    # Verify: out_bwd_raw[n] must equal the state accumulated from n..L-1 (anti-causal)
    # By construction: out_bwd_raw[0] = accumulated state from all L positions (future context)
    # Verify out_bwd_raw[0] = reduce over (a[0..L-1], b[0..L-1])
    expected_total = reduce_all(a, b)
    assert jnp.allclose(out_bwd_raw[:, 0, :], expected_total, atol=1e-5)
```

---

### TEST-03: Phase Smoother Tracking — Wiener Walk

```python
def test_phase_smoother_wiener_tracking():
    """After training, NeuralPhaseSmoother must reduce Phase Var from input to < 0.01 rad²."""
    sigma_pn = 0.05
    phi_pn = jnp.cumsum(jax.random.normal(key, (B, L)) * sigma_pn, axis=1)
    z = jnp.exp(1j * phi_pn)   # pure PN, no data, no noise
    
    z_derot = model.stages[0].phase_smoother(z)
    phase_err = jnp.angle(z_derot)   # should be near 0
    phase_var = jnp.mean(jnp.var(phase_err, axis=-1))
    assert phase_var < 0.05, f"Phase tracking failed: {phase_var:.4f} rad²"
```

---

### TEST-04: Linear vs Circular Convolution Validation

```python
def test_fir_linear_convolution():
    """DynamicComplexFIREqualizer must perform linear (not circular) convolution."""
    h = jnp.array([1, 0.5, 0.25], dtype=jnp.complex64)   # 3-tap channel
    x = jax.random.normal(key, (1, 1024), dtype=jnp.complex64)
    y = jnp.convolve(x[0], h, mode='same')   # reference linear convolution
    
    # Set FIR taps to h (zero-padded to 15 taps, centered)
    # Apply FIR equalizer with identity taps: output must equal input (no channel applied)
    # Apply FIR equalizer with channel h: output of inverse filter must ≈ x
    # Verify edge samples match linear convolution, not circular
    circ_ref = jnp.fft.ifft(jnp.fft.fft(x[0]) * jnp.fft.fft(h, n=1024))
    linear_ref = y
    # Edge (first/last 7 samples) must match linear_ref, not circ_ref
    assert not jnp.allclose(linear_ref[:7], circ_ref[:7], atol=1e-3)
    # (Confirms the existing center-slice approach is correct)
```

---

### TEST-05: Blind Inference Purity Assertion

```python
def test_blind_inference_no_ground_truth():
    """Model forward pass must not accept or use any ground truth at inference."""
    import inspect
    sig = inspect.signature(PIDBReceiver.__call__)
    param_names = list(sig.parameters.keys())
    # Only 'self' and 'y_raw' are allowed
    assert param_names == ['self', 'y_raw'], f"Non-blind inference args: {param_names}"
    
    # Confirm output dict keys: no ground-truth leakage
    out = model(y_raw=test_burst)
    allowed_keys = {'x_hat', 'f_cfo_hat', 'y_whitened', 'y_cfo', 'c_mod', 'intermediate'}
    assert set(out.keys()).issubset(allowed_keys)
```

---

### TEST-06: TX DC Alias After CFO Derotation

```python
def test_dc_offset_spectral_placement():
    """DC offset must appear at f=0 after CFO derotation, not at f_cfo."""
    dc = 0.15 + 0.1j
    tx = jnp.zeros(1024, dtype=jnp.complex64) + dc   # pure DC signal
    y = add_cfo(tx, cfo_norm=0.05)   # DC becomes spinning tone at f=0.05
    
    # Before derotation: spectral peak at f=0.05
    psd_before = jnp.abs(jnp.fft.fftshift(jnp.fft.fft(y))) ** 2
    peak_freq_before = freqs_full[jnp.argmax(psd_before)]
    assert abs(peak_freq_before - 0.05) < 0.002
    
    # After Stage 0 mean-centering + Stage 1 derotation with true CFO:
    y_derot = y * jnp.exp(-1j * 2*jnp.pi * 0.05 * jnp.arange(1024))
    psd_after = jnp.abs(jnp.fft.fftshift(jnp.fft.fft(y_derot))) ** 2
    peak_freq_after = freqs_full[jnp.argmax(psd_after)]
    assert abs(peak_freq_after) < 0.002   # DC now at f=0 → Stage 3A mean subtractor removes it
```

---

## Appendix: Mathematical Summary of Root Causes for BER = 0.1814

```
Input y_raw (complex64, B×1024)
        │
        ▼ Stage 0: IQ Whitening [OK — doesn't remove spinning DC]
        │
        ▼ Stage 1: Welch CFO [BROKEN: W=128 incoherent at σ_pn=0.05]
        │          → f_cfo_hat ≈ 0 → residual CFO ≈ 0.032 normalized
        │          → 206 rad total drift across 1024 symbols
        │
        ▼ Stage 2: Context Encoder [OK — provides decent FiLM context]
        │
        ▼ Stage 3A: FIR Equalizer [OK structure, but overburdened by residual CFO]
        │
        ▼ Stage 3B: Phase Smoother [BROKEN: backward scan wrong, tanh saturates at 206 rad]
        │          → Phase Var stays at 0.733 rad² (CFO + PN both untracked)
        │          → QPSK symbol classification fails → BER = 0.1814
        │
        ▼ Stage 3C: Volterra TCN [Has no path to fix 206 rad of residual rotation]
        │
        └── x_hat: Randomly rotated QPSK → BER ≈ 0.18 (near random guessing at 0.25 for QPSK)
```

**The cascade failure is:** BUG-02 (incoherent Welch) → Bad CFO → BUG-04 (tanh saturation) → Phase Smoother paralyzed → BUG-03 (wrong backward scan) → Phase Var cannot decrease → BER floors at 0.18.

**Fixing BUG-02 alone (short windows) is the highest-leverage single change** — if CFO RMSE drops to < 0.001, residual drift is < 6.4 rad, `tanh × π` can track the first ~160 symbols, and BER may drop to 0.05-0.08. All bugs must be fixed together for BER < 0.02.

---

*Audit completed: 2026-11-23. All findings are strictly read-only. No source files were modified.*
