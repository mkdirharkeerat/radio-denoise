# Phase 1B Diagnostic & Forensic Report (PI-DBR v4)

**Target Model**: PI-DBR v4 (Step 50000, Stages=6, num_taps=21)  
**Checkpoint**: `checkpoints/pi_dbr_qpsk/v4_cma_wlfir_phasor_6stages_20261123_135827/50000`  
**Date**: 2026-11-23 14:55:19  
**Evaluation Mode**: 100% Blind (`y_raw` input only — 0 pilots, 0 oracle inputs)  

---

## Executive Summary: Suite A (High-SNR >= 15 dB and All-SNR)

| Metric | High-SNR (>=15 dB) | All-SNR |
| :--- | :---: | :---: |
| **Linear-Avg Rot-Aligned EVM (dB)** | **2.65 dB** | **1.81 dB** |
| **Median Burst EVM (dB)** | 2.89 dB | 2.58 dB |
| **Rot-Min BER (d=0)** | **0.4875** | **0.4901** |
| **Rot-Delay-Min BER (d in [-2..2])** | **0.0410** | **0.2044** |
| **Windowed-128 BER** | 0.4759 | 0.4789 |
| **True Phase Var (rad^2)** | 548.4622 | 592.3952 |
| **CFO RMSE** | 0.008057 | 0.025161 |
| **CFO MAE** | 0.001675 | 0.013043 |
| **CFO Fail Rate (|err|>0.001)** | **7.97%** | **43.95%** |
| **Cycle-Slip Burst %** | **98.67%** | **99.19%** |

---

## Suite A: Full Table (High-SNR >= 15 dB and All-SNR)

| SNR Regime | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO RMSE | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High-SNR (>= 15 dB)** | **2.65** | 2.89 | **0.4875** | **0.0410** | 0.4759 | 548.4622 | 0.008057 | 0.001675 | 7.97% | 98.67% |
| **All-SNR (Overall)** | **1.81** | 2.58 | **0.4901** | **0.2044** | 0.4789 | 592.3952 | 0.025161 | 0.013043 | 43.95% | 99.19% |

---

## Suite B: Leave-One-Out (LOO) Impairment Ablation (SNR = 20 dB, N = 512)

| Condition | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full_All_Impairments** | 2.64 | 2.89 | 0.4877 | 0.0422 | 0.4764 | 617.2159 | 0.001831 | 8.0% | 98.8% |
| **No_CFO** | 2.62 | 2.89 | 0.4869 | 0.0423 | 0.4753 | 529.5182 | 0.000479 | 5.7% | 98.4% |
| **No_PhaseNoise** | 2.67 | 2.90 | 0.4876 | 0.0379 | 0.4766 | 605.0439 | 0.001692 | 7.2% | 98.6% |
| No_CFO_No_PhaseNoise | 2.67 | 2.89 | 0.4869 | 0.0355 | 0.4755 | 553.0728 | 0.000477 | 5.5% | 98.2% |
| **No_Multipath** | 2.91 | 2.91 | 0.4934 | 0.0016 | 0.4817 | 558.6332 | 0.000130 | 0.2% | 100.0% |
| No_Rapp | 2.63 | 2.89 | 0.4874 | 0.0431 | 0.4767 | 622.3126 | 0.002102 | 8.6% | 98.6% |
| No_IQ_Imbalance | 2.62 | 2.89 | 0.4876 | 0.0412 | 0.4762 | 579.2928 | 0.001650 | 7.8% | 98.8% |
| No_DC_Offset | 2.66 | 2.89 | 0.4876 | 0.0413 | 0.4763 | 574.2966 | 0.001751 | 6.4% | 98.8% |
| No_Quantization | 2.64 | 2.89 | 0.4878 | 0.0409 | 0.4764 | 607.8337 | 0.001751 | 7.6% | 98.8% |
| **AWGN_Only_20dB** | 2.92 | 2.93 | 0.4934 | 0.0000 | 0.4816 | 600.7825 | 0.000008 | 0.0% | 100.0% |

---

## Suite C: Isolated Single-Impairment Stress Test (SNR = 20 dB, N = 512)

| Isolated Condition | Linear-Avg Rot-Aligned EVM (dB) | Median Burst EVM (dB) | Rot-Min BER (d=0) | Rot-Delay-Min BER (d in [-2..2]) | Windowed-128 BER | True Phase Var (rad^2) | CFO MAE | CFO Fail Rate (|err|>0.001) | Cycle-Slip Burst % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Only_CFO | 2.92 | 2.92 | 0.4933 | 0.0000 | 0.4817 | 531.9271 | 0.000011 | 0.0% | 100.0% |
| **Only_PhaseNoise** | 2.92 | 2.93 | 0.4934 | 0.0000 | 0.4819 | 602.9111 | 0.000111 | 0.0% | 100.0% |
| **Only_Multipath** | 2.68 | 2.90 | 0.4866 | 0.0353 | 0.4748 | 592.2350 | 0.000390 | 5.1% | 98.2% |
| Only_Rapp | 2.92 | 2.93 | 0.4934 | 0.0000 | 0.4817 | 620.6097 | 0.000007 | 0.0% | 100.0% |
| Only_TX_IQ | 2.92 | 2.93 | 0.4934 | 0.0000 | 0.4819 | 589.6073 | 0.000007 | 0.0% | 100.0% |
| Only_TX_DC | 2.91 | 2.92 | 0.4933 | 0.0000 | 0.4818 | 556.3882 | 0.000021 | 0.0% | 100.0% |
| Only_CFO_and_PhaseNoise | 2.91 | 2.92 | 0.4933 | 0.0003 | 0.4817 | 578.2921 | 0.000113 | 0.0% | 100.0% |
| **Only_CFO_and_Multipath** | 2.67 | 2.90 | 0.4866 | 0.0370 | 0.4755 | 597.0215 | 0.001230 | 6.2% | 98.6% |

---

## Suite D: Top 5 Correlated Parameters (Worst-20% vs Best-20% High-SNR)

| Rank | Parameter | Best 20% Mean | Worst 20% Mean | Mean Shift (Delta) | Pearson r | Spearman rho | Sensitivity Assessment |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `rician_k` | 4.3759 | 5.2214 | +0.8455 | **+0.1301** | **+0.1147** | ⚠️ Secondary Driver |
| **#2** | `abs_dc` | 0.1558 | 0.1495 | -0.0063 | **-0.0248** | **-0.0441** | Neutral / Invariant |
| **#3** | `phase_noise_std` | 0.0262 | 0.0243 | -0.0020 | **+0.0217** | **-0.0291** | Neutral / Invariant |
| **#4** | `multipath_decay` | 0.4664 | 0.4791 | +0.0127 | **+0.0655** | **+0.0155** | Neutral / Invariant |
| **#5** | `rapp_v_sat` | 1.2818 | 1.2761 | -0.0058 | **-0.0490** | **+0.0138** | Neutral / Invariant |
