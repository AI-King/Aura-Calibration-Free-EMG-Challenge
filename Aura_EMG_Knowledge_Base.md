---
title: "Aura: Calibration-Free EMG Challenge — Complete Research & Engineering Playbook"
competition: vr-calibration-free-emg-challenge-pieeg
task: 6-Class Multi-Class Hand Gesture Classification
metric: Macro F1 Score
tags:
  - kaggle
  - emg
  - imu
  - biosignals
  - calibration-free
  - time-series
exp1_cv: 0.4560
exp1_lb: 0.37968
status: active
---

> [!info] Consolidated Into Masterbook
> All contents of this note have been merged into our unified single-file Obsidian Masterbook: **[[Aura_EMG_Complete_Study_Masterbook]]**.

# Aura: Calibration-Free EMG Challenge — Engineering Playbook

> [!abstract] Core Objective
> Predict 1 of 6 mutually exclusive hand gestures (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from **1.4-second wearable armband windows** (`8 EMG` + `6 IMU` channels) recorded on **completely unseen participants** (`test_1.xlsx … test_5.xlsx`, `348` total actions).

---

## 1. Data Structure & Hardware Physics

| Property | Training Set (`train_1..28.xlsx`) | Test Set (`test_1..5.xlsx`) |
| :--- | :--- | :--- |
| **Files** | 28 continuous session files (`1 file = 1 session`) | 5 pre-sliced session files (`60, 58, 110, 60, 60` actions) |
| **Granularity** | `1 row ≈ 4.37 ms` (`~228.7 Hz` burst USB packets) | `~325 consecutive rows = 1.4s = 1 action_id` |
| **Signal Centering** | Raw un-centered ADC (`-21,825` to `+203,811`) | Pre-cut 1.4s windows, `t` reset to `0`, mean-centered |
| **Labels** | `label_source == 'guided'` (`925,184` rows, 0% NaN) | Hidden target (`sample_submission.csv`: `348` rows) |
| **Privileged Cols** | `roll, pitch, yaw` + 8 camera curls (`0.03%` NaN) | Removed in test |

> [!warning] 3 Hardware Traps Discovered in EDA (`fig01` & `Cell 4A`)
> 1. **Capacitive Drift Ramp:** Even *after* mean-centering, raw `ch1..8` ramp linearly by `±2,000` units over 1.4s (`RMS = 1,181.6` $\rightarrow$ `104.1` after linear detrending).
> 2. **Strong Periodic Peak in `42–57 Hz` (`86.8%` of integrated `>20 Hz` power in `train_1, ch4, FIST`):** A narrowband peak near `45.6–46.3 Hz` (`PSD ≈ 3,081`; candidate `50 Hz` AC mains scaled by $228/250$) leaves high-pass-filtered `REST` (`RMS = 88.0`) nearly as loud as `FIST` (`RMS = 90.1`).
> 3. **IMU Duplicate Rows (`59.4%` frozen):** EMG updates at `~228.7 Hz` (`emg_new=1`), while IMU updates at `~92.9 Hz` (`imu_new=1` on `40.6%` of rows; `|diff| == 0.0` when `imu_new == 0`). IMU packets also arrive in bursts, requiring **uniform `100 Hz` clock interpolation (`np.interp`)** before computing jerk/FFT/1D-CNN.

![Fig 01: Raw Signal vs Preprocessing Pipeline](exp1_feature_plots/fig01_raw_vs_cleaned_emg_imu.png)

![PSD Area Proof: Log Illusion vs True Linear Area](exp1_feature_plots/fig01_c1_area_comparison.png)

---

## 2. Signal Cleaning & Calibration-Free Physics

Every 1.4s window goes through a 2-layer cleaning & invariance pipeline:

1. **Additive Noise Removal (Signal Domain):**
   * **Mean-Centering** (removes static DC hardware offset)
   * **Linear Detrending** (removes capacitive ramp)
   * **20 Hz 4th-Order Butterworth High-Pass** (removes `< 20 Hz` skin/motion wobble)
   * **43–57 Hz Bandstop / Notch + Spatial CAR (`ch_i - mean(ch1..8)`)** (attenuates the `42–57 Hz` band that held `86.8%` of integrated `>20 Hz` power in our illustrated window — candidate `50 Hz` mains interference)
2. **Multiplicative User-Scale Removal (Ratio Domain):**
   * Skin thickness, sweat, and contact pressure multiply a user's EMG by an unknown scalar $\alpha_{\text{user}}$ (`test_2 = 13` vs. `test_5 = 125`, `10x` shift!).
   * **Dividing removes $\alpha_{\text{user}}$:**
     * `norm_ch_i = RMS(ch_i) / sum(RMS(ch1..8))`
     * **28 Pairwise Log-Ratios:** $\log\left(\frac{\text{RMS}(\text{ch}_i)}{\text{RMS}(\text{ch}_j)}\right)$ *(Exp 1's `#1` feature group at `33.0%` gain!)*
     * `WL / RMS` (pure waveform frequency/wiggliness, cancels `10x` skin gain)
     * **Multi-Band PSD Shares:** `20–42 Hz`, `57–90 Hz`, `90–112 Hz` divided by total power
3. **Channel-Relabeling Invariance (Approximate Defense Against Band Rotation):**
   * **Sorted Channel Amplitude Shares** (`sort(norm_ch1..8)`)
   * **$8 \times 8$ Spatial Correlation Eigenvalues** ($\mathbf{P}\mathbf{C}\mathbf{P}^{-1}$ preserves eigenvalues under exact channel relabeling/permutation; note physical band movement can still alter the underlying signals!)

![Fig 02 BEFORE Exp 2 With Embedded Numbers](exp1_feature_plots/fig02_before_with_numbers.png)

![Fig 02 AFTER Exp 2 With Embedded Numbers](exp1_feature_plots/fig02_after_with_numbers.png)

![Fig 05: 28 Pairwise Log-Ratios](exp1_feature_plots/fig05_group4_pairwise_log_ratios.png)

---

## 3. Trustworthy Cross-Validation Strategy

> [!important] Why Random K-Fold Fails (`0.4619` Fake vs. `0.3573` True)
> Splitting 1.4s windows randomly mixes the **same user** into Train and Validation. We group strictly by `session_id` (`7 folds`: **24 Train files / 4 Unseen Val files**), locking near-identical sensor-fingerprint sessions (`plot_5.png`) together:
> * **Fold 3:** `[S9, S10, S11, S12]` — locks **`[S10, S11]`**
> * **Fold 5:** `[S17, S18, S19, S26]` — locks **`[S17, S18, S19, S26]`**
> * **Asymmetric Windowing:** Train uses `0.35s` sliding stride inside each `3.0s` guided block (`5,038` windows); Val uses non-overlapping `1.4s` cuts (`2,015` balanced windows, `336/class`).

![Trustworthy 7-Fold Cross-Validation Strategy](cv_strategy_visual.png)

---

## 4. Experiment Log & Diagnostics

| Exp ID | Key Setup | OOF CV Macro F1 | Public LB | Gap | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **EDA** | Raw RMS + GroupKFold | `0.3573` | — | — | Leaky random K-Fold was `0.4619` |
| **Exp 1** | 20 Hz HP + 114 feats (kept 19 raw scale + `sess_rank` + `Ridge` OOF) + LGB/XGB | **`0.4560`** *(LGB `0.4647`)* | **`0.37968`** | `-0.0763` | Predicted `45/58` (`77.6%`) `test_2` actions as `rest` *(no test labels, so cause stays a hypothesis)*; raw scale took `14%` gain and unclipped `Ridge` exploded on 7/8 curls (`thumb_up` $R^2=+0.46$) |
| **Exp 2** | **100% Strictly Single-Window** (`191` cols, 0 raw scale) + `43–57 Hz Notch` + `CAR` + `100 Hz IMU` + Eigenvalues + Clipped Stage-1 `LGBMRegressor` + `LGB/CAT/XGB` + T4 GPU `1D-ResNet-BiGRU` | **`0.5640`** | **`0.56877`** *(Priv `0.64856`)* | `+0.0048` | Eliminated raw-scale leakage (`+0.1080` CV, `+0.1901` Private LB over Exp 1); Ref `59154116` |
| **Exp 3–8b & Blends** | Riemannian `SPD(8)` (`Exp 4/6`), `CMR+100Hz+±3.5 MAD` (`Exp 7`), `2D-STFT SED` (`Exp 8`), `Tri-Modal DL` (`Exp 8b`), & Meta-Blends | **Best CV: `0.6615`** (`Exp 7+8`) | **Best Pub: `0.69314`** (`Exp 4+6`) | — | **Best Private LB: `0.76828`** (`70% Exp 7 + 30% Exp 8b`, `0.6540` CV, Ref `59289885`) — see full ledger in [[Aura_EMG_Complete_Study_Masterbook]] & [[experiments_log.csv]] |

![Fig 10: Exp 1 Model Forensic Diagnostics](exp1_feature_plots/fig10_exp1_model_diagnostics_cv_vs_test.png)

---

## 5. Linked Project Files & Companion Study Notes
* **Master Study Book (Full Q&A, Math Proofs & Visual Forensics):** [[Aura_EMG_Complete_Study_Masterbook]]
* **Step-by-Step Worked Preprocessing Example:** [[EMG_Preprocessing_Worked_Example]]
* **Training Notebooks:** [[training_pipeline_exp1.ipynb]] | [[training_pipeline_exp2.ipynb]]
* **EDA & Visual Analysis:** [[aura_emg_deep_eda_and_cv_output.ipynb]] | [[exp1_feature_visual_analysis_executed.ipynb]]
* **HTML CV Doc:** [[cross_validation_strategy.html]]
* **Tracking DB & CSV:** `mlflow.db` | [[experiments_log.csv]]
