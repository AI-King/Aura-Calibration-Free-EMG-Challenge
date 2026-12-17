---
title: "Aura EMG Complete Masterbook — DSP Physics, Riemannian Geometry, Deep Learning, Closed-Loop Architecture & Business ROI"
aliases:
  - Aura Complete Masterbook
  - Aura Study Masterbook
  - EMG Math & Stats Revision Guide
  - Calibration-Free Biosignal Forensics
competition: vr-calibration-free-emg-challenge-pieeg
tags:
  - kaggle
  - obsidian-masterbook
  - emg
  - imu
  - signal-processing
  - riemannian-geometry
  - deep-learning
  - treeshap
  - birdclef-transfer
  - closed-loop-systems
  - edge-ai
  - business-roi
exp1_cv: 0.4560
exp1_lb_public: 0.37968
exp1_lb_private: 0.45847
best_public_lb: 0.69314
best_cv: 0.6615
best_private_lb: 0.76828
created: 2026-11-25
updated: 2026-12-17
status: complete-unified-masterbook
---

# Aura: Calibration-Free EMG Challenge — Complete Technical & Business Masterbook

> [!abstract] Zero-Blank Revision Guarantee (Even If You Open This 2 Months From Now!)
> This document is written so that **even if you forget 100% of this project after 2 months**, you can read top-to-bottom in one sitting and recover every detail without opening another file:
> 1. **13 Embedded Full-Color Plots (`![Title](path.png)`):** Uses standard Markdown image syntax so **every image renders inline in BOTH Obsidian AND VS Code Preview**, followed immediately by a **Panel-by-Panel Visual Reading Guide** (*What is on X? What is on Y? What does every color/box/curve mean? What did we learn?*).
> 2. **Strict 7-Step Textbook Hypothesis Tests:** Every statistical test (`ANOVA F_gesture`, `ANOVA F_user`, `Kruskal-Wallis H`, `2-Sample Kolmogorov-Smirnov KS`, `Pearson/Spearman t-test`, `Adversarial ROC-AUC`) states formal **$H_0$, $H_1$, $\alpha$, Test Statistic, Null Distribution, Critical Value, Hand Calculation, Real Data Calculation, and Decision**.
> 3. **Zero Mystery Symbols:** Every equation explains its symbols **immediately in brackets** right below it, *plus* in **Section 0 (Master Symbol Glossary)**.
> 4. **Full Chronological Conversation Q&A:** Preserves the exact questions asked across our multi-day deep dive and the verified answers.

> [!tip] Golden Chart-Reading Habit (Avoid Caption Pitfalls!)
> Whenever you inspect any plot, write down **three facts before proposing a cause**:
> 1. **Exact Quantity:** Is it raw RMS, L1 amplitude share (`RMS / sum(RMS)`), squared power share (`RMS² / sum(RMS²)`), probability density, or a correlation eigenvalue?
> 2. **Exact Comparison:** Are you comparing *within* one file (`ch8` is the largest channel inside `test_2`) or *across* files (`ch8` is lower in `test_2` [`0.189`] than in `Train` [`0.204`])?
> 3. **Size of Difference:** Report exact medians/IQRs/spreads first; label any physical mechanism (e.g., AC mains hum, band rotation, dipolar coupling) as a **hypothesis** unless directly verified!

---

---

## 1. Overview & Executive Summary

This masterbook documents our end-to-end engineering solution for the **Aura: Calibration-Free EMG Challenge** (`vr-calibration-free-emg-challenge-pieeg`) — decoding **6 hand gestures** (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from `1.4s` forearm wearable windows (`8-ch sEMG + 6-axis IMU`) across **unseen human subjects with zero per-user calibration**.

### 1.1 Headline Results at a Glance

| Milestone | Model / Pipeline | 28-Session CV | Public LB | **Final Private LB** | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (`Exp 1`)** | `20 Hz HP` + raw scale + `Ridge` + `LGB/XGB` | `0.4560` | `0.37968` | `0.45847` | Raw voltage scale leaked (`14%` gain) across users |
| **Clean Single-Window (`Exp 2`)** | `43–57 Hz Notch + CAR` + `191` scale-invariant feats | `0.5640` | `0.56877` | `0.64856` | `+0.1901` Private LB from strict single-window DSP |
| **Riemannian Geometry (`Exp 4 -> 6`)** | Unsupervised 1-Band & 4-Band `SPD(8)` Tangent Space | `0.6146` | `0.69314` *(E4+6)* | `0.74077` *(Exp 6)* | `SPD(8)` accounted for `31.7% -> 47.6%` of LGB split gain |
| **Robust DSP (`Exp 7`)** | `CMR + 100 Hz Notch + ±3.5 MAD` 4-Band FB-Riem (`0` Stage-1) | `0.6436` | `0.56661` | `0.75718` | Solo pipeline #1; combined `B7` lifted Worst-6 `+0.0614` vs `B1` |
| **Solo Deep Learning (`Exp 8b`)** | 3-Seed `AuraTriModalNet` (`16ch STFT+PCEN + IMU + SPD(8) + LUPI`) | `0.6328` | `0.62339` | **`0.72557`** | Zero trees; all-time #1 `Worst-6 = 0.3182` (`+0.1733` Priv vs `Exp 8`) |
| **Highest CV Blend (`Exp 7+8`)** | `75% Exp 7` + `25% Exp 8` (`2D-STFT SED`) | **`0.6615`** | `0.59028` | `0.75213` | Highest local CV (`Good-22 0.7514`, `Fold 4 0.4712`) |
| **Best Private LB (`Exp 7+8b`)** | **`70% Exp 7` (`CMR+MAD` GBDT) + `30% Exp 8b` (`Tri-Modal` DL)** | `0.6540` | `0.59580` | **`0.76828`** | **All-time #1 (`+0.3098` over Exp 1; 100% single-window)** |

### 1.2 Table of Contents

1. **[Overview & Executive Summary](#1-overview--executive-summary)** — Headline results table & key takeaways
2. **[Competition Description, Hardware Physics & Evaluation Metric](#2-competition-description-hardware-physics--evaluation-metric)** — Task definition, Macro-F1 formula, `320×8 -> 1` window collapse & Stage-1 Ridge failure
3. **[Cross-Validation Strategy & Leakage Prevention](#3-cross-validation-strategy--leakage-prevention)** — Locked 7-fold session CV (`plot_5`, `plot_4`) & single-window causality
4. **[Exploratory Data Analysis (EDA) & Statistical Findings](#4-exploratory-data-analysis-eda--statistical-findings)** — 6 formal hypothesis tests (`ANOVA`, `Kruskal-Wallis`, `KS`, `Pearson`, `Adversarial AUC`), rotation/eigenvalue audit & Exp 1 forensics
5. **[Signal Processing (DSP), Worked Example & Feature Engineering](#5-signal-processing-dsp-worked-example--feature-engineering)** — LIP projections, Parseval proof, `Person A vs Person B` worked example, $\Delta^7$ scale quotient & pairwise log-ratios
6. **[Modeling, Experiment Journey & Results (`Exp 1 -> Exp 8b` + Final Blends)](#6-modeling-experiment-journey--results-exp-1---exp-8b--final-blends)** — Master scorecard, `.drawio` pipeline flowchart, Riemannian `SPD(8)` geometry & `Exp 5` MDM leak post-mortem
7. **[Error Analysis, TreeSHAP Forensics & Safe Ablations](#7-error-analysis-treeshap-forensics--safe-ablations)** — LightGBM TreeSHAP autopsy, physical interference audit, 11-row ablation matrix & the Kaggle Public LB Score Trap
8. **[Deep Learning Breakthrough (`BirdCLEF -> sEMG` & Tri-Modal Fusion)](#8-deep-learning-breakthrough-birdclef---semg--tri-modal-fusion)** — `Exp 8` (`2D-STFT SED`) $\rightarrow$ `Exp 8b` (`AuraTriModalNet`) $\rightarrow$ `Exp 7+8b` (`0.76828` Private LB)
9. **[Practitioner Q&A Compendium (`Q1–Q10`)](#9-practitioner-qa-compendium-q1q10)** — Mindset, scale-invariance pitfalls, external datasets, Public vs Private LB & Top-1 leak forensics
10. **[Business Perspective, Real-World Landscape, Live Production Demo App & Tech Stack](#10-business-perspective-proposed-edge-embodiment--closed-loop-system-design)** — Two-tier hardware/SDK architecture, `19.9 ms` target per-update compute budget, 3-loop self-calibration, real-world company/ROI reality check & annotated production demo app (`aura_demo_app/`)
11. **[Appendix: Master Symbol Glossary & Complete Workspace Asset Index](#11-appendix-master-symbol-glossary--complete-workspace-asset-index)** — Complete mathematical dictionary & clickable file/diagram index

> **Editable Draw.io Source Diagrams (`diagrams/`):** [ml_pipeline_evolution_flow.drawio](docs/diagrams/ml_pipeline_evolution_flow.drawio) | [edge_embodiment_deployment_flow.drawio](docs/diagrams/edge_embodiment_deployment_flow.drawio) | [closed_loop_system_architecture.drawio](docs/diagrams/closed_loop_system_architecture.drawio)

---

## 2. Competition Description, Hardware Physics & Evaluation Metric

### 2.1 Problem Statement, Data Scope & Evaluation Metric

* **Device & Input:** A wearable forearm armband (`PiEEG / Aura`) with **8 surface EMG muscle electrodes (`ch1..ch8` at `~228.7 Hz`)** and a **6-axis wrist IMU (`ax, ay, az` accelerometer + `gx, gy, gz` gyroscope at `~92.89 Hz`)**.
* **Prediction Task:** Given a **1.4-second window (`~320` millisecond rows)**, classify which of **6 hand gestures** the user performed:
  $$\mathcal{Y} = \{\texttt{rest}, \texttt{fist}, \texttt{open}, \texttt{point}, \texttt{pinch}, \texttt{thumb-up}\}$$
* **Evaluation Metric:** **Macro-Averaged F1 Score** across `348` test windows across **5 held-out test recording files (`test_1.xlsx … test_5.xlsx`)** with **zero per-session calibration**!

![Real 8-Channel Forearm sEMG Armband Hardware & Proximal Forearm Placement](figures/masterbook_figures/real_forearm_emg_armband.png)

> **Real-World Hardware Reference (8-Channel Forearm sEMG Armband):** Left: an actual 8-pod circumferential dry-electrode forearm sEMG armband (Thalmic Labs *Myo* reference form factor, pods `1–8` with internal stainless-steel surface electrodes). Right: real proximal forearm placement (`~2–3 in` below the elbow) directly over the forearm flexor/extensor muscle bellies that actuate finger pinch, fist, extension, and pointing. *(Image source: open-source Myo forearm acquisition reference from `laboratorioAI/dataAcquisition`, Escuela Politécnica Nacional.)*

```mermaid
flowchart LR
    A["Raw Excel Files<br/>28 Train + 5 Test"] --> B["Set Partitioning<br/>Guided Blocks & 1.4s Windows<br/>(320 x 8 Matrix X)"]
    B --> C["Inner-Product Projections<br/>1. Linear Detrend<br/>2. 20 Hz High-Pass<br/>3. 43-57 Hz Notch<br/>4. Spatial CAR"]
    C --> D["Vertical Collapse (axis=0)<br/>RMS_c (Energy) &<br/>WL_c (Wiggliness)"]
    D --> E["Quotient & Group Invariants<br/>norm_ch_c (7-Simplex)<br/>WL/RMS, log(ch_i/ch_j)<br/>Sorted Shares & Eigenvalues"]
    E --> F["Textbook Hypothesis Tests<br/>ANOVA F, Kruskal H,<br/>2-Sample KS, Adv AUC"]
    F --> G["Locked 7-Fold Session CV<br/>Stage-1 LGBM Curls +<br/>Stage-2 LGB/CAT/XGB/ResNet"]
```

---

#### Official Evaluation Metric: Macro-Averaged F1 Score
Predictions across all $N_{\text{test}} = 348$ test actions (`test_1=60, test_2=58, test_3=110, test_4=60, test_5=60`) are scored by **Unweighted Macro-Averaged F1** across the $K = 6$ gesture classes (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`):

$$\text{Macro-F1} = \frac{1}{6}\sum_{k=1}^{6} F_{1,k}, \qquad F_{1,k} = \frac{2\,\text{TP}_k}{2\,\text{TP}_k + \text{FP}_k + \text{FN}_k}$$

* **Why Macro-F1 Matters:** Even though `rest` accounts for `~50%` of test actions, every minority gesture (`point`, `pinch`, `fist`, `open`, `thumb-up` at `~10%` each) carries **equal `1/6` (`16.7%`) weight**. Collapsing even one active gesture (e.g., predicting `0` `pinch` or `point` actions on a noisy user) immediately slashes Macro-F1 by `~0.167`!



---

### 2.2 Hardware, Dataset & Telemetry Snapshot (`Aura_EMG_Knowledge_Base` Merged Summary)

| Property | Training Set (`train_1..28.xlsx`) | Test Set (`test_1..5.xlsx`) |
| :--- | :--- | :--- |
| **Files & Granularity** | 28 continuous session files (`1 row ≈ 4.37 ms`, `~228.7 Hz` burst packets) | 5 pre-cut session files (`test_1=60, test_2=58, test_3=110, test_4=60, test_5=60` = `348` actions) |
| **Signal Centering** | Raw un-centered ADC (`-21,825` to `+203,811` + `±2,000` capacitive ramp) | Pre-cut `1.4s` windows (`~325` rows), `t` reset to `0`, mean-centered |
| **Labels & IMU Refresh** | `label_source == 'guided'` (`925,184` rows, 0% NaN); IMU updates only on `40.6%` (`~92.89 Hz`) | Hidden target (`sample_submission.csv`: `348` rows); same `imu_new == 1` burst gating |
| **Privileged Camera Cols** | `roll, pitch, yaw` + 8 optical curls (`0.03%` NaN) | **Completely absent at test time** (used only for fold-safe LUPI auxiliary supervision!) |

### 2.3 Set-Theoretic Definition of the Calibration-Free Problem

Let all human recording sessions be partitioned into two **strictly disjoint sets**:

$$
\mathcal{S}_{\text{train}} = \{S_1, S_2, \dots, S_{28}\}, \qquad \mathcal{S}_{\text{test}} = \{T_1, T_2, T_3, T_4, T_5\}, \qquad \mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \emptyset
$$

*(Bracket Meaning: $\mathcal{S}_{\text{train}}$ = the 28 training Excel files [`1,110,954` total rows]; $\mathcal{S}_{\text{test}}$ = the 5 test Excel files [`111,620` rows = `348` pre-cut `1.4s` actions: `test_1=60, test_2=58, test_3=110, test_4=60, test_5=60`]; $\cap = \emptyset$ = zero shared sessions/users!)*

Look at the column sets inside Train vs. Test:
* **Test Column Set ($\lvert \mathcal{C}_{\text{test}} \rvert = 18$):**
  $$\mathcal{C}_{\text{test}} = \{\texttt{action\_id}, \texttt{t}, \texttt{emg\_new}, \texttt{imu\_new}\} \cup \underbrace{\{\texttt{ch1},\dots,\texttt{ch8}\}}_{\mathcal{C}_{\text{EMG}} \;(8)} \cup \underbrace{\{\texttt{ax},\texttt{ay},\texttt{az},\texttt{gx},\texttt{gy},\texttt{gz}\}}_{\mathcal{C}_{\text{IMU}} \;(6)}$$
* **Train Column Set ($\lvert \mathcal{C}_{\text{train}} \rvert = 36$):**
  $$\mathcal{C}_{\text{train}} = (\mathcal{C}_{\text{test}} \setminus \{\texttt{action\_id}\}) \cup \{\texttt{label}, \texttt{label\_source}\} \cup \mathcal{C}_{\text{priv}}$$
  where $\mathcal{C}_{\text{priv}}$ (`17` train-only privileged columns absent in test!) includes wrist angles (`roll, pitch, yaw`) and the **8 `[0, 1]` optical hand-tracking camera targets** (`thumb_curl, index_curl, middle_curl, ring_curl, pinky_curl, pinch, openness, thumb_up`).

---

### 2.4 Visual Diagram 1: Inside One `1.4s` Window (`320 × 8 -> 1 × 8` Collapse)

![Inside One 1.4-Second Window: Vertical vs Horizontal Operations](figures/eda_plots/averaging_320x8_visual.png)

#### Complete Visual Reading Guide for `averaging_320x8_visual.png` (Read This First!)
* **Why we generated this diagram:** Early on, it was confusing whether "averaging / filtering" happens across `ch1..ch8` horizontally or down the `320` millisecond rows vertically—and how `320` rows become `1` training sample.
* **Box 1 (Top-Left — The `320 × 8` Window Table):**
  * Every `1.4s` gesture window is a matrix $\mathbf{X} \in \mathbb{R}^{320 \times 8}$: **rows (`t = 0 .. 319`) are `~4.37 ms` time ticks**, and **columns (`ch1 .. ch8`) are the 8 physical electrodes** around the forearm.
  * **Blue highlight (`ch1` vertical column):** Operations that run down the `320` time ticks of one electrode (`axis=0`).
  * **Orange highlight (`t = 2` horizontal row):** Operations that run across all 8 electrodes at the exact same millisecond (`axis=1`).
* **Box 2 (Top-Right — Exact Axis & Shape of All 6 Steps):**
  * **Steps 1–3 (`Linear Detrend`, `20 Hz High-Pass`, `43–57 Hz Notch`):** Run **vertically (`axis=0`)** inside each column; table stays **`320 × 8`**.
  * **Step 4 (`Spatial CAR`):** Runs **horizontally (`axis=1`)** across `ch1..ch8` at each row $t$, subtracting that row's 8-channel mean (`185` at `t=2`) to erase shared wall-socket hum; table stays **`320 × 8`**.
  * **Step 5 (`RMS & WL`):** Runs **vertically (`axis=0`)**, collapsing all `320` rows down into **`1 × 8`** (`320` rows $\rightarrow$ **`1` row**!).
  * **Step 6 (`Channel Ratios`):** Runs **horizontally** across the `1 × 8` vector, dividing each `RMS_c` by their sum (`194.9`).
* **Box 3 (Bottom — Numerical Collapse):** Shows `[19.5, 14.2, 11.0, 39.0, 16.8, 12.4, 18.0, 64.0]` dividing by `Sum = 194.9` to produce `[0.100, 0.073, 0.056, 0.200, 0.086, 0.064, 0.092, 0.328]` (`Sum = 1.000`, skin-gain multiplier canceled!).

---

### 2.5 Visual Diagram 2: Stage-1 OOF Ridge Failure vs. Bounded Tree Regression (`Fig 09`)

![Fig 09: Stage-1 OOF Ridge Predictions vs True Optical Finger Curls](figures/exp1_feature_plots/fig09_group8_stage1_ridge_oof.png)

#### Complete Visual Reading Guide for `fig09_group8_stage1_ridge_oof.png`
* **Why we plotted this:** In Exp 1, we trained linear `Ridge` regressors out-of-fold to predict the 8 missing `[0, 1]` camera finger curls from EMG + IMU. We needed to check if Stage-1 actually worked!
* **How to read the 8 Scatter Plots:**
  * **X-axis:** True camera measurement (`0.0` = straight finger, `1.0` = curled).
  * **Y-axis:** Out-of-fold `Ridge` prediction on unseen validation users; **black dashed diagonal (`y = x`)** = ideal prediction.
  * **Red Titles = Failed (`7 out of 8` curls!):** Because linear `Ridge` ($\hat{y} = \mathbf{w}^\top \mathbf{x} + b$) is **not Lipschitz-bounded against outlier raw EMG amplitudes**, unseen loud users caused massive vertical outlier spikes (`index_curl R² = -3.17`, `thumb_curl R² = -2.30`, `pinch R² = -0.46`, `pinky_curl R² = -0.40`), polluting the 2 bottom-right derived ratio boxplots!
  * **Green Title = Succeeded (`thumb_up`):** `thumb_up` achieved **`R² = +0.46, r = 0.68, out = 0`** because wrist gravity/orientation (`ax, ay, az`) cleanly tracks thumb-up rotation without raw EMG blowups.
* **Engineering Decision Taken for Exp 2:** Replace unbounded `Ridge` with **tree-based `LGBMRegressor`** (whose leaf predictions are convex combinations of training labels in `[0, 1]`, mathematically preventing extrapolation outside `[0, 1]`) AND keep **only** Stage-1 columns with verified OOF $R^2 > 0.02$!

---

### 2.6 Conversation Q&A — Sessions, `1.4s` Real-Life Streaming & Optical Targets

> [!question] Q1: Is `train_1`, `train_2`, etc. one person per file? Are rows continuous, and why `1.4s` windows if real-life VR gestures have variable duration?
> **Answer:**
> * **1 File = 1 Continuous Session (`~175s`, `~39,600` rows at `~4.37 ms/row`):** Inside each file, `label_source == 'guided'` (`925,184` rows across 28 files, `0%` NaN) contains 6 prompted blocks per gesture (`~3.0s` active, `~1.55s` rest) separated by unguided transitions. Block IDs **must** be computed *before* filtering `guided` rows so windows never bridge across a transition gap!
> * **How fixed `1.4s` windows work in real-life variable-duration VR:** Live VR headsets maintain a **sliding `1.4s` FIFO ring buffer (`~320` rows)** and run inference every **`50–100 ms`** (`10–20 Hz` update rate), giving continuous real-time gesture tracking whether a user holds `fist` for `0.7s` or `5.0s`.

> [!question] Q2: Since optical curls (`pinky_curl`, `pinch`, etc.) are continuous in `[0, 1]`, should we use binary cross-entropy / log-loss or regression?
> **Answer:** They are **physical camera bend angles** (`0.0` to `1.0`), **not** class probabilities! Stage-1 uses **regression** (`L2 / Huber` loss in `LGBMRegressor`) out-of-fold to impute virtual finger curls on Test, while Stage-2 uses **multi-class cross-entropy** over the 6 discrete gesture labels.

---

---

## 3. Cross-Validation Strategy & Leakage Prevention

### 3.1 Visual Diagram 3: Complete Cross-Validation Architecture (`cv_strategy_visual.png`)

![Trustworthy 7-Fold Session-Grouped Cross-Validation Strategy](figures/eda_plots/cv_strategy_visual.png)

#### Complete Visual Reading Guide for `cv_strategy_visual.png`
* **Panel 1 (Top-Left — Random Window Split vs. Session-Grouped CV):** Splitting `1.4s` windows randomly puts windows from the **same recording session** into both Train and Validation, yielding an optimistic random-split score of **`0.4619` F1**, whereas holding out whole sessions (`GroupKFold`) gives a **session-grouped CV score of `0.3573` F1** (`-0.1046` drop). *(Scope note: `0.3573` is the recorded session-grouped CV score—calling it the "true" unseen-person score or attributing the `0.1046` drop specifically to memorized skin impedance goes beyond what this split comparison alone measures, since same-session windows also share posture, band placement, noise, and temporal proximity.)*
* **Panel 2 (Top-Right — Exact `7 × 28` Fold Assignment Matrix):** Every row is 1 fold: **24 Blue `TR` sessions (`86%`)** train the model, and **4 Orange `VAL` sessions (`14%`, matching the 5 unseen Test files!)** evaluate it. Notice purple headers: **`[S10, S11]` locked together in Fold 3** and **`[S17, S18, S19, S26]` locked together in Fold 5**.
* **Panel 3 (Bottom-Left — Asymmetric Windowing):** Training blocks (`3.0s`) use overlapping `0.35s` sliding stride (**`5` overlapping windows vs. `2` non-overlapping windows per block = `2.5x` as many windows**, with adjacent windows sharing `1.05s / 1.40s = 75%` of their rows; `5,038` total train windows), while Validation blocks use **non-overlapping `1.4s` cuts** (`~60–72` windows/file, `2,015` total balanced windows). That matches 4 of the 5 test files (`test_1=60, test_2=58, test_4=60, test_5=60`), while **`test_3` is larger with `110` actions** (`60 + 58 + 110 + 60 + 60 = 348` total test actions).
* **Panel 4 (Bottom-Right — Two-Stage OOF Hygiene):** Stage-1 regressors fit *only* on the 24 `TR` sessions and predict out-of-fold on the 4 `VAL` sessions so Stage-2 never sees ground-truth camera columns. *(Note: in Exp 2 we upgraded Rule 1 further by dropping file-wide calibration completely so every window is 100% causal single-window!)*

---

### 3.2 Visual Diagrams 4 & 5: Session Fingerprint Distance (`plot_5.png`) & Z-Score Proof (`plot_4.png`)

![Plot 5: Pairwise Euclidean Distance Heatmap Across 28 Training Sessions](figures/eda_plots/plot_5.png)

![Plot 4: Raw EMG Amplitude Across 28 Sessions vs Per-Session Z-Scored Gestures](figures/eda_plots/plot_4.png)

#### Complete Visual Reading Guide for `plot_5.png` & `plot_4.png`
1. **How to read `plot_5.png` (`28 × 28` Euclidean Distance Matrix):**
   * Pick any row `u` and column `v`: their intersection shows the Euclidean distance between those two sessions' standardized summary vectors (from **Bright Yellow = `0` distance** to **Dark Purple = `~10`**).
   * The yellow diagonal `(i, i)` is automatic (`0` distance from a session to itself). The informative cells are **off-diagonal**:
     * Bright yellow off-diagonal blocks at **`(10, 11)`** and **`(17, 18, 19, 26)`** show very similar standardized sensor summaries. *(Caution: similar summary statistics do **not** establish who wore the armband—locking those clusters into the same CV fold is a conservative precaution in case they came from repeat recordings or identical setups.)*
     * Dark blue/purple stripes along **`session 9` (Fold 3)** and **`sessions 13, 14, 16` (inside Fold 4 `[S13..S16]`)** show sessions whose standardized summaries sit far from the rest of the training set—these same sessions later scored poorly in Exp 1 OOF (`S9 = 0.14`, `Fold 4 [S13..S16] = 0.1798`)!
2. **How to read `plot_4.png` (Subject Shift vs. Z-Scored Gestures):**
   * **Left Panel:** Raw mean EMG RMS jumps from `~50` (`S3, S10, S20..25`) up to **`4,200–10,000` (`S13`)**!
   * **Right Panel:** Once per-user scale shift is removed, `fist` (`med +0.45`, top `+4.1`) and `open` separate clearly above `rest` (`med -0.40`).

#### Mathematical Formula Behind `plot_5.png` (Z-Score + Pairwise Euclidean Metric)
For each session $u \in \{1,\dots,28\}$ with raw $p$-dimensional summary vector $\mathbf{s}_u \in \mathbb{R}^p$:

$$
z_{u,d} = \frac{s_{u,d} - \mu_d}{\sigma_d}, \qquad D_{uv} = \lVert \mathbf{z}_u - \mathbf{z}_v \rVert_2 = \sqrt{\sum_{d=1}^{p} \left(z_{u,d} - z_{v,d}\right)^2}
$$

*(Bracket Meaning: $z_{u,d}$ = Z-standardized coordinate $d$ of session $u$; $\mu_d, \sigma_d$ = mean and std across the 28 sessions; $D_{uv} \ge 0$ = pairwise Euclidean distance plotted in cell `(u, v)` of `plot_5.png`.)*

> [!example] Hand Calculation: Regular Norm vs. Pairwise Distance
> If $\mathbf{z}_{10} = [1.0, 2.0]$, $\mathbf{z}_{11} = [1.1, 1.9]$, $\mathbf{z}_{13} = [-4.0, -3.0]$:
> * **Regular norm** (distance of 1 session to origin): $\lVert \mathbf{z}_{10} \rVert_2 = \sqrt{1^2 + 2^2} = \mathbf{2.236}$.
> * **Pairwise distance `S10 vs S11`:** $D_{10,11} = \sqrt{(1.0-1.1)^2 + (2.0-1.9)^2} = \sqrt{0.02} = \mathbf{0.141}$ *(Yellow $\rightarrow$ Lock together!)*
> * **Pairwise distance `S10 vs S13`:** $D_{10,13} = \sqrt{(1.0 - (-4.0))^2 + (2.0 - (-3.0))^2} = \sqrt{25 + 25} = \mathbf{7.071}$ *(Dark Purple $\rightarrow$ Outlier!)*

---

### 3.3 Conversation Q&A — File-Wide Leakage vs. Single-Window Causality

> [!question] Q3: Why did we drop `sess_rank` and `sess_rz` (file-wide percentile/median across all 60 windows of a file) before Exp 2?
> **Answer:** Because in real-time inference, Window #1 at $t = 1.4\text{s}$ **cannot see future Windows #2..#60** recorded minutes later ($P(y_t \mid \mathbf{X}_t, \mathbf{X}_{t+1:M})$ violates causality!), *and* if a test user's 58 windows contain a slightly different class mix than Train, file-wide medians shift! Exp 2 uses **100% strictly single-window ratios** ($P(y_t \mid \mathbf{X}_t)$).

---

---

## 4. Exploratory Data Analysis (EDA) & Statistical Findings

### 4.1 Formal Statistical Hypothesis Tests (Step-by-Step Derivations)

> [!important] Standard 7-Step Textbook Protocol Used for Every Test Below
> 1. **Model & Assumptions** $\rightarrow$ 2. **Formal $H_0$ & $H_1$** $\rightarrow$ 3. **Significance Level $\alpha_{\text{sig}}$ & Sample Sizes** $\rightarrow$ 4. **Test Statistic & Null Distribution (Symbols in Brackets)** $\rightarrow$ 5. **Critical Value & Rejection Rule** $\rightarrow$ 6. **Step-by-Step Calculation (Hand + Real Data)** $\rightarrow$ 7. **Statistical Decision & Engineering Conclusion**.

---

### 4.1.1 Hypothesis Test 1: One-Way Parametric ANOVA $F$-Test for Gesture Mean Differences (`F_gesture`)

* **Step 1 (Model & Assumptions):** Let $X_{ji}$ denote feature value (e.g., `ch4_rms`, `norm_ch1_rms`, or `pinky_curl`) of window $i \in \{1,\dots,n_j\}$ in gesture class $j \in \{1,\dots,k\}$ ($k = 6$ classes, total $N = \sum_{j=1}^6 n_j = 2,015$ non-overlapping windows). Textbook model: $X_{ji} = \mu_j + \varepsilon_{ji}$ with independent errors $\varepsilon_{ji} \sim \mathcal{N}(0, \sigma^2)$.
  * **Clustering / Independence Caveat:** Because `~72` repeated windows come from each of the `28` training sessions, windows within the same session are correlated rather than strictly independent! Therefore, textbook $F_{\text{crit}}$ and $p$-values below are **diagnostic feature-ranking heuristics**, not exact formal significance levels (exact inference would require a session-clustered mixed-effects model or session-level permutation test).
* **Step 2 (Hypotheses):**
  * **Null Hypothesis ($H_0$):** $\mu_1 = \mu_2 = \mu_3 = \mu_4 = \mu_5 = \mu_6$ *(Plain English: All 6 hand gestures have the exact same population **mean** for this feature. Note: equal means do **not** guarantee "zero class signal"—two gestures can share the exact same mean yet differ strongly in variance, skew, or tails!)*
  * **Alternative Hypothesis ($H_1$):** $\exists\, j \neq \ell \in \{1,\dots,6\} \text{ such that } \mu_j \neq \mu_\ell$ *(Plain English: At least two gestures have different population means.)*
* **Step 3 (Significance Level & Degrees of Freedom):** Nominal $\alpha_{\text{sig}} = 0.05$; $df_1 = k - 1 = 6 - 1 = \mathbf{5}$, $df_2 = N - k = 2015 - 6 = \mathbf{2,009}$.
* **Step 4 (Test Statistic & Null Distribution):**
  $$F_{\text{gesture}} = \frac{MS_{\text{between}}}{MS_{\text{within}}} = \frac{\frac{1}{k-1}\sum_{j=1}^{k} n_j (\bar{X}_j - \bar{X})^2}{\frac{1}{N-k}\sum_{j=1}^{k}\sum_{i=1}^{n_j} (X_{ji} - \bar{X}_j)^2} \;\underset{H_0}{\sim}\; F_{k-1,\; N-k}$$
  *(Bracket Meaning: $\bar{X}_j$ = sample mean of gesture $j$; $\bar{X}$ = overall mean across all $N=2,015$ windows; $MS_{\text{between}}$ = between-gesture mean square; $MS_{\text{within}}$ = pooled within-gesture mean square; under textbook i.i.d. $H_0$, $F \sim F_{5,\,2009}$ with $\mathbb{E}[F \mid H_0] = \frac{2009}{2007} = 1.001$.)*
* **Step 5 (Nominal Critical Value & Rejection Rule):** From `scipy.stats.f.ppf(0.95, 5, 2009)`:
  $$F_{\text{crit}} = F_{0.05,\; 5,\; 2009} = \mathbf{2.2186}$$
  **Decision Rule (under textbook i.i.d. assumptions):** Reject $H_0$ if $F_{\text{gesture}} > 2.2186$.
* **Step 6 (Real Dataset Calculations Across Features):**
  1. Privileged Euler `pitch` (EDA Cell 5A): $F_{\text{gesture}} = \mathbf{1.5769} \le 2.2186$ (nominal $p = 0.1632$).
  2. Privileged `pinky_curl` (EDA Cell 5A): $F_{\text{gesture}} = \mathbf{522.5707} > 2.2186$.
  3. Raw post-HP `ch1_rms` (`Fig 02 BEFORE`): $F_{\text{gesture}} = \mathbf{7.3} > 2.2186$.
  4. Exp 2 cleaned `norm_ch1_rms` (`Fig 02 AFTER`): $F_{\text{gesture}} = \mathbf{51.3} > 2.2186$ *(the **between-group to within-group mean-square ratio** increased roughly `7.0x`—note: this is an increase in variance-ratio separation of means, **not** "7 times more information" in bits!)*.
* **Step 7 (Decision & Engineering Verdict):**
  * **Fail to reject $H_0$** on `pitch` ($1.58 < 2.22$) and `roll` ($1.99 < 2.22$, nominal $p = 0.0775$) $\rightarrow$ **dropped** from Stage-1 imputation!
  * **Strong mean separation** on `pinky_curl` ($522.6$) and `norm_ch1_rms` ($51.3$) $\rightarrow$ **retained** as high-priority predictors!

---

### 4.1.2 Hypothesis Test 2: One-Way ANOVA $F$-Test for Session Mean Shifts (`F_user` & `F_user / F_gesture` Ratio)

* **Step 1 (Model & Assumptions):** Partition the **exact same $N = 2,015$ training windows** into $k = 28$ session groups $\mathcal{S}_1,\dots,\mathcal{S}_{28}$ ($X_{ui} = \mu_u + \varepsilon_{ui}$ for session $u \in \{1,\dots,28\}$). *(Same within-session dependence caveat as Test 1: repeated sequential windows inside each session are correlated, so $F_{\text{user}}$ serves as a diagnostic screening statistic rather than an exact i.i.d. significance test.)*
* **Step 2 (Hypotheses):**
  * **Null Hypothesis ($H_0$):** $\mu_{S_1} = \mu_{S_2} = \dots = \mu_{S_{28}}$ *(Plain English: All 28 training sessions share the exact same population **mean** for this feature. **Critical warning:** equal session means establish **only** equal means—NOT that a feature is "100% calibration-free"! Sessions can have identical means while still differing drastically in variance, skewness, or gesture-conditional behavior.)*
  * **Alternative Hypothesis ($H_1$):** $\exists\, u \neq v \in \{1,\dots,28\} \text{ such that } \mu_{S_u} \neq \mu_{S_v}$ *(Plain English: At least two sessions have different population means.)*
* **Step 3 (Significance Level & Degrees of Freedom):** Nominal $\alpha_{\text{sig}} = 0.05$; $df_1 = 28 - 1 = \mathbf{27}$, $df_2 = 2015 - 28 = \mathbf{1,987}$.
* **Step 4 (Test Statistic & Diagnostic $F$-Statistic Ratio):**
  $$F_{\text{user}} = \frac{MS_{\text{between, user}}}{MS_{\text{within, user}}} = \frac{\frac{1}{27}\sum_{u=1}^{28} n_u (\bar{X}_u - \bar{X})^2}{\frac{1}{1987}\sum_{u=1}^{28}\sum_{i=1}^{n_u} (X_{ui} - \bar{X}_u)^2} \;\underset{H_0}{\sim}\; F_{27,\; 1987}, \qquad R_F = \frac{F_{\text{user}}}{F_{\text{gesture}}}$$
  *(Bracket Meaning & Crucial Variance-Partitioning Warning: $\bar{X}_u$ = sample mean of session $u$. Notice that $F_{\text{user}}$ (`df = 27, 1987`) and $F_{\text{gesture}}$ (`df = 5, 2009`) each have their **own distinct within-group denominator** ($MS_{\text{within, user}} \neq MS_{\text{within, gesture}}$) and **different numerator degrees of freedom**! Therefore, their quotient $R_F = F_{\text{user}} / F_{\text{gesture}}$ is strictly a **ratio of two $F$-statistics**—it CANNOT measure what fraction of variance belongs to sessions vs. gestures! Also note that two separate one-way $\eta^2 = SS_{\text{between}} / SS_{\text{total}}$ values can count overlapping variation whenever session and gesture are associated; a **joint two-way or mixed-effects variance-components model** (estimating $\hat{\sigma}^2_{\text{session}}, \hat{\sigma}^2_{\text{gesture}}, \hat{\sigma}^2_{\text{error}}$ simultaneously) is needed to separate their contributions cleanly.)*
* **Step 5 (Nominal Critical Value & Informal Screening Heuristic):** $F_{\text{crit}} = F_{0.05,\; 27,\; 1987} = \mathbf{1.4913}$. Informal exploratory heuristic: inspect any feature with a very large $F_{\text{user}} / F_{\text{gesture}}$ ratio (e.g., `> 10x`) as a **candidate** for session-shift auditing—final keep/drop decisions always rely on `GroupKFold` CV, not $F$-ratios alone!
* **Step 6 (Step-by-Step Hand Calculation on 4 Windows + Real Dataset Numbers):**
  * *Hand Calculation ($N=4$, 2 sessions $\times$ 2 gestures: Person A `[rest=10, fist=14]`, Person B `[rest=100, fist=104]`, $\bar{X}=57$):*
    * **By Session ($k=2$, $\bar{X}_A=12, \bar{X}_B=102$):** $MS_{\text{between, user}} = \frac{2(12-57)^2 + 2(102-57)^2}{1} = \mathbf{8,100}$; $MS_{\text{within, user}} = \frac{(4+4)+(4+4)}{2} = \mathbf{8} \implies F_{\text{user}} = \frac{8100}{8} = \mathbf{1,012.5}$.
    * **By Gesture ($k=2$, $\bar{X}_{\text{rest}}=55, \bar{X}_{\text{fist}}=59$):** $MS_{\text{between, gesture}} = \frac{2(-2)^2 + 2(2)^2}{1} = \mathbf{16}$; $MS_{\text{within, gesture}} = \frac{4050+4050}{2} = \mathbf{4,050} \implies F_{\text{gesture}} = \frac{16}{4050} = \frac{8}{2025} \approx \mathbf{0.003951}$. *(Notice right here how $MS_{\text{within, user}} = 8$ vs. $MS_{\text{within, gesture}} = 4,050$ are completely different denominators—using the exact unrounded values gives $F_{\text{user}} / F_{\text{gesture}} = 1012.5 / (16/4050) = \mathbf{256,289.0625}$, which is NOT the between-mean-square ratio $8100 / 16 = 506.25$!)*
  * *Real Dataset Results:*
    * Raw `ch1_rms`: $F_{\text{user}} = \mathbf{373.9}$, $F_{\text{gesture}} = \mathbf{7.3} \implies F_{\text{user}} / F_{\text{gesture}} = \mathbf{50.9\times}$ *(computed from the unrounded $F$-statistics; dividing the 1-decimal displayed numbers $373.9 / 7.3$ gives $51.22\times$)*.
    * Cleaned `norm_ch1_rms`: $F_{\text{user}} = \mathbf{36.4}$, $F_{\text{gesture}} = \mathbf{51.3} \implies F_{\text{user}} / F_{\text{gesture}} = \mathbf{0.71\times}$.
    * Cleaned `srt_1`: $F_{\text{user}} = \mathbf{27.9}, \; F_{\text{gesture}} = \mathbf{17.9} \implies F_{\text{user}} / F_{\text{gesture}} = \mathbf{1.56\times}$.
* **Step 7 (Decision & Verdict):** All three $F_{\text{user}}$ statistics (`373.9`, `36.4`, `27.9`) exceed the nominal independent-window cutoff (`1.4913`) *(because repeated windows inside each session are correlated, treat this as a diagnostic comparison rather than an exact i.i.d. inference on population means)*. Moving from raw `ch1_rms` ($F_{\text{user}} / F_{\text{gesture}} = 50.9\times$) to `norm_ch1_rms` ($0.71\times$) and `srt_1` ($1.56\times$) lowers the session-vs-gesture $F$-statistic ratio sharply, flagging raw `ch1_rms` for removal while retaining `norm_ch1_rms` and `srt_1` for empirical validation in `GroupKFold` CV!

---

### 4.1.3 Hypothesis Test 3: Non-Parametric Kruskal-Wallis $H$-Test (Outlier-Proof Rank ANOVA)

* **Step 1 (Model & Assumptions):** Used in EDA Cell 4B & `Fig 05` when raw EMG features are heavily skewed/non-Gaussian. Pool all $N = 2,015$ observations across $k = 6$ gestures and replace values with their global ascending **ranks** $r_{ji} \in \{1, 2, \dots, N\}$ (averaging ties).
* **Step 2 (Hypotheses):**
  * **Null Hypothesis ($H_0$):** $F_1(x) = F_2(x) = \dots = F_6(x)$ for all $x \in \mathbb{R}$ *(Plain English: All 6 gesture groups come from the exact same population distribution, so pooled ranks are randomly distributed across groups. **Precision caveat:** Kruskal-Wallis compares **pooled rank distributions**—interpreting it specifically as a test of equal **medians** requires the additional assumption that all 6 groups share identical distribution shapes/scales!)*
  * **Alternative Hypothesis ($H_1$):** At least two gesture groups differ in their distribution / expected mean rank *(Plain English: Rejecting $H_0$ shows that pooled mean ranks are not all equal—it does **NOT** establish stochastic dominance, because two distributions whose CDFs cross can still have unequal mean ranks!)*
* **Step 3 (Significance Level & Degrees of Freedom):** $\alpha_{\text{sig}} = 0.05$; $df = k - 1 = 6 - 1 = \mathbf{5}$.
* **Step 4 (Test Statistic, Tie Correction & Null Distribution):**
  $$H = \frac{12}{N(N + 1)} \sum_{j=1}^{k} n_j \left(\bar{R}_j - \frac{N + 1}{2}\right)^2 = \frac{12}{N(N + 1)} \sum_{j=1}^{k} \frac{R_j^2}{n_j} - 3(N + 1)$$
  $$H_{\text{KW}} = \frac{H}{C} \;\underset{H_0}{\overset{d}{\longrightarrow}}\; \chi^2_{k-1}, \qquad C = 1 - \frac{\sum_{g}\left(t_g^3 - t_g\right)}{N^3 - N}$$
  *(Bracket Meaning: $R_j = \sum_{i=1}^{n_j} r_{ji}$ = sum of averaged ranks in gesture $j$; $\bar{R}_j = R_j / n_j$ = mean rank in gesture $j$; $\frac{N+1}{2}$ = expected mean rank under $H_0$; $t_g$ = number of observations in tied group $g$, so dividing by $C$ matches software like `scipy.stats.kruskal` when ties occur, and $C = 1$ when all values are distinct; $\chi^2_5$ = asymptotic Chi-Square distribution with 5 degrees of freedom for large $n_j$.)*
* **Step 5 (Critical Value & Rejection Rule):** From `scipy.stats.chi2.ppf(0.95, 5)`:
  $$\chi^2_{\text{crit}} = \chi^2_{0.05,\; 5} = \mathbf{11.0705}$$
  **Decision Rule:** Reject $H_0$ if $H_{\text{KW}} > 11.0705$.
* **Step 6 (Step-by-Step Hand Calculation on $N=6$ — Including Exact Permutation vs. Asymptotic Warning! — + Real Data):**
  * *Hand Calculation ($k=2$ gestures, $n_1=n_2=3$: `rest` $= [2, 5, 4]$, `fist` $= [20, 50, 1000]$ — notice the `1000` outlier!):*
    * Sorted values: $2\text{ (rk 1)}, \; 4\text{ (rk 2)}, \; 5\text{ (rk 3)}, \; 20\text{ (rk 4)}, \; 50\text{ (rk 5)}, \; 1000\text{ (rk 6)}$.
    * Rank sums: $R_{\text{rest}} = 1 + 2 + 3 = \mathbf{6}$; $R_{\text{fist}} = 4 + 5 + 6 = \mathbf{15}$ (`1000` only receives rank `6`, avoiding outlier distortion!).
    * Test statistic (no ties here, so $C = 1$): $H_{\text{KW}} = H = \frac{12}{6 \times 7}\left(\frac{6^2}{3} + \frac{15^2}{3}\right) - 3(7) = \frac{12}{42}(12 + 75) - 21 = 24.857 - 21 = \mathbf{3.857}$.
    * **Crucial Textbook Lesson (Exact Distribution vs. $\chi^2$ Approximation at Tiny $n$):** Even though $3.857$ slightly exceeds the asymptotic $\chi^2_{0.05, 1} = 3.841$, **the $\chi^2$ approximation is invalid at $n_1 = n_2 = 3$!** Counting all possible allocations of 3 ranks out of 6 gives only $\binom{6}{3} = \mathbf{20}$ equally likely permutations, and **2** give equally extreme separation (`{1,2,3}` vs `{4,5,6}` in either direction). Therefore, the **exact two-sided $p$-value is $2 / 20 = \mathbf{0.10} > 0.05 \implies$ FAIL TO REJECT $H_0$ at $\alpha = 0.05$!** *(Always use exact permutation tables when $n_j \le 5$; the $\chi^2_{k-1}$ approximation only becomes accurate for larger samples like our real $N = 2,015$ dataset!)*
  * *Real Dataset Calculations (`Fig 05` & EDA Cell 4B, $N = 2,015$ — subject to the same within-session clustering caveat):*
    * `ratio_ch7_ch8`: $H_{\text{KW}} = \mathbf{66.6} \gg 11.0705$.
    * `gyro_total_rms`: $H_{\text{KW}} = \mathbf{489.24} \gg 11.0705$.
* **Step 7 (Decision & Verdict):** Tiny $n=3$ toy example **fails to reject $H_0$** ($p_{\text{exact}} = 0.10$); on the real `2,015`-window dataset, `ratio_ch7_ch8` ($66.6$) and `gyro_total_rms` ($489.2$) show strong rank separation across gestures without outlier distortion!

---

### 4.1.4 Hypothesis Test 4: Two-Sample Kolmogorov-Smirnov (`KS`) Covariate Drift Test

* **Step 1 (Model & Assumptions):** Let $X_1,\dots,X_n \overset{\text{iid}}{\sim} F_{\text{train}}$ ($n = 2,015$ Train windows) and $Y_1,\dots,Y_m \overset{\text{iid}}{\sim} F_{\text{test}}$ ($m = 348$ pooled Test windows, or $m = 58, 60, 110$ for an individual test file) be continuous **unlabeled** samples of **1 feature column**.
* **Step 2 (Hypotheses):**
  * **Null Hypothesis ($H_0$):** $F_{\text{train}}(x) = F_{\text{test}}(x) \;\;\forall\, x \in \mathbb{R}$ *(Plain English: Zero covariate shift—Train and Test follow the exact same probability distribution in center, width, skewness, and modality.)*
  * **Alternative Hypothesis ($H_1$):** $\exists\, x \in \mathbb{R} \text{ such that } F_{\text{train}}(x) \neq F_{\text{test}}(x)$ *(Plain English: Distribution drift exists between Train and Test.)*
* **Step 3 (Significance Level & Sample Sizes):** $\alpha_{\text{sig}} = 0.05$; checked both **Pooled ($n=2015, m=348$)** and **Per-File ($n=2015, m_2=58, m_4=60$)** so opposite shifts cannot cancel out!
* **Step 4 (Test Statistic & Asymptotic Kolmogorov Distribution):**
  $$\hat{F}_{\text{train}}(x) = \frac{1}{n}\sum_{i=1}^n \mathbb{I}(X_i \le x), \qquad \hat{F}_{\text{test}}(x) = \frac{1}{m}\sum_{j=1}^m \mathbb{I}(Y_j \le x), \qquad D_{\text{KS}} = \sup_{x \in \mathbb{R}} \left\lvert \hat{F}_{\text{train}}(x) - \hat{F}_{\text{test}}(x) \right\rvert$$
  *(Bracket Meaning: $\hat{F}(x) \in [0, 1]$ = empirical cumulative step function; $D_{\text{KS}} \in [0, 1]$ = largest vertical gap between the two step functions; under $H_0$, $\sqrt{\frac{nm}{n+m}} D_{\text{KS}}$ converges to the universal Kolmogorov distribution $\mathcal{K}$.)*
* **Step 5 (Nominal Critical Values at $\alpha_{\text{sig}} = 0.05$ — Under i.i.d. Assumption):** Using $D_{0.05} = 1.3581\sqrt{\frac{n + m}{n \cdot m}}$:
  * **Pooled Test ($n=2015, m=348$):** $D_{\text{crit}} = 1.3581\sqrt{\frac{2363}{701220}} = \mathbf{0.0788}$
  * **`test_2` ($n=2015, m=58$):** $D_{\text{crit}} = 1.3581\sqrt{\frac{2073}{116870}} = \mathbf{0.1809}$
  * **`test_4` ($n=2015, m=60$):** $D_{\text{crit}} = 1.3581\sqrt{\frac{2075}{120900}} = \mathbf{0.1779}$
  *(Note: Because windows inside `test_2` come from a single person rather than 58 independent subjects, treat these i.i.d. $D_{\text{crit}}$ values as reference benchmarks. Plain-English meaning of $D_{\text{KS}}$: e.g., $D = 0.24$ means there exists a feature threshold $x^*$ where the fractions at or below $x^*$ in Train vs. `test_2` differ by **24 percentage points**! Labeling `< 0.10`, `0.10–0.25`, `> 0.40` as low/moderate/severe is an **application-specific engineering judgment**, not a universal statistical rule.)*
* **Step 6 (Hand Calculation + Real Dataset Calculations):**
  * *Hand Calculation (`Train = [10, 20, 30, 40]`, `Test = [25, 35]`):* At $x = 20$, $\hat{F}_{\text{train}}(20) = 2/4 = 0.50$ and $\hat{F}_{\text{test}}(20) = 0/2 = 0.00 \implies \text{Max Gap } D_{\text{KS}} = \lvert 0.50 - 0.00 \rvert = \mathbf{0.50}$.
  * *Real Dataset Results:*
    1. `srt_1` on `test_4` (`Fig test_2 Panel B`): $D_{\text{KS}} = \mathbf{0.07} < D_{\text{crit}} = 0.1779$!
    2. `srt_1` Pooled (`n=2015, m=348`): $D_{\text{KS}} = \mathbf{0.082}$ (8.2 percentage-point max ECDF gap, right above the nominal i.i.d. benchmark `0.0788`—yet per-file checks are still mandatory because `test_5` reaches `KS = 0.43`!).
    3. `srt_1` on `test_2`: $D_{\text{KS}} = \mathbf{0.24}$ (24-percentage-point max ECDF gap, vs `0.61` on single-channel `norm_ch4`).
    4. Raw `ch4_rms` on `test_5`: $D_{\text{KS}} = \mathbf{0.78} \gg 0.1779$.
* **Step 7 (Statistical Decision & MLOps Verdict):**
  * On `srt_1` (`test_4`: $0.07 < 0.1779$; `test_3`: $0.12 < 0.133$), the observed max ECDF gap stays below the nominal i.i.d. cutoff (**fail to reject $H_0$**). **Crucial textbook warning:** failing to reject $H_0$ (especially with only $m = 60$ clustered windows from one session) **never proves** two distributions are identical or "indistinguishable"—it only means the observed ECDF gap did not exceed the nominal i.i.d. benchmark!
  * On raw `ch4_rms` (`test_5`: $0.78$) and `eig_0` (`test_2`: $0.49 > 0.1809$), the observed ECDF gap far exceeds the nominal cutoff—confirming large per-session distribution shifts!

---

### 4.1.5 Hypothesis Test 5: Pearson Collinearity $t$-Test (`r = 0.9879` $\rightarrow$ `-0.0762`)

* **Step 1 (Setup):** $N_{\text{tot}} = 2,363$ combined windows (`2,015` Train + `348` Test) with paired features $(U_i, V_i)$.
* **Step 2 (Hypotheses):**
  * **$H_0$:** $\rho_{UV} = 0$ *(Features $U$ and $V$ are linearly orthogonal / uncorrelated.)*
  * **$H_1$:** $\rho_{UV} \neq 0$ *(Features share linear collinearity.)*
* **Step 3 & 4 (Statistic & Null Distribution at $\alpha_{\text{sig}} = 0.05$):**
  $$r = \frac{\sum_{i=1}^{N_{\text{tot}}}(U_i - \bar{U})(V_i - \bar{V})}{\sqrt{\sum (U_i - \bar{U})^2 \sum (V_i - \bar{V})^2}}, \qquad t = r\sqrt{\frac{N_{\text{tot}} - 2}{1 - r^2}} \;\underset{H_0}{\sim}\; t_{N_{\text{tot}} - 2}$$
  *(Bracket Meaning: $r \in [-1, +1]$ = sample Pearson correlation; $r^2$ = shared linear variance fraction; $t_{2361}$ = Student's $t$-distribution with $2,361$ degrees of freedom.)*
* **Step 5 (Critical Value):** Two-sided $\lvert t_{\text{crit}} \rvert = t_{0.025,\; 2361} = \mathbf{1.9610}$.
* **Step 6 & 7 (Calculations, Nonlinear Caveat & Verdict):**
  * **BEFORE (`ch1_rms` vs `ch1_wl`):** $r = \mathbf{0.9879} \implies t = 0.9879\sqrt{\frac{2361}{1 - 0.9879^2}} = \mathbf{+309.51} \gg 1.9610$, shared linear variance $r^2 = \mathbf{97.59\%}$ (`ch1_wl` is nearly a straight-line scalar multiple of `ch1_rms`!).
  * **AFTER (`norm_ch1_rms` vs `ch1_wl / ch1_rms`):** $r = \mathbf{-0.0762} \implies t = \mathbf{-3.71}$, shared **linear** variance $r^2 = (-0.0762)^2 = \mathbf{0.0058}$ (`0.58%`).
  * **Critical Math Warning (Small Correlation $\neq$ "New Information"!):** $r^2 = 0.0058$ ONLY rules out **linear** predictability—it does **not** prove `99.42%` "brand-new information"! **Counterexample:** Let $X \sim \text{Uniform}(-1, 1)$ (symmetric around $0$) and $Y = X^2$. Then $\operatorname{Cov}(X, Y) = \mathbb{E}[X^3] - 0 = 0 \implies r = \mathbf{0.00}$ (`r² = 0%`), even though knowing $X$ determines $Y$ with **100% certainty**! *(And as in Tests 1–4, repeated windows within sessions violate strict i.i.d. assumptions for the textbook $t_{2361}$ $p$-value.)*

---

### 4.1.6 Hypothesis Test 6: Two-Sample Classifier Diagnostic (Adversarial Validation ROC-AUC)

* **Step 1 (Setup):** Stack $n = 2,015$ Train vectors ($Z_i = 0$) and $m = 348$ Test vectors ($Z_j = 1$) across **all $d$ model features jointly**; obtain out-of-fold classifier scores $\hat{s}(\mathbf{x}) = \hat{P}(Z = 1 \mid \mathbf{x})$.
* **Step 2 (Hypotheses & One-Way Implication Warning):**
  * **$H_0$:** $P(\mathbf{X} \mid Z = 0) = P(\mathbf{X} \mid Z = 1)$, which implies that any fixed classifier has population $\text{AUC} = \mathbf{0.50}$.
  * **$H_1$:** $P(\mathbf{X} \mid Z = 0) \neq P(\mathbf{X} \mid Z = 1)$ (detected when the chosen classifier achieves $\text{AUC} > \mathbf{0.50}$).
  * **Critical One-Way Caution:** Observing $\widehat{\text{AUC}} \approx 0.50$ does **NOT** prove that Train and Test share the same joint distribution—it only means **this specific classifier family and hyperparameter setup** did not find a separation (a real multivariate difference, such as a subtle interaction shift, could still go undetected!).
* **Step 3, 4 & 5 (Tie-Adjusted Mann-Whitney / ROC-AUC Statistic & Why i.i.d. `SE_0` Cutoffs Are Invalid Here):**
  $$\widehat{\text{AUC}} = \frac{1}{nm}\sum_{i=1}^n \sum_{j=1}^m \left[\mathbb{I}\!\big(\hat{s}(\mathbf{y}_j) > \hat{s}(\mathbf{x}_i)\big) + \frac{1}{2}\,\mathbb{I}\!\big(\hat{s}(\mathbf{y}_j) = \hat{s}(\mathbf{x}_i)\big)\right]$$
  *(Bracket Meaning & Tie Sanity Check: $\widehat{\text{AUC}} \in [0, 1]$ gives full credit `1` when a Test window scores strictly higher than a Train window and **half credit `0.5` for exact ties**. Quick verification: if a trivial classifier outputs a constant `0.5` on every row, standard ROC-AUC equals **`0.50`**—this tie-adjusted formula gives `0.50`, whereas omitting the $+\frac{1}{2}$ tie term wrongly yields `0.00`!)*
  * **Why a Naive i.i.d. Mann-Whitney Threshold (`0.5276`) Is NOT Valid Here:** Computing $\text{SE}_0 = \sqrt{\frac{n+m+1}{12nm}} = 0.0168$ and $0.50 + 1.6449(0.0168) = 0.5276$ assumes **(a) strictly independent i.i.d. rows** AND **(b) a fixed, non-learned scoring function**. Both assumptions are violated here: windows are clustered within `28` Train and `5` Test sessions, and $\hat{s}(\cdot)$ is a **fitted out-of-fold ML classifier** whose predictions across CV folds are statistically dependent! Therefore, treat $\widehat{\text{AUC}}$ strictly as an **engineering diagnostic effect size** (e.g., investigating features driving $\widehat{\text{AUC}} > 0.85$), or calibrate a valid $p$-value via **session-level permutation testing** (permuting the 33 file-level Train/Test labels across sessions).
* **Step 6 & 7 (Execution Rule):** Run both **`StratifiedKFold`** (detects individual test-user fingerprints) and **`GroupKFold(groups=source_file)`** (detects systematic Train-vs-Test pipeline bugs), then inspect `clf.feature_importances_` to investigate any column driving high adversarial separability!

---

### 4.2 Channel-Relabeling Invariance, Order Statistics (`srt_k`) & Eigenvalues (`eig_k`)

### 4.2.1 Visual Diagram 12: Complete `test_2` Channel-Profile, `srt_1` & `eig_0` Audit

![Honest Check on test_2: Channel Profile, Sorted Shares, and Eigenvalue #1](figures/exp1_feature_plots/fig_test2_rotation_and_eigenvalues.png)

#### Complete Panel-by-Panel Visual Guide for `fig_test2_rotation_and_eigenvalues.png`
* **Panel A (Top-Left — Median L1 Amplitude Shares Across `ch1..ch8`):**
  * **X-axis:** Electrode slot (`ch1` $\rightarrow$ `ch8`); **Y-axis:** Per-channel median L1 RMS amplitude share (`norm_ch_i`).
  * **Within-file vs. Across-file comparison on `test_2` (thick orange):** Compared to Train, `test_2` has a lower median share on `ch4` (`0.062` vs `0.102`) and `ch8` (`0.189` vs `0.204`), and higher median shares on `ch2` (`0.175` vs `0.113`) and `ch3` (`0.178` vs `0.103`). Within `test_2` itself, `ch8` (`0.189`) remains its largest channel.
  * **Comparing `test_3` & `test_5` vs. `Train`:** `test_3` (`0.227`) & `test_5` (`0.210`) have their largest median amplitude share on **`ch7`** (and lower `ch8` at `0.143`/`0.137`), whereas `Train` (`0.204`), `test_1` (`0.272`), and `test_4` (`0.234`) peak on **`ch8`**—matching why fixed `norm_ch7` has a `77.5x` `F_user / F_gesture` ratio!
* **Panel B (Top-Right — `srt_1` = 2nd Largest Channel Amplitude Share KDE):**
  * Erases `ch#` labels and sorts each window's 8 L1 shares descending (`srt_0 >= srt_1 >= ... >= srt_7`).
  * **How to read the vertical axis (`Density`, peaking above `40`):** The Y-axis is **probability density**, NOT probability! Probability equals **area under the curve over an interval** ($\int_a^b f(x)\,dx$). Because **`test_5`'s purple curve** is concentrated in a very narrow range (**IQR `0.148–0.159`**, width `0.011`), its density peak **must** climb above `40` so total area stays equal to `1.0`.
  * **Exact comparison for `test_5` vs. `Train`:** `test_5` is **both narrower AND centered somewhat lower** (`med = 0.155`, IQR `0.148–0.159`) than Train (`med = 0.168`, IQR `0.150–0.186`), producing a 43-percentage-point maximum ECDF gap (`KS = 0.43`).
  * **Exact comparison for `test_2` vs. `Train`:** `test_2` (`0.177 [0.167–0.190]`) overlaps Train (`0.168 [0.150–0.186]`) much more closely than on `norm_ch4` (`KS` drops from `0.61` to `0.24`, i.e., a 24-percentage-point max ECDF gap; `F_user / F_gesture = 1.56x`).
* **Panel C (Middle-Left — `eig_0` = Largest Eigenvalue of Post-CAR $8\times 8$ Correlation Matrix, `0%` IMU):**
  * Built solely from unit-RMS `ch1..ch8` EMG (`0%` IMU). Because the 8 eigenvalues of an $8\times 8$ correlation matrix sum to `8.0`, **`eig_0 = 6.09` means the first principal component accounts for $6.09 / 8 \approx 76\%$ of the standardized variance** in a window with that value!
  * **What Panel C shows:** Even though `Pooled KS = 0.070` looks small, individual test files split cleanly: `test_1` (`3.32`), `test_4` (`3.53`), `test_3` (`3.75`) sit below Train (`4.07`), while **`test_2` (`6.09`, `KS = 0.49`)** and **`test_5` (`5.92`, `KS = 0.42`)** sit far to the right!
* **Panel D (Middle-Right — `eig_0` Across 6 Gestures on Train):**
  * `rest` (`4.25`), `fist` (`4.30`), and `open` (`4.33`) overlap near `~4.3`, while `point` (`3.76`) & `thumb-up` (`3.63`) sit lower; `F_user = 173.3` vs `F_gesture = 12.1` (`14.3x`).
* **Table E & Table F (Bottom Row):** `CAR` lowered `test_3`'s median `eig_0` from **`6.45` $\rightarrow$ `3.75`**, whereas **`test_2` (`6.12 -> 6.09`)** and **`test_5` (`6.24 -> 5.92`)** barely changed. *(Scope caution: the plotted eigenvalue alone cannot uniquely identify the physical mechanism—any dominant zero-sum spatial mode, unequal channel coupling, or dipolar interference can yield a large $\lambda_1$ after `CAR`; §6.2 below illustrates the exact linear algebra in both 2 channels and 8 channels!)*

---

### 4.2.2 Linear Algebra Scope: Exact Invariance to Channel Relabeling & Why Large $\lambda_1$ Can Survive `CAR`

1. **Exact Mathematical Theorem (Channel Relabeling via Permutation Matrix $\mathbf{P} \in O(8)$):**
   If the **exact same 8 measured signals** are relabeled/permuted ($\mathbf{E}_B = \mathbf{E}_A \mathbf{P}^\top$ where $\mathbf{P}^\top \mathbf{P} = \mathbf{I}_8$):
   * **Sorted Shares (`srt_0..7`):** $\operatorname{sort}_{\downarrow}(\mathbf{P}\mathbf{p}) = \operatorname{sort}_{\downarrow}(\mathbf{p})$ is **100% invariant**.
   * **Correlation Eigenvalues (`eig_0..7`):**
     $$\mathbf{C}_B = \frac{1}{T}\mathbf{E}_B^\top \mathbf{E}_B = \mathbf{P}\mathbf{C}_A\mathbf{P}^{-1} \implies \det(\mathbf{C}_B - \lambda\mathbf{I}_8) = \det(\mathbf{C}_A - \lambda\mathbf{I}_8)$$
     *(Bracket Meaning: identical characteristic polynomial guarantees identical eigenvalues $\lambda_1 \ge \dots \ge \lambda_8$ whenever the same 8 signals are permuted!)*
   * **Physical Scope Warning:** Physically rotating or sliding an armband on a human forearm can change *which underlying muscle fibers and skin-contact impedances* each electrode measures—so the measured signals themselves change! Thus **"invariant to channel relabeling"** is the strictly accurate mathematical statement, and it acts as an *approximate* defense against physical band rotation.
2. **Sign-Invariance of $\lambda_1$ ($2 \times 2$ Correlation Matrix — Without `CAR`):**
   For any two unit-variance signals with correlation $\rho \in [-1, +1]$:
   $$\mathbf{C}_2 = \begin{bmatrix} 1 & \rho \\ \rho & 1 \end{bmatrix} \implies \lambda_1 = 1 + \lvert\rho\rvert, \qquad \lambda_2 = 1 - \lvert\rho\rvert$$
   Strong negative correlation ($\rho = -0.90$) produces the **exact same** $\lambda_1 = 1 + \lvert -0.90 \rvert = \mathbf{1.90}$ as strong positive correlation ($\rho = +0.90$). *(Important 2-channel trap to avoid: do **not** mix this with applying `CAR` to only 2 channels! Subtracting the 2-channel mean $\bar{x} = \frac{x_1+x_2}{2}$ always produces $d = (x_1 - x_2)/2$ and $-d$ ($x_2^{\text{CAR}} = -x_1^{\text{CAR}}$). **Provided the post-CAR signals have positive variance** (i.e., $d$ varies over time), that forces post-CAR $\rho \equiv -1.0$, $\lambda_1 \equiv 2$, and $\lambda_2 \equiv 0$; if the two inputs are identical ($x_1 = x_2$ at every tick), both post-CAR outputs are identically zero and Pearson correlation is undefined!)*
3. **Why Large $\lambda_1$ Survives `CAR` on Our $8$-Channel Armband ($\mathbb{R}^8$):**
   In $\mathbb{R}^8$, `CAR` is the rank-$7$ orthogonal projection $\mathbf{P}_{\text{CAR}} = \mathbf{I}_8 - \frac{1}{8}\mathbf{1}_8\mathbf{1}_8^\top$ onto $\operatorname{span}\{\mathbf{1}_8\}^\perp$ (forcing $\lambda_8 = 0$ on the post-CAR covariance and correlation matrices whenever all channel variances are positive). While `CAR` annihilates uniform common modes $h(t)\mathbf{1}_8$, **any zero-sum spatial mode $\mathbf{d} \in \mathbb{R}^8$ satisfying $\mathbf{d}^\top \mathbf{1}_8 = 0$** passes through `CAR` **100% untouched** ($\mathbf{P}_{\text{CAR}}\mathbf{d} = \mathbf{d}$)!
   * **Concrete $8$-Channel Example:** Suppose $\mathbf{r}_t = s(t)\mathbf{d} + \boldsymbol{\eta}_t$ where $\mathbf{d} = [+1,+1,+1,+1,-1,-1,-1,-1]^\top$ (opposite halves of the band moving in anti-phase, $\mathbf{d}^\top \mathbf{1}_8 = 0$) with signal variance $\sigma_s^2 = 2.4$ plus independent per-channel noise variance $\sigma_\eta^2 = 1.0$. Because $\mathbf{P}_{\text{CAR}}\mathbf{d} = \mathbf{d}$, the post-CAR correlation matrix has largest eigenvalue:
     $$\lambda_1 = \frac{8\sigma_s^2 + \sigma_\eta^2}{\sigma_s^2 + \frac{7}{8}\sigma_\eta^2} = \frac{8(2.4) + 1.0}{2.4 + 0.875} = \frac{20.2}{3.275} \approx \mathbf{6.17} \quad (\text{and } \lambda_1 = 8 \text{ when } \sigma_\eta^2 = 0!)$$
   * *(Scope reminder: this demonstrates **one** mathematical structure that survives `CAR` in $\mathbb{R}^8$—the scalar number `eig_0 = 6.09` on `test_2` alone cannot uniquely identify which physical mechanism caused it!)*

---

### 4.2.3 Conversation Q&A — MLOps Drift & Operational Meaning of `KS`

> [!question] Q5: How does `KS` compare to MLOps production drift monitoring, and did we run `KS` on 1 feature or all features?
> **Answer:**
> * **1 Feature at a Time:** Every `KS` value (`ks_2samp`) compares **1 single column** (`Train` vs `Test`). For all columns jointly, we use **Adversarial Validation `AUC`** (Test 6 in Section 5.6).
> * **Exact Meaning of a `KS` Number:** A one-feature `KS` distance $D_{\text{KS}}$ is the maximum vertical gap between two ECDFs—for example, **$D = 0.24$** means there exists a feature threshold $x^*$ where the fraction of Train windows $\le x^*$ and the fraction of `test_2` windows $\le x^*$ differ by **24 percentage points**.
> * **Same Test as MLOps:** Evidently AI, NannyML, Arize, Fiddler, and WhyLogs run `ks_2samp(reference_col, live_batch_col)` on unlabeled production traffic, checking **per-segment / per-user** so opposite shifts don't cancel out (like `eig_0`'s `Pooled KS = 0.070` vs `test_2 = 0.49`). Any cutoff label (`< 0.10`, `0.24`, `> 0.40`) is an **application-specific engineering judgment**, not a universal statistical law!

---

### 4.3 Visual Diagram 13: Complete Exp 1 Forensic Audit (`CV = 0.4560` $\rightarrow$ `LB = 0.37968`)

![Fig 10: Exp 1 Model Forensic Diagnostics Across CV and Test](figures/exp1_feature_plots/fig10_exp1_model_diagnostics_cv_vs_test.png)

#### Complete Panel-by-Panel Visual Guide for `fig10_exp1_model_diagnostics_cv_vs_test.png`
* **Panel A (Top-Left — LightGBM Split Gain by Feature Group):**
  * **Blue Winners:** `Pairwise Log-Ratios (28)` = **`33.0%`** (#1!) and `Scale-Invariant EMG (40)` = **`27.0%`** (#2!).
  * **Red Culprits (`19.9%` combined poison!):** `Raw Scale EMG (16)` grabbed **`14.0%` split gain** (memorizing user skin gain!) and `Stage-1 Ridge OOF (10)` grabbed **`5.9%`** (corrupted by outlier explosions from `Fig 09`!).
* **Panel B (Top-Right — Per-Session OOF Macro F1 `S1..S28`):**
  * Held-out OOF performance varies widely across sessions: `S3` (`0.78`), `S20` (`0.80`), and `S21` (`0.76`) scored near `0.80`, **while several sessions scored poorly across multiple different folds**—specifically `S5` (`0.24`, Fold 2), `S9` (`0.14`) & `S11` (`0.14`, Fold 3), **all four Fold 4 sessions (`S13 = 0.09`, `S14 = 0.23`, `S15 = 0.20`, `S16 = 0.14`, giving `Fold 4 = 0.1798`)**, and `S22` (`0.08`) & `S23` (`0.22`, Fold 6).
  * **Scope note on Public LB (`0.3797`):** The dotted purple line plots the separate `Public LB = 0.3797` alongside `Global OOF CV = 0.4560` purely as a visual benchmark; **Panel B (evaluated on the 28 training sessions) cannot establish why the separate unseen test set scored `0.3797`**, though it shows that Exp 1's Macro F1 varies dramatically from one held-out session to another!
* **Panel C (Bottom-Left — Normalized OOF Confusion Matrix, Known Labels!):**
  * Because Validation has **known ground-truth labels**, Panel C lets you count actual mistakes: **`39%` of actual `pinch` windows**, **`28%` of actual `thumb-up`**, and **`22%` of actual `point`** were mispredicted as `rest`!
* **Panel D (Bottom-Right — Predicted Class Share in Test Files, Predictions Only!):**
  * **Crucial Distinction vs. Panel C:** Test has **no ground-truth labels**, so Panel D shows **predictions only**—you cannot count exact errors here! The grey bar on `test_2` means **`77.6%` (`45 / 58`) of `test_2`'s windows were *predicted* as `rest`** (and `50.3%` overall across `test_1..5`).
  * **How to read the dashed `16.7%` line on stacked bars:** That horizontal reference line can be compared directly **only against the bottom grey (`rest`) segment**! For the upper colored classes (`fist`, `open`, `point`, `pinch`, `thumb-up`), compare each colored segment's **vertical thickness**, not its top coordinate!

---

---

## 5. Signal Processing (DSP), Worked Example & Feature Engineering

### 5.1 Hardware Physics, Inner-Product Projections, Parseval's Area Proof & Worked Example

### 5.1.1 Visual Diagram 6: Complete 6-Panel Raw vs. Cleaned Signal Audit (`Fig 01`)

![Fig 01: Raw Signal vs Preprocessing Pipeline and Fresh IMU Packets](figures/exp1_feature_plots/fig01_raw_vs_cleaned_emg_imu.png)

#### Complete Panel-by-Panel Visual Guide for `fig01_raw_vs_cleaned_emg_imu.png`
* **Panel A1 (`FIST`, `train_1 ch4` Before High-Pass):**
  * **Grey diagonal line (`Mean-Centered Only`, `RMS = 1181.6`):** Even *after* subtracting the `+203,811` DC mean, skin-electrode capacitance charges steadily from **`-2,000` to `+2,000`** over `1.4s`, completely burying muscle activity!
  * **Blue flat wave (`Linear Detrended`, `RMS = 104.1`):** Subtracting the best-fit straight line $\hat{a} + \hat{b}t$ cuts false RMS by **`11.4x`** (`99.2%` of raw variance was just a ramp!).
* **Panel A2 (`REST`, `train_1 ch4` Before High-Pass):** Same linear drift (`-2,100` to `+1,900`, `RMS = 1174.8` $\rightarrow$ `175.8` after detrending) happens even when the hand is relaxed!
* **Panel B1 (`FIST`, High-Pass-Filtered `ch4 > 20 Hz`, `RMS = 90.1`) vs. Panel B2 (`REST`, High-Pass-Filtered `ch4 > 20 Hz`, `RMS = 88.0`):**
  * **Important Scope Note:** These traces show **high-pass-filtered channel 4** (`> 20 Hz`)—NOT isolated motor-unit bursts! A `20 Hz` high-pass filter still passes the prominent `~46 Hz` oscillation, which is why the relaxed `REST` trace (`B2`, `RMS = 88.0`) oscillates almost as strongly as `FIST` (`B1`, `RMS = 90.1`). The time trace alone cannot separate which peaks came from motor units vs. periodic interference.
* **Panel C1 (`Welch PSD`, Log Y-Axis):**
  * Left of the dotted `20 Hz` line, the grey curve shoots above `10^5` (low-frequency ramp drift), while the red high-passed curve plunges to `10^-3`. Notice the sharp red narrowband peak remaining near `~46 Hz`—this strong periodic component was **not** removed by Exp 1's `20 Hz` high-pass filter! *(Attributing its physical cause to `50 Hz` mains hum scaled by `228/250` is a **working domain hypothesis** rather than something the PSD proves on its own—see §3.2 below.)*
* **Panel C2 (`IMU Gyro gx Zoom 0.00s–0.30s`):**
  * **Grey staircase (`All Rows`):** Flat horizontal steps (`59.4%` of rows have `imu_new == 0` where hardware repeats the old number `|diff| == 0`!). Taking derivatives on the grey line creates fake `0` spikes.
  * **Blue dots (`Filtered imu_new == 1`, `~92.89 Hz`):** Only genuine fresh IMU packets. Notice micro-bursts (`0.07s`, `0.25s`) due to USB packet batching—which is why Exp 2 resamples blue dots onto a **uniform `100 Hz` (`10 ms`) clock** via `np.interp`!

---

### 5.1.2 Visual Diagrams 7 & 8: Annotated 4-Zone PSD & Linear vs. Log Area Proof (`86.8%`!)

![Annotated Welch PSD With 4 Shaded Frequency Zones](figures/exp1_feature_plots/fig01_c1_psd_annotated.png)

![Log Axis Illusion vs True Linear Area Under PSD Curve](figures/exp1_feature_plots/fig01_c1_area_comparison.png)

#### Complete Visual Reading Guide for Both PSD Proof Charts
1. **`fig01_c1_psd_annotated.png` (The 4 Frequency Bands & 3 Curves on `train_1, ch4, FIST`):**
   * **Band 1 (`0–20 Hz`, Grey):** Low-frequency drift peak (`~227,033`) drops to the `10^-3` floor after `Detrend + 20 Hz HP`.
   * **Band 3 (`42–57 Hz`, Amber):** Sharp narrowband peak near **`45.6 Hz`** (`Power ≈ 3,081`), strongly supporting the presence of a dominant **periodic component** in this band. Adding Exp 2's **`43–57 Hz` Bandstop Notch (dashed green curve)** removes that band, dropping this window's `RMS` from **`90.1` $\rightarrow$ `28.4`**.
   * **Bands 2A (`20–42 Hz`) & 2B (`57–114 Hz`, Green):** Red and dashed-green curves overlap identically outside the notch band, preserving the rest of the `20–114 Hz` spectrum.
   * *(Scope caution: the spectrum proves a strong periodic component near `45.6 Hz` for this window; attributing its exact physical origin to `50 Hz` wall-socket AC interference scaled by $228/250$, or calling the remaining bands "pure slow- and fast-twitch muscle activity," is a **working domain hypothesis** that requires hardware/experimental evidence beyond the PSD alone!)*
2. **`fig01_c1_area_comparison.png` (Why `86.8%` Looked Like `~30%` on a Log Plot):**
   * **Panel A (Log Y-Axis — Visual Illusion):** Equal vertical inches represent `10 -> 100 -> 1,000` (`10x` jumps), so shaded regions on a log plot distort visual area proportions.
   * **Panel B (Linear Y-Axis — Band-Power Integration):** Integrating the **linear** Welch PSD over frequency for this illustrated window shows **`7,079.4 / 8,155.4 = 86.8%`** of estimated `20–114 Hz` band power lies inside `42–57 Hz` (`90.1%` removed by the 4th-order notch including filter skirts: $\frac{90.1^2 - 28.4^2}{90.1^2} = 90.1\%$), while the remaining bands (`20–42` and `57–114 Hz`) account for **`1,075.9 = 13.2%`**.

---

### 5.1.3 Hilbert / Linear Inner-Product Space Proof of Detrending & CAR

Equip $\mathbb{R}^T$ with the scaled inner product $\langle \mathbf{u}, \mathbf{v} \rangle = \frac{1}{T}\sum_{t=0}^{T-1} u(t)v(t)$, whose norm is $\lVert \mathbf{u} \rVert_{\text{RMS}} = \sqrt{\langle \mathbf{u}, \mathbf{u} \rangle} = \text{RMS}(\mathbf{u})$:

* **Linear Detrending = Orthogonal Projection onto $\operatorname{span}\{\mathbf{1}, \mathbf{t}\}^\perp$:**
  $$\mathbf{x}_c^{(1)} = \left(\mathbf{I}_T - \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1}\mathbf{A}^\top\right)\mathbf{x}_c, \qquad \mathbf{A} = [\mathbf{1}, \mathbf{t}] \in \mathbb{R}^{T \times 2}$$
  *(Bracket Meaning: $\mathbf{1}$ = all-ones DC vector; $\mathbf{t} = [0,\dots,T-1]^\top$ = ramp vector; $\langle \mathbf{x}_c^{(1)}, \mathbf{1}\rangle = 0$ and $\langle \mathbf{x}_c^{(1)}, \mathbf{t}\rangle = 0$ guarantee zero DC mean and zero linear slope!)*
* **Spatial CAR = Orthogonal Projection onto $\operatorname{span}\{\mathbf{1}_8\}^\perp$ in $\mathbb{R}^8$:**
  $$\mathbf{r}_t^{\text{CAR}} = \left(\mathbf{I}_8 - \frac{1}{8}\mathbf{1}_8\mathbf{1}_8^\top\right)\mathbf{r}_t$$
  *(Bracket Meaning: $\mathbf{r}_t \in \mathbb{R}^8$ = 8 channel readings at tick $t$; $\mathbf{P}_{\text{CAR}}^2 = \mathbf{P}_{\text{CAR}}$, $\mathbf{P}_{\text{CAR}}^\top = \mathbf{P}_{\text{CAR}}$, and any uniform common-mode component $h(t)\mathbf{1}_8$ maps strictly to $\mathbf{0}$!)*

> [!question] Q4: Does resampling `92.89 Hz` IMU (`imu_new == 1`) onto a `100 Hz` grid misalign IMU with `228.7 Hz` EMG?
> **Answer:** Interpolation places the IMU readings onto a regular `10 ms` time grid $t_k = 0.01k\text{s}$ ($k = 0..140$) using the recorded timestamps `t`:
> * **If the original EMG and IMU timestamps are already synchronized**, evaluating both streams on the shared `t` axis **preserves** that time reference (`t = 0.70s` remains the midpoint of both streams while giving constant $\Delta t = 0.01\text{s}$ for jerk and 1D-CNNs).
> * **Important limitation:** If one sensor already has a built-in hardware latency or clock lag relative to the other, **interpolation alone cannot detect or remove that offset**!

---

### 5.1.4 FFT Band Energy Log-Ratios — Meaning, Why $\log$ Is Mandatory, & When to Avoid Them

After running a real FFT (`np.fft.rfft`) on a `1.4s` window (`~320` rows at `~228 Hz`, Nyquist $f_{\text{Nyq}} = 114\text{ Hz}$), the spectral power at bin $f_k$ is $P(f_k) = \lvert \operatorname{FFT}(f_k) \rvert^2$. Summing power over non-overlapping passband intervals defines the **band energies**:

$$P_{a\text{–}b} = \sum_{a \le f_k < b} P(f_k), \qquad \text{Band Log-Ratio} = \log\!\left(\frac{P_{a\text{–}b} + \epsilon}{P_{c\text{–}d} + \epsilon}\right)$$

*(Bracket Meaning: $P_{20\text{–}42}$ = total FFT power between `20 Hz` and `42 Hz` [above the `20 Hz` HP filter and below the `43–57 Hz` notch]; $P_{57\text{–}90}$ = mid active sEMG power above the notch; $P_{90\text{–}114}$ = upper sEMG power up to Nyquist; `42–57 Hz` is skipped because the notch filter attenuated it; $\epsilon = 10^{-12}$ guards against division by zero. Under uniform user gain $\alpha > 0$, both bands scale by $\alpha^2$, so $\alpha^2$ cancels identically in the ratio!)*

> [!question] Q4B: Why do we apply $\log$ to band energy ratios (what breaks without $\log$?), and should we ALWAYS use them in FFT / signal-processing tasks?
> **Answer:**
> 1. **Why $\log$ is essential (and what breaks without it):**
>    * **Severe asymmetry without $\log$:** If Band A is `10×` stronger than Band B, the raw ratio is **`10.0`** (`+9` from `1`); if Band B is `10×` stronger than Band A, the raw ratio is **`0.1`** (`-0.9` from `1`). Half the spectral tilt is crushed into `(0, 1)` while the other half stretches to `(1, +\infty)`. With $\log$, $\log(10) = \mathbf{+2.30}$ and $\log(0.1) = \mathbf{-2.30}$ — **perfectly symmetric around `0`** (proportional to **decibels**, $10\log_{10}(P_1/P_2)$).
>    * **Outlier blowups without $\log$:** On a quiet window where $P_{20\text{–}42} = 100$ and $P_{90\text{–}114} = 0.001$, the raw ratio explodes to **`100,000`**, wrecking linear models, neural nets, `StandardScaler`, and even histogram GBDT bin edges (`max_bin=255` in LightGBM/XGBoost). With $\log$, $\log(100,000) = \mathbf{11.5}$ stays smooth and well-binned!
> 2. **When to USE band energy log-ratios:**
>    * Whenever **broad spectral tilt** separates classes **and** overall amplitude varies across users/sensors/conditions (e.g., EMG gestures/fatigue, EEG `delta/theta/alpha/beta/gamma` ratios, conveyor bearing grinding $\log(P_{\text{high}}/P_{\text{low}})$, audio spectral tilt).
> 3. **4 Cases Where to AVOID band energy ratios:**
>    * **Absolute amplitude *is* the signal** (e.g., silence vs. alarm, earthquake magnitude, calibrated impact force): dividing bands throws away total energy!
>    * **Denominator band is pure electronics noise floor ($\text{SNR} \approx 0$):** If the upper band holds only constant sensor noise, $P_{\text{low}} / P_{\text{noise}}$ accidentally turns back into a raw loudness/SNR proxy instead of true spectral shape!
>    * **Exact narrowband frequency matters** (e.g., RPM tracking, musical pitch, Doppler shift, or exact bearing fault frequency `BPFO`): wide bands blur away exact peak frequencies (use **envelope spectrum** or **STFT peak tracking** instead).
>    * **Ultra-short spikes (`< 20 ms`) inside a long window:** Whole-window FFT smears brief impacts across the entire window — use **STFT spectrograms, wavelets, or time-domain crest/kurtosis** instead.

---

---

---

### 5.1.5 Complete Step-by-Step Numerical Worked Example: Person A (`1×`) vs. Person B (`10×` + Offset + Ramp + `50 Hz` Hum)

*(Merged from `EMG_Preprocessing_Worked_Example.md` — trace one `1.4s` window simplified to $N = 5$ ticks $t \in \{0,1,2,3,4\}$ across `ch1` and `ch4` using exact real-data magnitudes from `train_1..28` & `test_1..5`:)*

* **Setup (Raw Window $\mathbf{X} \in \mathbb{R}^{5 \times 8}$):**
  * **Person A (`1×` dry skin):** `ch1` $= [+10, -20, +30, -10, +20]$, `ch4` $= [+20, -40, +60, -20, +40]$.
  * **Person B (`10×` sweaty gain + `+200,000` static DC + `+1,000·t` capacitive ramp + `±500` shared `50 Hz` hum):** `ch1` $= [200600, 200300, 202800, 202400, 204700]$, `ch4` $= [200700, 200100, 203100, 202300, 204900]$.
* **Step 1 — Linear Detrending ($x_c^{(1)}(t) = x_c(t) - (\hat{a}_c + \hat{b}_c t)$):**
  * Subtracting $\hat{a}_1 + \hat{b}_1 t = 200,160 + 1,000\,t$ removes both the `+200,000` DC offset and the `+4,000` diagonal ramp (`99.2%` of raw variance in `fig01`), leaving $x_1^{(1)} \approx [+600, -700, +800, -600, +700]$ (`10×` muscle + `±500` room hum).
* **Step 2 & Step 3 — Zero-Phase `20 Hz` HP + `43–57 Hz` Notch (`sosfiltfilt`):** Removes `< 20 Hz` curved skin wobble and the `45.6 Hz` periodic peak (`86.8%` of `> 20 Hz` PSD power) with zero phase lag relative to IMU.
* **Step 4 — Spatial Common Average Reference (`CAR`):** Subtracting the 8-channel mean at each tick $t$ cancels any remaining shared `±500` room hum equally hitting all 8 channels, leaving Person B at exact **`10×`** of Person A (`ch1` $= [+100,-200,+300,-100,+200]$, `ch4` $= [+200,-400,+600,-200,+400]$).
* **Step 5 — Per-Channel Summaries ($\text{RMS}_c$ & $\text{WL}_c$):**
  * Person A: $\text{RMS}_1 = \sqrt{1900/5} = \mathbf{19.49}$, $\text{RMS}_4 = \mathbf{38.99}$, $\text{WL}_1 = \mathbf{37.50}$, channel sum $S_A = 194.9$.
  * Person B: $\text{RMS}_1 = \mathbf{194.94}$, $\text{RMS}_4 = \mathbf{389.87}$, $\text{WL}_1 = \mathbf{375.00}$, channel sum $S_B = 1949.0$.
* **Step 6 — Ratio Normalization (Exact Cancellation of Uniform $\alpha_{\text{user}} = 10$):**
  1. `norm_ch1_l1` $= 19.49/194.9 = \mathbf{0.100}$ (A) vs $194.94/1949.0 = \mathbf{0.100}$ (B) — **identical!**
  2. `ch1_wl_over_rms` $= 37.50/19.49 = \mathbf{1.924}$ (A) vs $375.00/194.94 = \mathbf{1.924}$ (B) — **identical!**
  3. `ratio_ch1_ch4` $= \log(19.49/38.99) = \mathbf{-0.693}$ (A) vs $\log(194.94/389.87) = \mathbf{-0.693}$ (B) — **identical!**

### 5.2 Scale Quotient Invariance ($\Delta^7$), Lipschitz Log-Ratios & Collinearity Removal

### 5.2.1 Visual Diagram 9: `Fig 02 BEFORE Exp 2` (Self-Contained Plot + Embedded Numbers)

![Fig 02 BEFORE Exp 2: Raw Post-HP EMG With Embedded Numerical Proof](figures/exp1_feature_plots/fig02_before_with_numbers.png)

#### Complete Panel-by-Panel Visual Guide for `fig02_before_with_numbers.png`
* **Panel A (`ch1_rms` Across 28 Blue Train & 5 Red Test Files, Log Y-Axis):**
  * **What you see:** Massive vertical jumps across users (`train_9 med = 13.1` vs `train_16 med = 186.3` = **`14.2x` gap**!). `test_2` (`13.2 [12.2–15.0]`, #5 lowest) and `test_5` (`125.1 [114.7–131.1]`, #1 highest) have **zero box overlap**!
  * **Embedded Math Badge:** `ANOVA F_user = 373.9` vs `F_gesture = 7.3` (**`F_user / F_gesture = 50.9x`**—a ratio of two separate one-way $F$-statistics with different denominators and degrees of freedom, not a direct variance ratio, showing raw `ch1_rms` separates sessions far more sharply than gestures!).
* **Panel B (`ch1_wl` Waveform Length Across 33 Files, Log Y-Axis):**
  * **What you see:** Visual mirror twin of Panel A across every single box!
  * **Embedded Math Badge:** `Pearson r(ch1_rms, ch1_wl) = 0.9879`, `Spearman rho = 0.9851` (`98.8%` redundant because both share $\alpha_{\text{user}}$!).
* **Panel C (`ch4_rms` Grouped by the 6 Gestures on `2,015` Pooled Train Windows):**
  * **What you see (Reading Boxplot Overlaps Correctly):** Distinguish two different intervals across the six printed IQR boxes (`rest [25–66]`, `fist [34–99]`, `open [33–69]`, `point [24–71]`, `pinch [26–60]`, `thumb-up [25–67]`): the **outermost box edges** span **`[24..99]`**, while the **interval shared by all six boxes** is $[\max Q_{25},\, \min Q_{75}] = \mathbf{[34..60]}$—confirming substantial middle-50% overlap! Meanwhile, `open`'s **5th percentile** (`p5 = 23.2`) sits above `rest`'s (`p5 = 15.6`) *(note: `p5` is a 5th percentile, NOT a minimum/floor—5% of windows still fall below it!)*.
  * **Exact F-Statistic Ratio (`18.2x`):** `F_user = 230.2` vs `F_gesture = 12.7` gives `F_user / F_gesture = 18.2x`. *(Precision note: dividing two ANOVA $F$-statistics gives a **ratio of $F$-statistics**, NOT a direct ratio of variances!)*
* **Panel D (`log1p(ch4_rms)` KDE Density Curves — Train vs. `test_1..5`):**
  * **What you see:** Train is a wide flat hill (`2.0..6.0`), while each test person sits in a separate narrow spike (`test_3 = 29.7` bimodal two humps vs `test_2 = 59.6` razor-thin spike `IQR 56.3–62.7` vs `test_5 = 124.5` far right). Notice **`test_2` flipped from #5 lowest on `ch1` to #2 highest on `ch4`**!
* **Table E & Table F (Bottom Row):** Directly links visual outliers (`Fold 4: S13–16` and `test_2`) to Exp 1 failure (**`Fold 4 F1 = 0.180`**, **`test_2` predicted `77.6%` [`45/58`] `rest`** vs Train's `30.5%`, **`LB = 0.3797`**!).

---

### 5.2.2 Visual Diagram 10: `Fig 02 AFTER Exp 2` (Notch + CAR + Window-Ratio Scaling)

![Fig 02 AFTER Exp 2: Cleaned Window-Ratio EMG With Embedded Numerical Proof](figures/exp1_feature_plots/fig02_after_with_numbers.png)

#### Complete Panel-by-Panel Visual Guide for `fig02_after_with_numbers.png`
* **Panel A (`norm_ch1_rms` = L1 Amplitude Share, Normal LINEAR Y-Axis!):**
  * **Exact distinction (Medians vs. IQRs vs. Full Range):** All **33 file medians** compressed from **`14.2x` $\rightarrow$ `2.57x`** (`0.056` to `0.145`), **while individual window whiskers visibly extend below `0.05` and above `0.25`** (never confuse a range of medians with a range of observations!). Comparing against **Train's IQR `[0.085–0.128]`** (`median = 0.106`), **`test_2`'s IQR `[0.085–0.111]` sits inside Train's middle 50%**, whereas **`test_5`'s IQR `[0.137–0.155]` (`median = 0.145`) is disjoint and sits completely ABOVE Train's middle 50%** (even though full-range whiskers still overlap). `F_user` dropped **`373.9` $\rightarrow$ `36.4`** (`F_u / F_g = 0.71x`).
* **Panel B (`ch1_wl / ch1_rms`, Normal LINEAR Y-Axis!):**
  * **What changed:** Dividing `WL` by `RMS` canceled $\alpha_{\text{user}}$—all 33 file medians sit inside `[0.79 .. 1.29]` and linear Pearson correlation with `norm_ch1_rms` dropped from **`0.9879` $\rightarrow$ `-0.0762`** ($r^2 = 0.0058$, meaning only `0.58%` shared linear variance—nearly linearly uncorrelated!).
* **Panel C (`norm_ch4_rms` L1 Amplitude Share by Gesture):** `F_user / F_gesture` ratio improved **`18.2x` $\rightarrow$ `5.1x`** (`F_gesture = 19.1`, `F_user = 97.1`; `fist` median `0.120 [0.094–0.161]`).
* **Panel D (`norm_ch4_rms` KDEs — Key Study Lesson on Pooling!):**
  * **Pooled `KS` fell from `0.132` $\rightarrow$ `0.098`, YET the orange `test_2` curve visibly remains shifted far left (`med = 0.062`, `KS = 0.61`!)**—a textbook demonstration of **how pooling all test files together can hide a severe session-specific shift**!
  * *(Study drill: cover the title, look at the orange curve, then read `KS = 0.61` in the legend—you can see the per-session shift directly from the data!)*
* **Table E & Table F (Bottom Row):** Removing the `42–57 Hz` band dropped its median share from `78.3%` $\rightarrow$ `0.65%` remaining and widened within-session 8-channel IQR spread on `test_2` (`8.7% -> 26.8%`, `3.1x`), `train_16` (`5.4% -> 40.1%`, `7.4x`), and `test_5` (`8.6% -> 79.9%`, `9.3x`)!

---

### 5.2.3 Visual Diagram 11: 28 Pairwise Log-Ratios (`Fig 05` — Exp 1's #1 Feature Group at `33%` Gain!)

![Fig 05: 28 Pairwise EMG Log-Ratios and Top Kruskal-Wallis Electrode Pairs](figures/exp1_feature_plots/fig05_group4_pairwise_log_ratios.png)

#### Complete Visual Reading Guide for `fig05_group4_pairwise_log_ratios.png`
* **Top Row (Six $8 \times 8$ Gesture Balance Heatmaps):** Cell $(i, j)$ shows mean $\log(\text{RMS}_i / \text{RMS}_j)$ (`Red > 0` means `ch_i` louder than `ch_j`; `Blue < 0` means `ch_i` quieter; diagonal $= 0$). Notice how `FIST` turns the `ch8` bottom row deep crimson (`+0.7`) vs `OPEN` and `THUMB-UP`!
* **Bottom-Left (Top 12 Pairs Ranked by Pooled Kruskal-Wallis $H$):** `ratio_ch7_ch8` (`H = 66.6`) and `ratio_ch1_ch6` (`H = 59.7`) rank highest in **feature-rank differences across the 6 gesture groups in the pooled `2,015` windows**. *(Scope note: a large pooled Kruskal-Wallis $H$ ranks overall pooled group differences—it does **not** by itself verify whether the exact same gesture ordering holds consistently within every individual user!)*

---

### 5.2.4 Equivalence Classes on $\Delta^7$, Lipschitz Log-Ratios & Collinearity Math

1. **Simplex Projection (`norm_ch_c` = L1 RMS Amplitude Share, NOT Power Share):**
   Let $S = \sum_{k=1}^{8}\text{RMS}_k$. Distinguish the **exact mathematical normalization** (defined for non-zero windows $S > 0$) from the **numerical code guard** (`+ 10^{-9}`):
   * **Exact Mathematical Definition ($S > 0$):** Under scaling $\mathbf{r}_B = \alpha \mathbf{r}_A$ ($\alpha > 0$), each channel share is a scalar in $[0, 1]$, and the **8-channel vector** lies on the 7-simplex $\Delta^7$:
     $$\text{share}_c^{(L_1)} = \frac{\text{RMS}_c}{S} \in [0, 1], \qquad \mathbf{p}^{(L_1)} = \left(\text{share}_1^{(L_1)}, \dots, \text{share}_8^{(L_1)}\right) \in \Delta^7, \qquad \sum_{c=1}^{8}\text{share}_c^{(L_1)} = 1 \quad (\alpha \text{ cancels identically!})$$
   * **Numerical Code Guard (`S + 1e-9`):** In Python, we compute:
     $$\text{norm\_ch}_c^{(L_1)} = \frac{\text{RMS}_c}{S + 10^{-9}} \implies \sum_{c=1}^{8}\text{norm\_ch}_c^{(L_1)} = \frac{S}{S + 10^{-9}}$$
     *(Edge-case & precision notes: (a) On normal EMG windows where $S \gg 10^{-9}$, $\frac{S}{S + 10^{-9}} \approx 1$ and $\alpha$ cancels to floating-point precision; **on an all-zero/silent window ($S = 0$)**, the code outputs `0` on every channel so the sum is **`0`**, NOT `1`, and the vector lies at the origin rather than on $\Delta^7$! (b) A **power/energy share** uses squared RMS, $\frac{\text{RMS}_c^2}{\sum_{k=1}^8 \text{RMS}_k^2}$. (c) While the 8 L1 shares sum to `1` inside any single non-zero window, taking the median **separately per channel** across windows need **not** sum to `1`!)*
2. **Lipschitz-Bounded Skew-Symmetric Pairwise Log-Ratio:**
   $$\rho_{i,j} = \log\!\left(\frac{\text{RMS}_i + \epsilon}{\text{RMS}_j + \epsilon}\right) = -\rho_{j,i}, \qquad \left\lvert \frac{\partial \rho_{i,j}}{\partial \text{RMS}_i} \right\rvert = \frac{1}{\text{RMS}_i + \epsilon} \le \frac{1}{\epsilon}$$
   *(Bracket Meaning: $\epsilon = 10^{-6}$ caps the derivative at $1/\epsilon$ and prevents division-by-zero blowups. Adding the same $\epsilon$ to both channels preserves exact sign-reversal symmetry $\rho_{j,i} = -\rho_{i,j}$, **but changes the magnitude near zero**: for example, if $\text{RMS}_i = 2\epsilon$ and $\text{RMS}_j = \epsilon$, the raw ratio is $2$, yet the guarded log-ratio is $\log\!\big((2\epsilon+\epsilon)/(\epsilon+\epsilon)\big) = \log(3/2) \approx \mathbf{0.405}$. Thus $\pm\log(2) \approx \pm 0.693$ for $2\times$ and $0.5\times$ is a good approximation only when both amplitudes are large relative to $\epsilon$.)*
3. **Rule for High Correlation (`r > 0.95`) Before Dropping Columns:**
   * If $B = c \cdot A$ (pure linear scaling such as meters vs. centimeters, $B = 100A$; note that °F vs. °C is affine, $F = 1.8C + 32$, rather than pure scaling) $\rightarrow$ **drop $B$**.
   * If $A = \alpha_{\text{user}} M$ and $B = \alpha_{\text{user}} M \Omega$ (shared size/skin factor) $\rightarrow$ **compute $B / A = \Omega$ (`WL / RMS`) first**, *then* drop raw $A$ and $B$!

---

---

## 6. Modeling, Experiment Journey & Results (`Exp 1 -> Exp 8b` + Final Blends)

### 6.1 Master Scorecard: Locked 7-Fold CV vs. Public LB vs. Final Private LB

![Full Experiment Journey: Locked CV vs Public & Private LB and 28-Session Waterfall](figures/masterbook_figures/fig_journey_cv_public_private_lb.png)

| Exp ID | Architecture / Feature Upgrade | # Feats | Solo LGB | 28-Sess CV | Good-22 | Worst-6 | Fold 4 | Public LB | **Private LB** | MLflow / Kaggle Ref |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **exp1** | `20 Hz HP` + raw scale + `Ridge` Stage-1 + `LGB/XGB` | `114` | `0.4647` | `0.4560` | — | — | `0.1798` | `0.37968` | **`0.45847`** | `087f9b8e` / `58600850` |
| **exp2** | `Detrend+20Hz+43-57Hz Notch+CAR`, `LGB/CAT/XGB/1D-NN` | `191` | `0.5538` | `0.5640` | — | — | `0.3538` | `0.56877` | **`0.64856`** | `2cb265e0` / `59154116` |
| **exp3** | `+192` raw spectral/peak/crest/P2P cols | `383` | `0.5409` | `0.5575` | — | — | `0.3533` | *Not sub* | — | `b502ead5` *(Rejected)* |
| **exp4** | `Polars` + **1-Band Riem `SPD(8)` (36)** + `Block-PCA (10)` + `P2P (16)` | `261` | `0.5969` | `0.6131` | `0.7043` | `0.2445` | `0.4271` | `0.67862` | **`0.71378`** | `f99d2d9d` / `59195565` |
| **exp5** | 4-Band FB-Riem (`144`) + in-sample `MDM` (`28`) | `379` | `0.6009` | `0.6018` | — | — | `0.4112` | *Not sub* | — | `83786728` *(MDM Leak!)* |
| **exp6** | **Clean Unsupervised 4-Band FB-Riem (`144`, 0 MDM)** | `351` | `0.6053` | `0.6146` | `0.7099` | `0.2269` | `0.4162` | `0.65969` | **`0.74077`** | `a3524270` / `59198542` |
| **exp4+6** | **50/50 Meta-Ensemble of Exp 4 + Exp 6** | `261+351` | `0.6051` | `0.6227` | `0.7166` | `0.2445` | `0.4544` | **`0.69314`** | **`0.72471`** | `44832388` / `59199965` |
| **exp7** | **CMR + `100Hz` Notch + `±3.5 MAD` 4-Band FB-Riem (0 Stage-1)** | `343` | **`0.6330`** | **`0.6436`** | **`0.7288`** | **`0.3114`** | **`0.4586`** | `0.56661` | **`0.75718`** | `47ff7195` / `59244325` |
| **exp4_ms** | Exp 4 w/ 3× GBDT + 5× 1D-NN multi-seed | `261` | `0.5998` | `0.6090` | — | — | `0.4178` | *Not sub* | — | `4d5a59ee` *(Rejected)* |
| **exp8_dl** | **Solo 3-Seed `Aura2DSpectroSEDNet` (`8×32×48` STFT + IMU + LUPI)** | `2D STFT` | — | `0.5644` | `0.6441` | `0.2657` | `0.3889` | `0.56743` | **`0.55232`** | `59252075` *(Solo DL!)* |
| **exp4+6+8** | **35% Exp 4 + 35% Exp 6 + 30% Exp 8 DL** | Hybrid | — | `0.6359` | **`0.7303`** | `0.2671` | `0.4558` | `0.68633` | **`0.72203`** | `a85a265d` / `59252561` |
| **exp8b_dl** | **Solo 3-Seed `AuraTriModalNet` (`16ch STFT+PCEN + IMU + 199-d SPD(8) + LUPI`)** | Tri-Modal | — | **`0.6328`** | `0.7126` | **`0.3182`** | `0.4538` | `0.62339` | **`0.72557`** | `6ac56f76` / `59289826` |
| **exp7+8** | **75% Exp 7 (`CMR+MAD` GBDT) + 25% Exp 8 (`2D-STFT` DL)** | Hybrid | — | **`0.6615`** | **`0.7514`** | `0.3147` | **`0.4712`** | `0.59028` | **`0.75213`** | `Late sub` / `59289846` |
| **exp7+8b+8** | **65% Exp 7 + 20% Exp 8b Tri-Modal DL + 15% Exp 8 DL** | Hybrid | — | `0.6608` | `0.7493` | `0.3173` | `0.4427` | `0.60997` | **`0.75171`** | `Late sub` / `59289867` |
| **exp7+8b** | **70% Exp 7 (`CMR+MAD` GBDT) + 30% Exp 8b (`Tri-Modal` DL)** | Hybrid | — | `0.6540` | `0.7435` | `0.3024` | `0.4443` | `0.59580` | **`0.76828`** | `Late sub` / `59289885` (**#1!**) |

---

### 6.2 End-to-End Zero-Leakage ML Architecture Flowchart (`.drawio`)

![End-to-End Zero-Leakage ML Pipeline Evolution Flowchart](figures/masterbook_figures/diagram_ml_pipeline_evolution.png)

> *Editable Draw.io Source:* [ml_pipeline_evolution_flow.drawio](docs/diagrams/ml_pipeline_evolution_flow.drawio)

---

### 6.3 Why Riemannian `SPD(8)` Geometry Dominates — And Why `MDM` (`Exp 5`) Leaked

![Riemannian SPD(8) Manifold & Exp 2->7 Performance](figures/masterbook_figures/fig_riemannian_spd_manifold_visual.png)

1. **Why Trees Alone Struggle With Covariance Matrices:** An $8 \times 8$ covariance matrix $\mathbf{C}_i = \frac{1}{T}\mathbf{X}_i^\top \mathbf{X}_i$ lives on the **curved cone of Symmetric Positive-Definite matrices $\mathcal{P}_8$** (`SPD(8)`), not flat Euclidean space! After trace-normalizing ($\tilde{\mathbf{C}}_i = 8\,\mathbf{C}_i / \operatorname{tr}(\mathbf{C}_i) + 0.01\mathbf{I}_8$, 100% invariant to uniform gain $\alpha > 0$), each window is projected onto the flat **Euclidean Tangent Space** at the **unsupervised Log-Euclidean Fréchet Mean** $\bar{\mathbf{C}}$ (computed solely on the 24 training sessions with **zero class labels**):
   $$\mathbf{T}_i = \operatorname{upper}\!\left(\operatorname{logm}\!\left(\bar{\mathbf{C}}^{-1/2}\,\tilde{\mathbf{C}}_i\,\bar{\mathbf{C}}^{-1/2}\right)\right) \in \mathbb{R}^{36}$$
   *(Off-diagonals scaled by $\sqrt{2}$ so Euclidean distance in $\mathbb{R}^{36}$ matches the Riemannian Frobenius tangent norm!)*
2. **Impact:** In our pipeline progression, single-band `SPD(8)` Tangent Space (`Exp 4`) accounted for **`31.66%` of LightGBM tree split gain** *(a share of tree split gain, not a percentage F1 improvement)* alongside `Block-PCA` and `P2P` updates (`0.5640 -> 0.6131` CV, `0.64856 -> 0.71378` Private LB). Extending tangent features across 4 frequency bands (`Full`, `Low 20–42`, `Mid 57–90`, `High 90–111 Hz` = `144` cols) in **`Exp 6`** accounted for **`47.63%` of LightGBM tree split gain** (`0.74077` Private LB).
3. **Critical Leakage Post-Mortem (`Exp 5` In-Sample `MDM`):** When `Exp 5` added supervised Minimum-Distance-to-Mean (`MDM`) distances to 6 class centroids computed directly on the training fold `tr_in` using `y_train_aug`, **training rows saw zero self-distance to their own ground-truth class** while unseen validation rows saw noisy inter-session distances (`19.01%` fake LightGBM gain, `rest` recall jumped to `0.795`, Fold 5 crashed `-0.0885`!). Removing `MDM` in `Exp 6` + adding an `assert not any(c.startswith("mdm_"))` guard recovered `+0.0175` blend CV (`0.5971 -> 0.6146`) immediately!
4. **Why `Exp 4 Multi-Seed` (`0.6090`) Regressed vs 1-Seed (`0.6131`):** While 3-seed `LGB/CAT` gained `+0.0029/+0.0016` and 5-seed `1D-NN` jumped `+0.0300` (`0.4721`), averaging 5 neural seeds smoothed out decisive probability spikes that previously complemented trees in the `30/30/20/20` blend. Lesson: always keep CV as final arbiter!

---

---

### 6.4 Quick Chronological Checklist (Synced With `mlflow.db` & `experiments_log.csv`)

![Exp 2 End-to-End Training & Offline Inference Flow](figures/eda_plots/exp2_training_and_inference_flow.png)

![How 1.4s Windows Are Sliced Inside One 3.0s Guided Block](figures/eda_plots/overlapping_windows_visual.png)

- [x] **Exp 1 (`087f9b8e`):** `0.4560` CV | `0.37968` Public LB | `0.45847` Private LB (`Ref 58600850`).
- [x] **Exp 2 (`2cb265e0`):** `0.5640` CV | `0.56877` Public LB | `0.64856` Private LB (`Ref 59154116`, clean `CAR` + `191` scale-invariant cols).
- [x] **Exp 3 (`b502ead5`):** `0.5575` CV (`-0.0065` vs Exp 2) $\rightarrow$ **Rejected on CV** (`+120` raw peak cols diluted GBDTs).
- [x] **Exp 4 (`f99d2d9d`):** `0.6131` CV | `0.67862` Public LB | `0.71378` Private LB (`Ref 59195565`, Polars + 1-Band Riemannian `SPD(8)`).
- [x] **Exp 5 (`83786728`):** `0.6018` CV $\rightarrow$ **Rejected / Not Submitted** (caught in-sample `MDM` class-prototype leakage).
- [x] **Exp 6 (`a3524270`):** `0.6146` CV | `0.65969` Public LB | `0.74077` Private LB (`Ref 59198542`, clean 4-Band FB-Riem, zero MDM).
- [x] **Exp 4+6 Blend (`44832388`):** `0.6227` CV | **`0.69314` Best Public LB** | `0.72471` Private LB (`Ref 59199965`).
- [x] **Exp 7 (`47ff7195`):** `0.6436` CV | `0.56661` Public LB *(Public trap!)* | `0.75718` Solo-Pipeline #1 Private LB (`Ref 59244325`, `+0.2987` over Exp 1!).
- [x] **Exp 4 Multi-Seed (`4d5a59ee`):** `0.6090` CV $\rightarrow$ **Rejected on CV** (5-seed NN probability smoothing reduced blend decisiveness).
- [x] **Exp 8 Solo DL (`Aura2DSpectroSEDNet`):** `0.5644` CV (`+0.1223` vs Exp 4 1D-NN!) | `0.56743` Public LB | `0.55232` Private LB (`Ref 59252075`).
- [x] **Exp 4+6+8DL (`a85a265d`):** `0.6359` CV (`Good22 0.7303`, `Worst6 0.2671`) | `0.68633` Public LB | `0.72203` Private LB (`Ref 59252561`).
- [x] **Exp 8b Solo Tri-Modal DL (`6ac56f76`):** **`0.6328` Solo DL CV** (`+0.0684` vs Exp 8, **`Worst-6 = 0.3182` All-Time #1!**) | `0.62339` Public LB | **`0.72557` Solo DL Private LB** (`Ref 59289826`, `+0.1733` over Exp 8 — pure DL beat Exp 4, Exp 4+6, and Exp 4+6+8!).
- [x] **Exp 7 + Exp 8 (`75/25`) Late Blend:** **`0.6615` Best CV** (`Good22 0.7514`, `Fold4 0.4712`) | `0.59028` Public LB | `0.75213` Private LB (`Ref 59289846`).
- [x] **Exp 7 + Exp 8b + Exp 8 (`65/20/15`) Late Blend:** `0.6608` CV (`Worst6 0.3173`) | `0.60997` Public LB | `0.75171` Private LB (`Ref 59289867`).
- [x] **Exp 7 + Exp 8b (`70/30`) Late Blend:** `0.6540` CV (`Good22 0.7435`) | `0.59580` Public LB | **`0.76828` ALL-TIME #1 PRIVATE LB (`Ref 59289885`, `+0.0111` over Exp 7, `+0.3098` over Exp 1!)**.

---

---

## 7. Error Analysis, TreeSHAP Forensics & Safe Ablations

### 7.1 Exact LightGBM TreeSHAP Autopsy (`pred_contrib=True` on Exp 6)

![Exp 6 Exact LightGBM TreeSHAP Forensics Across Crash Sessions](figures/exp1_feature_plots/fig_treeshap_worst_sessions_audit.png)

Why did 6 specific sessions (`S5=0.085`, `S22=0.129`, `S13=0.176`, `S16=0.253`, `S11=0.258`, `S9=0.300`) experience single-class collapses under `CAR`? Running exact LightGBM TreeSHAP (`aura-exp6-treeshap-forensics`) revealed:

| Failure Cohort | Top TreeSHAP Culprits (Mean `+` Log-Odds Push to Wrong Class) | Root Diagnosis |
| :--- | :--- | :--- |
| **Fold 4 (`S13 & S16` $\rightarrow$ `REST`)** | `riem_high_1_1 (+0.238)`, `riem_mid_1_4 (+0.180)`, `pred_pinch (+0.144)`, `riem_mid_1_1 (+0.132)`, `ratio_ch5_ch8 (+0.129)` | **`ch1` covariance explosion** (6 of Top 8 culprits) + Stage-1 cascade |
| **`S5` (`Wrong` $\rightarrow$ `POINT`)** | `riem_full_1_8 (+0.579)`, `pred_middle_curl (+0.275)`, `riem_mid_7_8 (+0.227)`, `riem_mid_1_8 (+0.207)` | **`ch8` & `ch1-ch8` covariance shift** (`+1.303` log-odds total) |
| **`S22` (`Wrong` $\rightarrow$ `THUMB-UP`)** | `pred_middle_curl (+0.313)`, `ch7_wl_over_rms (+0.261)`, `norm_ch6_mav_l1 (+0.203)`, `pred_pinch (+0.192)` | Stage-1 optical cascade + `ch3/ch6/ch7` shift |
| **`test_2` (`Pred` $\rightarrow$ `REST`)** | `pred_pinky_curl (+0.402)`, **`gyro_mag_max (+0.287)`**, **`acc_mag_max (+0.218)`**, **`gyro_mag_crest (+0.148)`** | `test_2` held wrist steadier $\rightarrow$ IMU peak shortcuts + Stage-1 |

---

### 7.2 Physical Interference Audit + 11-Row Safe Ablation Matrix (`exp6_audit_and_safe_ablations.ipynb`)

![Exp 6 Safe Ablation Scorecard & 8x8 Inter-Channel Correlation Matrix](figures/exp1_feature_plots/fig_audit_ablations_exp6.png)

Rather than guessing, we built a strictly controlled 11-variant LightGBM ablation matrix guarded by **Good-22 F1** (never break healthy sessions!) and tested 4 physical hypotheses (`100 Hz` harmonic, dry-electrode impulse pops, ring adjacency / `±1` cyclic rotation, and Stage-1 stacking leakage):

| Variant | Pooled OOF | Good-22 *(Guardrail)* | Worst-6 | Fold 4 | F4 `point` | `S5` false `pt` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0:** Exp 6 Ref (Flat-OOF Stage-1) | `0.6095` | `0.7038` | `0.2291` | `0.4215` | `4/48` | `46` | Caught subtle outer-train optical leak |
| **B1:** **NO Optical Cols (`343`, Clean)** | **`0.6258`** | **`0.7207`** | `0.2495` | `0.4005` | `2/48` | `45` | **`+0.0163`** & **`-336` regressors!** |
| **B2:** Strictly Nested Inner-6-Fold Stage-1 | `0.6242` | `0.7160` | `0.2597` | `0.4413` | `5/48` | `43` | Proved nested Stage-1 helps F4 (`+0.041`), below B1 on Good-22 |
| **B7:** **B1 + DSPv2 (`100Hz + CMR + MAD3.5-Cov`)** | **`0.6348`** | **`0.7170`** | **`0.3109`** | **`0.4458`** | **`10/48`** | **`18`** | **🏆 BREAKTHROUGH (vs B1: `+0.0614` Worst-6, `S5` `45->18`, `-0.0037` Good-22; vs B0: `+0.0818` Worst-6 incl. removing optical cols)** |
| **B5a / B5b:** Correlation-Matrix Riem | `0.6250` / `0.6129` | `0.7204` / `0.7054` | — | — | — | — | Neutral/Hurt — **Rejected** |
| **B8:** Mild Physics / `rest`-Noise Aug | `0.6244` | `0.7121` (`-0.0086`) | `0.2561` | `0.4206` | `6/48` | `28` | Hurt Good-22 — **Rejected** |
| **B3 / B4 / B6a / B6b:** T8 / Prune / Env / SpecCon | `0.612–0.619` | `0.711–0.716` | — | — | — | — | All below B1 (`0.6258`) — **Rejected** |

* **Ring Adjacency & Cyclic Shift Falsification:** Circular neighbor correlation (`0.4227`) was actually *lower* than opposite electrodes (`0.4560`), and `±1` cyclic channel shifting crushed Good-22 (`0.7207 -> 0.2662`, `65%–79%` flips) without rescuing Crash-6 — ruling out blind rotation augmentation!

---

### 7.3 The Hidden Monster (`CMR` + `±3.5 MAD`) & The `Exp 7` (`0.75718` Private LB) "Trust Your CV" Case Study

![Dry-Electrode Impulse Pops: CAR vs CMR & ±3.5 MAD Winsorization](figures/masterbook_figures/fig_cmr_vs_car_mad_pop_physics.png)

1. **Physical Discovery (`Cell 4`):** Worst sessions and several test files exhibit elevated **dry-electrode impulse pops** (`Pop/MAD` Median & P90, plus Median Kurtosis — matching `fig_cmr_vs_car_mad_pop_physics.png` Panel C):
   * **`Good-22 (Val)`:** `Pop/MAD` Med = `6.90`, P90 = `13.71`, Kurt Med = `1.63`
   * **`S13 (Crash)`:** `Pop/MAD` Med = `17.57`, P90 = `38.58`, Kurt Med = `6.44` | **`S16 (Crash)`:** `Pop/MAD` Med = `10.61`, P90 = `13.42`, Kurt Med = `7.96` | **`S9 (Crash)`:** `Pop/MAD` Med = `11.99`, P90 = `21.58`, Kurt Med = `3.92`
   * **`test_2`:** `Pop/MAD` Med = `14.24`, P90 = `22.04`, Kurt Med = `4.67` | **`test_5`:** `Pop/MAD` Med = `9.34`, P90 = `12.67`, Kurt Med = `6.03` *(vs `test_1`: Med = `5.61`, P90 = `8.07`, Kurt Med = `0.73`)*
2. **Why Combined `100 Hz Notch + CMR + ±3.5 MAD` Worked (`B7` $\rightarrow$ `Exp 7`):**
   * **Common Median Reference (`CMR`):** Unlike mean (`CAR`), a single popping electrode does **not** shift the 8-channel median, leaving the 7 healthy channels clean.
   * **`±3.5 MAD` Winsorized Covariance:** Sample covariance ($\mathbf{X}^\top\mathbf{X}$) squares voltage, turning a `20×` spike into a `400×` distortion! Clamping per-channel outliers to $\text{med}_c \pm 3.5\,\text{MAD}_c$ *before* trace-normalized covariance is **100% uniform-scale-invariant** (`10× test = 2.12e-07`!) and keeps `SPD(8)` clean. *(Note: `B7` changed the `100 Hz` notch, `CMR`, and `±3.5 MAD` covariance clipping together. **Against `B1`, `B7` lifted Worst-6 F1 by `0.0614`, reduced `S5` false `point` predictions from `45` to `18`, and lowered Good-22 F1 by `0.0037`** — preserving both the improvement and its small trade-off.)*
3. **The Classic "Trust Your CV" Lesson — With an Important Blend-Ordering Nuance:**
   * In `Exp 7`, `LGB(×3) = 0.6330`, `CAT-GPU(×3) = 0.6184`, `XGB-GPU(×3) = 0.6238`, `1D-NN(×2) = 0.4840`, and **`Blend4 = 0.6436` CV** (**winning `20 / 28` sessions**, lifting Fold 4 `point` recall `2.5×`!).
   * On Kaggle's aggregate scores (`ref = 59244325`), `Exp 7` scored **`0.56661` Public LB** and **`0.75718` Private LB** (`+0.19057` jump!). **Hypothesis (unverified, since Kaggle does not publish which `test_1..5` rows belong to Public vs. Private):** Public LB's small subset may have been weighted toward lower-pop sessions (where `Exp 7` dipped slightly on some validation sessions like `S8` and `S14`), while Private LB covered a broader mix including spikier sessions.
   * **Critical Nuance Between Final Blends:** While 28-session CV reliably tracked **broad multi-generation progress** (`Exp 1 -> Exp 2 -> Exp 4 -> Exp 6 -> Exp 7 -> final blends`), the two top blends **reversed order** on Private LB: **`75% Exp 7 + 25% Exp 8`** had the highest logged CV (`0.6615`) and scored **`0.75213` Private LB**, whereas **`70% Exp 7 + 30% Exp 8b`** had slightly lower CV (`0.6540`) and achieved our best Private LB (**`0.76828`**) — likely because solo `Exp 8b` (`0.72557` Priv) generalized far better than solo `Exp 8` (`0.55232` Priv).

<div style="border: 2px solid #C53030; border-left: 7px solid #C53030; background-color: #FFF5F5; border-radius: 8px; padding: 16px 20px; margin: 16px 0; color: #1A202C;">
<div style="color: #C53030; font-size: 1.18em; font-weight: 800; margin-bottom: 10px; border-bottom: 1px solid #FEB2B2; padding-bottom: 6px;">🚨 KAGGLE PUBLIC LB SCORE TRAP — How to Use the 2-Slot Rule Without Over-Trusting Small CV Gaps</div>

**What Our Logged Results Actually Teach:** During a live competition, you **only** see the small, noisy **Public LB** (`Exp 7 = 0.56661`, `Exp 7+8 = 0.59028`, `Exp 7+8b = 0.59580`) while **Private LB** (`0.75718` / `0.75213` / `0.76828`) is hidden. Our 28-session CV (`2,015` windows) reliably captured **broad progress** across major model generations (`Exp 1 = 0.456 -> Exp 7 = 0.644 -> final blends 0.654–0.662`), whereas Public LB would have caused us to dismiss our strongest `CMR+MAD` models in favor of `Exp 4+6` (`0.69314` Pub / `0.72471` Priv). **However**, CV did *not* rank the final closely-spaced blends monotonically: `Exp 7+8 (75/25)` led on CV (`0.6615 -> 0.75213` Priv), while `Exp 7+8b (70/30)` had slightly lower CV (`0.6540`) yet won Private LB (`0.76828`).

**How to Use Kaggle's 2 Final Submission Slots:**
1. **Slot 1 (<span style="color:#C53030; font-weight:700;">"Top CV / Strongest-Component Blend"</span>):** Never dismiss a verified, bug-free top-CV model (`Exp 7` / `Exp 7+8b`) just because Public LB dips — and when two blends are within `~0.007` CV, favor the blend whose **individual components** are each independently strong (`Exp 7` + `Exp 8b` over `Exp 7` + weaker `Exp 8`).
2. **Slot 2 (<span style="color:#C53030; font-weight:700;">"Orthogonal CV / Public LB Hedge"</span>):** Pair Slot 1 with a genuinely different strong-CV candidate (either your `#1` raw-CV blend `Exp 7+8` or your strongest Public-LB + CV hedge `Exp 4+6+8`).

**Takeaway:** Kaggle scores the **higher Private LB of your 2 selected slots** — using CV to eliminate weak generations while hedging between your top two diverse candidates protects against both Public-LB traps and small CV-noise reversals!
</div>

---

---

## 8. Deep Learning Breakthrough (`BirdCLEF -> sEMG` & Tri-Modal Fusion)

### 8.1 BirdCLEF Gold-Medal Techniques Applied to Wearable Biosignals

BirdCLEF (cross-microphone noisy bird spectrograms) shares the exact physics of Aura EMG (cross-skin-impedance noisy forearm signals):

| BirdCLEF Technique | Where Applied in Aura EMG | Outcome / Status |
| :--- | :--- | :--- |
| **Linear 2D Spectrogram (`Log-STFT`)** | Replaces raw 1D waveform in `Exp 8` (`[8, 32, 48]`, `20–114 Hz` linear — *never Mel!*) | **`+0.1223` solo NN jump** (`0.4421 -> 0.5644`)! |
| **SED Attention Time-Pooling** | Learns onset vs hold attention over `1.4s` frames | Core of `Aura2DSpectroSEDNet` |
| **SpecAugment + Mixup (`α=0.35`) + ChannelDrop** | Masks freq/time blocks, attenuates 1 random electrode, blends labels smoothly | Stopped `test_2 REST` collapse (`75% -> 55.2%`)! |
| **PCEN (Per-Channel Energy Norm)** | Adaptive per-bin AGC dividing stationary noise floor inside window | Integrated into Stream 1 (`ch 8..15`) of **`Exp 8b`** |
| **Things NOT to Copy** | Audio soundscape post-processing / file adaptation / Mel scale | **Forbidden** (strictly single-window causality!) |

### 8.2 Solo DL (`Exp 8`) $\rightarrow$ Tri-Modal DL (`Exp 8b`)

![Deep Learning Progression & Exp 8b Tri-Modal Architecture](figures/masterbook_figures/fig_dl_2d_stft_trimodal_architecture.png)

* **Exp 8 Solo DL (`Aura2DSpectroSEDNet`, `0.5644 CV / 0.56743 Pub / 0.55232 Priv`):** Even with **zero trees** and **zero Riemannian matrices**, pure 2D-STFT DL matched our entire 4-model Exp 2 ensemble (`0.5640`), lifted `Fold 5` to `0.7498`, beat Exp 4 & Exp 6 on `Worst-6` (`0.2657`), achieved strong `open` (`0.717`) & `pinch` (`0.497`) recall, and when blended `30%` with `Exp 4+6` pushed `CAR`-ensemble CV **`+0.0132` (`0.6227 -> 0.6359`, Good-22 `0.7303`, Priv LB `0.72203`)** — while pairing **`75% Exp 7 + 25% Exp 8 DL`** reached our highest local CV (**`0.6615` Pooled CV / `0.7514` Good-22 / `0.4712` Fold 4**, `0.75213` Private LB).
* **Exp 8b Solo Tri-Modal DL (`AuraTriModalNet`, `0.6328 CV / 0.62339 Pub / 0.72557 Priv`, `Ref 59289826`):** Adding Stream 1 (`16ch Log-STFT + PCEN`) + Stream 2 (`6ch 100 Hz IMU` 1D ResNet) + Stream 3 (`199-d` 4-Band `SPD(8)` + Ratios Gated ResMLP + Modality Dropout) + LUPI optical auxiliary loss delivered a **massive `+0.0684` CV / `+0.17325` Private LB leap over `Exp 8` (`0.55232 -> 0.72557`)** and **`+0.1907` CV over `Exp 4 1D-NN`**! With **zero trees**, `Exp 8b` set an **all-time record `Worst-6 = 0.3182`** (beating Exp 7 `0.3114`), hit `Fold 1 = 0.8053`, `open F1 = 0.756`, super-clean `50.0%` REST across `test_1/3/4/5` (`60.3%` on `test_2`), and beat **Exp 4 (`0.71378`), Exp 4+6 (`0.72471`), and Exp 4+6+8 (`0.72203`)** on Final Private LB!
* **Final All-Time #1 Meta-Blend (`70% Exp 7 + 30% Exp 8b`, `0.6540 CV / 0.59580 Pub / 0.76828 Priv`, `Ref 59289885`):** While including `15–25%` of `Exp 8` (`0.55232` Priv) gave the highest CV (`0.6608–0.6615`), its weaker solo Private LB slightly dragged held-out performance (`0.7517–0.7521`). Dropping `Exp 8` and blending our two strongest orthogonal paradigms — **70% `Exp 7` (`CMR+MAD` GBDTs, `0.75718` Priv)** + **30% `Exp 8b` (`CAR` Tri-Modal DL, `0.72557` Priv)** — smashed our previous best by **`+0.01110`** to **`0.76828` Final Private LB (`+0.30981` over Exp 1 `0.45847`)** with **100% single-window, zero-leakage generalization**!

---

---

## 9. Practitioner Q&A Compendium (`Q1–Q10`)

### 9.1 Conversation Q&A — Mindset & Compounding Mastery

> [!question] Q6: Based on our conversation, what level of practitioner do I look like, and how do I keep compounding until this math feels effortless?
> **Answer:**
> * **Honest Assessment:** Strong **Intermediate (~1–2+ years practical competitive ML intuition)**—sharp instincts on leakage (`sess_rank` future peeking), GBDT ratio dilution, MLOps reproducibility, and questioning visual illusions (`90%` log area, `test_2` spike)—now adding **Biosignal DSP, Linear Inner-Product Projections, and Statistical Drift Forensics**.
> * **The 4-Step Compounding Loop:** (1) Question suspicious charts/assumptions $\rightarrow$ (2) Work the formula on 4–6 numbers by hand $\rightarrow$ (3) Cross-check visual radar with courtroom numbers (`r`, `ANOVA F`, `KS`, `OOF F1`) $\rightarrow$ (4) Ship tracked experiments (`CV` $\leftrightarrow$ `LB`) and keep only what empirically wins!

---

### 9.2 Extended Technical & Competition Q&As (`Q7–Q10`)

> [!question] Q7: Can we extract per-window summary stats like `mean`, `median`, `std`, `skewness`, `entropy` divided by `rms_c`?
> **Answer:** **Only on voltage-scale quantities — dividing already-dimensionless statistics breaks scale invariance!**
> Because detrending + `20 Hz` HP forces $\text{mean}(x_c) \approx 0$ and $\text{std}(x_c) \equiv \text{RMS}_c$:
> * `mean(x_c) / rms_c ≈ 0` (useless!) and `std(x_c) / rms_c ≡ 1.0` (constant!) $\rightarrow$ use **rectified** `mean(|x_c|) / rms_c` (`form_factor`), `median(|x_c|) / rms_c`, or `IQR(|x_c|) / rms_c` instead (`0.00` `diag(g)` error!).
> * **NEVER divide `skewness`, `kurtosis`, or `entropy` by `rms_c`:** they are already dimensionless ($\sigma^3, \sigma^4$, or probability simplex), so dividing by `rms_c` **re-injects $1/g_c$ impedance leakage**! Always test new features with $x_c \leftarrow 10 x_c$ and $x_c \leftarrow g_c x_c$.

> [!question] Q8: Can we train a GAN/Diffusion to synthesize more training data, or pretrain on external 8-channel EMG competitions/datasets? Is it allowed?
> **Answer:**
> 1. **GAN/Diffusion on 28 sessions usually hurts:** By the Data Processing Inequality, a generator trained on 24 training sessions per fold cannot invent unseen forearm anatomies and easily corrupts fine `8×8` `SPD(8)` phase relations or risks CV leakage. **Physics/manifold synthesis** (or large real multi-subject datasets) works far better.
> 2. **External Public 8-Channel `200 Hz` Myo Datasets:** **`EMG-EPN-612`** (**612 unique subjects**, `CC BY 4.0` — commercial-safe ✅) and **`pieeg/Aura_Net`** (`MIT` ✅) can be used for **Deep Learning pretraining** (resampling `200 Hz -> 228 Hz` with random 8-channel permutation because Myo `ch1..ch8` $\neq$ Aura `ch1..ch8`). Avoid **`NinaPro DB5` (`CC BY-ND 4.0`)** for prize tracks because Kaggle's *License for Winning Solutions* requires allowing commercial modification/deployment, and **always disclose any external data/weights (`source, version, license`) in a public Kaggle Discussion before the deadline**.

> [!question] Q9: What are Public LB vs. Private LB, and why did `Exp 7` score `0.56661` Public vs. `0.75718` Private?
> **Answer:** Kaggle splits the `348` test windows into two hidden sets without disclosing which specific `test_1..5` rows belong to each: **Public LB** (fixed subset shown during the competition; noisy because each active class has very few examples, so a small session-mix skew — *hypothesized* to favor cleaner sessions — can swing Macro F1 heavily) and **Private LB** (remaining held-out test windows revealed at close, determining final rankings). Use your multi-session CV to filter out weak generations, and hedge across your 2 final submission slots rather than chasing Public LB!

> [!question] Q10: Why did Top-1 score `1.000` when our genuine calibration-free pipeline scored `0.76828` Private LB?
> **Answer:** Public notebooks (`foysalemonshanto/aura-emg-4-data-leaks-perfect-score-full-eda`) documented **4 structural dataset leaks** (recording/timestamp/packet metadata reconstructing hidden labels without decoding EMG physics — behaviors explicitly prohibited under Kaggle's *Data Use and Fair Play* rules). Building a **100% strictly single-window, zero-leakage model** that generalizes across unseen humans at **`0.76828` Private LB** (`Exp 7 + Exp 8b 70/30`, up from `0.45847` Exp 1!) builds real transferable engineering skill and deployable IP!

---

---

## 10. Business Perspective, Proposed Edge Embodiment & Closed-Loop System Design

From a product and venture perspective, PiEEG didn't host a Kaggle competition just for a leaderboard metric — they hosted it to solve **consumer wearables' #1 adoption killer: the 5-minute daily calibration tax**.

### 10.1 Two-Tier Edge Hardware & App Embodiment Architecture

![Real-World Product Embodiment Architecture](figures/masterbook_figures/diagram_edge_embodiment_deployment.png)

> *Editable Draw.io Source:* [edge_embodiment_deployment_flow.drawio](docs/diagrams/edge_embodiment_deployment_flow.drawio)

* **Tier 1 — Wristband MCU (`nRF52840 / STM32` + `ADS1299` 8-ch 24-bit ADC + 6-Axis IMU):**
  * Samples dry forearm sEMG (`228 Hz`) and wrist IMU (`93 Hz`). Notice **zero camera/optical hardware is needed at inference time** — the training optical rig was used solely as **LUPI** during model development!
  * Runs a tiny `< 10 KB` **Active/Rest Wake-Gate** directly on the MCU so heavy DSP/BLE streaming throttles down during idle rest, saving **`~65%` wearable battery**.
  * Streams timestamped encrypted packets over **BLE 5.3** (`~4.4 ms` transport).
* **Tier 2 — Companion Runtime (`XR Headset / Mobile / PC SDK` via C++/Rust SIMD + `ONNX Runtime INT8` / `TreeLite`):**
  * Maintains a **causal `1.4s` sliding ring buffer** stepped every `50–100 ms` (`10–20 Hz` prediction rate — zero future lookahead!).
  * Runs compiled DSP (`Detrend -> 20 Hz HP -> 50/100 Hz Notch -> CMR -> ±3.5 MAD -> 4-Band SPD(8)`), `ONNX INT8 / TreeLite` models (`< 25 MB` RAM footprint), and a **Confidence Gate ($p \ge \tau$) + $K=3$ Frame Hysteresis Debouncer** before emitting `OpenXR` / Unity / prosthetic commands.

![Target Per-Update Processing Budget & Illustrative Commercial Value](figures/masterbook_figures/fig_business_roi_and_latency_budget.png)

* **Target Per-Update Processing Budget (`19.9 ms` Design Target — Not Yet Benchmarked on Hardware):** `BLE 5.3 (4.4 ms)` + `Single-Window DSP (1.8 ms)` + `4-Band MAD-SPD(8) & Core (3.5 ms)` + `ONNX INT8 Inference (6.2 ms)` + `Confidence Gate & UI (4.0 ms)` = **`19.9 ms`** per inference update (within a `25 ms` per-update compute target).
* **Important Distinction — Gesture-Onset-to-Command Latency:** With a `50–100 ms` sliding hop and a **$K=3$ consecutive-frame confirmation rule**, the 3rd qualifying prediction arrives **`100–200 ms` after the first qualifying window** (plus any physiological EMG onset ramp). True end-to-end gesture-onset-to-command latency therefore requires separate on-device benchmarking!

---

### 10.2 Proposed Commercial Applications & Illustrative Value Proposition

*(Note: The table below outlines **proposed product applications and design hypotheses** motivated by our offline competition results — not bench-tested industrial or clinical deployments.)*

| Proposed Vertical | Pain Without Calibration-Free AI | Proposed How Our Pipeline Could Help |
| :--- | :--- | :--- |
| **1. Consumer XR / AR Glasses (`Meta / Apple / Android XR`)** | Camera hand-tracking struggles in darkness, under desks, or in pockets and increases headset SoC power draw; calibration-required bands hurt retail demos. | **Proposed:** Day-1 zero-setup UI control in occluded/dim conditions, potentially reducing always-on passthrough CV tracking load. |
| **2. Enterprise & Industrial AR (`Warehouse, Field Maintenance`)** | Workers wear gloves, share armbands across shifts, and operate in dusty/dim environments where optical tracking drops out. | **Proposed:** Multi-shift shareable wristband; combined `100 Hz notch + CMR + ±3.5 MAD` pop rejection is a candidate defense against dry-skin/static impulse artifacts (would require safety-certified validation before any machinery control!). |
| **3. Clinical Bionic Prosthetics & Stroke Rehab** | Residual limb swelling, sweat drift, and dry socket contacts force repeated clinic re-calibration. | **Proposed:** Single-window `4-Band SPD(8)` + combined `100 Hz notch + CMR + ±3.5 MAD` (against `B1`, `B7` lifted Worst-6 F1 by `0.0614`, reduced `S5` false `point` predictions from `45` to `18`, and lowered Good-22 F1 by `0.0037`) is a promising research direction for cross-user dry-electrode stability (requires clinical trials). |

> [!tip] How Our Algorithmic Findings Connect to Proposed Product Value
> * **Calibration-Free `SPD(8)` Geometry:** Targets eliminating the manual onboarding wizard in favor of immediate zero-calibration inference.
> * **Combined `100 Hz Notch + CMR + ±3.5 MAD` Pop Rejection (vs `B1`: `+0.0614` Worst-6, `S5` `45->18`, `-0.0037` Good-22; `Exp 7` `0.75718` / `Exp 7+8b` `0.76828` Private LB):** Targets dry-electrode impulse robustness without hydrogel.
> * **LUPI Camera Distillation:** Uses optical tracking strictly during training so deployed wristbands need zero cameras.

---

### 10.3 Closed-Loop Neuro-Motor Control & Silent Unsupervised Self-Calibration System

![Dual-Timescale Closed-Loop Neuro-Motor & Silent Self-Calibration System](figures/masterbook_figures/diagram_closed_loop_system.png)

> *Editable Draw.io Source:* [closed_loop_system_architecture.drawio](docs/diagrams/closed_loop_system_architecture.drawio)

A great wearable product doesn't stop at open-loop inference (`Exp 7` works at `t = 0` with zero user data) — once a human wears the band, the system closes **three nested feedback loops**:

1. **Loop 1 — Proposed Fast Human-in-the-Loop Control (`< 25 ms` Per-Update Processing Target; `+100–200 ms` `K=3` Confirmation Wait at `50–100 ms` Hop):**
   * Once confirmed by the debouncer, a gesture triggers immediate **VR cursor highlight + subtle haptic feedback**. Whether real-time visual/haptic feedback enables users to micro-adjust finger tension and improve practical interactive task success above offline single-window F1 (`~76.8%`) is a **design hypothesis to be evaluated in a future human user study**.
2. **Loop 2 — Slow Silent Unsupervised Riemannian Self-Calibration (`Minutes`, Zero Calibration Screen!):**
   * Without ever asking the user to hold poses or enter a calibration menu, high-confidence active windows (`p_max >= 0.85`, low Pop/MAD) gently nudge that wearer's **Log-Euclidean Riemannian Reference Matrix** on-device:
     $$\log \bar{\mathbf{C}}_{\text{user}}^{(t)} = (1 - \eta)\,\log \bar{\mathbf{C}}_{\text{user}}^{(t-1)} + \eta\,\log \tilde{\mathbf{C}}_t \qquad (\eta \approx 0.01)$$
   * **Why this is magic:** Over the first `3–5 minutes` of normal use, $\bar{\mathbf{C}}_{\text{user}}^{(t)}$ smoothly absorbs that person's **unique anatomy, sweat accumulation, muscle fatigue, and minor strap rotation** — giving personalized-level accuracy with **zero user calibration effort**!
3. **Loop 3 — Privacy-Safe Fleet MLOps (`Days`, Edge $\rightarrow$ Cloud $\rightarrow$ OTA):**
   * Never uploads raw EMG waveforms (GDPR/HIPAA-friendly); logs **only anonymized drift telemetry** (`Pop/MAD P90`, feature `KS` drift, `SPD(8)` entropy, confidence collapse flags) to catch bad hardware batches or trigger signed OTA model updates!

---

### 10.4 Real-World Company Landscape, Form-Factor Lessons & Honest ROI Reality Check

*(Verified against public 2018–2025 industry disclosures. Because private internal ROI metrics are rarely published, ROI drivers below are labeled explicitly as **verified public milestones** vs. **qualitative business-case drivers**.)*

| Company / Product | Form Factor & Status | Purpose & Verified Public Milestone | Primary Value / ROI Driver |
| :--- | :--- | :--- | :--- |
| **Meta Reality Labs (CTRL-labs)** — *Orion* & *Meta Neural Band* | **Wristband** (`42 g`, commercial release Sept 2025 w/ *Meta Ray-Ban Display*) | Acquired CTRL-labs (Sept 2019, reported \$500M–\$1B); unveiled *Orion* AR glasses + sEMG wristband (2024); published peer-reviewed ***Nature*** study (July 2025) validating out-of-the-box calibration-free wrist sEMG; shipped commercial **Meta Neural Band** (Sept 2025). | Enables subtle, hands-at-side input for AR glasses & virtual displays without bulky controllers or camera blind spots, making everyday smart glasses viable. |
| **Thalmic Labs** — *Myo Armband* | **Forearm Armband** *(Discontinued Oct 2018; rebranded North, later acquired by Google)* | Pioneering consumer 8-ch forearm sEMG + IMU band (launched ~2013) for gesture control of PCs, drones, and presentations; discontinued Oct 2018 amid calibration, drift, and wearability friction. | **Cautionary ROI lesson:** Forearm bands require bare skin (blocked by full sleeves) and squeeze expanding forearm muscles over long wear, limiting mass-consumer retention. |
| **Wearable Devices Ltd.** — *Mudra Link / Mudra Band* | **Wristband** *(Commercial peripheral)* | Surface Nerve Conductance (SNC) + sEMG + IMU wrist controller targeting AR/VR spatial computing, smart glasses, and touchless mouse/media control. | Peripheral hardware & SDK licensing for XR/productivity users seeking controller-free micro-gesture input. |
| **Ottobock** *(and bionic peers)* | **Prosthetic Socket** *(Medical-grade commercial)* | Embeds myoelectric sEMG electrodes inside residual-limb sockets to decode proportional multi-articulating bionic hand movements for amputees. | Medical/insurance reimbursement and reduced prosthetic abandonment; bare residual-limb socket contact already exists, so forearm/socket sEMG fits naturally. |
| **PiEEG** — *Aura* | **Open-Source Forearm Dev Kit** *(Competition host)* | Affordable Raspberry Pi / open-source 8-ch biosignal acquisition (`EMG/EEG/ECG`) lowering R&D barriers for neural-interface developers. | Developer ecosystem, educational hardware sales, and open-source benchmark leadership. |

#### Honest Reality Check: Where Human Armbands Have ROI — And Where They Don't
1. **Strongest Market for Human-Worn sEMG (`AR/VR Spatial Computing` & `Prosthetics`):**
   * **AR/VR Virtual Multi-Screen Workspaces:** When users sit with floating virtual monitors/TVs, controllers are cumbersome and cameras fail when hands rest at the side or in darkness. For all-day consumer wear under full sleeves, industry converged on **wrist-worn** hardware (e.g., *Meta Neural Band*, *Mudra Link*), using the same calibration-free ML principles trained on wrist-specific high-sensitivity sensors.
   * **Bionic Prosthetics & Rehab:** Forearm/socket placement is natural and high-value; calibration-free robustness directly reduces clinic tuning time.
2. **Where Human Armbands Do *Not* Have ROI (Harsh Process / Chemical Plants):**
   * On dusty, chemical-exposed plant floors (e.g., phthalic anhydride dust, full-body PPE, sweat, 10–14 hr shifts, tight labor budgets), shared sweaty forearm wearables are **unhygienic, unsafe on skin, and commercially unviable** — plant management budgets for **equipment uptime**, not operator gesture bands.
   * **True Industry 4.0 Transfer:** Instead of strapping sensors to workers, the genuine plant-floor ROI comes from **reusing this exact DSP + Riemannian `SPD` + `PCEN` Deep Learning + lightweight `<200 MB` edge stack on machine-mounted vibration & 3-phase current (`CT`) sensors** (blowers, molten-salt pumps, fans, gearboxes, flakers) to prevent costly unplanned plant shutdowns!

---

### 10.5 Live Production Demo App (`aura_demo_app/`), Annotated Walkthrough & Engineering Tech Stack

To demonstrate end-to-end ML systems engineering beyond offline Kaggle notebooks, we packaged our winning **70% `Exp 7` (`CMR + MAD` 4-Band Riemannian GBDT) + 30% `Exp 8b` (`AuraTriModalNet`)** ensemble into a containerized, resource-efficient web application ([aura_demo_app/README.md](aura_demo_app/README.md)) that replays all **5 unseen Kaggle test users (`test_1..test_5`)** in real time with zero per-user calibration.

![Aura Production Demo App — Annotated Architecture & Live UI Walkthrough](figures/masterbook_figures/fig_aura_demo_app_annotated.png)

#### Annotated UI Walkthrough (Key Highlights)
1. **Zero-Calibration Multi-Wearer Replay (`#1` & `#5`):** Switch live across all 5 held-out test recordings (`Alex / test_1` through `Zoe / test_5`) with zero recalibration, 4 classic monochrome themes (`Obsidian`, `Porcelain`, `Slate`, `Sandstone`), and race-free WebSocket replay controls (`0.5× = 2400 ms`, `1× = 1400 ms` natural window pace, `2× = 700 ms`).
2. **Forearm Armband Ring & Real-World Perturbation Stress Tests (`#2` & `#3`):** Live 8-pod monochrome luminance ring + `requestAnimationFrame`-smoothed muscle-pulse envelope paired with **Body Sweat (`0.5×–10×`)** gain scaling (proving unit-norm scale invariance live) and **Bump Armband (`0–25× MAD`)** spike injection.
3. **Raw vs. Confirmed (`K=3`) Gesture Output (`#6`):** Separates the instant single-window **Raw prediction** from the consecutive-streak **Confirmed (`K=3`)** command output; paused redraws never advance the confirmation streak, and switching wearers or seeking resets it cleanly.
4. **Collapsible Pro View Diagnostics (`#4`, `#7`, `#8`):** Exposes live backend latency and RSS memory (`~187 MB` RAM in `Edge Fast` mode with `15.9 MB` of model + test assets), **CAR vs. Robust Preprocessing** (`Sensor 2` red vs. green trace), the **`8×8` Full-Band Regularized Covariance** heatmap (`-1.6..+1.6` scale), a 1-click **Speed Test** naming the exact sampled windows (`test_1` windows `0–11`), and an on-demand **Champion `0.768`** toggle that reproduces **`348/348` submitted Kaggle gesture labels**.

#### Skills & Production Engineering Tech Stack (`aura_demo_app/`)

| Layer | Technologies & Libraries | Engineering Purpose & Resource-Efficiency Decisions |
| :--- | :--- | :--- |
| **Frontend UI & Visualization** | **React 18**, **TypeScript**, **Vite 5**, **Tailwind-free Custom CSS Variables**, **HTML5 Canvas (`rAF`)**, **Bespoke SVG** | `55.39 kB` gzipped static bundle; 4 classic monochrome themes (`Obsidian / Porcelain / Slate / Sandstone`); sub-pixel `requestAnimationFrame` pulse envelope & anatomical SVG hand poses. |
| **Backend & Real-Time Streaming** | **FastAPI**, **Uvicorn (ASGI)**, **Async WebSockets**, **Pydantic v2**, **Python `asyncio.Event`** | Race-free monotonic `control_seq` WebSocket state machine (preserves pause/seek controls across inference); `Cache-Control: no-store` static serving; 64-bit Windows/Linux RSS telemetry. |
| **Signal Processing (DSP) & Geometry** | **NumPy**, **SciPy (`scipy.signal` Butterworth/Notch, `scipy.linalg` SPD logm)** | Shared single-source-of-truth `B7` DSP (`50+100 Hz` notch + `CMR` + `±3.5 MAD` clipping), 4-band Riemannian `SPD(8)` tangent-space projection, and `16-ch` Log-STFT + `PCEN` spectrograms. |
| **Resource-Efficient ML Inference** | **Pure-NumPy CatBoost Oblivious-Tree Compiler**, **LightGBM**, **XGBoost**, **PyTorch CPU (`FP16` weights)** | Eliminated the heavy `catboost` (~150 MB) & `openpyxl` wheels by compiling CatBoost symmetric trees into vectorized NumPy (`< 1e-6` parity); `FP16` PyTorch weights shrink `Exp 8b` `Edge Fast` to `2.01 MB` (`15.9 MB` total Edge assets before Python/PyTorch runtime). |
| **Model Packaging & Offline Export** | **Kaggle Production Export Notebook** (`export_production_bundle_kaggle.ipynb`), **`.npz` Binary Test Pack** | Pre-packs all 5 test sessions into a `3.39 MB` compressed `.npz` (`test_users_pack.npz`) and exports dual-tier bundles (`Edge Fast` default + lazy-loaded `Champion 0.768` full ensemble). |
| **Containerization & Automated QA** | **Multi-Stage Docker** (`node:20-slim` $\rightarrow$ `python:3.10-slim`), **Docker Compose**, **`pytest` + FastAPI `TestClient`** | Reproducible single-container build (port `7860`); **6/6 automated tests** covering `/api/health`, `10×` Body Sweat scale invariance, consecutive-streak `HysteresisDebouncer` logic, and bounded-timeout WebSocket paused-redraw regression. |

---

---

## 11. Appendix: Master Symbol Glossary & Complete Workspace Asset Index

### 11.1 Complete Master Symbol Glossary

#### A. Set Theory & Data Indexing Symbols

| Symbol | Name | Plain-English Meaning (With Dataset Value) |
| :--- | :--- | :--- |
| $\in, \notin$ | Element of / Not in | $s \in \mathcal{S}_{\text{train}}$ means session $s$ belongs to the training set |
| $\subset, \subseteq$ | Subset | A 1.4s window $W$ is a contiguous subset of rows inside a guided block $B$ |
| $\cup, \cap, \setminus$ | Union, Intersection, Difference | $\mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \emptyset$ (zero shared recording files/sessions; zero shared people requires participant IDs or an external guarantee) |
| $\sqcup$ | Disjoint Union | Splitting 28 sessions into 7 non-overlapping folds: $\bigsqcup_{m=1}^7 \mathcal{V}_m = \mathcal{S}_{\text{train}}$ |
| $\lvert \mathcal{A} \rvert$ | Cardinality (Set Size) | Number of items in set $\mathcal{A}$: $\lvert \mathcal{S}_{\text{train}} \rvert = 28$, $\lvert \mathcal{S}_{\text{test}} \rvert = 5$, $\lvert \mathcal{Y} \rvert = 6$ |
| $\mathbb{R}^{T \times 8}$ | Real Matrix Space | All tables of $T$ time rows (`~320`) by $8$ EMG electrode columns (`ch1..ch8`) |
| $\Delta^7$ | 7-Dimensional Simplex | All 8-channel nonnegative fraction vectors whose 8 slices sum to $1.0$ (`100%`) |
| $\mathbb{I}(\text{cond})$ | Indicator Function | Equals $1$ when `cond` is true, and $0$ when `cond` is false |

#### B. Linear Algebra, Inner-Product Space (LIP) & Lipschitz Symbols

| Symbol | Name | Plain-English Meaning (With Dataset Value) |
| :--- | :--- | :--- |
| $\mathbf{X} = [x_{t,c}]$ | Window Signal Matrix | $T \times 8$ matrix where $t \in \{0,\dots,T-1\}$ is row time tick and $c \in \{1,\dots,8\}$ is channel |
| $\mathbf{x}_c \in \mathbb{R}^T$ | Column Vector of Channel $c$ | All $T \approx 320$ vertical time readings of one electrode (e.g., `ch4`) |
| $\langle \mathbf{u}, \mathbf{v} \rangle$ | Scaled Inner Product | Time-averaged dot product $\frac{1}{T}\sum_{t=0}^{T-1} u_t v_t$ measuring alignment of two waves |
| $\mathbf{u} \perp \mathbf{v}$ | Orthogonal Vectors | $\langle \mathbf{u}, \mathbf{v} \rangle = 0$ (zero linear overlap—e.g., detrended EMG $\perp$ linear ramp!) |
| $\lVert \mathbf{v} \rVert_1, \lVert \mathbf{v} \rVert_2$ | $L_1$ and $L_2$ Vector Norms | $\lVert \mathbf{v} \rVert_1 = \sum \lvert v_i \rvert$ (total sum); $\lVert \mathbf{v} \rVert_2 = \sqrt{\sum v_i^2}$ (Euclidean length) |
| $\mathbf{P}_{\mathcal{W}}$ | Orthogonal Projection Matrix | Matrix satisfying $\mathbf{P}^2 = \mathbf{P}$ and $\mathbf{P}^\top = \mathbf{P}$ that removes noise subspaces |
| $\mathbf{C} \in \mathbb{R}^{8 \times 8}$ | Spatial Correlation Matrix | $8 \times 8$ table where $C_{ij} \in [-1, +1]$ is waveform sync between `ch_i` and `ch_j` |
| $\lambda_1 \ge \dots \ge \lambda_8$ | Eigenvalues of $\mathbf{C}$ | Standardized variance accounted for by each principal component ($\sum_{k=1}^8 \lambda_k = \operatorname{tr}(\mathbf{C}) = 8$); the **eigenvector** gives the channel pattern (which may reflect muscle coordination, shared interference, or other effects) |
| $\mathbf{P}_{\text{perm}} \in O(8)$ | Permutation Matrix | Relabels/swaps channel slots ($\mathbf{P}^\top \mathbf{P} = \mathbf{I}_8$); exact invariance holds for relabeling and approximates band rotation |
| $L$-Lipschitz | Lipschitz Continuity Bound | $\lvert f(a) - f(b) \rvert \le L \lvert a - b \rvert$: bounds maximum slope (not output range) so tiny perturbations cannot blow up locally |

#### C. Signal Processing & Hypothesis Testing Symbols

| Symbol | Name | Plain-English Meaning (With Dataset Value) |
| :--- | :--- | :--- |
| $f_s, f_{\text{Nyq}}$ | Sampling & Nyquist Frequency | $f_s \approx 228.7\text{ Hz}$ for EMG ($f_{\text{Nyq}} = f_s/2 \approx 114.3\text{ Hz}$); $92.89\text{ Hz}$ raw IMU |
| $S_{xx}(f)$ | Power Spectral Density (PSD) | Signal power per Hz at frequency $f$; total area $\int S_{xx}(f)\,df = \text{RMS}^2$ |
| $\alpha_{\text{user}} > 0$ | Latent Subject Gain Multiplier | Unknown person-specific skin/sweat/pressure scale factor (`1x` to `15x+` across users) |
| $H_0, H_1$ | Null & Alternative Hypotheses | $H_0$ = "no difference / no effect / identical distributions"; $H_1$ = "a real difference exists" |
| $\alpha_{\text{sig}}, p\text{-value}$ | Significance Level & $p$-Value | $\alpha_{\text{sig}} = 0.05$ (`5%` false-alarm cap); reject $H_0$ when $p < \alpha_{\text{sig}}$ (or stat $>$ critical value) |
| $F_{\text{user}}, F_{\text{gesture}}$ | One-Way ANOVA $F$-Statistics | Ratio of between-group mean square to within-group mean square across `28` sessions vs `6` gestures |
| $H_{\text{KW}}$ | Kruskal-Wallis $H$-Statistic | Non-parametric pooled-rank test across $k$ groups (asymptotically $\chi^2_{k-1}$ for large $n_j$ under i.i.d. $H_0$) |
| $\hat{F}_n(x), D_{\text{KS}}$ | Empirical CDF & `KS` Statistic | $\hat{F}_n(x)$ = fraction of data $\le x$; $D_{\text{KS}} = \sup_x \lvert \hat{F}_{\text{train}}(x) - \hat{F}_{\text{test}}(x) \rvert \in [0, 1]$ |

---

### 11.2 Complete Workspace Asset & Artifact Index

| Asset | Purpose |
| :--- | :--- |
| [training_pipeline_exp7.ipynb](notebooks/training/training_pipeline_exp7.ipynb) | **#1 Solo Pipeline Private LB (`0.75718`) & `0.6436` CV** — `CMR + 100 Hz Notch + ±3.5 MAD` 4-Band FB-Riem (`0` Stage-1) |
| [training_pipeline_exp4.ipynb](notebooks/training/training_pipeline_exp4.ipynb) / [training_pipeline_exp6.ipynb](notebooks/training/training_pipeline_exp6.ipynb) | Clean `CAR` Riemannian baselines feeding our **`0.69314` Public LB** `50/50` blend |
| [exp6_treeshap_forensics.ipynb](notebooks/eda/exp6_treeshap_forensics.ipynb) / [exp6_audit_and_safe_ablations.ipynb](notebooks/eda/exp6_audit_and_safe_ablations.ipynb) | Exact LightGBM TreeSHAP forensics + Physical Audit + 11-Variant Safe Ablation Matrix |
| [training_pipeline_exp8_dl.ipynb](notebooks/training/training_pipeline_exp8_dl.ipynb) | Solo 3-Seed `Aura2DSpectroSEDNet` (`0.5644 CV / 0.56743 Pub / 0.55232 Priv`) |
| [training_pipeline_exp8b_trimodal_dl.ipynb](notebooks/training/training_pipeline_exp8b_trimodal_dl.ipynb) | **Solo Tri-Modal DL (`0.6328 CV / 0.72557 Priv / Worst-6 0.3182 #1`)** — `16ch LogSTFT+PCEN + 1D-IMU + 4-Band SPD(8) + LUPI` |
| [submission_exp7_exp8b_70_30.csv](experiments/submissions/submission_exp7_exp8b_70_30.csv) | **ALL-TIME #1 Private LB (`0.76828`, `Ref 59289885`)** — 70% `Exp 7` (`CMR+MAD` GBDT) + 30% `Exp 8b` (`Tri-Modal` DL) |
| [inference_kaggle_exp7.ipynb](notebooks/inference/inference_kaggle_exp7.ipynb) / [inference_kaggle_exp4_exp6_exp8dl_blend.ipynb](notebooks/inference/inference_kaggle_exp4_exp6_exp8dl_blend.ipynb) | Offline CPU Kaggle inference notebooks (`348/348` exact parity verified) |
| [aura_demo_app/README.md](aura_demo_app/README.md) & [aura_demo_app/Dockerfile](aura_demo_app/Dockerfile) | Containerized React 18 + TypeScript + FastAPI WebSocket production demo app (`15.9 MB` Edge assets, `348/348` Champion gesture labels reproduced, `6/6` pytest suite) |
| [ANTIGRAVITY_PROJECT_HANDOFF_CONTEXT.md](docs/ANTIGRAVITY_PROJECT_HANDOFF_CONTEXT.md) | Portable project handoff & study context pack for archiving/continuing on another PC |
| [experiments_log.csv](experiments/experiments_log.csv) & `mlflow.db` | Complete reproducible metric ledger across all 15 logged experiments & late blends |
