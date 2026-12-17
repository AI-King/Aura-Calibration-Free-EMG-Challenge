# Antigravity Project Handoff & Conversation Context — Aura: Calibration-Free EMG Challenge

> **How to use this file on your Home PC:**
> Open this project folder in Antigravity and start a new chat with:
> ```text
> Read ANTIGRAVITY_PROJECT_HANDOFF_CONTEXT.md to load our full project context, decisions, and experiment history. Refer to Aura_EMG_Complete_Study_Masterbook.md whenever I ask deep math, DSP, EDA, or business/architecture questions.
> ```

---

## 1. Project Identity, Goal & Working Style

- **Competition:** *Aura: Calibration-Free EMG Challenge* (`vr-calibration-free-emg-challenge-pieeg`) — closed; Kaggle late submissions still score both **Public LB** and **Final Private LB**.
- **Task:** 6-class hand gesture classification (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from `1.4s` forearm wearable windows:
  - **8-channel dry sEMG** (`ch1..ch8` at `~228.7 Hz`, `~320` rows/window)
  - **6-axis wrist IMU** (`ax, ay, az, gx, gy, gz` at `~92.89 Hz`, updated on `40.6%` of rows via `imu_new == 1`)
  - **Training set:** 28 continuous session Excel files (`train_1..28.xlsx`, `5,038` overlapping train windows, `2,015` clean non-overlapping val windows) + privileged optical camera curls (`roll/pitch/yaw` + 8 finger curls, **absent at test time** — used only for LUPI auxiliary supervision).
  - **Test set:** 5 pre-cut session files (`test_1=60, test_2=58, test_3=110, test_4=60, test_5=60` = `348` actions).
- **Evaluation Metric:** Unweighted **Macro-Averaged F1 Score** across all 6 classes (`1/6` weight each).
- **Core Scientific Boundary:** **100% strictly single-window causality, zero dataset leaks, zero test-file adaptation.** (Public Top-1 `1.000` scores came from 4 documented dataset metadata leaks; our entire focus is genuine calibration-free biosignal generalization and deep learning/ML mastery.)
- **User Preferences & Engineering Habits:**
  - Never run heavy Excel loading or model training locally on a laptop — run lightweight `.npz`/`.json`/`.csv` analysis locally and offload heavy training/inference to Kaggle/Colab GPUs.
  - Maintain strict scientific honesty: distinguish verified numbers from hypotheses (e.g., Kaggle does not disclose which `test_1..5` rows are in Public vs. Private LB), isolate ablation deltas (`B1 -> B7` vs `B0 -> B7`), and verify all generated plots visually.
  - Keep explanations clear, structured, mathematically exact, and linked to workspace files.

---

## 2. Locked Cross-Validation & Verification Discipline

- **CV Split:** Locked **7-fold GroupKFold by `session_id`** (contiguous 4-session blocks `[1..4]..[25..28]`; 24 train sessions / 4 unseen val sessions per fold, `2,015` non-overlapping `1.4s` validation windows).
- **Key Diagnostic Slices:**
  - **Good-22:** 22 healthy sessions (guardrail — never break healthy sessions to fix noisy ones).
  - **Worst-6 (`CRASH_6`):** `[S5, S9, S11, S13, S16, S22]` — dry-electrode pop-prone / hard sessions.
  - **Fold 4:** `[S13, S14, S15, S16]` — historically hardest fold.
- **Mandatory Guards:**
  - `10×` uniform scale-invariance unit test on every new feature/model pipeline (`< 1e-6` diff).
  - `348/348` exact prediction parity check between training OOF/test `.npz` probabilities and offline inference submissions.
  - Zero in-sample target-encoded features (`assert not any(c.startswith("mdm_"))`).

---

## 3. Complete Verified Experiment Scoreboard (`experiments_log.csv`)

| Exp ID | Architecture / Key Change | 28-Sess CV | Good-22 | Worst-6 | Fold 4 | Public LB | **Final Private LB** | Kaggle Ref / Dataset |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **exp1** | Baseline (`20 Hz HP` + raw scale + `Ridge` Stage-1 + `LGB/XGB`) | `0.4560` | — | — | `0.1798` | `0.37968` | `0.45847` | `58600850` / `aura-models-exp1` |
| **exp2** | Clean `43–57 Hz Notch + CAR` (`191` scale-inv cols) + `LGB/CAT/XGB/1D-NN` | `0.5640` | — | — | `0.3538` | `0.56877` | `0.64856` | `59154116` / `aura-models-exp2` |
| **exp3** | `+192` raw spectral peak/crest/P2P cols — *Rejected on CV* | `0.5575` | — | — | `0.3533` | — | — | `aura-models-exp3` |
| **exp4** | `Polars` + **1-Band Riem `SPD(8)` (36)** + `Block-PCA (10)` + `P2P` | `0.6131` | `0.7043` | `0.2445` | `0.4271` | `0.67862` | `0.71378` | `59195565` / `aura-models-exp4` |
| **exp5** | 4-Band FB-Riem + in-sample `MDM` — *Rejected (target leak)* | `0.6018` | — | — | `0.4112` | — | — | `aura-models-exp5` |
| **exp6** | Clean Unsupervised **4-Band FB-Riem (`144`, 0 MDM)** | `0.6146` | `0.7099` | `0.2269` | `0.4162` | `0.65969` | `0.74077` | `59198542` / `aura-models-exp6` |
| **exp4+6** | 50/50 Meta-Blend (`Exp 4 + Exp 6`) | `0.6227` | `0.7166` | `0.2445` | `0.4544` | **`0.69314`** | `0.72471` | `59199965` |
| **exp7** | **`CMR + 100 Hz Notch + ±3.5 MAD` 4-Band FB-Riem (`0` Stage-1) + 3-Seed `LGB/CAT/XGB` + 2-Seed `1D-NN`** | `0.6436` | `0.7288` | `0.3114` | `0.4586` | `0.56661` | `0.75718` | `59244325` / `aura-models-exp7` |
| **exp4_ms** | Exp 4 Multi-Seed (`3× GBDT + 5× 1D-NN`) — *Rejected on CV* | `0.6090` | — | — | `0.4178` | — | — | `aura-models-exp4-ms` |
| **exp8_dl** | Solo 3-Seed `Aura2DSpectroSEDNet` (`8×32×48` STFT + IMU + LUPI) | `0.5644` | `0.6441` | `0.2657` | `0.3889` | `0.56743` | `0.55232` | `59252075` / `aura-models-exp8-dl` |
| **exp4+6+8** | 35% Exp 4 + 35% Exp 6 + 30% Exp 8 DL | `0.6359` | `0.7303` | `0.2671` | `0.4558` | `0.68633` | `0.72203` | `59252561` |
| **exp8b_dl** | **Solo 3-Seed `AuraTriModalNet`** (`16ch Log-STFT+PCEN` + `6ch IMU` + `199-d 4-Band SPD(8)+Static` + ModDrop + Mixup + LUPI) | `0.6328` | `0.7126` | **`0.3182`** | `0.4538` | `0.62339` | **`0.72557`** | `59289826` / `aura-models-exp8b-dl` |
| **exp7+8** | 75% Exp 7 + 25% Exp 8 (`2D-STFT` DL) | **`0.6615`** | **`0.7514`** | `0.3147` | **`0.4712`** | `0.59028` | `0.75213` | `59289846` |
| **exp7+8b+8** | 65% Exp 7 + 20% Exp 8b + 15% Exp 8 | `0.6608` | `0.7493` | `0.3173` | `0.4427` | `0.60997` | `0.75171` | `59289867` |
| **exp7+8b** | **70% Exp 7 (`CMR+MAD` GBDT) + 30% Exp 8b (`Tri-Modal` DL)** | `0.6540` | `0.7435` | `0.3024` | `0.4443` | `0.59580` | **`0.76828`** | `59289885` (**All-Time #1!**) |

---

## 4. Core Scientific Breakthroughs & Verified Lessons (Do Not Lose These!)

1. **Dry-Electrode Impulse Pops & `CMR + 100 Hz Notch + ±3.5 MAD` (`B7` $\rightarrow$ `Exp 7`):**
   - Audit (`exp6_audit_and_safe_ablations.ipynb`) proved severe impulse pops in crash sessions & test files (`S13`: Med `17.57`, P90 `38.58`, Kurt `6.44`; `S16`: Med `10.61`, P90 `13.42`, Kurt `7.96`; `S9`: Med `11.99`, P90 `21.58`, Kurt `3.92`; `test_2`: Med `14.24`, P90 `22.04`, Kurt `4.67`; `test_5`: Med `9.34`, P90 `12.67`, Kurt `6.03` vs `Good-22`: Med `6.90`, P90 `13.71`, Kurt `1.63`).
   - Under `CAR`, a single-channel spike of amplitude $A$ leaves $7A/8$ on the source channel and injects $-A/8$ onto each of the 7 other channels; `CMR` (median) prevents cross-channel smearing.
   - **Exact isolated preprocessing trade-off (`B1 -> B7`):** Against `B1` (`0` optical cols), `B7` (`100 Hz notch + CMR + ±3.5 MAD` covariance clipping combined) lifted **Worst-6 F1 by `+0.0614`** (`0.2495 -> 0.3109`), cut **`S5` false `point` predictions from `45` to `18`**, and lowered **Good-22 F1 by `0.0037`** (`0.7207 -> 0.7170`).
2. **Riemannian `SPD(8)` Tangent Space Geometry:**
   - Trace-normalized $8\times 8$ covariance projected to the flat tangent space at the unsupervised Log-Euclidean Fréchet mean (fit on 24 train sessions, zero labels) accounted for `31.7%` (`Exp 4`, 1-band) and `47.6%` (`Exp 6`, 4-band) of LightGBM tree split gain.
3. **Deep Learning Breakthrough (`Exp 8` $\rightarrow$ `Exp 8b`):**
   - BirdCLEF transfer (`Linear Log-STFT`, `SED` attention, `SpecAugment`, `Mixup`, `ChannelDrop`, `PCEN`) + `199-d` 4-Band `SPD(8)` + `1D-IMU` + `Modality Dropout` + `LUPI` optical auxiliary head (`AuraTriModalNet`, `608-d` fusion) lifted solo DL from `0.4421` (`Exp 4 1D-NN`) $\rightarrow$ `0.5644` (`Exp 8`) $\rightarrow$ **`0.6328` CV / `0.72557` Private LB / `0.3182` All-Time #1 Worst-6** (`Exp 8b`).
4. **CV vs. Public/Private LB Nuance:**
   - 28-session CV reliably tracked **broad multi-generation progress** (`Exp 1 -> Exp 7 -> final blends`), while Public LB was noisy (`Exp 7` = `0.56661` Pub vs `0.75718` Priv).
   - **Subtlety on final blends:** `Exp 7+8 (75/25)` had the highest CV (`0.6615 -> 0.75213` Priv), whereas `Exp 7+8b (70/30)` had slightly lower CV (`0.6540`) yet achieved our best Private LB (**`0.76828`**) because `Exp 8b` Solo (`0.72557` Priv) was far stronger than `Exp 8` Solo (`0.55232` Priv).
5. **Verified Dead Ends (Do Not Repeat):**
   - `Exp 3` raw `+120` spectral peaks (`-0.0065`); `Exp 5` in-sample `MDM` (target leak); `Exp 4_ms` (`5×` NN smoothing hurt blend); `±1` cyclic channel shift (`ch1..8` are NOT a simple physical ring: neighbor corr `0.4227 <` opposite `0.4560`); `B3/B4/B5/B6/B8` ablations; dividing already-dimensionless stats (`skew`, `kurt`, `entropy`) by `rms_c` (re-injects $1/g_c$ impedance leakage).

---

## 5. Complete Workspace File Map

- **Primary Study & Reference Document (Start Here!):**
  - `Aura_EMG_Complete_Study_Masterbook.md` — Unified 11-section report (`970` lines, `25` embedded PNGs, `3` editable `.drawio` flowcharts, full math/DSP/EDA/experiments/Q&A/business & closed-loop design).
  - Companion legacy summaries (with redirect banners): `Aura_EMG_Knowledge_Base.md`, `EMG_Preprocessing_Worked_Example.md`.
- **Diagrams & Visual Figures:**
  - `diagrams/`: `ml_pipeline_evolution_flow.drawio`, `edge_embodiment_deployment_flow.drawio`, `closed_loop_system_architecture.drawio`.
  - `masterbook_figures/`: 8 publication-grade PNGs (5 analytical charts + 3 rendered `.drawio` previews).
  - `exp1_feature_plots/` + root PNGs: EDA, TreeSHAP (`fig_treeshap_worst_sessions_audit.png`), ablation (`fig_audit_ablations_exp6.png`), CV, PSD, and `Fig 01–10` plots.
- **Notebooks & Tracking:**
  - Training: `training_pipeline_exp1.ipynb` through `training_pipeline_exp8b_trimodal_dl.ipynb`.
  - Forensics/Ablations: `exp6_treeshap_forensics.ipynb`, `exp6_audit_and_safe_ablations.ipynb`, `aura_emg_deep_eda_and_cv_output.ipynb`.
  - Inference: `inference_kaggle_exp*.ipynb`.
  - Saved OOF/Test Probs & Summaries: `runs/per_model_probs_exp*.npz`, `runs/run_summary_exp*.json`, `runs/treeshap_audit_exp6.json`.
  - Final Submissions: `submissions/submission_exp8b_dl.csv`, `submissions/submission_exp7_exp8b_70_30.csv` (**#1 `0.76828` Priv**), `submissions/submission_exp7_exp8_75_25.csv`, `submissions/submission_exp7_exp8b_exp8_65_20_15.csv`.
  - Experiment Ledger & Helpers: `experiments_log.csv`, `mlflow.db`, `kaggle_utils.py`, `mlflow_tracker.py`.

---

## 6. How to Archive & Move to Your Home PC

1. **What to copy:** Copy this entire workspace folder (`Aura Calibration-Free EMG Challenge`) to your Home PC (e.g., via USB / OneDrive / Google Drive / private Git repo).
   - *Tip:* If raw `.xlsx` competition data files are inside the folder and you want a lightweight archive (`< 50 MB`), you can exclude the raw `.xlsx` files — everything needed for studying, plotting, and local blending lives in the `.md`, `.ipynb`, `.py`, `.csv`, `runs/`, `submissions/`, `diagrams/`, `masterbook_figures/`, and `exp1_feature_plots/` folders!
2. **Kaggle API Token (Security):** Never store your `KAGGLE_API_TOKEN` inside git/markdown. If you ever want to download/submit on Kaggle from your Home PC, set `$env:KAGGLE_API_TOKEN="<your-token>"` in your shell locally.
3. **Optional Future Ideas If You Revisit This Project on Your Home PC:**
   - Train `Exp 8b` on `CMR + 100 Hz Notch + ±3.5 MAD` inputs (matching `Exp 7`'s DSP instead of `CAR`) to see if `Exp 8b` solo climbs past `0.65+` CV / `0.75+` Private LB.
   - Pretrain `AuraTriModalNet` on `EMG-EPN-612` (`612` subjects, `CC BY 4.0`) with random 8-channel permutation and fine-tune on Aura.
   - Export `Exp 7` (`TreeLite`) + `Exp 8b` (`ONNX INT8`) and benchmark real per-update & onset-to-command latency on a laptop CPU or Raspberry Pi / Jetson.
