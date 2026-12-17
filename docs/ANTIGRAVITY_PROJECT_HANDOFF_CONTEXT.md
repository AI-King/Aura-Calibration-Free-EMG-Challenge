# Antigravity Project Handoff & Conversation Context — Aura: Calibration-Free EMG Challenge

> **How to resume this exact conversation on your Home PC:**
> 1. Either clone `https://github.com/AI-King/Aura-Calibration-Free-EMG-Challenge` OR unzip `Aura_Calibration-Free_EMG_Challenge_Full_Package.zip` from Google Drive (`Aura Calibration-Free EMG Challenge/`).
> 2. Open the project folder in Antigravity and start a new chat with:
> ```text
> Read docs/ANTIGRAVITY_PROJECT_HANDOFF_CONTEXT.md to load our full project context, decisions, production demo app details, and experiment history. Refer to Aura_EMG_Complete_Study_Masterbook.md whenever I ask deep math, DSP, EDA, or business/architecture questions.
> ```

---

## 1. Project Identity, Repositories & Working Style

- **GitHub Repository (Personal `AI-King`):** `https://github.com/AI-King/Aura-Calibration-Free-EMG-Challenge` (`main` branch, production-organized, Ruff + GitHub Actions CI passing).
  - *Note:* Never push this project to any office/Wonderbiz GitHub account.
- **Google Drive Backup Folder:** `Aura Calibration-Free EMG Challenge` (on `patil.mukesh230@gmail.com`).
- **Competition:** *Aura: Calibration-Free EMG Challenge* (`vr-calibration-free-emg-challenge-pieeg`) — closed; Kaggle late submissions still score both **Public LB** and **Final Private LB**.
- **Task:** 6-class hand gesture classification (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from single `1.4s` forearm wearable windows:
  - **8-channel dry sEMG** (`ch1..ch8` at `~228.7 Hz`, `~320` rows/window)
  - **6-axis wrist IMU** (`ax, ay, az, gx, gy, gz` at `~92.89 Hz`, updated on `40.6%` of rows via `imu_new == 1`)
  - **Training set:** 28 continuous session Excel files (`train_1..28.xlsx`, `5,038` overlapping train windows, `2,015` clean non-overlapping val windows) + privileged optical camera curls (`LUPI` auxiliary supervision only).
  - **Test set:** 5 pre-cut session files (`test_1=60, test_2=58, test_3=110, test_4=60, test_5=60` = `348` actions).
- **Evaluation Metric:** Unweighted **Macro-Averaged F1 Score** across all 6 classes (`1/6` weight each).
- **Core Scientific Boundary:** **100% strictly single-window causality, zero dataset leaks, zero test-file adaptation.**
- **User Preferences & Engineering Habits:**
  - Offload heavy Excel loading / model training to Kaggle/Colab GPUs; keep local runs lightweight.
  - Strict scientific honesty: never overclaim latency, accuracy, or unverified splits; visually verify all generated images; keep UI **classic monochrome** (no rainbow colors, no emojis, forearm armband rather than wrist, `"Body Sweat"` instead of `"Workout Sweat"`, natural `1.4s` replay pace).

---

## 2. Complete Verified Experiment Scoreboard (`experiments/experiments_log.csv`)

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

## 3. Core Scientific & Business Findings (Conversation Decisions)

1. **Dry-Electrode Impulse Pops & `B7` (`CMR + 100 Hz Notch + ±3.5 MAD`):**
   - Against `B1` (`0` optical cols), `B7` lifted **Worst-6 F1 by `+0.0614`** (`0.2495 -> 0.3109`), cut **`S5` false `point` predictions from `45` to `18`**, and lowered **Good-22 F1 by `0.0037`**.
   - Under `CAR`, a single-channel spike of amplitude $A$ leaves $7A/8$ on the source channel and injects $-A/8$ onto each of the 7 other channels; `CMR` eliminates cross-channel bleed.
2. **Riemannian `SPD(8)` Geometry:** Accounted for `31.7%` (`Exp 4`) and `47.6%` (`Exp 6`) of LightGBM tree split gain.
3. **Deep Learning Breakthrough (`Exp 8 -> Exp 8b`):** `AuraTriModalNet` (`608-d` fusion) reached `0.6328` CV / `0.72557` Private LB / `0.3182` All-Time #1 Worst-6 with zero trees.
4. **Real-World Company & ROI Reality Check (§10.4 of Masterbook):**
   - **Strongest human-worn ROI:** AR/VR spatial computing (industry converged on wristbands for all-day wear under sleeves — *Meta Neural Band* Sept 2025, *Mudra Link*) and myoelectric prosthetics (*Ottobock*). *Thalmic Myo* forearm band was discontinued Oct 2018 due to sleeve/wearability/calibration friction.
   - **Harsh Process/Chemical Plants:** Human armbands are unviable on dusty/chemical PPE plant floors; true Industry 4.0 ROI transfers this exact DSP + Riemannian `SPD` + `PCEN` DL stack to **machine-mounted vibration & 3-phase current (`CT`) sensors** on rotating plant equipment.

---

## 4. Production Demo App (`aura_demo_app/`) — Built, Tested & Verified

- **Frontend:** React 18 + TypeScript + Vite (`55.39 kB` gzipped in `aura_demo_app/static/`), **4 classic monochrome themes** (`Obsidian`, `Porcelain`, `Slate`, `Sandstone`), 2-board layout (`1 · Forearm Armband` with 8 monochrome luminance pods, calm `rAF` muscle-pulse envelope, `Body Sweat` & `Bump Armband` sliders + `2 · Detected Gesture` with bespoke SVG hand poses showing `Raw prediction` vs. `Confirmed (K=3)`), `Replay` controls (`0.5× = 2400 ms`, `1× = 1400 ms`, `2× = 700 ms`), and collapsible `Pro View` (`CAR vs. Robust Preprocessing`, `8×8 Full-Band Regularized Covariance`, `Edge Fast` vs `Champion 0.768`, 1-click Speed Test).
- **Backend:** FastAPI + Async WebSocket (`control_seq` + `asyncio.Event` race-free state machine; paused redraws do NOT advance confirmation streak), pure-NumPy CatBoost oblivious-tree compiler (`< 1e-6` parity, zero `catboost` wheel), `FP16` PyTorch CPU (`15.2 MB` Edge Fast assets included in repo; `~187 MB` live RSS RAM).
- **Champion Full Bundle (Optional):** Download `exp7_full_portable.pkl` (`204 MB`) & `exp8b_full_fp16.pt` (`40 MB`) from Kaggle dataset `speedforceyt/aura-production-demo-bundle` via `aura_demo_app/scripts/download_bundle.py` to reproduce **`348/348` submitted Kaggle gesture labels**.
- **CI & Automated Tests:** `pyproject.toml` (Ruff + pytest) + `.github/workflows/ci.yml` — `ruff check .` (0 errors), `ruff format --check .` (17/17 clean), `pytest` (**6/6 passed**, including `10×` scale invariance, consecutive-streak debouncer, and bounded WebSocket paused-redraw regression), `npx tsc --noEmit` (0 errors).

---

## 5. Organized Workspace Map

```text
Aura-Calibration-Free-EMG-Challenge/
├── README.md                                  # Executive portfolio overview
├── Aura_EMG_Complete_Study_Masterbook.md      # Complete 11-section study book (27 images, 0 broken links)
├── pyproject.toml                             # Ruff & pytest configuration
├── .github/workflows/ci.yml                   # GitHub Actions CI (Ruff + pytest + TypeScript/Vite)
├── aura_demo_app/                             # Dockerized React 18 + TypeScript + FastAPI app
├── notebooks/{eda,training,inference}/        # All EDA, Exp 1..8b training, and Kaggle inference notebooks
├── src/                                       # kaggle_utils.py, mlflow_tracker.py
├── docs/                                      # Knowledge Base, Worked Example, Handoff Context, .drawio diagrams
├── figures/{masterbook_figures,exp1_feature_plots,eda_plots}/
└── experiments/                               # experiments_log.csv, runs/, submissions/
```

---

## 6. Quick Commands on Your Home PC

```bash
# 1. Run the live production demo app locally
cd aura_demo_app
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860

# 2. Or run via Docker
cd aura_demo_app && docker compose up --build

# 3. Verify lint, format & tests
ruff check . && ruff format --check .
cd aura_demo_app && pytest -v tests/test_api.py -k "not champion_full"
```

*(Security note: never store `KAGGLE_API_TOKEN` in git/docs; set `$env:KAGGLE_API_TOKEN` locally when submitting or downloading from Kaggle.)*
