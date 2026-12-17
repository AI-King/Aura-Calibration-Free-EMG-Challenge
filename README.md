# Aura: Calibration-Free Forearm sEMG Gesture Decoding

[![Private LB](https://img.shields.io/badge/Kaggle_Private_LB-0.76828_(%2B0.310_vs_Baseline)-0f766e?style=flat-square)](experiments/experiments_log.csv)
[![Best CV](https://img.shields.io/badge/28--Session_Group_CV-0.6615-1d4ed8?style=flat-square)](experiments/experiments_log.csv)
[![CI](https://github.com/AI-King/Aura-Calibration-Free-EMG-Challenge/actions/workflows/ci.yml/badge.svg)](https://github.com/AI-King/Aura-Calibration-Free-EMG-Challenge/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/Code_Style-Ruff-261230?style=flat-square)](pyproject.toml)
[![Frontend](https://img.shields.io/badge/UI-React_18_%2B_TypeScript-0284c7?style=flat-square)](aura_demo_app/frontend)
[![Backend](https://img.shields.io/badge/API-FastAPI_%2B_WebSockets-059669?style=flat-square)](aura_demo_app/app)

> **End-to-end biosignal ML research & production deployment** for the *Aura: Calibration-Free EMG Challenge* (`vr-calibration-free-emg-challenge-pieeg`) — decoding **6 hand gestures** (`rest`, `fist`, `open`, `point`, `pinch`, `thumb-up`) from single `1.4s` forearm wearable windows (`8-ch sEMG + 6-axis IMU`) across **unseen human wearers with zero per-user calibration**.

![Aura Production Demo App — Annotated Architecture & Live UI Walkthrough](figures/masterbook_figures/fig_aura_demo_app_annotated.png)

---

## Key Results & Modeling Progression

All final models operate strictly on **single `1.4s` windows** (zero session-level lookahead, zero calibration, zero test-time leakage), validated on a locked **7-fold session-grouped CV** across 28 training sessions (`2,015` windows) and evaluated by Macro-F1 across 5 unseen test wearers (`348` windows).

| Milestone | Pipeline / Architecture | 28-Session CV | Public LB | **Private LB** | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline (`Exp 1`)** | `20 Hz HP` + raw scale + `Stage-1 Ridge` + `LGB/XGB` | `0.4560` | `0.37968` | `0.45847` | Raw voltage scale leaked (`14%` gain) across users |
| **Scale-Invariant DSP (`Exp 2`)** | `43–57 Hz Notch + CAR` + `191` scale-invariant features | `0.5640` | `0.56877` | `0.64856` | **`+0.1901` Private LB** from strict single-window DSP |
| **Riemannian `SPD(8)` (`Exp 4 -> 6`)** | Unsupervised 1-Band & 4-Band `SPD(8)` Tangent Space | `0.6146` | `0.69314` *(E4+6)* | `0.74077` *(Exp 6)* | `SPD(8)` accounted for `31.7% -> 47.6%` of LGB split gain |
| **Robust `B7` DSP (`Exp 7`)** | `50+100 Hz Notch + CMR + ±3.5 MAD` 4-Band FB-Riem (`0` Stage-1) | `0.6436` | `0.56661` | `0.75718` | **#1 solo pipeline**; `B7` lifted Worst-6 `+0.0614` vs `B1` |
| **Solo Deep Learning (`Exp 8b`)** | 3-Seed `AuraTriModalNet` (`16-ch STFT+PCEN + 1D-IMU + SPD(8) + LUPI`) | `0.6328` | `0.62339` | **`0.72557`** | Zero trees; all-time #1 `Worst-6 = 0.3182` (`+0.1733` vs `Exp 8`) |
| **Highest CV Blend (`Exp 7+8`)** | `75% Exp 7` + `25% Exp 8` (`2D-STFT SED`) | **`0.6615`** | `0.59028` | `0.75213` | Highest local CV (`Good-22 0.7514`, `Fold 4 0.4712`) |
| **Champion (`Exp 7+8b`)** | **`70% Exp 7` (`CMR+MAD` GBDT) + `30% Exp 8b` (`Tri-Modal` DL)** | `0.6540` | `0.59580` | **`0.76828`** | **All-time #1 Private LB (`+0.3098` over Exp 1)** |

![CV vs Public LB vs Private LB Journey](figures/masterbook_figures/fig_journey_cv_public_private_lb.png)

---

## Engineering Highlights

- **Physics-First Signal Processing (`B7` DSP):** Replaced `CAR` with **Common Median Referencing (`CMR`)** + dual `50/100 Hz` notch filtering + `±3.5 MAD` spike clipping so single-electrode contact bumps no longer contaminate the other 7 channels (`-A/8` cross-channel bleed).
- **Unsupervised 4-Band Riemannian `SPD(8)` Geometry:** Projects each window's regularized `8×8` spatial covariance across 4 physiological bands (`20–42`, `42–65`, `65–90`, `90–111 Hz`) onto the SPD tangent space — invariant to linear gain and sweat impedance shifts.
- **Cross-Domain Deep Learning (`BirdCLEF -> sEMG`):** Adapted `2D-STFT + PCEN` bioacoustics spectrograms into a **Tri-Modal Neural Network (`AuraTriModalNet`)** fusing `16-ch` EMG spectrograms, `1D-CNN` wrist IMU kinematics, and `4-band SPD(8)` embeddings with privileged-information (`LUPI`) auxiliary heads.
- **Resource-Efficient Production Serving (`aura_demo_app/`):**
  - Compiled CatBoost symmetric trees into **pure-NumPy vectorized oblivious trees** (`< 1e-6` parity, eliminating the `~150 MB` `catboost` wheel).
  - Stored `Exp 8b` weights in `FP16` PyTorch CPU (`2.01 MB` Edge Fast), keeping total Edge assets at **`15.2 MB`** and live backend RAM at **`~187 MB`**.
  - On-demand **Champion `0.768`** toggle reproduces **`348/348` submitted Kaggle gesture labels**.
  - Race-free monotonic `control_seq` FastAPI WebSocket loop with consecutive-streak `K=3` hysteresis debouncing, covered by **6/6 automated `pytest` tests** (including `10×` Body Sweat scale invariance and bounded-timeout WebSocket regression).

---

## Quickstart — Run the Live Production Demo App

The repository ships with the compact `15.2 MB` **Edge Fast** model & test-user bundle (`aura_demo_app/artifacts/`), so the app runs immediately after cloning.

### Option A: Local Python (Fastest)
```bash
cd aura_demo_app
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
```
Open **http://127.0.0.1:7860** in your browser.

### Option B: Docker (Multi-Stage Node 20 -> Python 3.10-slim)
```bash
cd aura_demo_app
docker compose up --build
```

### Run Quality Checks & Tests
```bash
# Python lint & format checks
ruff check .
ruff format --check .

# Backend API, DSP scale-invariance, debouncer & WebSocket tests
cd aura_demo_app && pytest -v tests/test_api.py -k "not champion_full"

# Frontend TypeScript check & production build
cd aura_demo_app/frontend && npx tsc --noEmit && npm run build
```

*(Optional: to enable the full `0.768` ensemble toggle locally, download `exp7_full_portable.pkl` and `exp8b_full_fp16.pt` from Kaggle dataset `speedforceyt/aura-production-demo-bundle` using `aura_demo_app/scripts/download_bundle.py`.)*

---

## Repository Structure

```text
Aura-Calibration-Free-EMG-Challenge/
├── README.md                                  # Executive portfolio overview (you are here)
├── Aura_EMG_Complete_Study_Masterbook.md      # Complete 11-section technical & business study book
├── pyproject.toml                             # Ruff lint/format & pytest configuration
├── .github/workflows/ci.yml                   # GitHub Actions CI (Ruff + pytest + TypeScript/Vite)
├── aura_demo_app/                             # Production Dockerized web app (React 18 + TS + FastAPI)
│   ├── app/                                   # DSP, features, pure-NumPy/PyTorch inference, WebSocket API
│   ├── frontend/                              # React 18 + TypeScript + Vite source (4 monochrome themes)
│   ├── static/                                # Pre-built 55 kB gzipped frontend bundle
│   ├── artifacts/                             # 15.2 MB Edge Fast weights + 5 unseen Kaggle test wearers
│   ├── tests/                                 # Automated pytest suite (API, 10x invariance, debouncer, WS)
│   └── Dockerfile & docker-compose.yml        # Multi-stage containerization
├── notebooks/
│   ├── eda/                                   # Deep EDA, Exp 1 feature forensics, TreeSHAP & safe ablations
│   ├── training/                              # Exp 1 -> Exp 8b reproducible training pipelines
│   └── inference/                             # Offline Kaggle CPU inference & ensemble blending notebooks
├── src/                                       # Reusable Kaggle & MLflow experiment tracking utilities
├── docs/                                      # Knowledge Base, Worked Example, Handoff Context, .drawio sources
├── figures/                                   # All 27 publication-grade figures (masterbook, EDA, Exp 1)
└── experiments/                               # Complete metric ledger (experiments_log.csv), runs/, submissions/
```

---

## Deep-Dive Documentation

- **[Aura_EMG_Complete_Study_Masterbook.md](Aura_EMG_Complete_Study_Masterbook.md)** — Full 11-section study book covering competition physics, 6 formal hypothesis tests, LIP/Parseval proofs, Riemannian `SPD(8)` geometry, TreeSHAP forensics, `BirdCLEF -> sEMG` deep learning, real-world company/ROI analysis, and the annotated production app walkthrough.
- **[aura_demo_app/README.md](aura_demo_app/README.md)** — API endpoints, WebSocket protocol, benchmark methodology, and Docker deployment guide.
- **[docs/Aura_EMG_Knowledge_Base.md](docs/Aura_EMG_Knowledge_Base.md)** — Fast revision sheet & experiment table.
- **[docs/EMG_Preprocessing_Worked_Example.md](docs/EMG_Preprocessing_Worked_Example.md)** — Step-by-step numerical DSP worked example (`Person A vs. Person B`).
