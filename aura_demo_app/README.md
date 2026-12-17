# Aura Forearm Armband — Calibration-Free EMG Replay Demo

A production-grade, resource-efficient **prerecorded test-user replay** studio for **8-channel forearm sEMG + 6-axis IMU** gesture decoding built on our **`0.76828` Final Private LB** calibration-free pipeline (**Exp 7 `CMR + 100 Hz Notch + ±3.5 MAD` 4-Band Riemannian `SPD(8)`** + **Exp 8b `AuraTriModalNet` Deep Learning**, 100% strictly single-window, zero dataset leaks).

## Key Engineering Highlights

1. **Multi-User Prerecorded Biosignal Replay (`test_1 .. test_5`, `348` real competition windows):**
   - All 5 unseen competition test wearers are packed into a compact **`3.39 MB` `test_users_pack.npz`** (zero Excel/openpyxl runtime overhead).
   - Switch between wearers mid-replay with **0s per-user calibration** (`1×` natural replay defaults to **`1,400 ms`** between prerecorded `1.4s` windows).
   - *Note on kurtosis definitions:* `user_profiles.json` summarizes per-window excess kurtosis using the **median across the 8 channels** before taking the median across windows, whereas the Masterbook audit (`exp6_audit_and_safe_ablations.ipynb`) takes the **mean across the 8 channels** per window before summarizing windows.
2. **Resource-Efficient Dual-Mode Runtime (Zero `catboost` Dependency!):**
   - **CatBoost Oblivious-Tree NumPy Compiler:** All 21 CatBoost multiclass oblivious trees are exported to pure vectorized NumPy arrays (`< 1e-6` exact parity, removing the `~100 MB` `catboost` wheel completely!).
   - **`Edge Fast` Mode (Default at Startup, `15.9 MB` Edge assets = `3.39 MB` data + `12.52 MB` models):** Eager-loads 1 fold × 1 seed of Exp 7 + Exp 8b (`FP16` storage). Local CPU backend benchmarks measured **`~46–66.5 ms`** mean per-update processing (`~186 MB` process RSS RAM).
   - **`Champion Full` Mode (`0.76828` Private LB):** Lazy-loads all 7 folds × multi-seed on demand (`21 LGB + 21 pure-NumPy CAT + 21 XGB + 14 1D-NN + 21 AuraTriModalNet`; local CPU median **`488.44 ms`** over 348 windows) with **348/348 submitted gesture labels reproduced** (note: `fp16` neural weight export can shift raw class probabilities by up to `3.71` percentage points while reproducing all 348 predicted labels).
3. **Interactive Perturbation & Pro View Console:**
   - **Body Sweat (`0.5× -> 10.0×`):** Proves uniform scale invariance live on real EMG windows.
   - **Bump Armband (`0 -> 25× MAD` on `ch1`):** Pro View compares **`CAR (50Hz)`** vs **`Robust (50+100Hz + CMR + ±3.5 MAD)`** preprocessing on Sensor 2, alongside the **`8×8` Full-Band Regularized Covariance** heatmap with color scale.
4. **Honest Latency & Debounce Distinction:**
   - Displays both the **raw window prediction** (which drives the displayed hand/action) and the **server-side `K=3` confirmed gesture** (`τ=0.45`).
   - Measured per-update backend processing time is distinct from gesture-onset-to-command confirmation wait: the **`100–200 ms`** `K=3` confirmation wait assumes the **proposed `50–100 ms` streaming hop** in hardware deployment, whereas this prerecorded replay demo defaults to **`1,400 ms`** between replay updates.

---

## Quick Start (Local)

```bash
cd aura_demo_app
# 1. (If artifacts/ is empty) Download compact bundle from Kaggle:
#    export KAGGLE_API_TOKEN="<your-token>"
#    python scripts/download_bundle.py
# 2. Run automated tests (10x scale-invariance, pop physics, Champion parity, WebSocket):
pytest -v
# 3. Launch live studio:
uvicorn app.main:app --host 127.0.0.1 --port 7860
```
Open **http://127.0.0.1:7860** (Swagger API docs at **http://127.0.0.1:7860/docs**).

## Docker & Free Cloud Deployment (Hugging Face Spaces / Render / Railway)

```bash
docker compose up --build
```
- **Hugging Face Spaces (Docker SDK):** Push `aura_demo_app/` (use `python scripts/download_bundle.py --edge-only` to keep model/data assets to **`15.9 MB`** before Python, CPU PyTorch, LightGBM, XGBoost, and OS layers) — port `7860` is already exposed by default.
- **Render / Railway:** Point to `aura_demo_app/Dockerfile`; container respects `$PORT` automatically.
