"""Resource-efficient Dual-Mode Inference Engine for Aura EMG.

- Mode 1 (`edge_fast`): Loads at startup (< 150 MB RSS RAM, ~15-30 ms CPU/window).
  Runs 1-fold compact Exp 7 (LGB + pure-NumPy CatBoost + XGB + 1D-NN) 70%
  + 1-fold Exp 8b (AuraTriModalNet) 30%.
- Mode 2 (`champion_full`): Lazy-loaded on demand. Runs the full 7-fold multi-seed
  Exp 7 (21 LGB + 21 pure-NumPy CAT + 21 XGB + 14 1D-NN) 70%
  + Exp 8b (21 AuraTriModalNet) 30% = exact 0.76828 Private LB champion!
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

from .dsp import CLASSES, apply_stress_perturbation, clean_window_dual, project_tangent_space
from .features import extract_exp7_features, extract_exp8b_features

torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))


def get_rss_mb() -> float:
    """Return current process resident memory (RSS) in MB cleanly across Windows & Linux."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            hproc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 1)
        else:
            with open("/proc/self/statm", encoding="utf-8") as fp:
                pages = int(fp.read().split()[1])
                return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def predict_catboost_numpy(cb_dict: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Bit-exact pure-NumPy evaluator for CatBoost oblivious trees (zero catboost dependency)."""
    X = np.asarray(X, dtype=np.float32)
    N = X.shape[0]
    raw = np.broadcast_to(cb_dict["bias"][None, :], (N, cb_dict["n_cls"])).astype(np.float64).copy()
    for g in cb_dict["groups"]:
        d = g["depth"]
        feats = g["feats"]
        borders = g["borders"]
        leaves = g["leaves"]
        T = feats.shape[0]
        if d == 0:
            raw += leaves[:, 0, :].sum(axis=0)[None, :]
            continue
        X_sel = X[:, feats]
        bits = (X_sel > borders[None, :, :]).astype(np.int32)
        weights = (1 << np.arange(d, dtype=np.int32))[None, None, :]
        leaf_idx = np.sum(bits * weights, axis=2)
        t_idx = np.arange(T, dtype=np.int32)[None, :]
        raw += leaves[t_idx, leaf_idx, :].sum(axis=1)
    raw = raw * cb_dict["scale"]
    raw -= raw.max(axis=1, keepdims=True)
    ex = np.exp(raw)
    return (ex / ex.sum(axis=1, keepdims=True)).astype(np.float64)


# ---------------------------------------------------------------------------
# PyTorch Architectures (Bit-exact to training_pipeline_exp7 & exp8b)
# ---------------------------------------------------------------------------
class SEBlock1D(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, c // r), nn.ReLU(True), nn.Linear(c // r, c), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)


class ResBlock1DSE(nn.Module):
    def __init__(self, inc: int, outc: int, k: int = 5, s: int = 1, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(inc, outc, k, stride=s, padding=k // 2, bias=False),
            nn.BatchNorm1d(outc),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(outc, outc, k, stride=1, padding=k // 2, bias=False),
            nn.BatchNorm1d(outc),
            SEBlock1D(outc),
        )
        self.sc = (
            nn.Sequential(nn.Conv1d(inc, outc, 1, stride=s, bias=False), nn.BatchNorm1d(outc))
            if (inc != outc or s != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.net(x) + self.sc(x))


class AuraSEResNetBiGRU(nn.Module):
    def __init__(self, in_c: int = 22, n_cls: int = 6, n_aux: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_c, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64), nn.GELU()
        )
        self.b1 = ResBlock1DSE(64, 64, 5, 2)
        self.b2 = ResBlock1DSE(64, 128, 5, 2)
        self.b3 = ResBlock1DSE(128, 128, 3, 1)
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.head_cls = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_cls)
        )
        self.head_aux = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, n_aux))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        g, _ = self.gru(h.permute(0, 2, 1))
        feat = torch.cat([g.mean(dim=1), g.max(dim=1)[0]], dim=-1)
        return self.head_cls(feat), self.head_aux(feat)


class SE2D(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, max(c // r, 4)), nn.ReLU(True), nn.Linear(max(c // r, 4), c), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)


class ResBlock2D(nn.Module):
    def __init__(self, inc: int, outc: int, stride: tuple[int, int] = (1, 1), drop: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inc, outc, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.GELU(),
            nn.Dropout2d(drop),
            nn.Conv2d(outc, outc, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            SE2D(outc),
        )
        self.sc = (
            nn.Sequential(nn.Conv2d(inc, outc, 1, stride=stride, bias=False), nn.BatchNorm2d(outc))
            if (inc != outc or stride != (1, 1))
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.net(x) + self.sc(x))


class ResBlock1DSimple(nn.Module):
    def __init__(self, inc: int, outc: int, k: int = 5, s: int = 1, drop: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(inc, outc, k, stride=s, padding=k // 2, bias=False),
            nn.BatchNorm1d(outc),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(outc, outc, k, stride=1, padding=k // 2, bias=False),
            nn.BatchNorm1d(outc),
        )
        self.sc = (
            nn.Sequential(nn.Conv1d(inc, outc, 1, stride=s, bias=False), nn.BatchNorm1d(outc))
            if (inc != outc or s != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.net(x) + self.sc(x))


class AuraTriModalNet(nn.Module):
    def __init__(self, geo_dim: int = 199, n_cls: int = 6, n_aux: int = 8):
        super().__init__()
        self.emg_stem = nn.Sequential(
            nn.Conv2d(16, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.GELU()
        )
        self.e1 = ResBlock2D(48, 64, stride=(2, 2))
        self.e2 = ResBlock2D(64, 112, stride=(2, 2))
        self.e3 = ResBlock2D(112, 160, stride=(2, 1))
        self.sed_att = nn.Sequential(nn.Linear(160, 64), nn.Tanh(), nn.Linear(64, 1))

        self.imu_stem = nn.Sequential(
            nn.Conv1d(6, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.GELU()
        )
        self.i1 = ResBlock1DSimple(32, 48, k=5, s=2)
        self.i2 = ResBlock1DSimple(48, 64, k=5, s=2)

        self.geo_in = nn.Sequential(
            nn.Linear(geo_dim, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.35)
        )
        self.geo_res = nn.Sequential(
            nn.Linear(160, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(160, 160),
            nn.LayerNorm(160),
        )

        self.fuse_norm = nn.LayerNorm(608)
        self.head_cls = nn.Sequential(
            nn.Dropout(0.40),
            nn.Linear(608, 160),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(160, n_cls),
        )
        self.head_aux = nn.Sequential(nn.Linear(608, 64), nn.GELU(), nn.Linear(64, n_aux))

    def forward(
        self, sp: torch.Tensor, im: torch.Tensor, geo: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.e3(self.e2(self.e1(self.emg_stem(sp))))
        h_t = h.mean(dim=2).permute(0, 2, 1)
        att_w = F.softmax(self.sed_att(h_t), dim=1)
        emg_feat = torch.cat([torch.sum(h_t * att_w, dim=1), h_t.max(dim=1)[0]], dim=-1)

        hi = self.i2(self.i1(self.imu_stem(im)))
        imu_feat = torch.cat([hi.mean(dim=-1), hi.max(dim=-1)[0]], dim=-1)

        g0 = self.geo_in(geo)
        geo_feat = F.silu(g0 + self.geo_res(g0))
        feat = self.fuse_norm(torch.cat([emg_feat, imu_feat, geo_feat], dim=-1))
        return self.head_cls(feat), self.head_aux(feat)


def _load_fp16_state(net: nn.Module, st_fp16: dict[str, torch.Tensor]) -> nn.Module:
    st_fp32 = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in st_fp16.items()}
    net.load_state_dict(st_fp32)
    net.eval()
    return net


class _LoadedTier:
    """Holds one loaded model tier (either edge_fast 1x1 or champion_full 7x3)."""

    def __init__(self, exp7_path: Path, exp8b_path: Path):
        with open(exp7_path, "rb") as f:
            b7 = pickle.load(f)
        b8b = torch.load(exp8b_path, map_location="cpu", weights_only=False)

        self.dsp_config = b7["dsp_config"]
        self.nn_mad_k = float(b7["nn_mad_k"])
        self.seq_len = int(b7["SEQ_LEN"])
        self.core_cols: list[str] = list(b7["core_cols"])
        self.refs7: np.ndarray = b7["fold_band_refs"]
        self.n_folds7 = len(self.refs7)

        self.lgb_boosters = [
            [lgb.Booster(model_str=s) for s in fold_s] for fold_s in b7["lgb_strs"]
        ]
        self.xgb_boosters = []
        for fold_u in b7["xgb_ubjs"]:
            f_list = []
            for raw_b in fold_u:
                bst = xgb.Booster()
                bst.load_model(bytearray(raw_b))
                bst.set_param({"nthread": 2})
                f_list.append(bst)
            self.xgb_boosters.append(f_list)
        self.cat_nps = b7["cat_np"]
        self.nn7_models = [
            [_load_fp16_state(AuraSEResNetBiGRU(22, 6, 8), st) for st in fold_st]
            for fold_st in b7["nn_fp16"]
        ]

        self.refs8b: np.ndarray = b8b["fold_band_refs"]
        self.sc_means8b: np.ndarray = b8b["scaler_means"]
        self.sc_scales8b: np.ndarray = b8b["scaler_scales"]
        self.geo_dim8b = int(b8b["geo_dim"])
        self.n_folds8b = len(self.refs8b)
        self.dl8b_models = [
            [_load_fp16_state(AuraTriModalNet(self.geo_dim8b, 6, 8), st) for st in fold_st]
            for fold_st in b8b["dl_fp16"]
        ]


class AuraInferenceEngine:
    """Dual-mode inference engine with lazy Champion loading for tiny default memory footprint."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self._tiers: dict[str, _LoadedTier] = {}
        self.available_modes: list[str] = []

        if (self.artifacts_dir / "exp7_edge_fast.pkl").exists() and (
            self.artifacts_dir / "exp8b_edge_fast_fp16.pt"
        ).exists():
            self.available_modes.append("edge_fast")
            # Eager-load ONLY the tiny Edge Fast tier at startup!
            self._get_tier("edge_fast")

        if (self.artifacts_dir / "exp7_full_portable.pkl").exists() and (
            self.artifacts_dir / "exp8b_full_fp16.pt"
        ).exists():
            self.available_modes.append("champion_full")

    def _get_tier(self, mode: str) -> _LoadedTier:
        if mode not in self._tiers:
            if mode == "edge_fast":
                self._tiers[mode] = _LoadedTier(
                    self.artifacts_dir / "exp7_edge_fast.pkl",
                    self.artifacts_dir / "exp8b_edge_fast_fp16.pt",
                )
            elif mode == "champion_full":
                self._tiers[mode] = _LoadedTier(
                    self.artifacts_dir / "exp7_full_portable.pkl",
                    self.artifacts_dir / "exp8b_full_fp16.pt",
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")
        return self._tiers[mode]

    def predict_window(
        self,
        t_arr: np.ndarray,
        imu_new_arr: np.ndarray,
        emg_raw: np.ndarray,
        imu_raw: np.ndarray,
        mode: str = "edge_fast",
        gain_mult: float = 1.0,
        pop_sigma: float = 0.0,
        pop_channel: int = 0,
        waveform_view: str = "cmr_mad",
    ) -> dict[str, Any]:
        if mode not in self.available_modes:
            mode = self.available_modes[0]
        tier = self._get_tier(mode)

        # 1. Single-Window DSP (+ optional live stress-test perturbation)
        t0 = time.perf_counter()
        emg_in = apply_stress_perturbation(
            emg_raw, gain_mult=gain_mult, pop_sigma=pop_sigma, pop_channel=pop_channel
        )
        win = clean_window_dual(t_arr, imu_new_arr, emg_in, imu_raw)
        t1 = time.perf_counter()

        # 2. Dual-Branch Feature Extraction (Exp 7 CMR+MAD + Exp 8b Tri-Modal)
        x_core7, c_fb7, x_seq7, ui_tel = extract_exp7_features(
            win,
            core_cols=tier.core_cols,
            use_100hz=bool(tier.dsp_config.get("use_100hz", True)),
            mad_k_cov=float(tier.dsp_config.get("mad_k_cov", 3.5)),
            mad_k_core=tier.dsp_config.get("mad_k_core", None),
            nn_mad_k=tier.nn_mad_k,
            seq_len=tier.seq_len,
        )
        sp8b, im8b, c_fb8b, st8b = extract_exp8b_features(win)
        t2 = time.perf_counter()

        # 3. Real Model Inference (70% Exp 7 + 30% Exp 8b)
        p_lgb = np.zeros((1, 6), dtype=np.float64)
        p_cat = np.zeros((1, 6), dtype=np.float64)
        p_xgb = np.zeros((1, 6), dtype=np.float64)
        p_nn7 = np.zeros((1, 6), dtype=np.float64)
        x_seq_t = torch.from_numpy(x_seq7)

        with torch.inference_mode():
            for f in range(tier.n_folds7):
                r7 = np.hstack(
                    [project_tangent_space(c_fb7[:, b], tier.refs7[f, b]) for b in range(4)]
                )
                x_tab = np.hstack([x_core7, r7])
                dmat = xgb.DMatrix(x_tab)

                n_lgb = len(tier.lgb_boosters[f])
                for m in tier.lgb_boosters[f]:
                    p_lgb += m.predict(x_tab) / (tier.n_folds7 * n_lgb)

                n_cat = len(tier.cat_nps[f])
                for cb in tier.cat_nps[f]:
                    p_cat += predict_catboost_numpy(cb, x_tab) / (tier.n_folds7 * n_cat)

                n_xgb = len(tier.xgb_boosters[f])
                for xm in tier.xgb_boosters[f]:
                    p_xgb += xm.predict(dmat).reshape(1, 6) / (tier.n_folds7 * n_xgb)

                n_nn = len(tier.nn7_models[f])
                for net in tier.nn7_models[f]:
                    p_nn7 += F.softmax(net(x_seq_t)[0], dim=-1).numpy() / (tier.n_folds7 * n_nn)

            p_exp7 = 0.30 * p_lgb + 0.30 * p_cat + 0.20 * p_xgb + 0.20 * p_nn7

            p_exp8b = np.zeros((1, 6), dtype=np.float64)
            sp_t = torch.from_numpy(sp8b)
            im_t = torch.from_numpy(im8b)
            for f in range(tier.n_folds8b):
                r8b = np.hstack(
                    [project_tangent_space(c_fb8b[:, b], tier.refs8b[f, b]) for b in range(4)]
                )
                g_raw = np.hstack([r8b, st8b])
                g_std = np.clip(
                    (g_raw - tier.sc_means8b[f]) / (tier.sc_scales8b[f] + 1e-12), -6.0, 6.0
                ).astype(np.float32)
                g_t = torch.from_numpy(g_std)
                n_dl = len(tier.dl8b_models[f])
                for net in tier.dl8b_models[f]:
                    p_exp8b += F.softmax(net(sp_t, im_t, g_t)[0], dim=-1).numpy() / (
                        tier.n_folds8b * n_dl
                    )

        p_blend = (0.70 * p_exp7 + 0.30 * p_exp8b)[0]
        p_exp7_1d = p_exp7[0]
        p_exp8b_1d = p_exp8b[0]
        t3 = time.perf_counter()

        # Prepare compact visualization slices (~120 time points for silky 60fps Canvas!)
        view_map = {"raw_det": "emg_raw_det", "car": "emg_car", "cmr_mad": "emg_cmr_mad"}
        wave = win[view_map.get(waveform_view, "emg_cmr_mad")]
        idx_ds = np.linspace(0, len(wave) - 1, min(120, len(wave))).astype(int)
        wave_ds = wave[idx_ds]
        # Normalize visually per-window so 10x gain shows clean waveform amplitude
        vis_scale = float(np.percentile(np.abs(wave_ds), 98)) + 1e-6
        wave_vis = np.clip(wave_ds / vis_scale, -2.5, 2.5).T

        # Channel 2 (index 1, unaffected by ch1 pop!) CAR vs CMR comparison for Stress-Test proof
        cmp_ch = 1 if pop_channel != 1 else 2
        ch_scale = float(np.percentile(np.abs(win["emg_cmr_mad"][idx_ds, cmp_ch]), 98)) + 1e-6
        car_cmp = np.clip(win["emg_car"][idx_ds, cmp_ch] / ch_scale, -4.5, 4.5)
        cmr_cmp = np.clip(win["emg_cmr_mad"][idx_ds, cmp_ch] / ch_scale, -4.5, 4.5)

        imu_abs = np.mean(np.abs(win["imu"]), axis=0)
        imu_norm = (imu_abs / (np.max(imu_abs) + 1e-6)).tolist()

        pred_idx = int(np.argmax(p_blend))
        return {
            "predicted_gesture": CLASSES[pred_idx],
            "confidence": round(float(p_blend[pred_idx]), 4),
            "probabilities": {c: round(float(p_blend[i]), 4) for i, c in enumerate(CLASSES)},
            "exp7_probabilities": {c: round(float(p_exp7_1d[i]), 4) for i, c in enumerate(CLASSES)},
            "exp8b_probabilities": {
                c: round(float(p_exp8b_1d[i]), 4) for i, c in enumerate(CLASSES)
            },
            "pop_mad_peak": round(float(win["pop_mad_peak"]), 2),
            "ui_telemetry": ui_tel,
            "latency": {
                "dsp_ms": round((t1 - t0) * 1000.0, 2),
                "features_ms": round((t2 - t1) * 1000.0, 2),
                "inference_ms": round((t3 - t2) * 1000.0, 2),
                "total_per_update_ms": round((t3 - t0) * 1000.0, 2),
                "rss_memory_mb": get_rss_mb(),
                "mode": mode,
            },
            "emg_waveform": np.round(wave_vis, 3).tolist(),
            "emg_car_ch2": np.round(car_cmp, 3).tolist(),
            "emg_cmr_ch2": np.round(cmr_cmp, 3).tolist(),
            "spd_matrix": np.round(c_fb7[0, 0], 3).tolist(),
            "imu_summary": [round(float(v), 3) for v in imu_norm],
        }
