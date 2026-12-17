"""Bit-exact feature extraction for Exp 7 (CMR+MAD 4-Band FB-Riem + 199 Core + 1D Seq)
and Exp 8b (16ch Log-STFT + PCEN + 6ch IMU + 4-Band SPD(8) + 55-d Static).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

from .dsp import (
    FS_EMG,
    IMU_COLS,
    SOS_FB_HIGH,
    SOS_FB_LOW,
    SOS_FB_MID,
    trace_norm_spd,
    winsorize_mad_np,
)

EMG_LEN = 320
IMU_LEN = 140
SPEC_F, SPEC_T = 32, 48


def _dedup_by_time_np(t_arr: np.ndarray, val_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(t_arr, kind="mergesort")
    t_s, v_s = t_arr[order], val_mat[order]
    t_u, idx, counts = np.unique(t_s, return_index=True, return_counts=True)
    if len(t_u) == len(t_s):
        return t_u, v_s
    return t_u, np.add.reduceat(v_s, idx, axis=0) / counts[:, None]


def _uniform_imu_all_np(win: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_arr, in_arr, imu_arr = win["t"], win["imu_new"], win["imu"].astype(np.float64)
    mask = in_arr == 1
    t_sel, v_sel = (t_arr[mask], imu_arr[mask]) if np.sum(mask) >= 6 else (t_arr, imu_arr)
    t_u, vals_u = _dedup_by_time_np(t_sel, v_sel)
    t_end = max(float(t_u[-1]), 0.1)

    t_grid_fixed = np.linspace(0.0, t_end, IMU_LEN)
    imu_fixed = np.column_stack([np.interp(t_grid_fixed, t_u, vals_u[:, c]) for c in range(6)])
    acc_s = max(np.sqrt(np.mean(imu_fixed[:, :3] ** 2)), 0.05)
    gyro_s = max(np.sqrt(np.mean(imu_fixed[:, 3:6] ** 2)), 0.10)
    imu_seq = np.concatenate(
        [imu_fixed[:, :3] / acc_s, imu_fixed[:, 3:6] / gyro_s], axis=1
    ).T.astype(np.float32)

    n_100 = max(int(round(t_end * 100.0)) + 1, 20)
    t_100 = np.linspace(0.0, t_end, n_100)
    imu_100 = np.column_stack([np.interp(t_100, t_u, vals_u[:, c]) for c in range(6)])
    return vals_u, imu_100, imu_seq


def extract_exp7_features(
    win: dict[str, np.ndarray],
    core_cols: list[str],
    use_100hz: bool = True,
    mad_k_cov: float = 3.5,
    mad_k_core: float | None = None,
    nn_mad_k: float = 3.5,
    seq_len: int = 140,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Extract Exp 7 core vector [1, 199], 4-Band MAD-SPD(8) [1, 4, 8, 8], and 22-ch 1D sequence [1, 22, 140]."""
    emg_raw = win["emg_cmr_100" if use_100hz else "emg_cmr"].astype(np.float64)
    emg = winsorize_mad_np(emg_raw, k=mad_k_core) if mad_k_core is not None else emg_raw

    core: dict[str, float] = {}
    emg_rms = np.sqrt(np.mean(emg**2, axis=0) + 1e-12)
    emg_mav = np.mean(np.abs(emg), axis=0)
    emg_wl = np.mean(np.abs(np.diff(emg, axis=0)), axis=0) if len(emg) > 1 else np.zeros(8)
    emg_p2p = np.max(emg, axis=0) - np.min(emg, axis=0)

    norm_rms_l1 = emg_rms / (np.sum(emg_rms) + 1e-9)
    norm_rms_l2 = emg_rms / (np.linalg.norm(emg_rms) + 1e-9)
    norm_mav_l1 = emg_mav / (np.sum(emg_mav) + 1e-9)
    norm_p2p_l1 = emg_p2p / (np.sum(emg_p2p) + 1e-9)

    core["emg_spatial_entropy"] = float(-np.sum(norm_rms_l1 * np.log(norm_rms_l1 + 1e-12)))
    core["emg_active_channels"] = float(np.sum(norm_rms_l1 > 0.125))
    core["emg_max_min_ratio"] = float(np.max(emg_rms) / (np.min(emg_rms) + 1e-6))

    band_powers = np.zeros(3, dtype=np.float64)
    for i in range(8):
        core[f"norm_ch{i + 1}_rms_l1"] = float(norm_rms_l1[i])
        core[f"norm_ch{i + 1}_rms_l2"] = float(norm_rms_l2[i])
        core[f"norm_ch{i + 1}_mav_l1"] = float(norm_mav_l1[i])
        core[f"ch{i + 1}_wl_over_rms"] = float(emg_wl[i] / (emg_rms[i] + 1e-9))
        core[f"ch{i + 1}_form_factor"] = float(emg_rms[i] / (emg_mav[i] + 1e-9))
        core[f"ch{i + 1}_p2p_over_rms"] = float(emg_p2p[i] / (emg_rms[i] + 1e-9))
        core[f"norm_ch{i + 1}_p2p_l1"] = float(norm_p2p_l1[i])

        x = emg[:, i]
        thr = 0.15 * emg_rms[i]
        dx = np.diff(x) if len(x) > 1 else np.zeros(1)
        ddx = np.diff(dx) if len(dx) > 1 else np.zeros(1)
        core[f"ch{i + 1}_zcr"] = (
            float(np.mean(((x[:-1] * x[1:]) < 0) & (np.abs(x[:-1] - x[1:]) >= thr)))
            if len(x) > 1
            else 0.0
        )
        core[f"ch{i + 1}_ssc"] = (
            float(np.mean(((dx[:-1] * dx[1:]) < 0) & (np.abs(dx[:-1]) >= thr)))
            if len(dx) > 1
            else 0.0
        )

        var_x = np.var(x) + 1e-12
        var_dx = np.var(dx) + 1e-12
        var_ddx = np.var(ddx) + 1e-12
        mob = np.sqrt(var_dx / var_x)
        core[f"ch{i + 1}_hjorth_mob"] = float(mob)
        core[f"ch{i + 1}_hjorth_comp"] = float(np.sqrt(var_ddx / var_dx) / (mob + 1e-9))

        if len(x) >= 32:
            freqs = np.fft.rfftfreq(len(x), d=1.0 / FS_EMG)
            psd = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
            p_low = float(np.sum(psd[(freqs >= 20) & (freqs < 42)]))
            p_mid = float(np.sum(psd[(freqs >= 57) & (freqs < 90)]))
            p_high = float(np.sum(psd[(freqs >= 90) & (freqs <= 114)]))
            p_tot = p_low + p_mid + p_high + 1e-12
            core[f"ch{i + 1}_band_low"] = float(p_low / p_tot)
            core[f"ch{i + 1}_band_mid"] = float(p_mid / p_tot)
            core[f"ch{i + 1}_band_high"] = float(p_high / p_tot)
            band_powers += np.array([p_low / p_tot, p_mid / p_tot, p_high / p_tot]) / 8.0
            p_sub = psd[freqs >= 20] + 1e-12
            p_sub = p_sub / np.sum(p_sub)
            core[f"ch{i + 1}_spec_ent"] = float(-np.sum(p_sub * np.log(p_sub)))
        else:
            for nm in ("band_low", "band_mid", "band_high", "spec_ent"):
                core[f"ch{i + 1}_{nm}"] = 0.0

    for i in range(8):
        for j in range(i + 1, 8):
            core[f"ratio_ch{i + 1}_ch{j + 1}"] = float(
                np.log((emg_rms[i] + 1e-6) / (emg_rms[j] + 1e-6))
            )

    emg_u = emg / (emg_rms[None, :] + 1e-9)
    corr_emg = (emg_u.T @ emg_u) / max(len(emg_u), 1)
    eigvals = np.sort(np.linalg.eigvalsh(corr_emg))[::-1]
    for k, ev in enumerate(eigvals):
        core[f"emg_corr_eig_{k}"] = float(ev)
    for k, sv in enumerate(np.sort(norm_rms_l1)[::-1]):
        core[f"emg_sorted_share_{k}"] = float(sv)

    if len(emg_raw) > 40:
        emg_low = signal.sosfiltfilt(SOS_FB_LOW, emg_raw, axis=0)
        emg_mid = signal.sosfiltfilt(SOS_FB_MID, emg_raw, axis=0)
        emg_high = signal.sosfiltfilt(SOS_FB_HIGH, emg_raw, axis=0)
    else:
        emg_low = emg_mid = emg_high = emg_raw

    C_fb = np.stack(
        [
            trace_norm_spd(winsorize_mad_np(b, k=mad_k_cov))
            for b in (emg_raw, emg_low, emg_mid, emg_high)
        ],
        axis=0,
    )

    sub_chunks = np.array_split(emg, 4, axis=0)
    sub_rms = np.array(
        [np.mean(np.sqrt(np.mean(c**2, axis=0) + 1e-12)) for c in sub_chunks if len(c) > 0]
    )
    if len(sub_rms) == 4:
        m_sub = np.mean(sub_rms) + 1e-9
        core["sub_peak_to_mean_ratio"] = float(np.max(sub_rms) / m_sub)
        core["sub_min_to_mean_ratio"] = float(np.min(sub_rms) / m_sub)
        core["sub_onset_ratio"] = float(sub_rms[0] / (sub_rms[-1] + 1e-9))
        core["sub_mid_to_ends_ratio"] = float(
            (sub_rms[1] + sub_rms[2]) / (sub_rms[0] + sub_rms[3] + 1e-9)
        )
        core["sub_active_duty"] = float(np.mean(sub_rms > 0.9 * m_sub))

    imu_raw, imu_100, _ = _uniform_imu_all_np(win)
    acc_r, gyro_r = imu_raw[:, :3], imu_raw[:, 3:6]
    acc_mag_r = np.sqrt(np.sum(acc_r**2, axis=1) + 1e-12)
    gyro_mag_r = np.sqrt(np.sum(gyro_r**2, axis=1) + 1e-12)
    acc_rms_tot = np.sqrt(np.mean(acc_mag_r**2)) + 1e-9
    gyro_rms_tot = np.sqrt(np.mean(gyro_mag_r**2)) + 1e-9

    core["acc_mag_mean"] = float(np.mean(acc_mag_r))
    core["acc_mag_max"] = float(np.max(acc_mag_r))
    core["acc_mag_crest"] = float(np.max(acc_mag_r) / acc_rms_tot)
    core["gyro_mag_mean"] = float(np.mean(gyro_mag_r))
    core["gyro_mag_max"] = float(np.max(gyro_mag_r))
    core["gyro_mag_crest"] = float(np.max(gyro_mag_r) / gyro_rms_tot)
    core["acc_to_gyro_ratio"] = float(acc_rms_tot / gyro_rms_tot)

    for j, col in enumerate(IMU_COLS):
        v = imu_raw[:, j]
        denom = acc_rms_tot if j < 3 else gyro_rms_tot
        core[f"imu_{col}_norm_rms"] = float(np.sqrt(np.mean(v**2)) / denom)
        core[f"imu_{col}_norm_max"] = float(np.max(np.abs(v)) / denom)
        c3 = np.array_split(v, 3)
        if len(c3) == 3 and all(len(c) > 0 for c in c3):
            core[f"imu_{col}_delta20_norm"] = float((np.mean(c3[2]) - np.mean(c3[0])) / denom)

    d_imu = np.diff(imu_100, axis=0) * 100.0
    d_acc_mag = np.sqrt(np.sum(d_imu[:, :3] ** 2, axis=1) + 1e-12)
    d_gyro_mag = np.sqrt(np.sum(d_imu[:, 3:6] ** 2, axis=1) + 1e-12)
    core["acc_jerk_norm_rms"] = float(np.sqrt(np.mean(d_acc_mag**2)) / acc_rms_tot)
    core["gyro_jerk_norm_rms"] = float(np.sqrt(np.mean(d_gyro_mag**2)) / gyro_rms_tot)

    x_core = np.array([core.get(c, 0.0) for c in core_cols], dtype=np.float32)
    x_core = np.nan_to_num(x_core, nan=0.0, posinf=0.0, neginf=0.0)[None, :]

    # 22-ch robust sequence for Exp 7 1D-SEResNet-BiGRU
    t_raw = win["t"]
    emg_clean = winsorize_mad_np(emg_raw, k=nn_mad_k)
    t_end = max(float(t_raw[-1]), 0.1)
    t_grid = np.linspace(0.0, t_end, seq_len)
    t_u, emg_u_seq = _dedup_by_time_np(t_raw, emg_clean)
    emg_100 = np.column_stack([np.interp(t_grid, t_u, emg_u_seq[:, c]) for c in range(8)])
    emg_scale = np.sqrt(np.mean(emg_100**2)) + 1e-6
    emg_norm = np.clip(emg_100 / emg_scale, -8.0, 8.0)
    emg_env = np.abs(emg_norm)
    t_imu = np.linspace(0.0, t_end, len(imu_100))
    imu_res = np.column_stack([np.interp(t_grid, t_imu, imu_100[:, c]) for c in range(6)])
    acc_s = max(np.sqrt(np.mean(imu_res[:, :3] ** 2)), 0.05)
    gyro_s = max(np.sqrt(np.mean(imu_res[:, 3:6] ** 2)), 0.1)
    imu_norm = np.concatenate([imu_res[:, :3] / acc_s, imu_res[:, 3:6] / gyro_s], axis=1)
    x_seq22 = np.concatenate([emg_norm, emg_env, imu_norm], axis=1).T.astype(np.float32)[None, :, :]

    ui_telemetry = {
        "band_low": round(float(band_powers[0]), 4),
        "band_mid": round(float(band_powers[1]), 4),
        "band_high": round(float(band_powers[2]), 4),
        "spatial_entropy": round(core["emg_spatial_entropy"], 4),
        "acc_rms": round(float(acc_rms_tot), 4),
        "gyro_rms": round(float(gyro_rms_tot), 4),
    }
    return x_core, C_fb[None, :, :, :], x_seq22, ui_telemetry


def _pcen_stft(
    mag: np.ndarray,
    s: float = 0.18,
    alpha: float = 0.80,
    delta: float = 2.0,
    r: float = 0.50,
    eps: float = 1e-6,
) -> np.ndarray:
    E = mag.astype(np.float64)
    M = np.empty_like(E)
    M[:, :, 0] = np.mean(E, axis=2)
    for t in range(1, E.shape[2]):
        M[:, :, t] = (1.0 - s) * M[:, :, t - 1] + s * E[:, :, t]
    pcen = (E / ((eps + M) ** alpha) + delta) ** r - (delta**r)
    return (pcen - float(np.mean(pcen))) / (float(np.std(pcen)) + 1e-6)


def extract_exp8b_features(
    win: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Exp 8b Tri-Modal inputs: spec16 [1,16,32,48], imu [1,6,140], C_fb [1,4,8,8], static [1,55]."""
    t_raw = win["t"]
    emg = win["emg_car"].astype(np.float64)

    t_end = max(float(t_raw[-1]), 0.1)
    t_grid = np.linspace(0.0, t_end, EMG_LEN)
    t_u, emg_u = _dedup_by_time_np(t_raw, emg)
    emg_uni = np.column_stack([np.interp(t_grid, t_u, emg_u[:, c]) for c in range(8)])
    emg_scale = np.sqrt(np.mean(emg_uni**2)) + 1e-9
    emg_norm = np.clip(emg_uni / emg_scale, -8.0, 8.0)

    freqs, _, Zxx = signal.stft(
        emg_norm.T, fs=FS_EMG, window="hann", nperseg=64, noverlap=56, boundary="zeros"
    )
    f_mask = (freqs >= 20.0) & (freqs <= 114.0)
    mag = np.abs(Zxx[:, f_mask, :])
    log_mag = np.log1p(mag)
    log_spec = (log_mag - float(np.mean(log_mag))) / (float(np.std(log_mag)) + 1e-6)
    pcen_spec = _pcen_stft(mag)
    spec16 = np.concatenate([log_spec, pcen_spec], axis=0)
    spec16_r = (
        F.interpolate(
            torch.from_numpy(spec16).unsqueeze(0).float(),
            size=(SPEC_F, SPEC_T),
            mode="bilinear",
            align_corners=False,
        )
        .numpy()
        .astype(np.float32)
    )

    if len(emg) > 40:
        emg_low = signal.sosfiltfilt(SOS_FB_LOW, emg, axis=0)
        emg_mid = signal.sosfiltfilt(SOS_FB_MID, emg, axis=0)
        emg_high = signal.sosfiltfilt(SOS_FB_HIGH, emg, axis=0)
    else:
        emg_low = emg_mid = emg_high = emg
    C_fb = np.stack(
        [
            trace_norm_spd(emg),
            trace_norm_spd(emg_low),
            trace_norm_spd(emg_mid),
            trace_norm_spd(emg_high),
        ],
        axis=0,
    )[None, :, :, :]

    imu_raw, imu_100, imu_seq = _uniform_imu_all_np(win)
    emg_rms = np.sqrt(np.mean(emg**2, axis=0) + 1e-12)
    static_feats: list[float] = []
    for i in range(8):
        for j in range(i + 1, 8):
            static_feats.append(float(np.log((emg_rms[i] + 1e-6) / (emg_rms[j] + 1e-6))))

    acc_r, gyro_r = imu_raw[:, :3], imu_raw[:, 3:6]
    acc_mag_r = np.sqrt(np.sum(acc_r**2, axis=1) + 1e-12)
    gyro_mag_r = np.sqrt(np.sum(gyro_r**2, axis=1) + 1e-12)
    acc_rms_tot = np.sqrt(np.mean(acc_mag_r**2)) + 1e-9
    gyro_rms_tot = np.sqrt(np.mean(gyro_mag_r**2)) + 1e-9
    static_feats.extend(
        [
            float(np.mean(acc_mag_r)),
            float(np.max(acc_mag_r)),
            float(np.max(acc_mag_r) / acc_rms_tot),
            float(np.mean(gyro_mag_r)),
            float(np.max(gyro_mag_r)),
            float(np.max(gyro_mag_r) / gyro_rms_tot),
            float(acc_rms_tot / gyro_rms_tot),
        ]
    )
    for j in range(6):
        v = imu_raw[:, j]
        denom = acc_rms_tot if j < 3 else gyro_rms_tot
        static_feats.append(float(np.sqrt(np.mean(v**2)) / denom))
        static_feats.append(float(np.max(np.abs(v)) / denom))
        c3 = np.array_split(v, 3)
        static_feats.append(
            float((np.mean(c3[2]) - np.mean(c3[0])) / denom)
            if len(c3) == 3 and all(len(c) > 0 for c in c3)
            else 0.0
        )
    d_imu = np.diff(imu_100, axis=0) * 100.0
    d_acc_mag = np.sqrt(np.sum(d_imu[:, :3] ** 2, axis=1) + 1e-12)
    d_gyro_mag = np.sqrt(np.sum(d_imu[:, 3:6] ** 2, axis=1) + 1e-12)
    static_feats.append(float(np.sqrt(np.mean(d_acc_mag**2)) / acc_rms_tot))
    static_feats.append(float(np.sqrt(np.mean(d_gyro_mag**2)) / gyro_rms_tot))

    x_st = np.nan_to_num(np.array(static_feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)[
        None, :
    ]
    return spec16_r, imu_seq[None, :, :], C_fb, x_st
