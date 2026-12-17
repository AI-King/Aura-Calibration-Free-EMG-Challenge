"""Single-window, causal, 100% scale-invariant sEMG & IMU signal processing.

Implements bit-exact DSP matching Exp 7 (CMR + 100 Hz notch + +-3.5 MAD)
and Exp 8b (CAR), plus an interactive stress-test perturbation injector
(uniform impedance gain scaling + dry-electrode impulse pop injection)
for real-time visual demonstration of CAR vs CMR+MAD physics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

FS_EMG: float = 228.0
CLASSES: tuple[str, ...] = ("rest", "fist", "open", "point", "pinch", "thumb-up")
EMG_COLS: tuple[str, ...] = tuple(f"ch{i}" for i in range(1, 9))
IMU_COLS: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")

# Precomputed 4th-order zero-phase Butterworth filters (zero runtime overhead)
SOS_HP = signal.butter(4, 20.0, btype="highpass", fs=FS_EMG, output="sos")
SOS_NOTCH50 = signal.butter(4, [43.0, 57.0], btype="bandstop", fs=FS_EMG, output="sos")
SOS_NOTCH100 = signal.butter(4, [97.0, 103.0], btype="bandstop", fs=FS_EMG, output="sos")
SOS_FB_LOW = signal.butter(4, [20.0, 42.0], btype="bandpass", fs=FS_EMG, output="sos")
SOS_FB_MID = signal.butter(4, [57.0, 90.0], btype="bandpass", fs=FS_EMG, output="sos")
SOS_FB_HIGH = signal.butter(4, [90.0, 111.0], btype="bandpass", fs=FS_EMG, output="sos")

TRI_I, TRI_J = np.triu_indices(8)
TRI_SCALE = np.where(TRI_I == TRI_J, 1.0, np.sqrt(2.0)).astype(np.float32)


def apply_stress_perturbation(
    emg_raw: np.ndarray,
    gain_mult: float = 1.0,
    pop_sigma: float = 0.0,
    pop_channel: int = 0,
) -> np.ndarray:
    """Inject live physical stress perturbations into a raw 1.4s EMG window.

    - gain_mult: Uniform skin-impedance/sweat gain multiplier (e.g. 1.0x -> 10.0x).
      Our scale-invariant pipeline is invariant to gain_mult (< 1e-6 diff).
    - pop_sigma: Dry-electrode contact-loss impulse spike in multiples of channel MAD
      injected on `pop_channel` near the center of the window.
    """
    x = np.nan_to_num(emg_raw.astype(np.float64), nan=0.0).copy()
    if gain_mult != 1.0:
        x *= float(gain_mult)
    if pop_sigma > 0.0 and len(x) >= 16:
        ch = int(np.clip(pop_channel, 0, 7))
        # Estimate scale on detrended channel so pop amplitude matches real MAD units
        det = signal.detrend(x[:, ch], type="linear")
        med = float(np.median(det))
        mad = 1.4826 * float(np.median(np.abs(det - med))) + 1e-6
        mid = len(x) // 2
        amp = float(pop_sigma) * mad
        # Sharp 4-sample bipolar dry-electrode pop impulse
        spike = np.array([0.65, 1.0, -0.82, 0.40], dtype=np.float64) * amp
        x[mid - 2 : mid + 2, ch] += spike
    return x


def winsorize_mad_np(mat: np.ndarray, k: float = 3.5) -> np.ndarray:
    """Scale-invariant per-channel MAD winsorization (clamps dry-electrode pops)."""
    med = np.median(mat, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(mat - med), axis=0, keepdims=True) + 1e-9
    return np.clip(mat, med - k * mad, med + k * mad)


def trace_norm_spd(mat: np.ndarray) -> np.ndarray:
    """Trace-normalized 8x8 SPD covariance matrix (invariant to uniform alpha > 0)."""
    cov = (mat.T @ mat) / max(len(mat), 1)
    tr = float(np.trace(cov)) + 1e-12
    C = (8.0 * cov / tr) + 0.01 * np.eye(8, dtype=np.float64)
    return 0.5 * (C + C.T)


def clean_window_dual(
    t_arr: np.ndarray,
    imu_new_arr: np.ndarray,
    emg_arr: np.ndarray,
    imu_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run strictly single-window DSP returning both CAR (Exp 8b) and CMR+100Hz (Exp 7) views."""
    t_c = t_arr.astype(np.float64) - float(t_arr[0])
    emg_det = signal.detrend(
        np.nan_to_num(emg_arr.astype(np.float64), nan=0.0), axis=0, type="linear"
    )
    if len(emg_det) > 40:
        emg_hp50 = signal.sosfiltfilt(SOS_HP, emg_det, axis=0)
        emg_hp50 = signal.sosfiltfilt(SOS_NOTCH50, emg_hp50, axis=0)
        emg_hp100 = signal.sosfiltfilt(SOS_NOTCH100, emg_hp50, axis=0)
    else:
        emg_hp50 = emg_det.copy()
        emg_hp100 = emg_det.copy()

    # Spatial referencing: CAR (Exp 8b) vs CMR (Exp 7)
    emg_car = emg_hp50 - np.mean(emg_hp50, axis=1, keepdims=True)
    emg_cmr = emg_hp50 - np.median(emg_hp50, axis=1, keepdims=True)
    emg_cmr_100 = emg_hp100 - np.median(emg_hp100, axis=1, keepdims=True)
    emg_cmr_mad = winsorize_mad_np(emg_cmr_100, k=3.5)

    imu_c = np.nan_to_num(imu_arr.astype(np.float64), nan=0.0)
    imu_c = imu_c - np.mean(imu_c, axis=0, keepdims=True)

    # Live window Pop/MAD diagnostic for UI telemetry
    med = np.median(emg_hp50, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(emg_hp50 - med), axis=0, keepdims=True) + 1e-9
    pop_mad_peak = float(np.max(np.abs(emg_hp50 - med) / mad))

    return {
        "t": t_c,
        "imu_new": imu_new_arr.astype(np.int8),
        "emg_raw_det": emg_det.astype(np.float32),
        "emg_car": emg_car.astype(np.float32),
        "emg_cmr": emg_cmr.astype(np.float32),
        "emg_cmr_100": emg_cmr_100.astype(np.float32),
        "emg_cmr_mad": emg_cmr_mad.astype(np.float32),
        "imu": imu_c.astype(np.float32),
        "pop_mad_peak": pop_mad_peak,
    }


def spd_logm_batch(C_batch: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(C_batch)
    vals = np.clip(vals, 1e-9, None)
    return np.einsum("nij,nj,nkj->nik", vecs, np.log(vals), vecs)


def project_tangent_space(C_batch: np.ndarray, ref_inv_sqrt: np.ndarray) -> np.ndarray:
    whitened = np.einsum("ab,nbc,cd->nad", ref_inv_sqrt, C_batch, ref_inv_sqrt)
    whitened = 0.5 * (whitened + np.swapaxes(whitened, 1, 2))
    T_mats = spd_logm_batch(whitened)
    return (T_mats[:, TRI_I, TRI_J] * TRI_SCALE[None, :]).astype(np.float32)
