"""Pydantic v2 API schemas & Confidence-Gate + K-Frame Hysteresis state machine."""

from __future__ import annotations

from collections import deque
from typing import Literal

from pydantic import BaseModel, Field

RuntimeMode = Literal["edge_fast", "champion_full"]
WaveformView = Literal["raw_det", "car", "cmr_mad"]


class PredictRequest(BaseModel):
    user_id: str = Field(default="test_1", description="Simulated test user file (test_1..test_5)")
    action_index: int = Field(default=0, ge=0, description="Action index within the selected user")
    mode: RuntimeMode = Field(
        default="edge_fast", description="edge_fast (<30ms CPU) or champion_full (0.76828 Priv LB)"
    )
    gain_mult: float = Field(
        default=1.0, ge=0.2, le=15.0, description="Uniform skin-impedance gain multiplier"
    )
    pop_sigma: float = Field(
        default=0.0, ge=0.0, le=30.0, description="Dry-electrode pop spike in MAD units"
    )
    pop_channel: int = Field(
        default=0, ge=0, le=7, description="Target electrode channel for pop injection (0..7)"
    )
    waveform_view: WaveformView = Field(default="cmr_mad", description="EMG oscilloscope view mode")


class LatencyBreakdown(BaseModel):
    dsp_ms: float
    features_ms: float
    inference_ms: float
    total_per_update_ms: float
    rss_memory_mb: float
    mode: RuntimeMode
    debounce_note: str = "Per-update compute latency only; K=3 confirmation at 50-100ms hop adds 100-200ms onset-to-command wait."


class PredictResponse(BaseModel):
    user_id: str
    action_index: int
    action_id: str
    n_user_actions: int
    predicted_gesture: str
    confidence: float
    probabilities: dict[str, float]
    exp7_probabilities: dict[str, float]
    exp8b_probabilities: dict[str, float]
    champion_ref_gesture: str | None = None
    matches_champion_ref: bool | None = None
    pop_mad_peak: float
    ui_telemetry: dict[str, float]
    latency: LatencyBreakdown
    # Compact visualization payloads for 60fps Canvas rendering
    emg_waveform: list[list[float]]  # [8, ~120] downsampled cleanly for UI
    emg_car_ch2: list[float]  # Channel 2 after CAR (to show -A/8 pop smear live!)
    emg_cmr_ch2: list[float]  # Channel 2 after CMR (clean!)
    spd_matrix: list[list[float]]  # [8, 8] Full-band trace-normalized SPD(8)
    imu_summary: list[float]  # [6] normalized mean abs ax..gz


class HysteresisDebouncer:
    """Confidence Gate (p >= tau) + K-consecutive-frame Hysteresis debouncer."""

    def __init__(self, tau: float = 0.45, k_frames: int = 3):
        self.tau = float(tau)
        self.k_frames = max(int(k_frames), 1)
        self.history: deque[str] = deque(maxlen=self.k_frames)
        self.confirmed_gesture: str = "rest"

    def reset(self) -> None:
        self.history.clear()
        self.confirmed_gesture = "rest"

    def update(self, gesture: str, confidence: float) -> dict[str, object]:
        gated = gesture if confidence >= self.tau else "rest"
        self.history.append(gated)
        if len(self.history) == self.k_frames and len(set(self.history)) == 1:
            self.confirmed_gesture = gated
        streak = 0
        for g in reversed(self.history):
            if g == gated:
                streak += 1
            else:
                break
        return {
            "raw_gesture": gesture,
            "gated_gesture": gated,
            "confirmed_gesture": self.confirmed_gesture,
            "streak": streak,
            "k_required": self.k_frames,
            "tau": self.tau,
        }
