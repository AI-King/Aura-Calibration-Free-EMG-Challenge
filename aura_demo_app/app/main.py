"""FastAPI Production Backend + WebSocket Real-Time Multi-User Biosignal Streamer."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .data_store import MultiUserTestStore
from .models import AuraInferenceEngine, get_rss_mb
from .schemas import HysteresisDebouncer, LatencyBreakdown, PredictRequest, PredictResponse

APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.environ.get("AURA_ARTIFACTS_DIR", str(APP_ROOT / "artifacts")))
STATIC_DIR = APP_ROOT / "static"

store: MultiUserTestStore | None = None
engine: AuraInferenceEngine | None = None


def _ensure_loaded() -> tuple[MultiUserTestStore, AuraInferenceEngine]:
    global store, engine
    if store is None:
        store = MultiUserTestStore(ARTIFACTS_DIR)
    if engine is None:
        engine = AuraInferenceEngine(ARTIFACTS_DIR)
    return store, engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(
    title="Aura Calibration-Free EMG — Real-Time Multi-User Demo",
    description=(
        "Production-grade, resource-efficient wearable sEMG + IMU inference studio. "
        "Simulates 5 real unseen test users (test_1..test_5) with zero calibration using "
        "Exp 7 (CMR + 100 Hz Notch + +-3.5 MAD 4-Band SPD(8)) + Exp 8b (Tri-Modal DL) = 0.76828 Private LB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    st, eng = _ensure_loaded()
    return {
        "status": "ok",
        "total_test_actions": st.total_actions,
        "users": [u["user_id"] for u in st.list_users()],
        "available_modes": eng.available_modes,
        "loaded_modes": list(eng._tiers.keys()),
        "rss_memory_mb": get_rss_mb(),
        "champion_private_lb": 0.76828,
        "champion_cv": 0.6540,
        "best_cv_blend": 0.6615,
    }


@app.get("/api/users")
def list_users() -> dict[str, Any]:
    st, eng = _ensure_loaded()
    return {"users": st.list_users(), "available_modes": eng.available_modes}


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    st, eng = _ensure_loaded()
    try:
        w = st.get_window(req.user_id, req.action_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    res = eng.predict_window(
        t_arr=w["t"],
        imu_new_arr=w["imu_new"],
        emg_raw=w["emg"],
        imu_raw=w["imu"],
        mode=req.mode,
        gain_mult=req.gain_mult,
        pop_sigma=req.pop_sigma,
        pop_channel=req.pop_channel,
        waveform_view=req.waveform_view,
    )
    ref_g = w["champion_ref_gesture"]
    matches = (
        (res["predicted_gesture"] == ref_g)
        if (ref_g is not None and req.pop_sigma == 0.0)
        else None
    )
    return PredictResponse(
        user_id=w["user_id"],
        action_index=w["action_index"],
        action_id=w["action_id"],
        n_user_actions=w["n_user_actions"],
        predicted_gesture=res["predicted_gesture"],
        confidence=res["confidence"],
        probabilities=res["probabilities"],
        exp7_probabilities=res["exp7_probabilities"],
        exp8b_probabilities=res["exp8b_probabilities"],
        champion_ref_gesture=ref_g,
        matches_champion_ref=matches,
        pop_mad_peak=res["pop_mad_peak"],
        ui_telemetry=res["ui_telemetry"],
        latency=LatencyBreakdown(**res["latency"]),
        emg_waveform=res["emg_waveform"],
        emg_car_ch2=res["emg_car_ch2"],
        emg_cmr_ch2=res["emg_cmr_ch2"],
        spd_matrix=res["spd_matrix"],
        imu_summary=res["imu_summary"],
    )


@app.get("/api/benchmark")
def benchmark(
    user_id: str = "test_2", n_windows: int = 12, mode: str = "edge_fast"
) -> dict[str, Any]:
    """Run a live reproducible CPU latency & agreement benchmark on real user windows."""
    st, eng = _ensure_loaded()
    if mode not in eng.available_modes:
        raise HTTPException(
            status_code=400, detail=f"Mode '{mode}' unavailable. Options: {eng.available_modes}"
        )
    n = max(1, min(int(n_windows), 60))
    totals, dsps, feats, infs = [], [], [], []
    agree = 0
    for idx in range(n):
        w = st.get_window(user_id, idx)
        res = eng.predict_window(w["t"], w["imu_new"], w["emg"], w["imu"], mode=mode)
        lat = res["latency"]
        totals.append(lat["total_per_update_ms"])
        dsps.append(lat["dsp_ms"])
        feats.append(lat["features_ms"])
        infs.append(lat["inference_ms"])
        if w["champion_ref_gesture"] and res["predicted_gesture"] == w["champion_ref_gesture"]:
            agree += 1
    return {
        "user_id": user_id,
        "mode": mode,
        "n_windows": n,
        "mean_total_ms": round(sum(totals) / n, 2),
        "p95_total_ms": round(sorted(totals)[int(0.95 * (n - 1))], 2),
        "mean_dsp_ms": round(sum(dsps) / n, 2),
        "mean_features_ms": round(sum(feats) / n, 2),
        "mean_inference_ms": round(sum(infs) / n, 2),
        "champion_parity_pct": round(100.0 * agree / n, 1),
        "rss_memory_mb": get_rss_mb(),
    }


@app.websocket("/ws/stream")
async def stream_biosignals(ws: WebSocket) -> None:
    """Real-time wearable wristband simulator over WebSocket.

    Client can send JSON control messages mid-stream (zero reconnect!):
      { "user_id": "test_2", "mode": "edge_fast", "playing": true, "interval_ms": 650,
        "gain_mult": 10.0, "pop_sigma": 20.0, "pop_channel": 0, "waveform_view": "cmr_mad",
        "tau": 0.45, "k_frames": 3, "step_action": 5 }
    """
    await ws.accept()
    st, eng = _ensure_loaded()
    cfg: dict[str, Any] = {
        "user_id": "test_1",
        "mode": "edge_fast",
        "playing": True,
        "interval_ms": 750,
        "gain_mult": 1.0,
        "pop_sigma": 0.0,
        "pop_channel": 0,
        "waveform_view": "cmr_mad",
        "tau": 0.45,
        "k_frames": 3,
    }
    debouncer = HysteresisDebouncer(tau=cfg["tau"], k_frames=cfg["k_frames"])
    action_idx = 0
    control_seq = 1  # Monotonic counter so controls arriving mid-inference are never clobbered
    last_emitted_seq = 0
    wake_event = asyncio.Event()
    wake_event.set()
    last_debounced_key: tuple[str, int] | None = None
    last_deb_state: dict[str, object] | None = None

    async def recv_controls() -> None:
        nonlocal action_idx, control_seq, last_debounced_key, last_deb_state
        while True:
            msg = await ws.receive_json()
            if "user_id" in msg and msg["user_id"] != cfg["user_id"]:
                cfg["user_id"] = str(msg["user_id"])
                action_idx = 0
                debouncer.reset()
                last_debounced_key = None
                last_deb_state = None
                control_seq += 1
            for k in (
                "mode",
                "playing",
                "interval_ms",
                "gain_mult",
                "pop_sigma",
                "pop_channel",
                "waveform_view",
            ):
                if k in msg:
                    cfg[k] = msg[k]
                    control_seq += 1
            if "tau" in msg or "k_frames" in msg:
                cfg["tau"] = float(msg.get("tau", cfg["tau"]))
                cfg["k_frames"] = int(msg.get("k_frames", cfg["k_frames"]))
                debouncer.tau = cfg["tau"]
                debouncer.k_frames = max(1, cfg["k_frames"])
                debouncer.history = type(debouncer.history)(
                    debouncer.history, maxlen=debouncer.k_frames
                )
                control_seq += 1
            if "step_action" in msg and msg["step_action"] is not None:
                action_idx = int(msg["step_action"])
                debouncer.reset()
                last_debounced_key = None
                last_deb_state = None
                control_seq += 1
            wake_event.set()

    recv_task = asyncio.create_task(recv_controls())
    try:
        while True:
            has_pending = control_seq != last_emitted_seq
            if cfg["playing"] or has_pending:
                emit_seq = control_seq
                wake_event.clear()
                w = st.get_window(cfg["user_id"], action_idx)
                res = await asyncio.to_thread(
                    eng.predict_window,
                    w["t"],
                    w["imu_new"],
                    w["emg"],
                    w["imu"],
                    str(cfg["mode"]),
                    float(cfg["gain_mult"]),
                    float(cfg["pop_sigma"]),
                    int(cfg["pop_channel"]),
                    str(cfg["waveform_view"]),
                )
                win_key = (w["user_id"], w["action_index"])
                if win_key != last_debounced_key or last_deb_state is None:
                    last_deb_state = debouncer.update(res["predicted_gesture"], res["confidence"])
                    last_debounced_key = win_key
                    deb = last_deb_state
                else:
                    # Redrawing the same paused window must NOT advance confirmation streak
                    deb = {**last_deb_state, "raw_gesture": res["predicted_gesture"]}
                ref_g = w["champion_ref_gesture"]
                payload = {
                    "user_id": w["user_id"],
                    "action_index": w["action_index"],
                    "action_id": w["action_id"],
                    "n_user_actions": w["n_user_actions"],
                    "champion_ref_gesture": ref_g,
                    "matches_champion_ref": (res["predicted_gesture"] == ref_g)
                    if (ref_g is not None and float(cfg["pop_sigma"]) == 0.0)
                    else None,
                    "debouncer": deb,
                    **res,
                }
                await ws.send_json(payload)
                last_emitted_seq = emit_seq
                # Only auto-advance if still playing and no new control arrived mid-inference
                if cfg["playing"] and control_seq == emit_seq:
                    action_idx = (w["action_index"] + 1) % w["n_user_actions"]
                if control_seq != emit_seq:
                    continue
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    wake_event.wait(), timeout=max(0.12, float(cfg["interval_ms"]) / 1000.0)
                )
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_spa() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})
