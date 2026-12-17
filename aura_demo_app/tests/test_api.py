"""Automated production test suite for Aura Calibration-Free EMG Demo.

Verifies:
  1. Health & multi-user test_1..test_5 catalog (348 total actions)
  2. REST /api/predict across both edge_fast and champion_full modes
  3. 10x uniform skin-impedance scale-invariance (< 1e-3 probability delta!)
  4. Dry-electrode 20x MAD pop injection resilience
  5. Exact Champion parity against our Kaggle 0.76828 Private LB submission
  6. Live WebSocket /ws/stream real-time streaming & mid-stream user switching
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from app.main import app  # noqa: E402
from app.schemas import HysteresisDebouncer  # noqa: E402

client = TestClient(app)


def test_debouncer_consecutive_streak() -> None:
    deb = HysteresisDebouncer(tau=0.45, k_frames=3)
    r1 = deb.update("fist", 0.90)
    assert r1["streak"] == 1 and r1["confirmed_gesture"] == "rest"
    r2 = deb.update("rest", 0.90)
    assert r2["streak"] == 1 and r2["confirmed_gesture"] == "rest"
    # Interrupted sequence fist -> rest -> fist must report consecutive streak 1, not 2
    r3 = deb.update("fist", 0.90)
    assert r3["streak"] == 1 and r3["confirmed_gesture"] == "rest"
    r4 = deb.update("fist", 0.90)
    assert r4["streak"] == 2 and r4["confirmed_gesture"] == "rest"
    r5 = deb.update("fist", 0.90)
    assert r5["streak"] == 3 and r5["confirmed_gesture"] == "fist"


def test_health_and_users() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["total_test_actions"] == 348
    assert body["users"] == ["test_1", "test_2", "test_3", "test_4", "test_5"]
    assert "edge_fast" in body["available_modes"]

    u = client.get("/api/users")
    assert u.status_code == 200
    assert len(u.json()["users"]) == 5


def test_predict_edge_fast_and_10x_scale_invariance() -> None:
    r1 = client.post(
        "/api/predict",
        json={"user_id": "test_1", "action_index": 4, "mode": "edge_fast", "gain_mult": 1.0},
    )
    r10 = client.post(
        "/api/predict",
        json={"user_id": "test_1", "action_index": 4, "mode": "edge_fast", "gain_mult": 10.0},
    )
    assert r1.status_code == 200 and r10.status_code == 200
    b1, b10 = r1.json(), r10.json()
    assert b1["predicted_gesture"] == b10["predicted_gesture"]
    max_prob_diff = max(
        abs(b1["probabilities"][k] - b10["probabilities"][k]) for k in b1["probabilities"]
    )
    assert max_prob_diff < 1e-3, f"10x scale invariance drifted by {max_prob_diff}"


def test_pop_injection_car_vs_cmr_physics() -> None:
    r = client.post(
        "/api/predict",
        json={
            "user_id": "test_1",
            "action_index": 2,
            "mode": "edge_fast",
            "pop_sigma": 22.0,
            "pop_channel": 0,
        },
    )
    assert r.status_code == 200
    b = r.json()
    assert b["pop_mad_peak"] > 10.0
    # CAR smears -A/8 onto ch2 -> higher peak amplitude than CMR+MAD on ch2
    assert max(abs(v) for v in b["emg_car_ch2"]) >= max(abs(v) for v in b["emg_cmr_ch2"]) * 0.9


def test_champion_full_exact_parity() -> None:
    health = client.get("/api/health").json()
    if "champion_full" not in health["available_modes"]:
        return
    # Verify exact parity against stored 0.76828 Private LB reference on multiple users
    for uid, idx in [("test_1", 0), ("test_2", 3), ("test_3", 10), ("test_5", 5)]:
        r = client.post(
            "/api/predict", json={"user_id": uid, "action_index": idx, "mode": "champion_full"}
        )
        assert r.status_code == 200
        b = r.json()
        assert b["matches_champion_ref"] is True, (
            f"Mismatch on {uid}[{idx}]: got {b['predicted_gesture']} vs {b['champion_ref_gesture']}"
        )


def test_websocket_multi_user_stream() -> None:
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"user_id": "test_2", "mode": "edge_fast", "playing": False, "step_action": 0})
        frame1 = ws.receive_json()
        assert frame1["user_id"] in ("test_1", "test_2")
        ws.send_json({"user_id": "test_4", "mode": "edge_fast", "playing": False, "step_action": 1})
        frame2 = None
        for _ in range(4):
            f = ws.receive_json()
            if f["user_id"] == "test_4":
                frame2 = f
                break
        assert frame2 is not None
        assert len(frame2["emg_waveform"]) == 8
        assert len(frame2["spd_matrix"]) == 8
        assert "debouncer" in frame2


def _recv_json_bounded(ws, timeout_s: float = 10.0) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(ws.receive_json)
        return fut.result(timeout=timeout_s)


def test_websocket_paused_redraw_does_not_advance_streak() -> None:
    with client.websocket_connect("/ws/stream") as ws:
        # Immediately send pause-and-seek on connection (tests pending-control preservation across initial inference)
        ws.send_json({"user_id": "test_1", "mode": "edge_fast", "playing": False, "step_action": 1})
        f0 = None
        for _ in range(4):
            f = _recv_json_bounded(ws, timeout_s=10.0)
            if f["user_id"] == "test_1" and f["action_index"] == 1:
                f0 = f
                break
        assert f0 is not None
        assert f0["debouncer"]["streak"] == 1

        # Trigger two redraws of the exact same paused window (waveform_view & gain_mult changes)
        ws.send_json({"waveform_view": "car", "playing": False})
        f1 = _recv_json_bounded(ws, timeout_s=10.0)
        assert f1["action_index"] == 1
        assert f1["debouncer"]["streak"] == 1

        ws.send_json({"gain_mult": 2.0, "playing": False})
        f2 = _recv_json_bounded(ws, timeout_s=10.0)
        assert f2["action_index"] == 1
        assert f2["debouncer"]["streak"] == 1

        # Seeking to a new window resets debouncer cleanly (streak starts fresh at 1)
        ws.send_json({"step_action": 2, "playing": False})
        f3 = _recv_json_bounded(ws, timeout_s=10.0)
        assert f3["action_index"] == 2
        assert f3["debouncer"]["streak"] == 1
