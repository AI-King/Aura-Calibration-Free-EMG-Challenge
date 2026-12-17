"""Ultra-lightweight Multi-User Test Data Store (zero Excel/openpyxl runtime overhead).

Loads the pre-packed `test_users_pack.npz` (~4 MB containing all 348 real actions across
test_1..test_5) in < 15 ms with < 8 MB RAM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .dsp import CLASSES

USER_PERSONAS: dict[str, dict[str, str]] = {
    "test_1": {
        "label": "User 1 (test_1)",
        "badge": "Clean Contact",
        "note": "Low-pop baseline user (60 actions)",
    },
    "test_2": {
        "label": "User 2 (test_2)",
        "badge": "High Dry-Pop",
        "note": "Severe dry-electrode spikes & kurtosis (58 actions)",
    },
    "test_3": {
        "label": "User 3 (test_3)",
        "badge": "Extended Session",
        "note": "Long multi-gesture session (110 actions)",
    },
    "test_4": {
        "label": "User 4 (test_4)",
        "badge": "Moderate Drift",
        "note": "Standard calibration-free wearer (60 actions)",
    },
    "test_5": {
        "label": "User 5 (test_5)",
        "badge": "High Kurtosis",
        "note": "Heavy-tailed dry-electrode artifacts (60 actions)",
    },
}


class MultiUserTestStore:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        pack_path = self.artifacts_dir / "test_users_pack.npz"
        prof_path = self.artifacts_dir / "user_profiles.json"

        if not pack_path.exists():
            raise FileNotFoundError(
                f"Missing {pack_path}. Run scripts/download_bundle.py to fetch the compact test_1..5 bundle."
            )

        data = np.load(pack_path, allow_pickle=True)
        self.t: np.ndarray = data["t"]
        self.imu_new: np.ndarray = data["imu_new"]
        self.emg: np.ndarray = data["emg"]
        self.imu: np.ndarray = data["imu"]
        self.offsets: np.ndarray = data["offsets"]
        self.action_ids: list[str] = [str(x) for x in data["action_ids"].tolist()]
        self.source_files: list[str] = [str(x) for x in data["source_files"].tolist()]
        self.champion_ref_probs: np.ndarray | None = (
            data["champion_ref_probs"] if "champion_ref_probs" in data.files else None
        )
        self.profiles: dict[str, dict[str, Any]] = (
            json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}
        )

        # Build fast per-user index -> global action index map
        self.user_indices: dict[str, list[int]] = {}
        for g_idx, sf in enumerate(self.source_files):
            self.user_indices.setdefault(sf, []).append(g_idx)

    @property
    def total_actions(self) -> int:
        return len(self.action_ids)

    def list_users(self) -> list[dict[str, Any]]:
        out = []
        for uid in sorted(self.user_indices.keys(), key=lambda s: int(s.split("_")[-1])):
            meta = USER_PERSONAS.get(uid, {"label": uid, "badge": "Wearer", "note": ""})
            prof = self.profiles.get(uid, {})
            out.append(
                {
                    "user_id": uid,
                    "label": meta["label"],
                    "badge": meta["badge"],
                    "note": meta["note"],
                    "n_actions": len(self.user_indices[uid]),
                    "pop_mad_med": prof.get("pop_mad_med"),
                    "pop_mad_p90": prof.get("pop_mad_p90"),
                    "kurt_med": prof.get("kurt_med"),
                }
            )
        return out

    def get_window(self, user_id: str, action_index: int) -> dict[str, Any]:
        if user_id not in self.user_indices:
            raise KeyError(
                f"Unknown user_id '{user_id}'. Available: {list(self.user_indices.keys())}"
            )
        idxs = self.user_indices[user_id]
        local_idx = int(action_index) % len(idxs)
        g_idx = idxs[local_idx]
        s0, s1 = int(self.offsets[g_idx]), int(self.offsets[g_idx + 1])

        champ_ref_gesture = None
        if self.champion_ref_probs is not None:
            champ_ref_gesture = CLASSES[int(np.argmax(self.champion_ref_probs[g_idx]))]

        return {
            "user_id": user_id,
            "action_index": local_idx,
            "global_index": g_idx,
            "n_user_actions": len(idxs),
            "action_id": self.action_ids[g_idx],
            "t": self.t[s0:s1],
            "imu_new": self.imu_new[s0:s1],
            "emg": self.emg[s0:s1],
            "imu": self.imu[s0:s1],
            "champion_ref_gesture": champ_ref_gesture,
        }
