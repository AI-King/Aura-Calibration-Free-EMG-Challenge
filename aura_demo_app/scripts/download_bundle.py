"""Download the compact production demo bundle from Kaggle into aura_demo_app/artifacts/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kaggle_utils import download_dataset_file  # noqa: E402

OWNER = "speedforceyt"
SLUG = "aura-production-demo-bundle"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

CORE_FILES = [
    "test_users_pack.npz",
    "user_profiles.json",
    "exp7_edge_fast.pkl",
    "exp8b_edge_fast_fp16.pt",
]
CHAMPION_FILES = [
    "exp7_full_portable.pkl",
    "exp8b_full_fp16.pt",
]


def main() -> None:
    include_full = "--edge-only" not in sys.argv
    files = CORE_FILES + (CHAMPION_FILES if include_full else [])
    for fname in files:
        out = ART_DIR / fname
        print(f"Downloading {OWNER}/{SLUG}/{fname} -> {out} ...")
        download_dataset_file(OWNER, SLUG, fname, str(out))
        print(f"  OK ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("Set KAGGLE_API_TOKEN env var first.")
    main()
