"""Local MLflow SQLite Experiment Tracker + Leaderboard Mapper.

Maintains:
  - Local SQLite MLflow DB: sqlite:///mlflow.db
  - Human-readable table:   experiments_log.csv
"""

import json
import os
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DB_PATH = WORKSPACE / "mlflow.db"
LOG_CSV = WORKSPACE / "experiments" / "experiments_log.csv"
EXP_NAME = "aura_emg_challenge"


def _init_mlflow():
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")
    mlflow.set_experiment(EXP_NAME)


def log_experiment(
    exp_id, summary_json_path, model_dataset_ref, inference_kernel_slug, submission_csv_path=None
):
    """Log a completed Colab training run summary into local MLflow and experiments_log.csv."""
    _init_mlflow()
    summary = json.loads(Path(summary_json_path).read_text(encoding="utf-8"))
    run_name = summary.get("run_name", exp_id)
    params = dict(summary.get("params", {}))
    params["exp_id"] = exp_id
    params["model_dataset_ref"] = model_dataset_ref
    params["inference_kernel"] = inference_kernel_slug
    params["colab_mlflow_run_id"] = str(summary.get("mlflow_run_id", ""))

    metrics = {k: float(v) for k, v in summary.get("metrics", {}).items() if v is not None}
    fold_f1s = summary.get("fold_f1s", [])

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for k, f in enumerate(fold_f1s):
            mlflow.log_metric("fold_f1", float(f), step=k)
        mlflow.log_artifact(str(summary_json_path))
        if submission_csv_path and Path(submission_csv_path).exists():
            mlflow.log_artifact(str(submission_csv_path))
        local_run_id = run.info.run_id

    row = {
        "exp_id": exp_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": run_name,
        "local_mlflow_run_id": local_run_id,
        "model_dataset": model_dataset_ref,
        "inference_kernel": inference_kernel_slug,
        "num_features": params.get("num_features"),
        "lgb_oof_f1": round(metrics.get("lgb_oof_macro_f1", 0.0), 4),
        "xgb_oof_f1": round(metrics.get("xgb_oof_macro_f1", 0.0), 4),
        "blend_oof_f1": round(metrics.get("blend_oof_macro_f1", 0.0), 4),
        "fold_f1_mean": round(metrics.get("fold_f1_mean", 0.0), 4),
        "fold_f1_min": round(metrics.get("fold_f1_min", 0.0), 4),
        "lb_public_f1": summary.get("lb_score"),
        "submission_ref": None,
        "notes": "",
    }

    if LOG_CSV.exists():
        df = pd.read_csv(LOG_CSV)
        df = df[df["exp_id"] != exp_id]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(LOG_CSV, index=False)
    print(f"Logged {exp_id} to local MLflow (run_id={local_run_id}) and {LOG_CSV.name}")
    return local_run_id


def update_lb_score(exp_id, lb_score, submission_ref=None, notes=""):
    """Attach the real Kaggle Public LB score to an existing local MLflow run & experiments_log.csv."""
    _init_mlflow()
    df = pd.read_csv(LOG_CSV)
    mask = df["exp_id"] == exp_id
    if not mask.any():
        raise ValueError(f"Experiment '{exp_id}' not found in {LOG_CSV}")

    local_run_id = str(df.loc[mask, "local_mlflow_run_id"].iloc[0])
    cv_score = float(df.loc[mask, "blend_oof_f1"].iloc[0])
    lb_val = float(lb_score)
    gap = lb_val - cv_score

    client = mlflow.tracking.MlflowClient()
    client.log_metric(local_run_id, "lb_public_macro_f1", lb_val)
    client.log_metric(local_run_id, "lb_minus_cv_gap", gap)
    if submission_ref is not None:
        client.set_tag(local_run_id, "kaggle_submission_ref", str(submission_ref))
    if notes:
        client.set_tag(local_run_id, "lb_notes", notes)

    df.loc[mask, "lb_public_f1"] = round(lb_val, 5)
    if submission_ref is not None:
        df.loc[mask, "submission_ref"] = str(submission_ref)
    if notes:
        df.loc[mask, "notes"] = notes
    df.to_csv(LOG_CSV, index=False)
    print(
        f"Mapped {exp_id}: CV={cv_score:.4f} | Public LB={lb_val:.5f} | Gap={gap:+.4f} (MLflow run {local_run_id})"
    )
