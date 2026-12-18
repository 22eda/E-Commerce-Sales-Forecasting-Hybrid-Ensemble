"""Paths and settings shared by the pipeline, the API and the dashboard."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SF_ROOT", Path(__file__).resolve().parents[2]))

RAW_CSV = ROOT / "data" / "online_retail.csv"
DAILY_CSV = ROOT / "data" / "processed" / "daily_revenue.csv"
ARTIFACT_DIR = Path(os.environ.get("SF_ARTIFACT_DIR", ROOT / "artifacts"))
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = "daily-revenue-forecast"

# Same evaluation setup as the thesis notebook.
TEST_DAYS = 60
VAL_DAYS = 98
SEED = 42

# Monitoring: alert when the champion's recent error is this much worse
# than the error it had at selection time.
DRIFT_RATIO = 1.25
