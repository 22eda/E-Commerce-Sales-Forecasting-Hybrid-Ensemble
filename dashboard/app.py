"""Streamlit dashboard: forecast, model comparison and monitoring.

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from salesforecast import config  # noqa: E402
from salesforecast.data import load_daily  # noqa: E402
from salesforecast.train import load  # noqa: E402

LABELS = {"sarimax": "SARIMAX", "log_xgboost": "Log-XGBoost", "naive_last_week": "Naive (last week)"}
COLORS = {"actual": "#1F2937", "sarimax": "#2563EB", "log_xgboost": "#16A34A", "naive_last_week": "#9CA3AF"}

st.set_page_config(page_title="Daily Revenue Forecast", page_icon="📈", layout="wide")


@st.cache_resource
def get_bundle():
    return load(config.ARTIFACT_DIR)


@st.cache_data
def get_series():
    return load_daily()


bundle, series = get_bundle(), get_series()
champ = bundle.champion
test = bundle.test

st.title("Daily Revenue Forecast")
st.caption("Online Retail II (UCI), Dec 2009 to Dec 2011. Bachelor's thesis turned into a "
           "service: data pipeline → model selection → API → monitoring.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Champion model", LABELS[champ])
c2.metric("Test MAE (60 days)", f"£{test[champ]['mae']:,.0f}")
c3.metric("vs. naive RMSE", f"{(1 - test[champ]['rmse'] / test['naive_last_week']['rmse']):.0%} lower")
c4.metric("Trained until", str(bundle.trained_until.date()))

tab_fc, tab_bt, tab_mon, tab_about = st.tabs(["Forecast", "Backtest", "Monitoring", "How it works"])

with tab_fc:
    left, right = st.columns([1, 3])
    horizon = left.slider("Days ahead", 1, 28, 14)
    lookback = left.slider("History shown (days)", 30, 365, 90)
    chosen = left.multiselect("Models", list(bundle.models), default=[champ], format_func=LABELS.get)

    fig = go.Figure()
    hist = series.iloc[-lookback:]
    fig.add_scatter(x=hist.index, y=hist, name="Actual", line=dict(color=COLORS["actual"], width=1.5))
    table = {}
    for name in chosen:
        fc = bundle.models[name].forecast(series, horizon)
        table[LABELS[name]] = fc
        fig.add_scatter(x=fc.index, y=fc, name=LABELS[name],
                        line=dict(color=COLORS[name], dash="dash", width=2))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickprefix="£",
                      legend=dict(orientation="h", y=1.08))
    right.plotly_chart(fig, use_container_width=True)
    if table:
        df = pd.DataFrame(table)
        df.index = df.index.strftime("%a %d %b %Y")
        right.dataframe(df.style.format("£{:,.0f}"), use_container_width=True)
    st.info("The store is closed on Saturdays, which is why those days forecast £0.")

with tab_bt:
    st.subheader("One-day-ahead forecasts on the last 60 days")
    bt = bundle.backtest
    fig = go.Figure()
    for col in bt.columns:
        fig.add_scatter(x=bt.index, y=bt[col], name=LABELS.get(col, "Actual"),
                        line=dict(color=COLORS[col], width=2 if col in ("actual", champ) else 1,
                                  dash=None if col == "actual" else "dash"))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickprefix="£")
    st.plotly_chart(fig, use_container_width=True)

    rows = [{"Model": LABELS[n], "Validation RMSE (chooses champion)": bundle.selection[n]["rmse"],
             "Test MAE": test[n]["mae"], "Test RMSE": test[n]["rmse"], "Test R²": test[n]["r2"]}
            for n in bundle.models]
    st.dataframe(pd.DataFrame(rows).style.format({c: "£{:,.0f}" for c in
                 ["Validation RMSE (chooses champion)", "Test MAE", "Test RMSE"]} | {"Test R²": "{:.3f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("The champion is chosen on a validation window that ends before the test window, "
               "so the test numbers are an honest estimate.")

with tab_mon:
    st.subheader("Weekly retraining replay")
    replay_path = config.ARTIFACT_DIR / "replay.csv"
    if replay_path.exists():
        rep = pd.read_csv(replay_path)
        live = rep.dropna(subset=["live_mae"])
        fig = go.Figure()
        fig.add_bar(x=live["week_ending"], y=live["live_mae"], name="Live MAE of last week's champion",
                    marker_color=["#DC2626" if d else "#2563EB" for d in live["drift"]])
        fig.add_scatter(x=live["week_ending"], y=live["reference_mae"] * config.DRIFT_RATIO,
                        name=f"Alert threshold ({config.DRIFT_RATIO}× validation MAE)",
                        line=dict(color="#D97706", dash="dot"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis_tickprefix="£")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(rep, hide_index=True, use_container_width=True)
        st.caption("Each week the previous champion is scored on the 7 days it had not seen, then the "
                   "pipeline retrains. Red bars crossed the alert threshold: the November gift season "
                   "is harder to forecast than the validation period.")
    else:
        st.write("Run `python -m salesforecast.monitor` to create the replay report.")

with tab_about:
    st.markdown("""
**Pipeline**

1. `salesforecast.data` cleans 1,067,371 raw transactions to 805,549 and builds a 739-day revenue series.
2. `salesforecast.train` backtests SARIMAX, Log-XGBoost and a naive baseline, picks the champion on a
   validation window, reports test metrics, refits on all data and logs the run to MLflow.
3. `api/` serves forecasts with FastAPI; this dashboard reads the same model bundle.
4. A GitHub Actions job retrains weekly and runs `salesforecast.monitor`, which flags drift when the
   champion's live error exceeds its validation error by 25%.

**Why SARIMAX?** With 651 training days the feature-heavy models had too little data to beat a
well-specified seasonal model. The thesis Bi-LSTM and stacking ensemble scored lower and are not served.
""")
