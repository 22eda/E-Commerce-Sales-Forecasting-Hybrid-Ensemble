#!/bin/sh
# APP=api (default) serves FastAPI, APP=dashboard serves Streamlit.
set -e
if [ "${APP:-api}" = "dashboard" ]; then
  exec streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" \
    --server.headless true --browser.gatherUsageStats false
fi
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
