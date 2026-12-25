#!/usr/bin/env bash
# App Service startup command (set by setup_azure.sh): bash deploy/startup.sh
python -m streamlit run app/streamlit_app.py \
  --server.port "${PORT:-8000}" \
  --server.address 0.0.0.0 \
  --server.headless true
