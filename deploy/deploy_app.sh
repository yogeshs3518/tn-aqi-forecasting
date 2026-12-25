#!/usr/bin/env bash
# Packages the dashboard and deploys it to the App Service web app.
# Run after code changes:   bash deploy/deploy_app.sh
# Reads RG and APP from the environment or from .env (AQI_WEBAPP).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .env ]]; then set -a; source .env; set +a; fi
RG="${RG:-${AZURE_RESOURCE_GROUP:-rg-ml-projects}}"
APP="${APP:-${AQI_WEBAPP:?Set APP to the web app name}}"

ZIP="$(pwd)/aqi_dashboard.zip"
rm -f "$ZIP"
# only what the app needs: code, component definitions, bundled raw data, config
zip -qr "$ZIP" app src azureml data/raw requirements.txt deploy/startup.sh .streamlit \
  -x "*/__pycache__/*" "*.pyc"
echo "Package: $(du -h "$ZIP" | cut -f1)"

az webapp deploy -g "$RG" -n "$APP" --src-path "$ZIP" --type zip --track-status false -o none
rm -f "$ZIP"
echo "Deployed to https://$APP.azurewebsites.net (the first start installs packages and takes a few minutes)"
