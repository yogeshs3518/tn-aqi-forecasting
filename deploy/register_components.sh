#!/usr/bin/env bash
# Registers the Azure ML environment and the four pipeline components.
# Run again after changing anything in src/ or azureml/, so new pipeline runs use the new code.
# Each run creates a new version (a timestamp); the dashboard and submit_pipeline.py use the latest.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
RG="${RG:-${AZURE_RESOURCE_GROUP:-rg-ml-projects}}"
WS="${WS:-${AZUREML_WORKSPACE:-ml-projects}}"
VERSION="$(date +%Y%m%d%H%M%S)"

az ml environment create -f azureml/environment.yml --set version="$VERSION" -g "$RG" -w "$WS" -o none
echo "  registered environment aqi-env:$VERSION"
for f in src/aml_*.yml; do
  az ml component create -f "$f" --set version="$VERSION" \
    --set environment="azureml:aqi-env:$VERSION" -g "$RG" -w "$WS" -o none
  echo "  registered $(basename "$f") as version $VERSION"
done
