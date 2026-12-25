#!/usr/bin/env bash
# Pausing and removing this project's Azure resources in the SHARED portfolio workspace.
#
#   bash deploy/teardown.sh stop        # stop this project's dashboard (the site goes offline)
#   bash deploy/teardown.sh start       # start it again
#   bash deploy/teardown.sh free        # move the shared App Service plan to F1 (affects every dashboard on it)
#   bash deploy/teardown.sh paid        # move the shared plan back to B1 (always on)
#   bash deploy/teardown.sh remove      # remove ONLY this project: its web app, blob container and Azure ML assets
#   bash deploy/teardown.sh delete-all  # delete the whole resource group, i.e. EVERY project (cannot be undone)
#
# Note: a stopped web app is still billed for its App Service plan. The plan is shared by all
# project dashboards, so one B1 plan costs the same whether it hosts one dashboard or several.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then set -a; source .env; set +a; fi
RG="${RG:-${AZURE_RESOURCE_GROUP:-rg-ml-projects}}"
WS="${WS:-${AZUREML_WORKSPACE:-ml-projects}}"
PLAN="${PLAN:-asp-ml-projects}"
APP="${APP:-${AQI_WEBAPP:-}}"
STORAGE="${AQI_STORAGE_ACCOUNT:-}"
CONTAINER="${AQI_CONTAINER:-aqi}"

case "${1:-}" in
  stop)   az webapp stop -g "$RG" -n "$APP" && echo "Stopped $APP" ;;
  start)  az webapp start -g "$RG" -n "$APP" && echo "Started https://$APP.azurewebsites.net" ;;
  free)   az appservice plan update -g "$RG" -n "$PLAN" --sku F1 -o none
          az webapp config set -g "$RG" -n "$APP" --always-on false -o none
          echo "Plan $PLAN moved to F1 (free). Dashboards on it sleep when idle and wake slowly." ;;
  paid)   az appservice plan update -g "$RG" -n "$PLAN" --sku B1 -o none
          az webapp config set -g "$RG" -n "$APP" --always-on true -o none
          echo "Plan $PLAN moved to B1 (always on)." ;;
  remove) read -r -p "Remove the AQI project's web app, blob container and Azure ML assets? Type 'aqi' to confirm: " ok
          [[ "$ok" == "aqi" ]] || exit 1
          [[ -n "$APP" ]] && az webapp delete -g "$RG" -n "$APP" && echo "Deleted web app $APP"
          [[ -n "$STORAGE" ]] && az storage container delete --name "$CONTAINER" --account-name "$STORAGE" \
            --auth-mode login -o none && echo "Deleted container $CONTAINER"
          for c in aqi_prepare aqi_gb_v1 aqi_sarima aqi_gb_final aqi_ensemble aqi_select_register aqi_publish; do
            az ml component archive -n "$c" -g "$RG" -w "$WS" -o none 2>/dev/null && echo "Archived component $c"
          done
          az ml environment archive -n aqi-env -g "$RG" -w "$WS" -o none 2>/dev/null && echo "Archived environment aqi-env"
          az ml data archive -n tn-aqi-raw -g "$RG" -w "$WS" -o none 2>/dev/null && echo "Archived data asset tn-aqi-raw"
          az ml model archive -n aqi-forecaster -g "$RG" -w "$WS" -o none 2>/dev/null && echo "Archived model aqi-forecaster"
          echo "The datastore aqi_results and the experiment tn-aqi-pipeline can be removed in Azure ML studio." ;;
  delete-all) read -r -p "Delete resource group $RG and EVERY project in it? Type the name to confirm: " ok
          [[ "$ok" == "$RG" ]] && az group delete -n "$RG" --yes --no-wait && echo "Deleting $RG" ;;
  *)      echo "usage: $0 stop|start|free|paid|remove|delete-all"; exit 1 ;;
esac
