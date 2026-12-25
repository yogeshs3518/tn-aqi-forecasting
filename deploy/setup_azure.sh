#!/usr/bin/env bash
# Creates every Azure resource for the project, deploys the dashboard and starts the first pipeline run.
#
# Usage (from the project root, after `az login`):
#     ADMIN_PASSWORD='choose-a-password' bash deploy/setup_azure.sh
#
# Optional overrides: LOCATION, RG, WS, CLUSTER, VM_SIZE, MAX_NODES, PLAN, APP, SKU
# Running it again is safe: existing resources are updated, not duplicated.
set -euo pipefail

LOCATION="${LOCATION:-australiaeast}"
RG="${RG:-rg-ml-projects}"
WS="${WS:-ml-projects}"
CLUSTER="${CLUSTER:-cpu-cluster}"
VM_SIZE="${VM_SIZE:-Standard_DS3_v2}"
PLAN="${PLAN:-asp-ml-projects}"
SKU="${SKU:-B1}"
CONTAINER="aqi"
DATASTORE="aqi_results"
ADMIN_PASSWORD="${ADMIN_PASSWORD:?Set ADMIN_PASSWORD, e.g. ADMIN_PASSWORD='...' bash deploy/setup_azure.sh}"

cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$*"; }

step "Checking Azure CLI login and the ml extension"
SUB=$(az account show --query id -o tsv)
echo "Subscription: $(az account show --query name -o tsv) ($SUB)"
az extension add --name ml --upgrade --yes --only-show-errors
for ns in Microsoft.MachineLearningServices Microsoft.Web Microsoft.Storage Microsoft.ContainerRegistry Microsoft.KeyVault Microsoft.Insights; do
  az provider register --namespace "$ns" --only-show-errors >/dev/null
done

# the app name becomes https://<APP>.azurewebsites.net and must be unique across Azure
if [[ -z "${APP:-}" ]]; then
  EXISTING=$(az webapp list -g "$RG" --query "[?starts_with(name,'aqi-dashboard')].name | [0]" -o tsv 2>/dev/null || true)
  APP="${EXISTING:-aqi-dashboard-$(echo "$SUB" | tr -d '-' | cut -c1-6)}"
fi

step "1/8 Resource group $RG in $LOCATION"
az group create --name "$RG" --location "$LOCATION" -o none

step "2/8 Azure ML workspace $WS (also creates storage, key vault and app insights)"
if ! az ml workspace show -n "$WS" -g "$RG" -o none 2>/dev/null; then
  az ml workspace create -n "$WS" -g "$RG" -l "$LOCATION" -o none
fi
STORAGE_ID=$(az ml workspace show -n "$WS" -g "$RG" --query storage_account -o tsv)
STORAGE=$(basename "$STORAGE_ID")
WS_ID=$(az ml workspace show -n "$WS" -g "$RG" --query id -o tsv)
echo "Storage account: $STORAGE"

step "3/8 Blob container '$CONTAINER' and datastore '$DATASTORE'"
KEY=$(az storage account keys list -g "$RG" -n "$STORAGE" --query "[0].value" -o tsv)
az storage container create --name "$CONTAINER" --account-name "$STORAGE" --account-key "$KEY" -o none
DS_FILE="$(mktemp -d)/datastore.yml"
cat > "$DS_FILE" <<EOF
\$schema: https://azuremlschemas.azureedge.net/latest/azureBlob.schema.json
name: $DATASTORE
type: azure_blob
description: Results of the AQI pipeline (latest/, runs/) and files uploaded from the dashboard (uploads/)
account_name: $STORAGE
container_name: $CONTAINER
credentials:
  account_key: $KEY
EOF
az ml datastore create -f "$DS_FILE" -g "$RG" -w "$WS" -o none
rm -f "$DS_FILE"

step "4/8 Compute cluster $CLUSTER ($VM_SIZE, 0 to ${MAX_NODES:-3} nodes, scales to zero when idle)"
if ! az ml compute show -n "$CLUSTER" -g "$RG" -w "$WS" -o none 2>/dev/null; then
  az ml compute create -n "$CLUSTER" --type amlcompute --size "$VM_SIZE" \
    --min-instances 0 --max-instances "${MAX_NODES:-3}" --idle-time-before-scale-down 300 -g "$RG" -w "$WS" -o none
fi

step "5/8 Environment, components and data asset"
RG="$RG" WS="$WS" bash deploy/register_components.sh
if ! az ml data show -n tn-aqi-raw --label latest -g "$RG" -w "$WS" -o none 2>/dev/null; then
  az ml data create --name tn-aqi-raw --version 1 --type uri_folder --path data/raw \
    --description "Daily pollutant data for 12 Tamil Nadu stations, 2023-2024" -g "$RG" -w "$WS" -o none
fi

step "6/8 App Service plan $PLAN ($SKU) and web app $APP"
az appservice plan create -n "$PLAN" -g "$RG" -l "$LOCATION" --is-linux --sku "$SKU" -o none
if ! az webapp show -n "$APP" -g "$RG" -o none 2>/dev/null; then
  az webapp create -n "$APP" -g "$RG" -p "$PLAN" --runtime "PYTHON:3.11" -o none
fi
PRINCIPAL=$(az webapp identity assign -n "$APP" -g "$RG" --query principalId -o tsv)

step "7/8 Permissions for the web app's managed identity and settings"
az role assignment create --assignee-object-id "$PRINCIPAL" --assignee-principal-type ServicePrincipal \
  --role "Storage Blob Data Contributor" --scope "$STORAGE_ID" -o none --only-show-errors || true
az role assignment create --assignee-object-id "$PRINCIPAL" --assignee-principal-type ServicePrincipal \
  --role "AzureML Data Scientist" --scope "$WS_ID" -o none --only-show-errors || true
ALWAYS_ON=true; [[ "$SKU" == "F1" ]] && ALWAYS_ON=false
az webapp config set -n "$APP" -g "$RG" --web-sockets-enabled true --always-on "$ALWAYS_ON" \
  --startup-file "bash deploy/startup.sh" -o none
az webapp config appsettings set -n "$APP" -g "$RG" -o none --settings \
  AQI_RESULTS_SOURCE=azure AQI_STORAGE_ACCOUNT="$STORAGE" AQI_CONTAINER="$CONTAINER" AQI_DATASTORE="$DATASTORE" \
  AZURE_SUBSCRIPTION_ID="$SUB" AZURE_RESOURCE_GROUP="$RG" AZUREML_WORKSPACE="$WS" AZUREML_COMPUTE="$CLUSTER" \
  ADMIN_PASSWORD="$ADMIN_PASSWORD" SCM_DO_BUILD_DURING_DEPLOYMENT=true

cat > .env <<EOF
AQI_RESULTS_SOURCE=local
AZURE_SUBSCRIPTION_ID=$SUB
AZURE_RESOURCE_GROUP=$RG
AZUREML_WORKSPACE=$WS
AZUREML_COMPUTE=$CLUSTER
AQI_DATASTORE=$DATASTORE
AQI_STORAGE_ACCOUNT=$STORAGE
AQI_CONTAINER=$CONTAINER
AQI_WEBAPP=$APP
EOF
echo "Wrote .env (not committed to git)"

step "8/8 Deploying the dashboard code"
RG="$RG" APP="$APP" bash deploy/deploy_app.sh

step "Starting the first pipeline run (the environment image is built on the first run, about 10-15 minutes)"
python3 azureml/submit_pipeline.py

cat <<EOF

Done.
  Dashboard:   https://$APP.azurewebsites.net
  Azure ML:    https://ml.azure.com  (workspace $WS, experiment tn-aqi-pipeline)

The dashboard shows "No results found yet" until the first pipeline run finishes.
Follow the run in Azure ML studio, then refresh the dashboard.
EOF
