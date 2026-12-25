# Deploying the project on Azure

This guide puts the whole project on Azure: the pipeline runs as an **Azure ML pipeline job**, the results are stored in **Blob Storage**, and the dashboard runs on **Azure App Service** with a public URL.

## Architecture

```mermaid
flowchart LR
    subgraph AML["Azure ML workspace"]
        direction LR
        D[("Data asset<br/>tn-aqi-raw")] --> P1["1. Prepare"]
        P1 --> M1["2a. GB v1"]
        P1 --> M2["2b. SARIMA"]
        P1 --> M3["2c. GB final"]
        M2 --> E["3. Ensemble"]
        M3 --> E
        M1 --> S["4. Select best<br/>+ register"]
        M2 --> S
        M3 --> S
        E --> S
        S --> P5["5. Publish"]
    end
    P5 --> B[("Blob Storage<br/>aqi/latest/<br/>aqi/runs/&lt;job&gt;/")]
    B --> W["App Service<br/>Streamlit dashboard"]
    V(["Visitors"]) --> W
    A(["Admin"]) -- "upload + submit" --> W
    W -- "uploads/ + new job" --> AML
```

- **Pipeline:** seven registered components (`src/aml_*.yml`) that call `src/steps.py`, with all settings in `src/config.yaml`.
  - **Model steps:** gradient boosting v1, SARIMA and gradient boosting final each run as their own step, in parallel. Each is tuned on six validation windows spread over the year: the AIC order search for SARIMA, and a 40-trial Optuna search for final boosting.
  - **Ensemble step:** tunes the SARIMA/boosting weight on validation.
  - **Evaluate/select step:** picks the candidate with the lowest validation MAE, scores everything once on the four untouched test windows against three baselines, writes a model card and registers the selected model.
- **Environment:** `azureml/environment.yml` with pinned pandas, scikit-learn and statsmodels, built into a Docker image on the first run.
- **Tracking:**
  - Every model step logs its validation and test MAE and the error per validation window; the tuning step also logs every Optuna trial.
  - The select step logs the test scores of all models and baselines, and registers the winner as the MLflow model `aqi-forecaster`, with the model card as its description and its scores as tags.
- **Results:** the publish step writes the dashboard files to `aqi/latest/` (what the dashboard reads) and to `aqi/runs/<job name>/` (history).
- **Dashboard:** reads from Blob Storage using the web app's managed identity, so no keys are stored in the app. Visitors can use every tab; the **Run pipeline** tab needs an admin password and submits a new Azure ML job, optionally with uploaded station files.

**Prefer clicking through the portal?** [AZURE_ML_STUDIO_GUIDE.md](AZURE_ML_STUDIO_GUIDE.md) does the same setup in Azure ML studio without the command line.

There is no schedule because the data does not change. A new run is only needed after a code change or when new station files are uploaded.

## What gets created and what it costs

| Resource | Purpose | Approximate cost |
|---|---|---|
| Azure ML workspace | Pipeline, experiments, model registry | free (pay for what it uses) |
| Storage account | Data asset, results, uploads | cents per month |
| Key Vault, Application Insights | Created with the workspace | cents per month |
| Container Registry (Basic) | Stores the environment image, created on the first run | about USD 5 per month |
| Compute cluster (Standard_DS3_v2, 0 to 1 nodes) | Runs the pipeline | billed only while a run is active; a run takes about 10 to 15 minutes |
| App Service plan B1 (Linux) | Hosts the dashboard, always on | about USD 13 to 18 per month depending on region |

Prices change and differ by region; check the [Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/). Setting a budget alert in Cost Management is a good idea. `deploy/teardown.sh` can move the dashboard to the free F1 tier or remove just this project (see below).

## Prerequisites

1. An Azure subscription (pay-as-you-go works).
2. [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli). On macOS: `brew install azure-cli`.
3. Python 3.10 or newer and git.
4. The project, with its Python packages:

```bash
git clone https://github.com/yogeshs3518/tn-aqi-forecasting.git
cd tn-aqi-forecasting
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
az login
```

If you have more than one subscription, select the right one with `az account set --subscription "<name or id>"`.

## Deploy

```bash
ADMIN_PASSWORD='choose-a-long-password' bash deploy/setup_azure.sh
```

The script runs these steps (about 10 minutes, plus the first pipeline run):

1. Resource group `rg-ml-projects` in `australiaeast`
2. Azure ML workspace `ml-projects` (with its storage account, key vault and app insights)
3. Blob container `aqi` and the Azure ML datastore `aqi_results` that points to it
4. Compute cluster `cpu-cluster` (Standard_DS3_v2, 0 to 3 nodes so the model steps run in parallel, scales down after 5 idle minutes; `MAX_NODES=1` for a small quota)
5. The environment, the seven components and the data asset `tn-aqi-raw` (the 12 station files)
6. App Service plan `asp-ml-projects` (B1) and the web app `aqi-dashboard-xxxxxx`
7. Managed identity for the web app with two roles: *Storage Blob Data Contributor* on the storage account and *AzureML Data Scientist* on the workspace
8. Deploys the dashboard code, then submits the first pipeline run

Defaults can be changed with environment variables, for example:

```bash
LOCATION=australiasoutheast VM_SIZE=Standard_D2s_v3 ADMIN_PASSWORD='...' bash deploy/setup_azure.sh
```

At the end it prints the dashboard URL. The script also writes a `.env` file with the resource names, which the other scripts and `submit_pipeline.py` read. `.env` is in `.gitignore`.

## First run

The first pipeline run takes longer (about 40 to 50 minutes) because Azure ML builds the Docker image for the environment before about 15 minutes of tuning. Later runs reuse the image and take about 20 to 25 minutes.

To follow it, open [Azure ML studio](https://ml.azure.com), pick the `ml-projects` workspace, go to **Jobs**, then the `tn-aqi-pipeline` experiment. The useful views:

- **Pipeline graph:** the seven steps; the three model steps run side by side
- **Metrics** of each model step: validation and test MAE, error per validation window, and the Optuna trial chart for gradient boosting final
- **Models:** `aqi-forecaster` (the candidate with the lowest validation MAE) with a new version for every run, its model card and test scores
- **Outputs + logs** of any step, for troubleshooting

When the run completes, refresh the dashboard. The caption under the title shows which job produced the results.

## Everyday use

| Task | Command |
|---|---|
| Run the pipeline from your laptop | `python azureml/submit_pipeline.py --wait` |
| Run with other settings | `python azureml/submit_pipeline.py --horizon 14 --trials 20` |
| Run the tests | `pip install -r requirements-dev.txt && pytest` |
| Check the pipeline without submitting | `python azureml/submit_pipeline.py --dry-run` |
| After changing `src/` or `azureml/` | `bash deploy/register_components.sh` |
| After changing the dashboard | `bash deploy/deploy_app.sh` |
| Dashboard logs | `az webapp log tail -g rg-ml-projects -n <app name>` |

**From the dashboard:** open the **Run pipeline** tab, enter the admin password, choose the bundled data or upload station files, and press **Submit Azure ML pipeline**. Uploaded files are stored in `aqi/uploads/<timestamp>/` and used as the job input. Use **Check status** to follow the job, then **Load the new results** when it completes.

To change the admin password:

```bash
az webapp config appsettings set -g rg-ml-projects -n <app name> --settings ADMIN_PASSWORD='new-password'
```

## Controlling cost

```bash
bash deploy/teardown.sh free     # move the dashboard to the free F1 tier (sleeps when idle, slow first load)
bash deploy/teardown.sh paid     # back to B1, always on (use this while applying for jobs)
bash deploy/teardown.sh stop     # take the dashboard offline (B1 is still billed while stopped)
bash deploy/teardown.sh remove   # remove only this project (web app, container, Azure ML assets)
bash deploy/teardown.sh delete-all   # delete the whole resource group, i.e. every project
```

The compute cluster costs nothing between runs because it scales to zero.

## Troubleshooting

- **Quota error when creating the cluster or starting a run:** the subscription has no cores for that VM family in the region. Request a quota increase in Azure ML studio (Quota page) or use another size, for example `VM_SIZE=Standard_D2s_v3` or `Standard_D4s_v3`, and rerun the setup script.
- **Dashboard shows "Could not load results" right after setup:** role assignments for the managed identity can take 5 to 10 minutes to apply. Wait and refresh. Until the first run completes, the dashboard shows "No results found yet".
- **Dashboard shows "Application Error":** check `az webapp log tail`. The first start installs the Python packages and can take several minutes.
- **"Could not submit the job" in the Run tab:** check that the web app has the *AzureML Data Scientist* role on the workspace and that `deploy/register_components.sh` has been run at least once.
- **A step fails in Azure ML:** open the step in studio and read `user_logs/std_log.txt`. The same command can be run locally, for example `cd src && python steps.py prepare --raw ../data/raw --processed out/processed`.

## Files added for Azure

```
azureml/
|-- environment.yml, conda.yaml     Docker environment for the pipeline
|-- pipeline.yml                    the pipeline graph (submit with az ml job create)
`-- submit_pipeline.py              submit a run from the command line (Python SDK)
src/
|-- aml_1_prepare.yml ... aml_5_publish.yml   the seven pipeline components
|-- config.yaml, config.py          training, tuning and evaluation settings
|-- steps.py                        step entry points (run by the components)
|-- models.py                       models, time splits, leakage-free windows, MLflow wrapper
|-- tuning.py                       Optuna search, SARIMA order search, ensemble weight, conformal intervals
|-- evaluation.py                   test metrics, bootstrap CIs, Diebold-Mariano, model card
|-- azure_jobs.py                   build, submit and track pipeline jobs (used by the dashboard)
`-- storage.py                      read results from local files or Blob Storage
deploy/
|-- setup_azure.sh                  create everything and deploy
|-- register_components.sh          register a new version of the environment and components
|-- deploy_app.sh                   deploy the dashboard code
|-- startup.sh                      App Service start command
`-- teardown.sh                     stop, downgrade or delete
```
