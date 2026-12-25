# Step-by-step: running the project in Azure ML studio

This guide sets up everything by clicking through **Azure ML studio** (ml.azure.com) and the **Azure portal** (portal.azure.com). No command line is needed. (For a scripted setup instead, see [AZURE_DEPLOYMENT.md](AZURE_DEPLOYMENT.md).)

## What gets built

```
                          +--> 2a. Gradient boosting (v1) ----------------------+
tn-aqi-raw --> 1. Prepare +--> 2b. SARIMA ---------+--> 3. Ensemble ------------+--> 4. Evaluate, select --> 5. Publish
 (data)       (clean+AQI) +--> 2c. Gradient boosting (final) --+                 |    + register             |
                                                   +-----------------------------+                           v
                                                                                                Blob Storage: latest/, runs/
                                                                                                             |
                                                                                        Streamlit dashboard (App Service)
```

**How the models are trained and judged**

- **Time split:**
  - Test windows: the last four 28-day windows (11 Sep to 31 Dec 2024), scored once and never used for any choice.
  - Validation windows: six 28-day windows spread over the year before that (Sep 2023 to Sep 2024), used for every tuning and selection decision.
- **No look-ahead:** before every window, gaps in the data are refilled using only earlier data, and only days with measured readings are scored.
- **Steps 2a, 2b and 2c run in parallel as separate executions.** Each scores its model on validation and test, fits it on all data, and forecasts:
  - **2a** is the untuned first version, kept as a reference.
  - **2b** chooses a SARIMA order for each station by AIC.
  - **2c** runs an Optuna search (40 trials) and calibrates its 80% interval on validation.
- **Step 3** tunes the SARIMA/boosting weight on validation.
- **Step 4** picks the candidate with the lowest **validation** MAE, then evaluates everything on the test windows against three baselines:
  - MAE with confidence intervals, RMSE, MASE
  - a Diebold-Mariano significance test
  - error by horizon and by station
  - how well days above AQI 100 and 200 are caught
  - interval coverage

  It writes a model card and registers the selected model as **`aqi-forecaster`**.
- **Step 5** writes the files the dashboard reads.

## Files you need from the project

| File / folder | Used in |
|---|---|
| `azureml/conda.yaml` | Step 4 (environment) |
| `data/raw/` (12 CSV files) | Step 5 (data asset) |
| `src/` (code plus the 7 `aml_*.yml` component files) | Step 6 (components) |
| `azureml/pipeline.yml` | Step 7, option B |
| the whole repository on GitHub | Step 10 (dashboard) |

### Shared portfolio workspace

This project is set up to live in a workspace shared by all portfolio projects:

| Shared by all projects | Belongs to this project only |
|---|---|
| resource group `rg-ml-projects` | blob container `aqi` and datastore `aqi_results` |
| workspace `ml-projects` (with its storage account, key vault, Application Insights, container registry) | environment `aqi-env`, data asset `tn-aqi-raw` |
| compute cluster `cpu-cluster` | components `aqi_*`, experiment `tn-aqi-pipeline`, model `aqi-forecaster` |
| App Service plan `asp-ml-projects` (one B1 plan can host several dashboards at no extra cost) | web app `aqi-dashboard-...` |

A new project follows the same pattern with its own prefix (for example `churn`): its own container and datastore, `churn-env`, `churn_*` components, its own experiment and model, and its own web app on the same plan.

Use names exactly as written below (`cpu-cluster`, `aqi-env`, `tn-aqi-raw`, `aqi_results`, `aqi`). The component files and the dashboard refer to them.

---

## Step 1. Create the workspace

1. Go to **ml.azure.com** and sign in.
2. Select **Create workspace**.
3. Fill in:
   - **Name:** `ml-projects`
   - **Subscription:** your pay-as-you-go subscription
   - **Resource group:** create new, `rg-ml-projects`
   - **Region:** Australia East
4. Select **Create** and wait about 2 minutes, then open the workspace.

The workspace also creates a storage account, a key vault and Application Insights in `rg-ml-projects`.

## Step 2. Create the compute cluster

1. In the left menu, select **Compute**, then the **Compute clusters** tab, then **+ New**.
2. **Location:** Australia East. **Virtual machine tier:** Dedicated. **Type:** CPU.
3. Select **Select from all options**, search for **Standard_DS3_v2** (4 cores, 14 GB), select it, then **Next**.
4. Fill in:
   - **Compute name:** `cpu-cluster`
   - **Minimum number of nodes:** `0` (so it costs nothing when idle)
   - **Maximum number of nodes:** `3` (so the three model steps run at the same time; use `1` if your quota is small, and they will run one after another)
   - **Idle seconds before scale down:** `300`
5. Select **Create**.

If you get a quota error, lower the maximum nodes to 1, pick **Standard_D2s_v3** or **Standard_D4s_v3**, or request more quota on the **Quota** page. Three DS3_v2 nodes need 12 cores of the DSv2 family.

## Step 3. Create the results container and datastore

The pipeline writes the dashboard files to a blob container called `aqi`.

**3a. Create the container (Azure portal)**

1. In **portal.azure.com**, open the resource group `rg-ml-projects`, then the **storage account** that was created with the workspace (its name is usually based on the workspace name, for example `mlprojects1234...`; the workspace's Overview page in the portal also shows it).
2. Select **Data storage > Containers > + Container**, enter the name `aqi`, then **Create**.
3. While you are here, select **Security + networking > Access keys** and copy **key1**. Also note the storage account name.

**3b. Register it as a datastore (Azure ML studio)**

1. In studio, select **Data** in the left menu, then the **Datastores** tab, then **+ Create**.
2. Fill in:
   - **Datastore name:** `aqi_results`
   - **Datastore type:** Azure Blob Storage
   - **Account selection method:** From Azure subscription. Pick your subscription and the storage account from 3a.
   - **Blob container:** `aqi`
   - **Authentication type:** Account key. Paste key1.
3. Select **Create**.

## Step 4. Create the environment

1. Select **Environments** in the left menu, then the **Custom environments** tab, then **+ Create**.
2. **Name:** `aqi-env`. **Select environment source:** *Use existing docker image with optional conda file*.
3. **Container registry image path:** `mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest`
4. Select **Next**. On the conda file page, delete the example text and paste the contents of `azureml/conda.yaml`.
5. Select **Next**, then **Create**.

The Docker image is built the first time a job uses it (about 10 minutes). It also creates a Container Registry, which costs about USD 5 a month.

## Step 5. Upload the data asset

1. Select **Data** in the left menu, then **+ Create**.
2. **Name:** `tn-aqi-raw`. **Type:** Folder (uri_folder). Select **Next**.
3. **Data source:** From local files. Select **Next**.
4. **Datastore:** `workspaceblobstore`. Select **Next**.
5. **Upload > Upload folder**, choose the project's `data/raw` folder (12 CSV files), select **Next**, then **Create**.

## Step 6. Register the seven components

The component files are in `src/`, next to the code they run. Each component uploads the whole `src` folder, which is small.

Before uploading, delete any `__pycache__` folder inside `src/` if one exists.

For **each** of these files, in this order:

| File | Registers as |
|---|---|
| `aml_1_prepare.yml` | `aqi_prepare` |
| `aml_2_gb_v1.yml` | `aqi_gb_v1` |
| `aml_2_sarima.yml` | `aqi_sarima` |
| `aml_2_gb_final.yml` | `aqi_gb_final` |
| `aml_3_ensemble.yml` | `aqi_ensemble` |
| `aml_4_select.yml` | `aqi_select_register` |
| `aml_5_publish.yml` | `aqi_publish` |

1. Select **Components** in the left menu, then **+ New component** (on some versions the button is **+ Create**).
2. Choose to upload from a **local folder** and select the project's `src` folder.
3. When asked for the component definition, pick the `.yml` file for this round.
4. Select **Next**, check the name and inputs on the review page, then **Create**.

At the end, the Components page should list all seven.

The component files use the environment `azureml:aqi-env:1`, which is version 1 of the environment from step 4. If your `aqi-env` has a different version number (shown on its Environments page), change the `environment:` line in each `aml_*.yml` file to that number before uploading. If you later change any code in `src/`, register the component again with a higher `version:` number in its YAML file, so pipelines pick up the new code.

**If the upload wizard gives you trouble**, use the studio terminal instead. Go to **Notebooks**, upload the project, open a **Terminal** (it asks you to create a small compute instance; stop it afterwards), then run:

```bash
cd tn-aqi-forecasting
for f in src/aml_*.yml; do az ml component create -f "$f" -g rg-ml-projects -w ml-projects; done
```

## Step 7. Build and submit the pipeline

### Option A: Designer (drag and drop)

1. Select **Designer** in the left menu, then **Create a new pipeline using custom components** (the **+** tile).
2. In the left panel, open the **Data** tab and drag **tn-aqi-raw** onto the canvas.
3. Open the **Component** tab and drag all seven components onto the canvas.
4. Connect them by dragging from an output port (bottom of a box) to an input port (top of a box):

   | From | To |
   |---|---|
   | tn-aqi-raw | **1. Clean data** > `raw` |
   | 1 > `processed` | `processed` on **2a**, **2b**, **2c**, **3**, **4** and **5** (six connections) |
   | 2b SARIMA > `model_output` | 3 Ensemble > `sarima` |
   | 2c GB final > `model_output` | 3 Ensemble > `gb_final` |
   | 2a GB v1 > `model_output` | 4 Select > `gb_v1` |
   | 2b SARIMA > `model_output` | 4 Select > `sarima` |
   | 2c GB final > `model_output` | 4 Select > `gb_final` |
   | 3 Ensemble > `model_output` | 4 Select > `ensemble` |
   | 4 Evaluate/select > `selected` | 5 Publish > `selected` |

5. Select the **gear icon (Settings)** on the right. Under **Select compute type** choose *Compute cluster*, then pick `cpu-cluster`.
6. Leave the defaults on the model steps (`horizon` 28, `n_val_folds` 6, `n_test_folds` 4, and on step 2c `n_trials` 40) and on step 4 (`model_name` = `aqi-forecaster`). All other settings, such as the Optuna search space and the SARIMA grid, are in `src/config.yaml`.
7. Point step 5's outputs at the results container. Select the **5. Publish** box, then **Output settings** in its right panel:
   - `latest_out`: datastore **aqi_results**, path `latest/`, mode **Upload**
   - `run_out`: datastore **aqi_results**, path `runs/${{name}}/`, mode **Upload**
8. Select **Configure & Submit**:
   - **Experiment:** create new, `tn-aqi-pipeline`
   - **Job display name:** for example `AQI pipeline - first run`
   - Select **Review + Submit**, then **Submit**.
9. Optional: select **Save** so you can rerun the draft later.

### Option B: Submit the pipeline file

From the studio terminal (see the end of step 6):

```bash
az ml job create -f azureml/pipeline.yml -g rg-ml-projects -w ml-projects --web
```

`azureml/pipeline.yml` describes the same graph as option A, including the output paths.

## Step 8. Check the results

Open **Jobs** > `tn-aqi-pipeline` > your run. The first run takes 40 to 50 minutes (environment image build, cluster start, then about 15 minutes of tuning). Later runs take about 20 to 25 minutes.

- **Graph:** steps 2a, 2b and 2c run side by side. Green means completed.
- **Each model step > Metrics:**
  - `val_mae` (what selection uses), `test_mae`, and a `val_window_mae` chart across the six validation windows
  - for step 2c, also a `trial_val_mae` / `best_val_mae_so_far` chart of the Optuna search, and `conformal_margin`
- **Each model step > Outputs + logs:**
  - `user_logs/std_log.txt` shows every Optuna trial (2c) and the AIC order search (2b)
  - `tuning_trials.csv` (2c) and `sarima_orders.csv` (2b) hold the full results
- **Step 4 > Outputs + logs:**
  - `std_log.txt` shows the validation ranking, the selected model and the full test table
  - the artifacts include `model_comparison.csv`, `model_card.md` and the horizon, station and event tables
- **Step 4 > Metrics:** `val_mae_<model>`, `test_mae_<model>` (including baselines), `selected_test_mae` and `interval_coverage`.
- **Models (left menu):** `aqi-forecaster` has a new version with the model card as its description and tags:
  - `model_type`, `selected_on`, `val_mae`
  - `test_mae`, `test_mae_95ci`, `test_rmse`, `candidates`
- **Dashboard files:** go to **Data > Datastores > aqi_results > Browse**. The `latest/` folder should contain the daily data, predictions, comparison, forecast, evaluation files, model card and `run_info.json`.

**What to expect** (from a run of the same code on the same pinned environment):

| Model | Validation MAE | Test MAE |
|---|---|---|
| Ensemble (SARIMA + GB final) | 21.9 | 25.1 |
| Gradient boosting (final) | 21.9 | 25.3 |
| SARIMA | 22.8 | 25.7 |
| Gradient boosting (v1) | 25.1 | 28.9 |
| Baseline: persistence | | 27.5 |

The ensemble (weight about 0.1 on SARIMA) is normally the one selected and registered. Small differences are possible if the Optuna search hits its time limit before 40 trials. Check `n_trials_completed` on step 2c.

**Using the registered model.** It takes daily history and returns a forecast per station and day; `horizon` is optional:

```python
import mlflow, pandas as pd
model = mlflow.pyfunc.load_model("models:/aqi-forecaster/latest")
history = pd.read_csv("tn_aqi_daily.csv")[["StationId", "Date", "AQI", "PM2.5", "PM10", "NO2", "CO"]]
forecast = model.predict(history, params={"horizon": 14})
```

## Step 9. Push the project to GitHub

The dashboard is deployed from GitHub. Create a repository named `tn-aqi-forecasting` under your account and push the project. Make sure there is no `.env` file in it; `.gitignore` already excludes it.

## Step 10. Put the dashboard online (Azure portal)

**10a. Create the web app**

1. In portal.azure.com, select **Create a resource > Web App**.
2. Fill in:
   - **Resource group:** `rg-ml-projects`
   - **Name:** for example `aqi-dashboard-yogesh` (this becomes `https://<name>.azurewebsites.net`)
   - **Publish:** Code. **Runtime stack:** Python 3.11. **Operating system:** Linux. **Region:** Australia East
   - **Pricing plan:** create new, **Basic B1**
3. On the **Deployment** tab, enable **Continuous deployment**, connect your GitHub account and pick the `tn-aqi-forecasting` repository and the `main` branch.
4. Select **Review + create**, then **Create**.

**10b. Give the app permission to read results and submit jobs**

1. Open the web app. Select **Settings > Identity**, set **System assigned** to **On**, then **Save**.
2. On the same page, select **Azure role assignments > + Add role assignment** and add both of these:
   - **Scope:** Storage. **Resource:** the workspace storage account (from 3a). **Role:** *Storage Blob Data Contributor*
   - **Scope:** Resource group. **Resource group:** `rg-ml-projects`. **Role:** *AzureML Data Scientist*

**10c. Settings**

1. Select **Settings > Environment variables**. On the **App settings** tab, add each of these with **+ Add**, then **Apply**:

   | Name | Value |
   |---|---|
   | `AQI_RESULTS_SOURCE` | `azure` |
   | `AQI_STORAGE_ACCOUNT` | the storage account name from 3a |
   | `AQI_CONTAINER` | `aqi` |
   | `AQI_DATASTORE` | `aqi_results` |
   | `AZURE_SUBSCRIPTION_ID` | your subscription ID (shown on the resource group's Overview) |
   | `AZURE_RESOURCE_GROUP` | `rg-ml-projects` |
   | `AZUREML_WORKSPACE` | `ml-projects` |
   | `AZUREML_COMPUTE` | `cpu-cluster` |
   | `ADMIN_PASSWORD` | a long password of your choice |
   | `SCM_DO_BUILD_DURING_DEPLOYMENT` | `true` |

2. Select **Settings > Configuration > General settings**:
   - **Startup command:** `bash deploy/startup.sh`
   - **Web sockets:** On
   - **Always on:** On
   - Select **Save**.

**10d. Deploy and open it**

1. Select **Deployment > Deployment Center**. The GitHub connection from 10a runs a GitHub Actions build on every push. Check that the latest run succeeded on the **Logs** tab, or under the **Actions** tab on GitHub.
2. Select **Overview > Browse** (or open `https://<name>.azurewebsites.net`). The first load after a deploy can take a couple of minutes while packages install.

The caption under the dashboard title shows which Azure ML job produced the results. Role assignments can take 5 to 10 minutes to apply, so if you see "Could not load results" right after setup, wait and refresh.

## Step 11. Running again

- **From the dashboard:** open the **Run pipeline** tab and enter the admin password. Choose the bundled data or upload station CSV files, then select **Submit Azure ML pipeline**. Use **Check status**, then **Load the new results** when the job completes.
- **From studio:** open the previous job and select **Resubmit** (or **Clone** to change settings).

Each run registers a new version of `aqi-forecaster` and replaces the files in `latest/`. A copy is kept under `runs/<job name>/`.

## Costs and switching things off

| Item | Cost |
|---|---|
| Compute cluster | only while a job runs (minimum nodes = 0) |
| Container Registry (Basic) | about USD 5 per month |
| App Service B1 | about USD 13 to 18 per month depending on region |
| Storage, key vault, Application Insights | cents per month |

- **To pause the dashboard cheaply:** web app > **App Service plan > Scale up** > Free F1. It then sleeps when idle and loads slowly. Move it back to B1 while you are applying for jobs.
- **To remove only this project:** delete its web app, the `aqi` blob container, and its Azure ML assets (components, environment, data asset and model whose names start with `aqi` / `tn-aqi`). Deleting the resource group `rg-ml-projects` would remove every project.
- **Budget alert:** set one under **Cost Management > Budgets**.

## Troubleshooting

| Problem | Fix |
|---|---|
| A step fails | Open the step, **Outputs + logs > user_logs/std_log.txt**. The same command runs locally, e.g. `cd src && python steps.py model --model sarima --processed <folder> --output out` |
| Step 2c takes too long | Lower `n_trials` on step 2c (for example 20), or `timeout_minutes` in `src/config.yaml` |
| "Environment aqi-env not found" | The environment must be named exactly `aqi-env` (step 4) |
| "Datastore aqi_results not found" in step 5 | Check the datastore name (step 3b) and the output paths (step 7, point 7) |
| Quota error | Use a smaller VM size in step 2 or request quota |
| Dashboard: "Application Error" | Web app > **Log stream**. Check the startup command and that the GitHub Actions build succeeded |
| Dashboard: "No results found yet" | The pipeline has not finished, or `latest/` is empty. Check step 8 |
| Dashboard: "Could not submit the job" | Check the *AzureML Data Scientist* role (10b) and that all seven components are registered |
