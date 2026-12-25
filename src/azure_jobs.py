"""Build, submit and track the Azure ML pipeline.

Used by azureml/submit_pipeline.py (command line) and by the dashboard's
Run pipeline tab, so a job started from either place is the same.

Settings come from environment variables (see .env.example):
    AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZUREML_WORKSPACE,
    AZUREML_COMPUTE (default cpu-cluster), AQI_DATASTORE (default aqi_results)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPONENT_DIR = ROOT / "src"
# step name -> (registered component name, local YAML file)
COMPONENTS = {
    "prepare": ("aqi_prepare", "aml_1_prepare.yml"),
    "gb_v1": ("aqi_gb_v1", "aml_2_gb_v1.yml"),
    "sarima": ("aqi_sarima", "aml_2_sarima.yml"),
    "gb_final": ("aqi_gb_final", "aml_2_gb_final.yml"),
    "ensemble": ("aqi_ensemble", "aml_3_ensemble.yml"),
    "select_register": ("aqi_select_register", "aml_4_select.yml"),
    "publish": ("aqi_publish", "aml_5_publish.yml"),
}
EXPERIMENT = "tn-aqi-pipeline"
RAW_DATA_ASSET = "azureml:tn-aqi-raw@latest"
MODEL_NAME = "aqi-forecaster"

# Azure ML job states, grouped for the dashboard
RUNNING_STATES = {"NotStarted", "Queued", "Preparing", "Provisioning", "Starting", "Running", "Finalizing"}
FAILED_STATES = {"Failed", "Canceled", "CancelRequested", "NotResponding"}


@dataclass
class AzureSettings:
    subscription_id: str = field(default_factory=lambda: os.environ.get("AZURE_SUBSCRIPTION_ID", ""))
    resource_group: str = field(default_factory=lambda: os.environ.get("AZURE_RESOURCE_GROUP", ""))
    workspace: str = field(default_factory=lambda: os.environ.get("AZUREML_WORKSPACE", ""))
    compute: str = field(default_factory=lambda: os.environ.get("AZUREML_COMPUTE", "cpu-cluster"))
    datastore: str = field(default_factory=lambda: os.environ.get("AQI_DATASTORE", "aqi_results"))

    def missing(self):
        return [k for k in ("subscription_id", "resource_group", "workspace") if not getattr(self, k)]

    def datastore_uri(self, path):
        return f"azureml://datastores/{self.datastore}/paths/{path.strip('/')}/"


def get_ml_client(settings=None):
    """MLClient using DefaultAzureCredential (az login locally, managed identity on App Service)."""
    from azure.ai.ml import MLClient
    from azure.identity import DefaultAzureCredential

    s = settings or AzureSettings()
    if s.missing():
        raise RuntimeError(f"Missing Azure settings: {', '.join(s.missing())}")
    return MLClient(DefaultAzureCredential(exclude_interactive_browser_credential=True),
                    s.subscription_id, s.resource_group, s.workspace)


def load_components(ml_client=None, registered=True):
    """Registered components (latest version) from the workspace, or the local YAML files."""
    from azure.ai.ml import load_component

    if registered:
        return {step: ml_client.components.get(name, label="latest") for step, (name, _) in COMPONENTS.items()}
    return {step: load_component(source=COMPONENT_DIR / f) for step, (_, f) in COMPONENTS.items()}


def build_pipeline(components, settings, raw_path=RAW_DATA_ASSET, horizon=28, n_val_folds=6, n_test_folds=4,
                   n_trials=40, source="bundled"):
    """Assemble the pipeline job (same graph as azureml/pipeline.yml). Nothing is sent to Azure here."""
    from azure.ai.ml import Input, Output
    from azure.ai.ml.dsl import pipeline as dsl_pipeline

    c = components

    @dsl_pipeline(
        name="tn_aqi_pipeline",
        display_name=f"AQI pipeline ({source}, {horizon} days)",
        description="Clean data, run each model as its own step, build the ensemble, register the best model, publish",
        compute=settings.compute,
    )
    def aqi_pipeline(raw):
        prepare = c["prepare"](raw=raw)
        processed = prepare.outputs.processed
        win = {"horizon": horizon, "n_val_folds": n_val_folds, "n_test_folds": n_test_folds}
        gb_v1 = c["gb_v1"](processed=processed, **win)
        sarima = c["sarima"](processed=processed, **win)
        gb_final = c["gb_final"](processed=processed, n_trials=n_trials, **win)
        ensemble = c["ensemble"](processed=processed, sarima=sarima.outputs.model_output,
                                 gb_final=gb_final.outputs.model_output)
        select_register = c["select_register"](
            processed=processed, gb_v1=gb_v1.outputs.model_output, sarima=sarima.outputs.model_output,
            gb_final=gb_final.outputs.model_output, ensemble=ensemble.outputs.model_output,
            model_name=MODEL_NAME)
        publish = c["publish"](processed=processed, selected=select_register.outputs.selected, source=source)
        # per-run copy and the 'latest' folder the dashboard reads
        publish.outputs.run_out = Output(type="uri_folder", mode="upload",
                                         path=settings.datastore_uri("runs/${{name}}"))
        publish.outputs.latest_out = Output(type="uri_folder", mode="upload",
                                            path=settings.datastore_uri("latest"))
        return {}

    job = aqi_pipeline(raw=Input(type="uri_folder", path=raw_path))
    job.experiment_name = EXPERIMENT
    job.tags = {"source": source, "horizon": str(horizon), "val_windows": str(n_val_folds),
                "test_windows": str(n_test_folds), "optuna_trials": str(n_trials)}
    return job


def submit(ml_client, job):
    """Submit and return (job name, Azure ML studio link)."""
    created = ml_client.jobs.create_or_update(job)
    return created.name, created.studio_url


def job_status(ml_client, name):
    j = ml_client.jobs.get(name)
    return j.status, j.studio_url


def recent_jobs(ml_client, limit=5):
    """Most recent pipeline runs of this experiment: (name, status, display name, created time)."""
    out = []
    for j in ml_client.jobs.list(parent_job_name=None):
        if getattr(j, "experiment_name", None) != EXPERIMENT:
            continue
        created = getattr(getattr(j, "creation_context", None), "created_at", None)
        out.append((j.name, j.status, j.display_name, created))
        if len(out) >= limit:
            break
    return out
