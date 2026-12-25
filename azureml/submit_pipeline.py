"""Submit the AQI pipeline to Azure ML from the command line.

Examples (run from the project root after `az login`):
    python azureml/submit_pipeline.py                       # bundled data, default settings
    python azureml/submit_pipeline.py --wait                # stream the logs until it finishes
    python azureml/submit_pipeline.py --horizon 14 --trials 20
    python azureml/submit_pipeline.py --local-components    # use src/aml_*.yml instead of registered components
    python azureml/submit_pipeline.py --dry-run             # build and validate only, nothing is submitted

Azure settings are read from environment variables or a .env file in the project root
(AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZUREML_WORKSPACE, AZUREML_COMPUTE, AQI_DATASTORE).
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import azure_jobs as aj  # noqa: E402


def load_dotenv(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(description="Submit the AQI pipeline to Azure ML")
    ap.add_argument("--raw", default=aj.RAW_DATA_ASSET, help="input data: data asset or azureml:// datastore path")
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--val-folds", type=int, default=6, help="validation windows (tuning and selection)")
    ap.add_argument("--test-folds", type=int, default=4, help="test windows (final scores)")
    ap.add_argument("--trials", type=int, default=40, help="Optuna trials for gradient boosting")
    ap.add_argument("--local-components", action="store_true", help="use src/aml_*.yml")
    ap.add_argument("--wait", action="store_true", help="stream logs until the job ends")
    ap.add_argument("--dry-run", action="store_true", help="build the pipeline without submitting")
    a = ap.parse_args()

    settings = aj.AzureSettings()
    source = "bundled" if a.raw == aj.RAW_DATA_ASSET else "custom"

    if a.dry_run:
        comps = aj.load_components(registered=False)
        job = aj.build_pipeline(comps, settings, a.raw, a.horizon, a.val_folds, a.test_folds, a.trials, source)
        print(f"Pipeline '{job.display_name}' built with steps: {', '.join(job.jobs)}")
        print(f"Outputs go to {settings.datastore_uri('latest')} and {settings.datastore_uri('runs/<job name>')}")
        return

    ml = aj.get_ml_client(settings)
    comps = aj.load_components(ml, registered=not a.local_components)
    job = aj.build_pipeline(comps, settings, a.raw, a.horizon, a.val_folds, a.test_folds, a.trials, source)
    name, url = aj.submit(ml, job)
    print(f"Submitted job {name}\nStudio: {url}")
    if a.wait:
        ml.jobs.stream(name)
        status, _ = aj.job_status(ml, name)
        print(f"Job {name} finished with status {status}")
        sys.exit(0 if status == "Completed" else 1)


if __name__ == "__main__":
    main()
