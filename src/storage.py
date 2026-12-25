"""Where the dashboard reads results from and where uploads go.

Two back ends with the same methods:
  LocalStore  - data/processed/ on disk (default, used for local runs)
  BlobStore   - an Azure Blob Storage container (used on App Service)

Selected with the AQI_RESULTS_SOURCE environment variable ("local" or "azure").
For Azure, authentication is either
  AZURE_STORAGE_CONNECTION_STRING  (also used for the Azurite emulator in tests), or
  AQI_STORAGE_ACCOUNT + DefaultAzureCredential (managed identity on App Service, az login locally).
"""

import io
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LATEST = "latest"
UPLOADS = "uploads"


class LocalStore:
    kind = "local"

    def __init__(self, folder=ROOT / "data" / "processed"):
        self.folder = Path(folder)

    def describe(self):
        return f"local folder {self.folder}"

    def exists(self, name):
        return (self.folder / name).exists()

    def read_bytes(self, name):
        return (self.folder / name).read_bytes()

    def read_csv(self, name, **kw):
        return pd.read_csv(self.folder / name, **kw) if self.exists(name) else None

    def read_json(self, name):
        return json.loads(self.read_bytes(name)) if self.exists(name) else None


class BlobStore:
    kind = "azure"

    def __init__(self, container=None, prefix=LATEST, account=None, connection_string=None):
        from azure.storage.blob import BlobServiceClient

        self.container_name = container or os.environ.get("AQI_CONTAINER", "aqi")
        self.prefix = prefix.strip("/")
        conn = connection_string or os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if conn:
            service = BlobServiceClient.from_connection_string(conn)
        else:
            from azure.identity import DefaultAzureCredential
            account = account or os.environ.get("AQI_STORAGE_ACCOUNT")
            if not account:
                raise RuntimeError("Set AQI_STORAGE_ACCOUNT or AZURE_STORAGE_CONNECTION_STRING")
            service = BlobServiceClient(f"https://{account}.blob.core.windows.net",
                                        credential=DefaultAzureCredential(exclude_interactive_browser_credential=True))
        self.service = service
        self.container = service.get_container_client(self.container_name)

    def describe(self):
        return f"blob container '{self.container_name}/{self.prefix}' in {self.service.account_name}"

    def _blob(self, name, prefix=None):
        p = self.prefix if prefix is None else prefix.strip("/")
        return self.container.get_blob_client(f"{p}/{name}" if p else name)

    def exists(self, name):
        return self._blob(name).exists()

    def read_bytes(self, name):
        return self._blob(name).download_blob().readall()

    def read_csv(self, name, **kw):
        if not self.exists(name):
            return None
        return pd.read_csv(io.BytesIO(self.read_bytes(name)), **kw)

    def read_json(self, name):
        return json.loads(self.read_bytes(name)) if self.exists(name) else None

    def upload(self, folder, files):
        """Upload {file name: bytes} under folder/ and return the folder path inside the container."""
        folder = folder.strip("/")
        for name, data in files.items():
            self._blob(Path(name).name, prefix=folder).upload_blob(data, overwrite=True)
        return folder

    def write(self, name, data):
        self._blob(name).upload_blob(data, overwrite=True)


def get_store():
    if os.environ.get("AQI_RESULTS_SOURCE", "local").lower() == "azure":
        return BlobStore()
    return LocalStore()
