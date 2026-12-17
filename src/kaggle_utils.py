"""Reusable Kaggle API helpers built on kagglesdk (works with KGAT_ API tokens).

Requires env var KAGGLE_API_TOKEN.
Provides:
  - upload_dataset_folder(folder, ref, title, notes, subtitle)
  - download_dataset_file(owner, slug, file_name, out_path)
  - push_notebook_kernel(nb_path, slug, title, competition_sources, dataset_sources, enable_gpu)
  - get_kernel_status(owner, slug)
  - list_kernel_outputs(owner, slug)
  - submit_csv(competition, csv_path, message)
  - list_submissions(competition)
"""

import os

import requests
from kagglesdk import KaggleClient
from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
from kagglesdk.competitions.types.competition_api_service import (
    ApiCreateSubmissionRequest,
    ApiListSubmissionsRequest,
    ApiStartSubmissionUploadRequest,
)
from kagglesdk.datasets.types.dataset_api_service import (
    ApiCreateDatasetRequest,
    ApiCreateDatasetVersionRequest,
    ApiCreateDatasetVersionRequestBody,
    ApiDatasetNewFile,
    ApiDownloadDatasetRequest,
    ApiGetDatasetRequest,
)
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
    ApiSaveKernelRequest,
)


def _upload_blob(client, path, blob_type):
    req = ApiStartBlobUploadRequest()
    req.type = blob_type
    req.name = os.path.basename(path)
    req.content_length = os.path.getsize(path)
    req.last_modified_epoch_seconds = int(os.path.getmtime(path))
    resp = client.blobs.blob_api_client.start_blob_upload(req)
    with open(path, "rb") as fp:
        r = requests.put(resp.create_url, data=fp)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Blob upload failed for {path}: HTTP {r.status_code} {r.text[:200]}")
    return resp.token


def _new_file(token):
    f = ApiDatasetNewFile()
    f.token = token
    return f


def upload_dataset_folder(folder, ref, title, notes="update", subtitle=None):
    """Create (private) dataset `ref` ('owner/slug') from files in `folder`, or push a new version."""
    owner, slug = ref.split("/")
    client = KaggleClient()
    tokens = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            tokens.append(_upload_blob(client, p, ApiBlobType.DATASET))
            print("uploaded", name, f"{os.path.getsize(p) / 1e6:.2f} MB")

    exists = True
    try:
        g = ApiGetDatasetRequest()
        g.owner_slug, g.dataset_slug = owner, slug
        client.datasets.dataset_api_client.get_dataset(g)
    except Exception:
        exists = False

    if exists:
        body = ApiCreateDatasetVersionRequestBody()
        body.version_notes = notes
        body.files = [_new_file(t) for t in tokens]
        body.delete_old_versions = False
        req = ApiCreateDatasetVersionRequest()
        req.owner_slug, req.dataset_slug, req.body = owner, slug, body
        resp = client.datasets.dataset_api_client.create_dataset_version(req)
        print("new dataset version:", ref)
    else:
        req = ApiCreateDatasetRequest()
        req.owner_slug, req.slug, req.title = owner, slug, title
        req.license_name = "CC0-1.0"
        req.subtitle = subtitle
        req.description = notes
        req.is_private = True
        req.files = [_new_file(t) for t in tokens]
        resp = client.datasets.dataset_api_client.create_dataset(req)
        print("created dataset:", ref)
    return resp


def download_dataset_file(owner, slug, file_name, out_path):
    """Download a single file from a private/public Kaggle dataset using kagglesdk."""
    client = KaggleClient()
    req = ApiDownloadDatasetRequest()
    req.owner_slug = owner
    req.dataset_slug = slug
    req.file_name = file_name
    req.raw = True
    resp = client.datasets.dataset_api_client.download_dataset(req)
    with open(out_path, "wb") as fp:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fp.write(chunk)
    return out_path


def push_notebook_kernel(
    nb_path,
    slug,
    title,
    competition_sources=None,
    dataset_sources=None,
    enable_gpu=False,
    enable_internet=False,
):
    """Push and execute a Jupyter notebook on Kaggle Kernels."""
    client = KaggleClient()
    with open(nb_path, encoding="utf-8") as f:
        nb_text = f.read()
    req = ApiSaveKernelRequest()
    req.slug = slug
    req.new_title = title
    req.text = nb_text
    req.language = "python"
    req.kernel_type = "notebook"
    req.is_private = True
    req.enable_gpu = enable_gpu
    req.enable_internet = enable_internet
    req.competition_data_sources = competition_sources or []
    req.dataset_data_sources = dataset_sources or []
    return client.kernels.kernels_api_client.save_kernel(req)


def get_kernel_status(owner, slug):
    client = KaggleClient()
    req = ApiGetKernelSessionStatusRequest()
    req.user_name = owner
    req.kernel_slug = slug
    return client.kernels.kernels_api_client.get_kernel_session_status(req)


def list_kernel_outputs(owner, slug):
    client = KaggleClient()
    req = ApiListKernelSessionOutputRequest()
    req.user_name = owner
    req.kernel_slug = slug
    return client.kernels.kernels_api_client.list_kernel_session_output(req)


def submit_csv(competition, csv_path, message):
    """Upload and submit a CSV file to a Kaggle competition via kagglesdk."""
    client = KaggleClient()
    start_req = ApiStartSubmissionUploadRequest()
    start_req.competition_name = competition
    start_req.file_name = os.path.basename(csv_path)
    start_req.content_length = os.path.getsize(csv_path)
    start_req.last_modified_epoch_seconds = int(os.path.getmtime(csv_path))
    start_resp = client.competitions.competition_api_client.start_submission_upload(start_req)

    with open(csv_path, "rb") as fp:
        r = requests.put(start_resp.create_url, data=fp)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Submission upload failed: HTTP {r.status_code} {r.text[:200]}")

    sub_req = ApiCreateSubmissionRequest()
    sub_req.competition_name = competition
    sub_req.blob_file_tokens = start_resp.token
    sub_req.submission_description = message
    return client.competitions.competition_api_client.create_submission(sub_req)


def list_submissions(competition):
    """List competition submissions and public scores."""
    client = KaggleClient()
    req = ApiListSubmissionsRequest()
    req.competition_name = competition
    resp = client.competitions.competition_api_client.list_submissions(req)
    return resp.submissions or []
