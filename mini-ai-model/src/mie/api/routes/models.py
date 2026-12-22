"""Model manager routes: catalog, downloads, lifecycle, config and storage.

Every model operation is explicit: nothing is downloaded or loaded unless a
request asks for it. Downloads run in a background thread; progress is polled
through ``GET /models/{model_id}/download``.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from mie.models.manager import ModelManager
from mie.models.schemas import (
    DiscoveryResponse,
    DownloadProgressResponse,
    LoadResponse,
    ManagedModelListResponse,
    ModelConfig,
    ModelDetailResponse,
    StorageResponse,
    UninstallResponse,
    VerifyResponse,
)

router = APIRouter(prefix="/api/v1/models", tags=["models"])


def _manager(request: Request) -> ModelManager:
    return request.app.state.manager


@router.get("", response_model=ManagedModelListResponse)
def list_models(request: Request) -> ManagedModelListResponse:
    return _manager(request).list_models()


@router.get("/storage", response_model=StorageResponse)
def model_storage(request: Request) -> StorageResponse:
    return _manager(request).storage()


@router.post("/discover", response_model=DiscoveryResponse)
def discover_models(request: Request) -> DiscoveryResponse:
    return _manager(request).discover()


@router.get("/{model_id}", response_model=ModelDetailResponse)
def model_detail(model_id: str, request: Request) -> ModelDetailResponse:
    return _manager(request).describe(model_id)


@router.get("/{model_id}/download", response_model=DownloadProgressResponse)
def download_progress(model_id: str, request: Request) -> DownloadProgressResponse:
    return _manager(request).download_status(model_id)


@router.post(
    "/{model_id}/download",
    response_model=DownloadProgressResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_download(model_id: str, request: Request) -> DownloadProgressResponse:
    return _manager(request).start_download(model_id)


@router.delete("/{model_id}/download", response_model=DownloadProgressResponse)
def cancel_download(model_id: str, request: Request) -> DownloadProgressResponse:
    return _manager(request).cancel_download(model_id)


@router.post("/{model_id}/load", response_model=LoadResponse)
def load_model(model_id: str, request: Request) -> LoadResponse:
    return _manager(request).load(model_id)


@router.post("/{model_id}/unload", response_model=LoadResponse)
def unload_model(model_id: str, request: Request) -> LoadResponse:
    return _manager(request).unload(model_id)


@router.post("/{model_id}/verify", response_model=VerifyResponse)
def verify_model(model_id: str, request: Request) -> VerifyResponse:
    return _manager(request).verify(model_id)


@router.get("/{model_id}/config", response_model=ModelConfig)
def get_model_config(model_id: str, request: Request) -> ModelConfig:
    return _manager(request).get_config(model_id)


@router.put("/{model_id}/config", response_model=ModelConfig)
def set_model_config(model_id: str, config: ModelConfig, request: Request) -> ModelConfig:
    return _manager(request).set_config(model_id, config)


@router.delete("/{model_id}", response_model=UninstallResponse)
def uninstall_model(model_id: str, request: Request) -> UninstallResponse:
    return _manager(request).uninstall(model_id)
