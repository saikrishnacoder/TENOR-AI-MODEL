"""Test helpers: a local HTTP file server and catalog/model builders.

The server implements ``Range`` so resume behaviour is exercised for real over
HTTP instead of through mocks. No test touches the internet or a real model.
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from mie.models.catalog import Catalog, CatalogFile, CatalogModel


class _FileHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        payloads: dict[str, bytes] = self.server.payloads  # type: ignore[attr-defined]
        data = payloads.get(self.path)
        if data is None:
            body = b"not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        start = 0
        range_header = self.headers.get("Range")
        status = 200
        if range_header and range_header.startswith("bytes="):
            start = int(range_header.split("=", 1)[1].split("-", 1)[0] or 0)
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
            status = 206
            self.server.ranges.append(range_header)  # type: ignore[attr-defined]
        body = data[start:]
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class FileServer(ThreadingHTTPServer):
    payloads: dict[str, bytes]
    ranges: list[str]
    daemon_threads = True


def start_file_server() -> tuple[FileServer, str]:
    server = FileServer(("127.0.0.1", 0), _FileHandler)
    server.payloads = {}
    server.ranges = []
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="test-file-server")
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def stop_file_server(server: FileServer) -> None:
    server.shutdown()
    server.server_close()


def make_model(
    *,
    model_id: str = "tiny-test",
    payload: bytes,
    base_url: str | None = None,
    url: str | None = None,
    sha256: str | None = "auto",
    version: str = "1.0",
    min_ram_gb: float = 0.5,
    min_vram_mb: int = 0,
) -> tuple[CatalogModel, bytes]:
    """Build one catalog model; ``sha256='auto'`` computes the real digest."""
    digest = hashlib.sha256(payload).hexdigest() if sha256 == "auto" else sha256
    file_name = f"{model_id}.gguf"
    if url is None and base_url is not None:
        url = f"{base_url}/{file_name}"
    catalog_file = CatalogFile(
        name=file_name,
        url=url,
        size_bytes=len(payload),
        sha256=digest,
    )
    model = CatalogModel(
        model_id=model_id,
        display_name=f"Test {model_id}",
        family="test",
        params_b=0.1,
        quantization="Q4_K_M",
        format="gguf",
        size_bytes=len(payload),
        licence_spdx="MIT",
        licence_url="https://example.invalid/licence",
        source_url="https://example.invalid/source",
        min_ram_gb=min_ram_gb,
        min_vram_mb=min_vram_mb,
        backend="llamacpp",
        context_length=2048,
        version=version,
        files=[catalog_file],
    )
    return model, payload


def fake_hardware(*, total_gb: float = 16.0, vram_mb: int | None = None) -> SimpleNamespace:
    devices = []
    if vram_mb is not None:
        devices.append(
            SimpleNamespace(
                name="Fake GPU", vram_total_mb=vram_mb, driver_version="1.0", cuda_runtime=None
            )
        )
    return SimpleNamespace(
        memory=SimpleNamespace(total_gb=total_gb, available_gb=total_gb / 2),
        gpu=SimpleNamespace(available=vram_mb is not None, devices=devices),
    )


def catalog_of(*models: CatalogModel) -> Catalog:
    return Catalog(models=list(models))
