"""``mie`` command line: serve the API, inspect hardware and models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from mie import __version__
from mie.config.settings import Settings, describe_sources, get_settings, is_loopback_host
from mie.core.exceptions import MieError
from mie.core.logging import configure_logging
from mie.hardware.detector import detect_hardware
from mie.models.catalog import load_catalog
from mie.models.registry import ModelRegistry
from mie.runtime.launcher import LaunchError, serve_local, studio_lock
from mie.runtime.local_check import check_local, local_studio_settings
from mie.runtime.status import runtime_status
from mie.utils.paths import humanize_bytes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mie",
        description="Mini Intelligence Engine — local AI engine control",
    )
    parser.add_argument("--version", action="version", version=f"mie {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the local API and Mini AI Studio")
    serve.add_argument("--host", help="Bind address (default: from settings)")
    serve.add_argument("--port", type=int, help="Port (default: from settings)")
    serve.add_argument("--reload", action="store_true", help="Reload on code changes (dev)")
    serve.add_argument(
        "--local-studio",
        action="store_true",
        help="Serve token-protected Studio on loopback with a verified installed model",
    )
    serve.add_argument("--log-level", help="Override the configured log level")

    doctor = subparsers.add_parser("doctor", help="Check installation, hardware and runtime")
    doctor.add_argument(
        "--json", action="store_true", dest="as_json", help="Machine-readable output"
    )

    local = subparsers.add_parser(
        "check-local", help="Verify the installed local Studio profile without starting it"
    )
    local.add_argument(
        "--json", action="store_true", dest="as_json", help="Machine-readable output"
    )

    models = subparsers.add_parser("models", help="Inspect catalog entries and local files")
    models_commands = models.add_subparsers(dest="models_command", required=True)
    models_commands.add_parser("list", help="List catalog entries and local model files")

    subparsers.add_parser("version", help="Print the MIE version")
    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.local_studio:
        if args.reload or args.host not in (None, "127.0.0.1"):
            print("Local Studio requires 127.0.0.1 with reload disabled.", file=sys.stderr)
            return 2
        settings = local_studio_settings()
        with studio_lock(settings.data_dir):
            return serve_local(
                settings,
                port=args.port if args.port is not None else settings.port,
                level=args.log_level or settings.log_level,
            )

    settings = get_settings()
    host = args.host or settings.host
    if not is_loopback_host(host) and not (
        settings.allow_non_local_bind and settings.require_token
    ):
        print(
            "error: refusing to bind to a non-loopback address; MIE is local-only. "
            "Set allow_non_local_bind=true and require_token=true to override.",
            file=sys.stderr,
        )
        return 2
    level = (args.log_level or settings.log_level).upper()
    configure_logging(level, json_output=settings.log_json, config_file=settings.log_config_file)
    with studio_lock(settings.data_dir):
        uvicorn.run(
            "mie.api.app:create_app",
            factory=True,
            host=host,
            port=args.port or settings.port,
            log_level=level.lower(),
            reload=args.reload,
            proxy_headers=False,
        )
    return 0


def _hardware_summary(settings: Settings) -> dict[str, object]:
    hardware = detect_hardware(settings, refresh=True)
    primary_gpu = hardware.gpu.devices[0] if hardware.gpu.devices else None
    return {
        "os": f"{hardware.os.system} {hardware.os.release}".strip(),
        "cpu": hardware.cpu.model or "unknown",
        "logical_cores": hardware.cpu.logical_cores,
        "ram_total_gb": hardware.memory.total_gb,
        "ram_available_gb": hardware.memory.available_gb,
        "disk_free_gb": hardware.disk.free_gb,
        "python": hardware.python.version,
        "git": hardware.git.version if hardware.git.available else None,
        "gpu": None
        if primary_gpu is None
        else {
            "name": primary_gpu.name,
            "vram_total_mb": primary_gpu.vram_total_mb,
            "driver": primary_gpu.driver_version,
            "cuda": hardware.gpu.cuda_driver_version,
        },
        "gpu_reason": hardware.gpu.reason,
        "torch": hardware.torch.model_dump(),
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.ensure_directories()
    registry = ModelRegistry(settings.database_path)
    registry.initialize()

    payload: dict[str, object] = {
        "version": __version__,
        "settings": describe_sources(settings),
        "database": registry.ping(),
        "hardware": _hardware_summary(settings),
        "runtime": runtime_status(settings),
    }

    if args.as_json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    hardware = payload["hardware"]
    runtime = payload["runtime"]
    print(f"MIE {__version__}")
    print(f"  environment : {payload['settings']['environment']}")
    print(f"  data dir    : {payload['settings']['data_dir']}")
    print(f"  database    : SQLite {payload['database']}")
    print(f"  OS          : {hardware['os']}")
    print(f"  CPU         : {hardware['cpu']} ({hardware['logical_cores']} logical cores)")
    print(
        f"  RAM         : {hardware['ram_total_gb']} GB total, "
        f"{hardware['ram_available_gb']} GB available"
    )
    if hardware["gpu"]:
        gpu = hardware["gpu"]
        print(
            f"  GPU         : {gpu['name']} ({gpu['vram_total_mb']} MiB), "
            f"driver {gpu['driver']}, CUDA {gpu['cuda'] or 'unknown'}"
        )
    else:
        print(f"  GPU         : not available ({hardware['gpu_reason']})")
    torch_info = hardware["torch"]
    print(
        "  PyTorch     : "
        + (
            f"{torch_info['version']} (CUDA {torch_info['cuda_version'] or 'no'})"
            if torch_info["installed"]
            else "not installed"
        )
    )
    print(
        f"  runtime     : device={runtime['device']} ({runtime['device_reason']}), "
        f"backend={runtime['backend']} (available={runtime['backend_available']})"
    )
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.ensure_directories()
    registry = ModelRegistry(settings.database_path)
    registry.initialize()
    registry.sync_from_directory(settings.model_directory)
    catalog = load_catalog()

    print(f"Catalog ({len(catalog.models)} entries)")
    for model in catalog.models:
        marker = "*" if model.recommended else " "
        print(
            f" {marker} {model.model_id:<38} {model.params_b:>4.1f}B {model.quantization:<8} "
            f"{humanize_bytes(model.size_bytes):>9}  {model.licence_spdx}"
        )

    local = registry.list_local_files()
    print(f"\nLocal files in {settings.model_directory} ({len(local)})")
    if not local:
        print("  (none)")
    for record in local:
        print(
            f"  {record.name:<38} {humanize_bytes(record.size_bytes):>9}  "
            f"{record.status:<10} {record.path}"
        )
    return 0


def cmd_check_local(args: argparse.Namespace) -> int:
    report = check_local()
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print("Local Studio checks passed" if report["ready"] else "Local Studio needs attention")
        if report["model"]:
            print(f"  Model: {report['model']}")
        for component, status in report["checks"].items():
            print(f"  {component}: {status}")
    return 0 if report["ready"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "doctor":
            return cmd_doctor(args)
        if args.command == "check-local":
            return cmd_check_local(args)
        if args.command == "models":
            return cmd_models(args)
        if args.command == "version":
            print(f"mie {__version__}")
            return 0
    except LaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except MieError as exc:
        print(f"error: {exc.message} ({exc.code})", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
