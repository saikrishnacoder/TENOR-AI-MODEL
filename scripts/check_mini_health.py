"""Check that the hosted dashboard can reach its configured Mini model."""
from __future__ import annotations

import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check_health(url: str) -> tuple[bool, str]:
    request = Request(url, headers={"Accept": "application/json"})
    try:
        response = urlopen(request, timeout=8)
    except HTTPError as exc:
        response = exc

    with response:
        code = response.getcode()
        data = json.loads(response.read(16_384))
    if not isinstance(data, dict):
        raise ValueError("Health endpoint did not return an object")

    database_ready = data.get("database") == "ok"
    inference = data.get("inference_status")
    if inference not in ("ready", "unavailable", "unconfigured", "local_only", "not_checked"):
        inference = "unknown"
    ready = code == 200 and database_ready and inference == "ready" and data.get("inference_ready") is True
    return ready, f"HTTP {code}, database {'ready' if database_ready else 'unavailable'}, Mini {inference}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public dashboard /api/health/ URL")
    args = parser.parse_args()

    for attempt in range(1, 4):
        try:
            ready, message = check_health(args.url)
        except (URLError, OSError, ValueError):
            ready, message = False, "Dashboard health request failed or returned an invalid response"
        print(f"Attempt {attempt}: {message}", flush=True)
        if ready:
            return 0
        if attempt < 3:
            time.sleep(5)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
