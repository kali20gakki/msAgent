#!/usr/bin/env python3
"""Check vLLM health, model API, and profiler routes."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.error
import urllib.request


def url(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def probe(target: str, method: str = "GET", body: bytes | None = None) -> tuple[int, str]:
    req = urllib.request.Request(target, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=8) as response:
            return response.status, response.read(512).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(512).decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, str(exc)


def route_exists(base: str, path: str) -> tuple[bool, int, str]:
    status, text = probe(url(base, path), "OPTIONS")
    if status not in (0, 404, 405):
        return status < 500, status, text
    status, text = probe(url(base, path), "POST")
    return status in (200, 201, 202, 204, 400, 405, 422), status, text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read JSON config: {exc}", file=sys.stderr)
        return 2
    nodes = config.get("nodes", [])
    if not nodes:
        print("ERROR: config.nodes is empty", file=sys.stderr)
        return 2
    proxy = config.get("proxy", {})
    if not proxy.get("host") or not proxy.get("port"):
        print("ERROR: config.proxy must contain host and port", file=sys.stderr)
        return 2
    proxy_base = f"{proxy.get('scheme', 'http')}://{proxy['host']}:{proxy['port']}"

    failed = 0
    for node in nodes:
        name = node.get("name", "unnamed")
        try:
            base = f"{node.get('scheme', 'http')}://{node['host']}:{node['port']}"
        except KeyError as exc:
            print(f"  FAIL: missing field {exc}")
            failed += 1
            continue
        print(f"[{name}] stage={node.get('stage')} node={base} proxy={proxy_base}")
        status, text = probe(url(base, node.get("health_path", "/health")))
        ok = 200 <= status < 300
        print(f"  health: {'OK' if ok else 'FAIL'} HTTP {status or 'connection-error'}")
        failed += not ok
        status, _ = probe(url(proxy_base, "/v1/models"))
        ok = 200 <= status < 300
        print(f"  models: {'OK' if ok else 'FAIL'} HTTP {status or 'connection-error'}")
        failed += not ok
        for key, default in (("start_profile_path", "/start_profile"), ("stop_profile_path", "/stop_profile")):
            exists, status, _ = route_exists(base, node.get(key, default))
            print(f"  {key}: {'OK' if exists else 'FAIL'} HTTP {status or 'connection-error'}")
            failed += not exists
    print(f"\npreflight: {'PASS' if failed == 0 else f'FAIL ({failed} checks)'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
