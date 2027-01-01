# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Cross-platform (Windows + Linux) atomic GPU lease helper for local RTX 2070 runs.

Implements both the Python module contract for ``scripts/jepax3_x3r2.py`` and the CLI
contract for ``scripts/x4_gwaya_e2e_eval.py`` / ``scripts/hivemind_dogfood_parity.py``.
Configure path via ``RTX2070_LEASE_FILE`` (default: ``~/.agora/rtx2070.lock``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def lease_file() -> Path:
    env_path = os.environ.get("RTX2070_LEASE_FILE", "").strip()
    return Path(env_path) if env_path else (Path.home() / ".agora" / "rtx2070.lock")


def _read_lock(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _is_expired(record: dict[str, Any] | None, now: float) -> bool:
    return not record or float(record.get("expires_at", 0.0)) <= now


def status() -> dict[str, Any]:
    path, now = lease_file(), time.time()
    rec = _read_lock(path)
    if _is_expired(rec, now):
        return {"held": False, "holder": None, "path": str(path)}
    return {"held": True, "path": str(path), **rec}


def try_acquire(holder: str, purpose: str = "", ttl_s: float = 1800.0, pid: int | None = None) -> bool:
    path, now = lease_file(), time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"holder": holder, "purpose": purpose, "pid": pid or os.getpid(),
               "acquired_at": now, "expires_at": now + max(1.0, float(ttl_s))}
    for _ in range(3):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            return True
        except FileExistsError:
            cur = _read_lock(path)
            if cur and cur.get("holder") == holder:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(path)
                return True
            if _is_expired(cur, now):
                path.unlink(missing_ok=True)
                continue
            return False
    return False


def wait_and_acquire(holder: str, purpose: str = "", ttl_s: float = 1800.0,
                     timeout_s: float = 60.0, pid: int | None = None) -> bool:
    deadline = time.time() + max(0.0, float(timeout_s))
    while not try_acquire(holder, purpose, ttl_s, pid=pid):
        if time.time() >= deadline:
            return False
        time.sleep(0.25)
    return True


def release(holder: str) -> bool:
    path = lease_file()
    cur = _read_lock(path)
    if cur and cur.get("holder") == holder:
        path.unlink(missing_ok=True)
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-platform RTX 2070 local GPU lease")
    sub = ap.add_subparsers(dest="cmd", required=True)
    acq = sub.add_parser("acquire")
    for flag, kw in (("--holder", {"required": True}), ("--purpose", {"default": ""}),
                     ("--ttl", {"type": float, "default": 1800.0}), ("--timeout", {"type": float, "default": 0.0}),
                     ("--pid", {"type": int, "default": os.getpid()})):
        acq.add_argument(flag, **kw)
    sub.add_parser("release").add_argument("--holder", required=True)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status()))
        return 0
    if a.cmd == "acquire":
        return 0 if wait_and_acquire(a.holder, a.purpose, a.ttl, timeout_s=a.timeout, pid=a.pid) else 1
    return 0 if release(a.holder) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
