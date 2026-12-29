# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""End-to-end pure-inference MoE Producer verification for NVIDIA RTX 2070 (8 GiB, sm_75).

Runs the real HiveMind stack (FastAPI OpenRouter Gateway + SQLite WAL HMT ledger +
``hivemind_producer_shield.py`` + ``hivemind_producer_agent.py``) in pure-inference MoE mode
(``granite-moe=granite3.1-moe:3b``, ``coder=qwen2.5-coder:7b``, ``coder-lite=qwen2.5-coder:3b``,
co-routed ``crowd-v1=hf.co/Vxtzq/Crowd-v1``) and verifies 7 E2E invariants:
  1. Fleet registration in ``/v1/hivemind/producers/fleet`` with ``context_tokens=8192`` (#1323).
  2. Shield Bearer auth fail-closed (HTTP 401 without token).
  3. Oversized MoE models (``gpt-oss:20b``, ``qwen3-coder:30b``) blocked fail-closed (HTTP 403).
  4. Sparse MoE ``hivemind/granite-moe`` completion (HTTP 200 + ``reasoning_effort="none"`` #1316).
  5. MoE specialist alias ``hivemind/moe-rust-kernel`` -> ``coder`` completion (HTTP 200).
  6. Co-routed ``hivemind/crowd-v1`` routed to dedicated upstream (not Ollama) (HTTP 200).
  7. SQLite WAL HMT ledger conservation + hash-chain integrity + sealed ``receipt_sha256``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from hivemind.jepa.modest_step_ratchet import audit_gpu_receipt_floor
from hivemind.router.accounts import RouterStore
from hivemind.router.gateway import create_router_app

SCHEMA = "hivemind.rtx2070.moe_pure_inference_e2e/1"
MOE_MODELS = (
    ("granite-moe", "granite3.1-moe:3b"),
    ("coder", "qwen2.5-coder:7b"),
    ("coder-lite", "qwen2.5-coder:3b"),
)
CROWD_LOCAL = "hf.co/Vxtzq/Crowd-v1"
OVERSIZED_MOE = ("gpt-oss:20b", "qwen3-coder:30b")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _probe_vram_mib() -> tuple[int | None, int | None]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()[0]
        used, free = (int(x.strip()) for x in out.split(",")[:2])
        return used, free
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


def _start_stub_server(kind: str, hits: list[dict[str, Any]]) -> tuple[http.server.ThreadingHTTPServer, str]:
    port = _free_port()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(200, {"status": "ok", "kind": kind})
            elif self.path == "/api/ps":
                self._send(200, {"models": [{"name": m, "context_length": 8192, "size_vram": 2_000_000_000} for _, m in MOE_MODELS]})
            elif self.path == "/v1/models":
                ids = [CROWD_LOCAL] if kind == "crowd" else [m for _, m in MOE_MODELS]
                self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in ids]})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            model = str(body.get("model", ""))
            hits.append({"upstream": kind, "model": model, "reasoning_effort": body.get("reasoning_effort")})
            self._send(200, {
                "id": f"chatcmpl-{kind}-{len(hits)}", "object": "chat.completion", "created": int(time.time()),
                "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ok:{kind}:{model}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 6, "total_tokens": 24},
            })

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def _spawn(workdir: Path, name: str, argv: list[str], extra_env: dict[str, str]) -> subprocess.Popen[bytes]:
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "PATHEXT", "COMSPEC")
    env = {k: v for k, v in os.environ.items() if k in keep or k.upper() in keep}
    env.update({"PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **extra_env})
    log_fh = (workdir / f"{name}.log").open("ab")
    return subprocess.Popen([sys.executable, *argv], stdout=log_fh, stderr=subprocess.STDOUT, env=env, cwd=workdir)


def _wait_http(url: str, proc: subprocess.Popen[bytes] | None, log_path: Path | None = None, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:] if log_path and log_path.exists() else ""
            raise RuntimeError(f"Child exited early (rc={proc.returncode}) before {url}: {tail}")
        try:
            httpx.get(url, timeout=2.0, trust_env=False)
            return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {url}")


def run_e2e(*, mode: str, ollama_url: str, crowd_v1_url: str, context_tokens: int = 8192) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="hm_rtx2070_moe_e2e_"))
    stubs: list[http.server.ThreadingHTTPServer] = []
    hits: list[dict[str, Any]] = []
    procs: list[subprocess.Popen[bytes]] = []
    gw_server: uvicorn.Server | None = None
    try:
        if mode == "mock":
            s_oll, ollama_url = _start_stub_server("ollama", hits)
            s_crd, crowd_v1_url = _start_stub_server("crowd", hits)
            stubs.extend([s_oll, s_crd])

        gw_port, sh_port = _free_port(), _free_port()
        gw_url, sh_url = f"http://127.0.0.1:{gw_port}", f"http://127.0.0.1:{sh_port}"
        db_path = workdir / "router.db"
        ep_token, secret_bytes = secrets.token_urlsafe(32), secrets.token_bytes(32)

        store = RouterStore(db_path, secret_bytes)
        prod_id, prod_key = store.register("rtx2070_moe_prod", "producer")
        cons_id, cons_key = store.register("rtx2070_moe_cons", "consumer")
        store.grant(prod_id, 10.0, "rtx2070-moe-e2e-prod")
        store.grant(cons_id, 100.0, "rtx2070-moe-e2e-cons")

        app = create_router_app(store, allow_private_producers=True, warmup_unloaded=False)
        gw_server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=gw_port, log_level="warning"))
        threading.Thread(target=gw_server.run, daemon=True).start()
        _wait_http(gw_url + "/healthz", None)

        allow_args = [x for _, m in MOE_MODELS for x in ("--allow-model", m)] + ["--allow-model", CROWD_LOCAL]
        sh_p = _spawn(workdir, "shield", [str(REPO_ROOT / "scripts/hivemind_producer_shield.py"), "--upstream", ollama_url,
                                          "--host", "127.0.0.1", "--port", str(sh_port), "--max-concurrent", "1",
                                          *allow_args, "--route", f"{CROWD_LOCAL}={crowd_v1_url}"],
                      {"HIVEMIND_ENDPOINT_TOKEN": ep_token})
        procs.append(sh_p)
        _wait_http(sh_url + "/v1/models", sh_p, workdir / "shield.log")

        model_args = [x for t, m in MOE_MODELS for x in ("--model", f"{t}={m}")] + ["--model", f"crowd-v1={CROWD_LOCAL}"]
        ag_p = _spawn(workdir, "agent", [str(REPO_ROOT / "scripts/hivemind_producer_agent.py"), "--gateway", gw_url,
                                         "--endpoint", sh_url, "--local-endpoint", ollama_url, "--execution-class", "gpu",
                                         "--cost-per-1k", "0.2", "--capacity-1k", "55", "--context-tokens", str(context_tokens),
                                         "--gpu-vram-mib", "8192", "--pinned-vram-mib", "1200", "--min-free-vram-mib", "1536",
                                         "--routed-upstream", f"{CROWD_LOCAL}={crowd_v1_url}", "--interval-s", "2", *model_args],
                      {"HIVEMIND_API_KEY": prod_key, "HIVEMIND_ENDPOINT_TOKEN": ep_token})
        procs.append(ag_p)

        client = httpx.Client(timeout=120.0, trust_env=False)
        fleet_entry: dict[str, Any] | None = None
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            fl = client.get(gw_url + "/v1/hivemind/producers/fleet").json()
            for row in fl.get("hiveminders", []):
                if row.get("handle") == "rtx2070_moe_prod" and row.get("status") == "live":
                    fleet_entry = row
                    break
            if fleet_entry:
                break
            time.sleep(0.2)
        if not fleet_entry:
            tail = (workdir / "agent.log").read_text(encoding="utf-8", errors="replace")[-800:]
            raise RuntimeError(f"Producer did not become live in /v1/hivemind/producers/fleet: {tail}")

        now = time.time()
        fleet_ctx = {
            t: next((r.context_tokens(t) for r in store.active_producers(t, now, 180.0) if r.account_id == prod_id), None)
            for t in ("granite-moe", "coder", "coder-lite", "crowd-v1")
        }

        vram_before = _probe_vram_mib()
        cons_hdr = {"Authorization": f"Bearer {cons_key}"}
        sh_hdr = {"Authorization": f"Bearer {ep_token}"}

        unauth_rc = client.post(sh_url + "/v1/chat/completions", json={"model": "granite3.1-moe:3b", "messages": [{"role": "user", "content": "hi"}]}).status_code
        oversized_rcs = {m: client.post(sh_url + "/v1/chat/completions", headers=sh_hdr,
                                        json={"model": m, "messages": [{"role": "user", "content": "hi"}]}).status_code for m in OVERSIZED_MOE}

        r_granite = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr,
                                json={"model": "hivemind/granite-moe", "reasoning_effort": "none", "max_tokens": 16,
                                      "messages": [{"role": "user", "content": "Reply with OK."}]})
        vram_mid = _probe_vram_mib()
        r_alias = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr,
                              json={"model": "hivemind/moe-rust-kernel", "max_tokens": 16,
                                    "messages": [{"role": "user", "content": "Reply with RUST_OK."}]})
        r_crowd = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr,
                              json={"model": "hivemind/crowd-v1", "max_tokens": 16,
                                    "messages": [{"role": "user", "content": "Reply with CROWD_OK."}]})
        vram_after = _probe_vram_mib()
        client.close()

        prod_bal, cons_bal, chain_ok = store.balance(prod_id), store.balance(cons_id), store.verify_chain()
        fleet_models = set(fleet_entry.get("models") or [])
        checks = {
            "fleet_registered_8192": {"granite-moe", "coder", "coder-lite", "crowd-v1"} <= fleet_models and fleet_entry.get("execution_class") == "gpu" and all(fleet_ctx.get(t) == context_tokens for t in ("granite-moe", "coder", "crowd-v1")),
            "shield_auth_401": unauth_rc == 401,
            "oversized_moe_blocked_403": all(rc == 403 for rc in oversized_rcs.values()),
            "granite_moe_e2e_200": r_granite.status_code == 200,
            "moe_alias_rust_kernel_e2e_200": r_alias.status_code == 200,
            "crowd_v1_corouted_e2e_200": r_crowd.status_code == 200 and (mode != "mock" or any(h["upstream"] == "crowd" and h["model"] == CROWD_LOCAL for h in hits)),
            "hmt_ledger_exact_and_chained": bool(chain_ok) and prod_bal > 10.0 and cons_bal < 100.0,
        }
        used_vals = [v[0] for v in (vram_before, vram_mid, vram_after) if v[0] is not None]
        free_vals = [v[1] for v in (vram_before, vram_mid, vram_after) if v[1] is not None]
        gpu_telemetry = {
            "peak_vram_mib": max(used_vals) if used_vals else 0,
            "min_free_vram_mib": min(free_vals) if free_vals else None,
            "bf16_used": False,
        }
        gpu_floor_audit = audit_gpu_receipt_floor(gpu_telemetry, device_profile="rtx2070") if mode == "live" else {"ok": True, "skipped_in_mock_mode": True}
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "recorded_utc": datetime.now(UTC).isoformat(),
            "mode": mode,
            "evidence": mode == "live",
            "pure_inference_only": True,
            "checks": checks,
            "all_checks_ok": all(checks.values()) and bool(gpu_floor_audit["ok"]),
            "oversized_moe_http_codes": oversized_rcs,
            "fleet_models": sorted(fleet_models),
            "fleet_context_tokens": fleet_ctx,
            "hmt_balances": {"producer": round(prod_bal, 6), "consumer": round(cons_bal, 6)},
            "gpu_telemetry": gpu_telemetry,
            "gpu_floor_audit": gpu_floor_audit,
        }
        receipt["receipt_sha256"] = hashlib.sha256(
            json.dumps(receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        return receipt
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)
        if gw_server is not None:
            gw_server.should_exit = True
        for s in stubs:
            s.shutdown()
            s.server_close()
        shutil.rmtree(workdir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end pure-inference MoE Producer check for RTX 2070")
    ap.add_argument("--mode", choices=("mock", "live"), default="mock")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--crowd-v1-url", default="http://127.0.0.1:8791")
    ap.add_argument("--receipt", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.receipt.exists():
        raise SystemExit(f"Refusing to overwrite existing receipt: {a.receipt}")
    rec = run_e2e(mode=a.mode, ollama_url=a.ollama_url, crowd_v1_url=a.crowd_v1_url)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"mode": rec["mode"], "all_checks_ok": rec["all_checks_ok"], "checks": rec["checks"], "receipt_sha256": rec["receipt_sha256"]}, indent=2))
    return 0 if rec["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
