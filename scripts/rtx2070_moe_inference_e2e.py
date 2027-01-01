# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Pure-inference MoE Producer & inference-node validator for NVIDIA RTX 2070 (8 GiB, sm_75).

Modes:
  - ``mock`` / ``live``: Spawns the real HiveMind Gateway + SQLite WAL HMT ledger + Shield + Producer Agent and
    checks 9 E2E invariants (8192-ctx fleet registration, 401 auth, 403 oversized MoE block, 400 context-overflow
    refusal, granite-moe completion, granite-moe SSE streaming, moe-rust-kernel alias, co-routed crowd-v1, WAL chain).
  - ``fleet-probe``: Read-only audit of a live HiveMind OpenRouter Gateway (/health + /v1/hivemind/producers/fleet).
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

SCHEMA = "hivemind.rtx2070.moe_pure_inference_e2e/2"
MOE_MODELS = (("granite-moe", "granite3.1-moe:3b"), ("coder", "qwen2.5-coder:7b"), ("coder-lite", "qwen2.5-coder:3b"))
CROWD_LOCAL = "hf.co/Vxtzq/Crowd-v1"
OVERSIZED_MOE = ("gpt-oss:20b", "qwen3-coder:30b")
DEFAULT_GATEWAY_URL = "https://hivemind-openrouter-1003063861791.us-central1.run.app"
EXPECTED_FLEET_TIERS = ("granite-moe", "coder", "coder-lite", "crowd-v1")


def _seal(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["receipt_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    return out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _probe_vram_mib() -> tuple[int | None, int | None]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        used, free = (int(x.strip()) for x in out.split(",")[:2])
        return used, free
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None, None


def _start_stub_server(kind: str, hits: list[dict[str, Any]]) -> tuple[http.server.ThreadingHTTPServer, str]:
    port = _free_port()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send(200, json.dumps({"status": "ok", "kind": kind}).encode())
            elif self.path == "/api/ps":
                self._send(200, json.dumps({"models": [{"name": m, "context_length": 8192, "size_vram": 2_000_000_000} for _, m in MOE_MODELS]}).encode())
            elif self.path == "/v1/models":
                ids = [CROWD_LOCAL] if kind == "crowd" else [m for _, m in MOE_MODELS]
                self._send(200, json.dumps({"object": "list", "data": [{"id": m, "object": "model"} for m in ids]}).encode())
            else:
                self._send(404, b'{"error":"not_found"}')

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            model, is_stream = str(body.get("model", "")), bool(body.get("stream") is True)
            hits.append({"upstream": kind, "model": model, "stream": is_stream, "reasoning_effort": body.get("reasoning_effort")})
            cid, now = f"chatcmpl-{kind}-{len(hits)}", int(time.time())
            if is_stream:
                c1 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
                      "choices": [{"index": 0, "delta": {"role": "assistant", "content": f"stream:{kind}"}, "finish_reason": None}]}
                c2 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": model,
                      "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20}}
                self._send(200, f"data: {json.dumps(c1)}\n\ndata: {json.dumps(c2)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")
                return
            self._send(200, json.dumps({
                "id": cid, "object": "chat.completion", "created": now, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ok:{kind}:{model}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 6, "total_tokens": 24},
            }).encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def _spawn(workdir: Path, name: str, argv: list[str], extra_env: dict[str, str]) -> subprocess.Popen[bytes]:
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "PATHEXT", "COMSPEC")
    env = {k: v for k, v in os.environ.items() if k in keep or k.upper() in keep}
    env.update({"PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **extra_env})
    return subprocess.Popen([sys.executable, *argv], stdout=(workdir / f"{name}.log").open("ab"), stderr=subprocess.STDOUT, env=env, cwd=workdir)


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


def probe_fleet(*, gateway_url: str, handle: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """Read-only probe verifying an RTX 2070 producer node on a live HiveMind OpenRouter Gateway."""
    base, own = gateway_url.rstrip("/"), client is None
    cli = client or httpx.Client(timeout=15.0, trust_env=False)
    try:
        r_health, r_fleet = cli.get(base + "/health"), cli.get(base + "/v1/hivemind/producers/fleet")
        fleet = r_fleet.json() if r_fleet.status_code == 200 else {}
        target = next((row for row in (fleet.get("hiveminders") or []) if row.get("handle") == handle), None)
        advertised = set((target or {}).get("models") or [])
        checks = {
            "gateway_health_200": r_health.status_code == 200 and r_health.json().get("status") == "ok",
            "fleet_endpoint_200": r_fleet.status_code == 200 and fleet.get("object") == "hivemind.producer_fleet",
            "rtx2070_handle_live": bool(target and target.get("status") == "live" and int(target.get("live_endpoints") or 0) >= 1),
            "rtx2070_moe_tiers_advertised": {"granite-moe", "coder-lite", "crowd-v1"} <= advertised and not (set(OVERSIZED_MOE) & advertised),
        }
        return _seal({
            "schema": SCHEMA, "recorded_utc": datetime.now(UTC).isoformat(), "mode": "fleet-probe", "evidence": True,
            "gateway_url": base, "target_handle": handle, "checks": checks, "all_checks_ok": all(checks.values()),
            "fleet_summary": {"live_hiveminders": fleet.get("live_hiveminders", 0), "distinct_physical_gpus": fleet.get("distinct_physical_gpus", 0), "live_models": sorted(fleet.get("live_models") or [])},
            "target_entry": target,
        })
    finally:
        if own:
            cli.close()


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
        ep_token, store = secrets.token_urlsafe(32), RouterStore(workdir / "router.db", secrets.token_bytes(32))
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
                                          *allow_args, "--route", f"{CROWD_LOCAL}={crowd_v1_url}"], {"HIVEMIND_ENDPOINT_TOKEN": ep_token})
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
        fleet_entry, deadline = None, time.monotonic() + 30.0
        while time.monotonic() < deadline and not fleet_entry:
            fl = client.get(gw_url + "/v1/hivemind/producers/fleet").json()
            fleet_entry = next((r for r in fl.get("hiveminders", []) if r.get("handle") == "rtx2070_moe_prod" and r.get("status") == "live"), None)
            if not fleet_entry:
                time.sleep(0.2)
        if not fleet_entry:
            raise RuntimeError(f"Producer did not become live: {(workdir / 'agent.log').read_text(encoding='utf-8', errors='replace')[-800:]}")

        now = time.time()
        fleet_ctx = {t: next((r.context_tokens(t) for r in store.active_producers(t, now, 180.0) if r.account_id == prod_id), None) for t in EXPECTED_FLEET_TIERS}
        vram_before = _probe_vram_mib()
        cons_hdr, sh_hdr = {"Authorization": f"Bearer {cons_key}"}, {"Authorization": f"Bearer {ep_token}"}

        unauth_rc = client.post(sh_url + "/v1/chat/completions", json={"model": "granite3.1-moe:3b", "messages": [{"role": "user", "content": "hi"}]}).status_code
        oversized_rcs = {m: client.post(sh_url + "/v1/chat/completions", headers=sh_hdr, json={"model": m, "messages": [{"role": "user", "content": "hi"}]}).status_code for m in OVERSIZED_MOE}
        r_ctx = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr, json={"model": "hivemind/granite-moe", "num_ctx": context_tokens * 2, "max_tokens": 8, "messages": [{"role": "user", "content": "OK"}]})
        r_granite = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr, json={"model": "hivemind/granite-moe", "reasoning_effort": "none", "max_tokens": 16, "messages": [{"role": "user", "content": "Reply with OK."}]})
        vram_mid = _probe_vram_mib()
        with client.stream("POST", gw_url + "/v1/chat/completions", headers=cons_hdr,
                           json={"model": "hivemind/granite-moe", "reasoning_effort": "none", "stream": True, "max_tokens": 16, "messages": [{"role": "user", "content": "Stream OK."}]}) as r_sse:
            sse_rc, sse_ct, sse_body = r_sse.status_code, r_sse.headers.get("content-type", ""), r_sse.read().decode("utf-8", errors="replace")
        r_alias = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr, json={"model": "hivemind/moe-rust-kernel", "max_tokens": 16, "messages": [{"role": "user", "content": "Reply with RUST_OK."}]})
        r_crowd = client.post(gw_url + "/v1/chat/completions", headers=cons_hdr, json={"model": "hivemind/crowd-v1", "max_tokens": 16, "messages": [{"role": "user", "content": "Reply with CROWD_OK."}]})
        vram_after = _probe_vram_mib()
        client.close()

        prod_bal, cons_bal, chain_ok = store.balance(prod_id), store.balance(cons_id), store.verify_chain()
        fleet_models = set(fleet_entry.get("models") or [])
        ctx_err = r_ctx.json().get("error", {}) if r_ctx.headers.get("content-type", "").startswith("application/json") else {}
        checks = {
            "fleet_registered_8192": set(EXPECTED_FLEET_TIERS) <= fleet_models and fleet_entry.get("execution_class") == "gpu" and all(fleet_ctx.get(t) == context_tokens for t in ("granite-moe", "coder", "crowd-v1")),
            "shield_auth_401": unauth_rc == 401,
            "oversized_moe_blocked_403": all(rc == 403 for rc in oversized_rcs.values()),
            "context_overflow_400_refused": r_ctx.status_code == 400 and ctx_err.get("code") == "context_not_available",
            "granite_moe_e2e_200": r_granite.status_code == 200,
            "granite_moe_stream_sse_200": sse_rc == 200 and "text/event-stream" in sse_ct and "data: [DONE]" in sse_body,
            "moe_alias_rust_kernel_e2e_200": r_alias.status_code == 200,
            "crowd_v1_corouted_e2e_200": r_crowd.status_code == 200 and (mode != "mock" or any(h["upstream"] == "crowd" and h["model"] == CROWD_LOCAL for h in hits)),
            "hmt_ledger_exact_and_chained": bool(chain_ok) and prod_bal > 10.0 and cons_bal < 100.0,
        }
        used_vals = [v[0] for v in (vram_before, vram_mid, vram_after) if v[0] is not None]
        free_vals = [v[1] for v in (vram_before, vram_mid, vram_after) if v[1] is not None]
        gpu_telemetry = {"peak_vram_mib": max(used_vals) if used_vals else 0, "min_free_vram_mib": min(free_vals) if free_vals else None, "bf16_used": False}
        gpu_floor_audit = audit_gpu_receipt_floor(gpu_telemetry, device_profile="rtx2070") if mode == "live" else {"ok": True, "skipped_in_mock_mode": True}
        return _seal({
            "schema": SCHEMA, "recorded_utc": datetime.now(UTC).isoformat(), "mode": mode, "evidence": mode == "live",
            "pure_inference_only": True, "checks": checks, "all_checks_ok": all(checks.values()) and bool(gpu_floor_audit["ok"]),
            "oversized_moe_http_codes": oversized_rcs, "fleet_models": sorted(fleet_models), "fleet_context_tokens": fleet_ctx,
            "hmt_balances": {"producer": round(prod_bal, 6), "consumer": round(cons_bal, 6)},
            "gpu_telemetry": gpu_telemetry, "gpu_floor_audit": gpu_floor_audit,
        })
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
    ap = argparse.ArgumentParser(description="Pure-inference MoE Producer & inference-node validator for RTX 2070")
    ap.add_argument("--mode", choices=("mock", "live", "fleet-probe"), default="mock")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--crowd-v1-url", default="http://127.0.0.1:8791")
    ap.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    ap.add_argument("--handle", default="rtx2070-moe-producer")
    ap.add_argument("--receipt", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.receipt.exists():
        raise SystemExit(f"Refusing to overwrite existing receipt: {a.receipt}")
    rec = probe_fleet(gateway_url=a.gateway_url, handle=a.handle) if a.mode == "fleet-probe" else run_e2e(mode=a.mode, ollama_url=a.ollama_url, crowd_v1_url=a.crowd_v1_url)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"mode": rec["mode"], "all_checks_ok": rec["all_checks_ok"], "checks": rec["checks"], "receipt_sha256": rec["receipt_sha256"]}, indent=2))
    return 0 if rec["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
