#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Zero-dependency HiveMind OpenRouter client & local loopback bridge for JEPA-LeanLM (`hivemind/jepa-leanlm`).

Designed for any local Linux workstation (including older CPU-only Linux machines with zero GPU)
to access the `JEPA-LeanLM` Neuro-Symbolic Lean 4 Prover & Premise Retriever (`hivemind/jepa-leanlm`
and `hivemind/jepa-leanlm-ollama`) hosted on `socreateai-agora-hermes-node1` through the GCP Cloud Run
`hivemind-openrouter` gateway (`https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app`).

Supports:
  1. Direct CLI commands (`prove`, `retrieve`, `audit`, `models`, `env`) for Claude Code & Antigravity (`agy`).
  2. Local loopback HTTP bridge (`serve --port 8094`) exposing `/v1/jepa/prove`, `/v1/jepa/retrieve`,
     `/v1/jepa/audit`, `/v1/chat/completions`, `/api/generate`, `/v1/models`, and `/health` on
     `http://127.0.0.1:8094` so the `jepa-leanlm-prover` skill works identically on any old Linux machine.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping
import urllib.error
import urllib.request

DEFAULT_GATEWAYS: tuple[str, ...] = (
    "https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app",
    "https://hivemind-openrouter-1003063861791.us-central1.run.app",
)
DEFAULT_MODEL: str = "hivemind/jepa-leanlm"
DEFAULT_OLLAMA_MODEL: str = "hivemind/jepa-leanlm-ollama"


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Resolve `HIVEMIND_API_KEY` from CLI flag, environment, or standard HiveMind credential files."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("HIVEMIND_API_KEY", "").strip()
    if env_key:
        return env_key

    json_creds = Path.home() / ".hivemind" / "credentials.json"
    if json_creds.is_file():
        try:
            data = json.loads(json_creds.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("api_key"), str) and data["api_key"].strip():
                return data["api_key"].strip()
        except (OSError, ValueError):
            pass

    candidate_files = (
        Path.home() / ".config" / "hivemind" / "credentials.env",
        Path.home() / ".hivemind" / "credentials.env",
        Path.home() / ".hivemind" / "api_key",
        Path.home() / "hivemind-producer" / "api_key",
    )
    for path in candidate_files:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        for line in text.splitlines():
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue
            if clean.startswith("export "):
                clean = clean[len("export ") :].strip()
            if clean.startswith("HIVEMIND_API_KEY="):
                val = clean.split("=", 1)[1].strip().strip("'\"")
                if val:
                    return val
            elif clean.startswith(("hm-", "hm_live_")) and "=" not in clean:
                return clean
    return ""


def resolve_gateway(explicit_gateway: str | None = None) -> str:
    if explicit_gateway and explicit_gateway.strip():
        return explicit_gateway.strip().rstrip("/")
    env_gw = os.environ.get("HIVEMIND_GATEWAY", "").strip()
    if env_gw:
        return env_gw.rstrip("/")
    return DEFAULT_GATEWAYS[0]


def call_openrouter_json(
    path: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    api_key: str = "",
    gateway: str | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Perform an HTTPS JSON request to the GCP Cloud Run `hivemind-openrouter` gateway."""
    gw = resolve_gateway(gateway)
    url = f"{gw}{path}"
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(dict(payload)).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
        except ValueError:
            err_json = {"error": {"message": err_body, "http_status": exc.code}}
        raise RuntimeError(f"HTTP {exc.code} from {url}: {json.dumps(err_json)}") from exc


def remote_prove(
    prompt: str,
    *,
    api_key: str,
    gateway: str | None = None,
    domain_filter: str | None = None,
    top_k: int = 3,
    use_ollama: bool = True,
    model: str = DEFAULT_MODEL,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Invoke `hivemind/jepa-leanlm` on GCP `hivemind-openrouter` for neuro-symbolic proof synthesis."""
    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "options": {
            "jepa_mode": "prove",
            "top_k": int(top_k),
            "use_ollama": bool(use_ollama),
            **({"domain_filter": domain_filter} if domain_filter else {}),
        },
    }
    resp = call_openrouter_json(
        "/v1/chat/completions",
        method="POST",
        payload=chat_payload,
        api_key=api_key,
        gateway=gateway,
        timeout_s=timeout_s,
    )
    if isinstance(resp.get("jepa_receipt"), dict):
        out = dict(resp["jepa_receipt"])
        if "hivemind" in resp:
            out["hivemind_openrouter"] = resp["hivemind"]
        return out
    content = ""
    choices = resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content") or "")
    return {
        "query": prompt,
        "synthesized_proof_term": content,
        "full_lean4_module": content,
        "hivemind_openrouter": resp.get("hivemind", {}),
        "raw_chat_response": resp,
    }


def remote_retrieve(
    query: str,
    *,
    api_key: str,
    gateway: str | None = None,
    domain_filter: str | None = None,
    top_k: int = 5,
    model: str = DEFAULT_MODEL,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Invoke `hivemind/jepa-leanlm` on GCP `hivemind-openrouter` for Stage-14 `J_pairs` premise retrieval."""
    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": f"/retrieve {query}"}],
        "max_tokens": 1024,
        "options": {
            "jepa_mode": "retrieve",
            "top_k": int(top_k),
            **({"domain_filter": domain_filter} if domain_filter else {}),
        },
    }
    resp = call_openrouter_json(
        "/v1/chat/completions",
        method="POST",
        payload=chat_payload,
        api_key=api_key,
        gateway=gateway,
        timeout_s=timeout_s,
    )
    if isinstance(resp.get("jepa_retrieval"), dict):
        out = dict(resp["jepa_retrieval"])
        if "hivemind" in resp:
            out["hivemind_openrouter"] = resp["hivemind"]
        return out
    return {"query": query, "hits": [], "raw_chat_response": resp}


def remote_audit(
    challenge_signature: str,
    solution_code: str,
    *,
    api_key: str,
    gateway: str | None = None,
    model: str = DEFAULT_MODEL,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Invoke `hivemind/jepa-leanlm` on GCP `hivemind-openrouter` for `J_stp` Tri-Axial Epistemic Audit."""
    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": f"/audit {solution_code}"}],
        "max_tokens": 512,
        "options": {
            "jepa_mode": "audit",
            "challenge_signature": challenge_signature,
        },
    }
    resp = call_openrouter_json(
        "/v1/chat/completions",
        method="POST",
        payload=chat_payload,
        api_key=api_key,
        gateway=gateway,
        timeout_s=timeout_s,
    )
    if isinstance(resp.get("jepa_audit"), dict):
        return dict(resp["jepa_audit"])
    return {"passed": False, "raw_chat_response": resp}


def build_local_bridge_handler(api_key: str, gateway: str) -> type[BaseHTTPRequestHandler]:
    """Create a local HTTP handler that mirrors `127.0.0.1:8094` and bridges via GCP `hivemind-openrouter`."""

    class LocalBridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
            raw = json.dumps(dict(body), indent=2, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/healthz"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": "hivemind_openrouter_local_bridge",
                        "gateway": gateway,
                        "model": DEFAULT_MODEL,
                    },
                )
                return
            if self.path == "/v1/models":
                try:
                    models = call_openrouter_json("/v1/models", api_key=api_key, gateway=gateway, timeout_s=15.0)
                    self._send_json(200, models)
                except Exception as exc:
                    self._send_json(502, {"error": {"message": str(exc)}})
                return
            self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                if self.path == "/v1/jepa/prove":
                    res = remote_prove(
                        str(body.get("prompt") or ""),
                        api_key=api_key,
                        gateway=gateway,
                        domain_filter=body.get("domain_filter"),
                        top_k=int(body.get("top_k", 3)),
                        use_ollama=bool(body.get("use_ollama", True)),
                    )
                    self._send_json(200, res)
                    return
                if self.path == "/v1/jepa/retrieve":
                    res = remote_retrieve(
                        str(body.get("query") or ""),
                        api_key=api_key,
                        gateway=gateway,
                        domain_filter=body.get("domain_filter"),
                        top_k=int(body.get("top_k", 5)),
                    )
                    self._send_json(200, res)
                    return
                if self.path == "/v1/jepa/audit":
                    res = remote_audit(
                        str(body.get("challenge_signature") or ""),
                        str(body.get("solution_code") or ""),
                        api_key=api_key,
                        gateway=gateway,
                    )
                    self._send_json(200, res)
                    return
                if self.path == "/api/generate":
                    res = remote_prove(
                        str(body.get("prompt") or ""),
                        api_key=api_key,
                        gateway=gateway,
                        use_ollama=bool(body.get("use_ollama", True)),
                    )
                    self._send_json(
                        200,
                        {
                            "model": body.get("model", DEFAULT_MODEL),
                            "response": res.get("full_lean4_module", ""),
                            "done": True,
                            "jepa_receipt": res,
                        },
                    )
                    return
                if self.path == "/v1/chat/completions":
                    payload = dict(body)
                    if payload.get("model") in (None, "", "jepa-leanlm:latest", "hivemind-jepa-leanlm"):
                        payload["model"] = DEFAULT_MODEL
                    payload["stream"] = False
                    resp = call_openrouter_json(
                        "/v1/chat/completions",
                        method="POST",
                        payload=payload,
                        api_key=api_key,
                        gateway=gateway,
                        timeout_s=90.0,
                    )
                    self._send_json(200, resp)
                    return
                self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})
            except Exception as exc:
                self._send_json(502, {"error": {"message": str(exc)}})

    return LocalBridgeHandler


def print_env_instructions(gateway: str, api_key: str) -> None:
    masked = f"{api_key[:7]}...{api_key[-4:]}" if len(api_key) >= 12 else "<YOUR_HIVEMIND_API_KEY>"
    print(
        f"""# ==============================================================================
# HiveMind OpenRouter -> JEPA-LeanLM Setup for Local Old Linux Machine
# (Claude Code & Google Antigravity `agy` Sessions — Zero Local GPU Required)
# ==============================================================================
export HIVEMIND_GATEWAY="{gateway}"
export HIVEMIND_API_KEY="{masked}"   # from ~/.config/hivemind/credentials.env
export OPENAI_BASE_URL="{gateway}/v1"
export OPENAI_API_KEY="$HIVEMIND_API_KEY"
export HIVEMIND_JEPA_MODEL="{DEFAULT_MODEL}"

# 1. Start the local loopback bridge on your old Linux machine (so 127.0.0.1:8094 works identically):
python3 scripts/hivemind_jepa_leanlm_client.py serve --host 127.0.0.1 --port 8094 &

# 2. Or call JEPA-LeanLM directly via CLI from Claude Code / Antigravity (`agy`):
python3 scripts/hivemind_jepa_leanlm_client.py prove "theorem add_comm_nat (a b : Nat) : a + b = b + a" --use-ollama
python3 scripts/hivemind_jepa_leanlm_client.py retrieve "tadpole cancellation K3" --top-k 5
"""
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HiveMind OpenRouter client & local bridge for JEPA-LeanLM (`hivemind/jepa-leanlm`)."
    )
    parser.add_argument("--gateway", help="HiveMind OpenRouter gateway URL")
    parser.add_argument("--api-key", help="HiveMind API key (defaults to $HIVEMIND_API_KEY or ~/.config/hivemind/credentials.env)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prove = sub.add_parser("prove", help="Synthesize & verify a Lean 4 proof via hivemind/jepa-leanlm on OpenRouter")
    p_prove.add_argument("prompt", help="Lean 4 theorem signature or natural-language mathematical goal")
    p_prove.add_argument("--domain-filter", help="Optional domain filter (e.g. dualscale, k3, mechanica, flt, navierstokes)")
    p_prove.add_argument("--top-k", type=int, default=3)
    p_prove.add_argument("--use-ollama", action="store_true", default=True, help="Use Option B jepa-leanlm:latest on the T4 producer (default: True)")
    p_prove.add_argument("--no-ollama", dest="use_ollama", action="store_false", help="Use pure sub-ms J_pairs retrieval without Ollama")
    p_prove.add_argument("--model", default=DEFAULT_MODEL)

    p_ret = sub.add_parser("retrieve", help="Retrieve Top-K verified Lean 4 premises via Stage-14 J_pairs on OpenRouter")
    p_ret.add_argument("query", help="Theorem signature or mathematical concept query")
    p_ret.add_argument("--domain-filter", help="Optional domain filter")
    p_ret.add_argument("--top-k", type=int, default=5)
    p_ret.add_argument("--model", default=DEFAULT_MODEL)

    p_aud = sub.add_parser("audit", help="Run J_stp Tri-Axial Epistemic Audit via OpenRouter")
    p_aud.add_argument("--signature", required=True, help="Target theorem signature")
    p_aud.add_argument("--code", required=True, help="Candidate Lean 4 solution code")

    sub.add_parser("models", help="List live models on the GCP HiveMind OpenRouter gateway")
    sub.add_parser("env", help="Print environment variables & bridge instructions for Claude Code and Antigravity (`agy`)")

    p_serve = sub.add_parser("serve", help="Run a local 127.0.0.1:8094 bridge forwarding to GCP HiveMind OpenRouter")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8094)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    gateway = resolve_gateway(args.gateway)
    api_key = resolve_api_key(args.api_key)

    if args.cmd == "env":
        print_env_instructions(gateway, api_key)
        return 0

    if args.cmd == "models":
        res = call_openrouter_json("/v1/models", api_key=api_key, gateway=gateway, timeout_s=20.0)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if not api_key:
        print(
            "ERROR: HIVEMIND_API_KEY is required. Set export HIVEMIND_API_KEY=hm-... or run:\n"
            "  python3 scripts/hivemind_connect.py register --handle my-linux-pc --save-credentials",
            file=sys.stderr,
        )
        return 1

    if args.cmd == "prove":
        res = remote_prove(
            args.prompt,
            api_key=api_key,
            gateway=gateway,
            domain_filter=args.domain_filter,
            top_k=args.top_k,
            use_ollama=args.use_ollama,
            model=args.model,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "retrieve":
        res = remote_retrieve(
            args.query,
            api_key=api_key,
            gateway=gateway,
            domain_filter=args.domain_filter,
            top_k=args.top_k,
            model=args.model,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "audit":
        res = remote_audit(
            args.signature,
            args.code,
            api_key=api_key,
            gateway=gateway,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.cmd == "serve":
        handler_cls = build_local_bridge_handler(api_key=api_key, gateway=gateway)
        server = ThreadingHTTPServer((args.host, args.port), handler_cls)
        print(
            f"[HiveMind JEPA-LeanLM Local Bridge] Listening on http://{args.host}:{args.port} "
            f"-> forwarding to {gateway} ({DEFAULT_MODEL})",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
