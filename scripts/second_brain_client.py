#!/usr/bin/env python3
"""CLI & stdio MCP Bridge Client for the Remote Option 2 Bi-Temporal Second Brain VM.

Allows Claude Code, Antigravity (agy), Hermes, and OpenCode on a local Linux dev box
or socreateai-agora-hermes-node1 to connect to `agora-second-brain-opt2` over HTTPS
(`https://<ip>.sslip.io`) or internal VPC (`http://10.150.0.17:8088`).

Environment variables (never commit tokens):
  AGORA_SB_URL        Base URL (e.g. https://34-86-165-1.sslip.io or http://10.150.0.17:8088)
  AGORA_SB_API_TOKEN  Bearer API token from /var/lib/agora-second-brain/secrets/api_token
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import httpx


def _headers(token: str) -> dict[str, str]:
    hdr = {"Content-Type": "application/json"}
    if token:
        hdr["Authorization"] = f"Bearer {token}"
    return hdr


def call_remote(
    *,
    base_url: str,
    token: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    with httpx.Client(timeout=timeout_s) as client:
        if method.upper() == "GET":
            resp = client.get(url, headers=_headers(token))
        else:
            resp = client.post(url, headers=_headers(token), json=payload or {})
        resp.raise_for_status()
        return dict(resp.json())


def serve_mcp_stdio(*, base_url: str, token: str, timeout_s: float = 30.0) -> None:
    """Proxy line-delimited JSON-RPC 2.0 MCP frames over stdio to the remote VM /mcp endpoint."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if "id" not in req:
            continue
        try:
            resp = call_remote(
                base_url=base_url,
                token=token,
                method="POST",
                path="/mcp",
                payload=req,
                timeout_s=timeout_s,
            )
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32001, "message": str(exc)}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agora Option 2 Bi-Temporal Second Brain CLI & MCP stdio bridge")
    parser.add_argument("--url", default=os.environ.get("AGORA_SB_URL", "http://127.0.0.1:8088"))
    parser.add_argument("--token", default=os.environ.get("AGORA_SB_API_TOKEN", ""))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Check remote Qdrant, Neo4j 5.26, and T4 GPU bridge health")
    sub.add_parser("t4-status", help="Inspect live GCP T4 GPU probe status from the Second Brain VM")
    sub.add_parser("mcp-stdio", help="Run as a local stdio MCP server proxying to the remote VM")

    p_search = sub.add_parser("search", help="Run Qdrant Hybrid + HippoRAG 2 PPR multi-hop search")
    p_search.add_argument("query")
    p_search.add_argument("--as-of", dest="as_of_utc", default=None)
    p_search.add_argument("--top-k", type=int, default=8)
    p_search.add_argument("--no-ppr", action="store_true")

    p_asof = sub.add_parser("as-of", help="Query bi-temporal Neo4j 5.26 facts valid as-of a UTC timestamp")
    p_asof.add_argument("--entity", default="")
    p_asof.add_argument("--as-of", dest="as_of_utc", default="")
    p_asof.add_argument("--include-superseded", action="store_true")

    p_t4d = sub.add_parser("t4-dispatch", help="Create an AMCP T4 job manifest for AgoraSwarmHermes (T4-first)")
    p_t4d.add_argument("--job-type", required=True, choices=["vllm_pooling_embed", "paddleocr_pdf_batch", "graph_extract_ollama", "jepa_lean_verify", "t4_worker_activate"])
    p_t4d.add_argument("--summary", required=True)
    p_t4d.add_argument("--source-uri", action="append", default=[])
    p_t4d.add_argument("--collection", default="agora_docs_papers")

    args = parser.parse_args(argv)
    if args.cmd == "mcp-stdio":
        serve_mcp_stdio(base_url=args.url, token=args.token)
        return 0
    if args.cmd == "health":
        out = call_remote(base_url=args.url, token="", method="GET", path="/health")
    elif args.cmd == "t4-status":
        out = call_remote(base_url=args.url, token=args.token, method="GET", path="/v1/t4/status")
    elif args.cmd == "search":
        out = call_remote(
            base_url=args.url,
            token=args.token,
            method="POST",
            path="/v1/search",
            payload={"query": args.query, "as_of_utc": args.as_of_utc, "top_k": args.top_k, "use_hipporag_ppr": not args.no_ppr},
        )
    elif args.cmd == "as-of":
        q = f"/v1/graph/as-of?entity={args.entity}&as_of_utc={args.as_of_utc}&include_superseded={'true' if args.include_superseded else 'false'}"
        out = call_remote(base_url=args.url, token=args.token, method="GET", path=q)
    elif args.cmd == "t4-dispatch":
        out = call_remote(
            base_url=args.url,
            token=args.token,
            method="POST",
            path="/v1/amcp/t4-dispatch",
            payload={
                "job_type": args.job_type,
                "summary": args.summary,
                "source_uris": args.source_uri,
                "collection": args.collection,
            },
        )
    else:  # pragma: no cover
        return 2

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
