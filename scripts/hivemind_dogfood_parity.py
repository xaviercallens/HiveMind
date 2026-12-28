#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Dogfood parity: does a request of our own coding loop survive HiveMind's own stack?

The loop calls a local Ollama directly (``POST /api/chat``). This tool sends the same requests through

    client -> gateway -> producer shield -> (recording tap) -> Ollama

with the real gateway app, the real shield script and the real producer agent script, each in its own process on a free
loopback port with a temporary database, and records what arrives, what comes back and what is charged.

    params    CPU, stub upstream: which request parameters reach the producer (table: sent / after gateway / after shield)
    failures  CPU, stub upstream: producer killed before / during a request, overload, time-outs, expired heartbeat
    gpu       real Ollama: text equality, token counts, context, latency and ledger, behind a control of two direct runs
    select    build the frozen prompt list from a loop run directory (the prompts stay private, ids and hashes are public)

The recording tap sits between the shield and the model server. It is needed because the gateway overwrites ``usage`` and
``model`` in its answer, so only the tap sees the model server's own numbers. Nothing here is started on a public address.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.util
import json
import os
import secrets
import select
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODEL = "hivemind/qwen35-core"
TIER = "qwen35-core"
SECRET_ENV = "DOGFOOD_STORE_SECRET"
GRANT_HMT = 100_000.0
VRAM_FLOOR_MIB = 4_300
SELECTION_SALT = "dogfood-parity-20261227:"


# ---------------------------------------------------------------------------------------------------------------------
# the loop's request, and its nearest OpenAI-format equivalents
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopRequest:
    """One request exactly as the coding loop describes it (its own settings are the defaults)."""

    system: str
    user: str
    seed: int
    temperature: float = 0.2
    num_ctx: int = 8192
    num_predict: int = 2048
    think: bool = False
    keep_alive: str = "10m"

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]


def native_payload(req: LoopRequest, model: str) -> dict[str, Any]:
    """Byte for byte the body the loop's client posts to ``/api/chat``."""
    return {
        "model": model,
        "messages": req.messages,
        "stream": False,
        "keep_alive": req.keep_alive,
        "options": {"num_ctx": req.num_ctx, "num_predict": req.num_predict, "temperature": req.temperature, "seed": req.seed},
        "think": req.think,
    }


def openai_payload(req: LoopRequest, model: str, *, top_p: float | None = None, effort: str | None = "none") -> dict[str, Any]:
    """The same request in the OpenAI format. ``top_p`` is a value the loop never sends (see the protocol)."""
    body: dict[str, Any] = {
        "model": model,
        "messages": req.messages,
        "stream": False,
        "temperature": req.temperature,
        "seed": req.seed,
        "max_tokens": req.num_predict,
        "options": {"num_ctx": req.num_ctx},
    }
    if top_p is not None:
        body["top_p"] = top_p
    if effort is not None:
        body["reasoning_effort"] = effort
    return body


def everything_payload(req: LoopRequest, model: str) -> dict[str, Any]:
    """Every spelling a client could try for every setting of the loop: used only to see what is dropped."""
    return {
        **openai_payload(req, model),
        "think": req.think,
        "keep_alive": req.keep_alive,
        "num_ctx": req.num_ctx,
        "num_predict": req.num_predict,
        "options": {"num_ctx": req.num_ctx, "num_predict": req.num_predict, "temperature": req.temperature, "seed": req.seed},
    }


def gateway_body(client_body: Mapping[str, Any], local_name: str) -> dict[str, Any]:
    """The body a gateway that drops nothing we send would post to the producer (arm B sends it to Ollama directly)."""
    body = {k: v for k, v in client_body.items() if k not in ("num_ctx", "num_predict", "think", "keep_alive")}
    body["model"] = local_name
    body["max_completion_tokens"] = body["max_tokens"]
    return body


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_hash(system: str, user: str) -> str:
    """The loop's own prompt hash, so that a rebuilt prompt can be checked against a stored draw."""
    return hashlib.sha256((system + "\n\x00\n" + user).encode()).hexdigest()


def seal(payload: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON without ``receipt_sha256``."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# recording tap / stub model server
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class StubScript:
    """How the stub answers. ``delay_s`` is spent before the answer (blocking) or spread over the pieces (streaming)."""

    delay_s: float = 0.0
    status: int = 200
    answer: str = "stub answer of the model server"
    pieces: int = 10
    prompt_tokens: int = 1234
    completion_tokens: int = 7
    models: tuple[str, ...] = ("qwen3.5:9b",)
    resident: tuple[str, ...] = ("qwen3.5:9b",)


@dataclass
class Exchange:
    """One request seen by the recorder."""

    method: str
    path: str
    body: Any
    started: float
    ended: float = 0.0
    status: int = 0
    response: Any = None
    client_gone_after_s: float | None = None
    finished_work: bool = False

    @property
    def seconds(self) -> float:
        return self.ended - self.started


class Recorder:
    """A loopback HTTP server that records POST bodies and either answers itself (stub) or forwards to ``upstream``."""

    def __init__(self, upstream: str | None = None, script: StubScript | None = None) -> None:
        self.upstream = upstream.rstrip("/") if upstream else None
        self.script = script or StubScript()
        self.exchanges: list[Exchange] = []
        self.lock = threading.Lock()
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                return

            def do_GET(self) -> None:
                recorder._handle(self, "GET")

            def do_POST(self) -> None:
                recorder._handle(self, "POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = int(self.server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def posts(self) -> list[Exchange]:
        with self.lock:
            return [e for e in self.exchanges if e.method == "POST"]

    def wait_for_posts(self, count: int, timeout_s: float = 15.0) -> None:
        deadline = time.monotonic() + timeout_s
        while len(self.posts()) < count:
            if time.monotonic() > deadline:
                raise TimeoutError(f"only {len(self.posts())} of {count} requests reached the model server")
            time.sleep(0.02)

    # -- request handling
    def _handle(self, h: BaseHTTPRequestHandler, method: str) -> None:
        raw = h.rfile.read(int(h.headers.get("content-length") or 0))
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        exchange = Exchange(method, h.path, body, time.monotonic())
        with self.lock:
            self.exchanges.append(exchange)
        try:
            if self.upstream is not None:
                self._forward(h, method, raw, exchange)
            elif method == "GET":
                self._stub_get(h)
            elif isinstance(body, dict) and body.get("stream") is True and self.script.status == 200:
                self._stub_stream(h, body, exchange)
            else:
                self._stub_blocking(h, body, exchange)
        except (BrokenPipeError, ConnectionResetError):
            if exchange.client_gone_after_s is None:
                exchange.client_gone_after_s = time.monotonic() - exchange.started
        finally:
            exchange.ended = time.monotonic()

    def _forward(self, h: BaseHTTPRequestHandler, method: str, raw: bytes, exchange: Exchange) -> None:
        parts = urlsplit(self.upstream or "")
        connection = http.client.HTTPConnection(parts.hostname or "127.0.0.1", parts.port, timeout=900)
        headers = {"Content-Type": "application/json"}
        if h.headers.get("authorization"):
            headers["Authorization"] = str(h.headers["authorization"])
        try:
            connection.request(method, h.path, body=raw or None, headers=headers)
            response = connection.getresponse()
            data = response.read()
            exchange.ended = time.monotonic()
            exchange.status = response.status
            try:
                exchange.response = json.loads(data)
            except ValueError:
                exchange.response = None
            self._send(h, response.status, data, response.headers.get("content-type") or "application/json")
            exchange.finished_work = True
        except (OSError, http.client.HTTPException):
            exchange.status = 599
            h.close_connection = True
        finally:
            connection.close()

    @staticmethod
    def _send(h: BaseHTTPRequestHandler, status: int, data: bytes, content_type: str = "application/json") -> None:
        h.send_response(status)
        h.send_header("Content-Type", content_type)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _stub_get(self, h: BaseHTTPRequestHandler) -> None:
        s = self.script
        if h.path == "/api/ps":
            payload: Any = {"models": [{"name": m, "size_vram": 6_000_000_000} for m in s.resident]}
        elif h.path == "/api/tags":
            payload = {"models": [{"name": m, "size": 6_000_000_000} for m in s.models]}
        else:
            payload = {"object": "list", "data": [{"id": m, "object": "model"} for m in s.models]}
        self._send(h, 200, json.dumps(payload).encode())

    def _idle(self, h: BaseHTTPRequestHandler, seconds: float, exchange: Exchange) -> bool:
        """Pretend to generate for ``seconds``. Returns False as soon as the caller has hung up (Ollama stops then, too)."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            readable, _, _ = select.select([h.connection], [], [], min(0.05, max(0.0, deadline - time.monotonic())))
            if readable and h.connection.recv(1, socket.MSG_PEEK) == b"":
                exchange.client_gone_after_s = time.monotonic() - exchange.started
                h.close_connection = True
                return False
        return True

    def _stub_blocking(self, h: BaseHTTPRequestHandler, body: Any, exchange: Exchange) -> None:
        s = self.script
        if not self._idle(h, s.delay_s, exchange):
            return
        model = body.get("model") if isinstance(body, dict) else None
        if s.status != 200:
            payload: Any = {"error": {"message": "stub refusal", "type": "invalid_request_error"}}
        else:
            payload = {
                "id": "stub", "object": "chat.completion", "created": 1, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": s.answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": s.prompt_tokens, "completion_tokens": s.completion_tokens,
                          "total_tokens": s.prompt_tokens + s.completion_tokens},
            }
        exchange.status, exchange.response, exchange.finished_work = s.status, payload, True
        self._send(h, s.status, json.dumps(payload).encode())

    def _stub_stream(self, h: BaseHTTPRequestHandler, body: Mapping[str, Any], exchange: Exchange) -> None:
        s = self.script
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Transfer-Encoding", "chunked")
        h.end_headers()

        def event(payload: Any) -> None:
            data = f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n".encode()
            h.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            h.wfile.flush()

        for i in range(s.pieces):
            event({"id": "stub", "object": "chat.completion.chunk", "model": body.get("model"),
                   "choices": [{"index": 0, "delta": {"content": f"piece{i:02d} "}}]})
            if not self._idle(h, s.delay_s / max(1, s.pieces), exchange):
                return
        event({"id": "stub", "object": "chat.completion.chunk", "model": body.get("model"), "choices": [],
               "usage": {"prompt_tokens": s.prompt_tokens, "completion_tokens": s.pieces}})
        event("[DONE]")
        h.wfile.write(b"0\r\n\r\n")
        exchange.status, exchange.finished_work = 200, True


# ---------------------------------------------------------------------------------------------------------------------
# the HiveMind stack in its own processes
# ---------------------------------------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def serve_gateway(args: argparse.Namespace) -> int:
    """Child process: the gateway app of the checkout on ``PYTHONPATH``, with its defaults unless a flag says otherwise."""
    import uvicorn

    from hivemind.router import gateway as gateway_module
    from hivemind.router.accounts import RouterStore
    from hivemind.router.gateway import create_router_app

    store = RouterStore(args.db, bytes.fromhex(os.environ[SECRET_ENV]))
    accounts: dict[str, dict[str, str]] = {}
    for handle, role in (("dogfood_consumer", "consumer"), ("dogfood_producer", "producer"), ("dogfood_producer_two", "producer")):
        account_id, key = store.register(handle, role)
        accounts[handle] = {"account_id": account_id, "key": key}
    store.grant(accounts["dogfood_consumer"]["account_id"], GRANT_HMT, "dogfood-parity")
    offset = Path(args.clock_offset_file)

    def clock() -> float:
        return time.time() + (float(offset.read_text() or "0") if offset.is_file() else 0.0)

    kwargs: dict[str, Any] = {}
    if args.producer_timeout_s is not None:
        kwargs["http_client"] = httpx.Client(timeout=args.producer_timeout_s, follow_redirects=False)
    # allow_private_producers: loopback producers need it; the public deployment never sets it (it wants https and public addresses).
    # warmup_unloaded=False: this tool must never make a model server load a model by itself.
    app = create_router_app(store, allow_private_producers=True, warmup_unloaded=False, clock=clock, **kwargs)
    fd = os.open(args.accounts_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump({"accounts": accounts, "gateway_file": str(Path(gateway_module.__file__ or "").resolve())}, handle)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


@dataclass
class Reply:
    """What the client saw."""

    status: int
    seconds: float
    body: Any = None
    error_code: str | None = None
    text: str = ""
    stream_error: str | None = None
    done: bool = False
    retry_after: str | None = None


class Stack:
    """Gateway + shield + producer agent as three child processes, all on loopback, database in a temporary directory."""

    def __init__(self, model_url: str, *, code_root: Path = ROOT, local_name: str = "qwen3.5:9b", max_concurrent: int | None = None,
                 producer_timeout_s: float | None = None, heartbeat_s: float = 2.0, with_agent: bool = True) -> None:
        self.model_url = model_url
        self.code_root = code_root.resolve()  # the children run in another directory
        self.local_name = local_name
        self.max_concurrent = max_concurrent
        self.producer_timeout_s = producer_timeout_s
        self.heartbeat_s = heartbeat_s
        self.with_agent = with_agent
        self.dir = Path(tempfile.mkdtemp(prefix="hm_dogfood_"))
        self.db = self.dir / "router.db"
        self.offset_file = self.dir / "clock_offset"
        self.secret = secrets.token_hex(32)
        self.endpoint_token = secrets.token_urlsafe(32)
        self.gateway_port, self.shield_port = free_port(), free_port()
        self.gateway_url = f"http://127.0.0.1:{self.gateway_port}"
        self.shield_url = f"http://127.0.0.1:{self.shield_port}"
        self.procs: dict[str, subprocess.Popen[bytes]] = {}
        self.accounts: dict[str, dict[str, str]] = {}

    def __enter__(self) -> Self:
        try:
            self._spawn("gateway", [str(Path(__file__).resolve()), "serve-gateway", "--db", str(self.db), "--port", str(self.gateway_port),
                                    "--accounts-out", str(self.dir / "accounts.json"), "--clock-offset-file", str(self.offset_file),
                                    *(["--producer-timeout-s", str(self.producer_timeout_s)] if self.producer_timeout_s is not None else [])],
                        {SECRET_ENV: self.secret})
            self._wait_http(self.gateway_url + "/healthz", "gateway")
            started = json.loads((self.dir / "accounts.json").read_text())
            if not Path(started["gateway_file"]).is_relative_to(self.code_root):
                raise RuntimeError(f"the gateway runs code outside {self.code_root}")
            self.accounts = started["accounts"]
            self.start_shield()
            if self.with_agent:
                self.start_agent()
                self.wait_live()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        for name in ("agent", "shield", "gateway"):
            self.stop(name)

    def _spawn(self, name: str, argv: Sequence[str], env: Mapping[str, str]) -> None:
        keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "PATHEXT", "COMSPEC")
        clean = {k: v for k, v in os.environ.items() if k in keep or k.upper() in keep}
        clean.update({"PYTHONPATH": str(self.code_root / "src"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", **env})
        with (self.dir / f"{name}.log").open("ab") as log:
            self.procs[name] = subprocess.Popen([sys.executable, *argv], stdout=log, stderr=subprocess.STDOUT, env=clean, cwd=self.dir)

    def _wait_http(self, url: str, name: str, timeout_s: float = 240.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.procs[name].poll() is not None:
                raise RuntimeError(f"{name} exited: {self.log(name)[-800:]}")
            try:
                httpx.get(url, timeout=2.0)
                return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise TimeoutError(f"{name} did not answer")

    def log(self, name: str) -> str:
        return (self.dir / f"{name}.log").read_text(errors="replace")

    def start_shield(self) -> None:
        extra = ["--max-concurrent", str(self.max_concurrent)] if self.max_concurrent is not None else []
        self._spawn("shield", [str(self.code_root / "scripts/hivemind_producer_shield.py"), "--upstream", self.model_url, "--port", str(self.shield_port),
                               "--allow-model", self.local_name, *extra], {"HIVEMIND_ENDPOINT_TOKEN": self.endpoint_token})
        self._wait_http(self.shield_url + "/v1/models", "shield")

    def start_agent(self) -> None:
        self._spawn("agent", [str(self.code_root / "scripts/hivemind_producer_agent.py"), "--gateway", self.gateway_url, "--endpoint", self.shield_url,
                              "--model", f"{TIER}={self.local_name}", "--cost-per-1k", "0.4", "--capacity-1k", "60",
                              "--local-endpoint", self.model_url, "--interval-s", str(self.heartbeat_s)],
                    {"HIVEMIND_API_KEY": self.accounts["dogfood_producer"]["key"], "HIVEMIND_ENDPOINT_TOKEN": self.endpoint_token})

    def heartbeats(self) -> int:
        return self.log("agent").count("heartbeat ok")

    def wait_live(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while self.heartbeats() < 1:
            if time.monotonic() > deadline or self.procs["agent"].poll() is not None:
                raise RuntimeError(f"the producer agent never registered: {self.log('agent')[-800:]}")
            time.sleep(0.1)

    def stop(self, name: str, sig: int | None = None) -> None:
        """Stop one of OUR child processes (never anything else)."""
        proc = self.procs.get(name)
        if proc is None or proc.poll() is not None:
            return
        force_sig = getattr(signal, "SIGKILL", None)
        if os.name == "nt" or (force_sig is not None and sig == force_sig):
            proc.kill()
        else:
            proc.send_signal(signal.SIGTERM if sig is None else sig)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=8)

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.accounts['dogfood_consumer']['key']}"}

    def chat(self, body: Mapping[str, Any], *, timeout_s: float = 900.0) -> Reply:
        t0 = time.monotonic()
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            if body.get("stream") is True:
                return self._chat_stream(client, body, t0)
            response = client.post(self.gateway_url + "/v1/chat/completions", json=dict(body), headers=self.headers())
        return reply_from_response(response, time.monotonic() - t0)

    def _chat_stream(self, client: httpx.Client, body: Mapping[str, Any], t0: float) -> Reply:
        with client.stream("POST", self.gateway_url + "/v1/chat/completions", json=dict(body), headers=self.headers()) as response:
            if response.status_code != 200:
                response.read()
                return reply_from_response(response, time.monotonic() - t0)
            reply = Reply(200, 0.0)
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    reply.done = True
                    continue
                event = json.loads(data)
                if "error" in event:
                    reply.stream_error = str(event["error"].get("code"))
                if "hivemind" in event:
                    reply.body = {"hivemind": event["hivemind"]}
                for choice in event.get("choices") or []:
                    reply.text += str((choice.get("delta") or {}).get("content") or "")
        reply.seconds = time.monotonic() - t0
        return reply

    def ledger(self) -> dict[str, Any]:
        return ledger_state(self.db, bytes.fromhex(self.secret), self.accounts)


def reply_from_response(response: httpx.Response, seconds: float) -> Reply:
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    text = ""
    if isinstance(body, dict) and body.get("choices"):
        text = str((body["choices"][0].get("message") or {}).get("content") or "")
    return Reply(response.status_code, seconds, body, str(error.get("code")) if isinstance(error, dict) else None, text,
                 retry_after=response.headers.get("retry-after"))


def ledger_state(db: Path, secret: bytes, accounts: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """Balances, holds, conservation (every delta summed against what was minted) and the hash chain, read from the database."""
    from hivemind.router.accounts import RouterStore

    store = RouterStore(db, secret)
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        total = float(conn.execute("SELECT COALESCE(SUM(delta), 0.0) FROM ledger").fetchone()[0])
        holds = int(conn.execute("SELECT COUNT(*) FROM holds WHERE state='active'").fetchone()[0])
        usage = [dict(zip(("model", "prompt", "completion", "billed", "charge"), row, strict=True)) for row in conn.execute(
            "SELECT model_id, prompt_tokens, completion_tokens, billed_tokens, charge FROM usage ORDER BY utc")]
    minted = store.total_minted()
    return {
        "consumer": store.balance(accounts["dogfood_consumer"]["account_id"]),
        "producer": store.balance(accounts["dogfood_producer"]["account_id"]),
        "minted": minted,
        "conservation_error": abs(total - minted),
        "conserved": abs(total - minted) < 1e-6,
        "active_holds": holds,
        "chain_ok": bool(store.verify_chain()),
        "usage": usage,
    }


def ledger_ok(state: Mapping[str, Any]) -> bool:
    return bool(state["conserved"] and state["chain_ok"] and state["active_holds"] == 0)


# ---------------------------------------------------------------------------------------------------------------------
# test 1: parameters
# ---------------------------------------------------------------------------------------------------------------------

SAMPLE = LoopRequest(system="You are a junior maintainer.", user="Fix the typo in README.md, then answer in the edit format.", seed=20261224)


def dig(body: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(body, Mapping) or part not in body:
            return None
        body = body[part]
    return body


PARAMETER_PATHS: tuple[str, ...] = (
    "model", "messages", "stream", "temperature", "seed", "max_tokens", "max_completion_tokens", "options.num_ctx", "options.num_predict",
    "options.temperature", "options.seed", "num_ctx", "num_predict", "think", "reasoning_effort", "keep_alive", "top_p",
)


def parameter_table(sent: Mapping[str, Any], after_gateway: Mapping[str, Any], after_shield: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per setting: the value sent, seen after the gateway and seen after the shield (``None`` = absent)."""
    rows = []
    for path in PARAMETER_PATHS:
        values = [dig(body, path) for body in (sent, after_gateway, after_shield)]
        if path == "messages":
            values = [sha256_text(json.dumps(v, sort_keys=True))[:12] if v is not None else None for v in values]
        a, g, s = values
        verdict = "absent" if a is None and g is None else "added" if a is None else "dropped" if g is None else "kept" if a == g else "changed"
        rows.append({"parameter": path, "sent": a, "after_gateway": g, "after_shield": s, "gateway": verdict, "shield": "kept" if g == s else "changed"})
    return rows


def run_params(code_root: Path = ROOT) -> dict[str, Any]:
    """client -> gateway -> recorder -> shield -> stub, with every spelling of every setting, then a request without ``max_tokens``."""
    stub = Recorder()
    out: dict[str, Any] = {}
    try:
        with Stack(stub.url, code_root=code_root, with_agent=False) as stack:
            middle = Recorder(upstream=stack.shield_url)
            try:
                register(stack, middle.url, stack.local_name, "dogfood_producer", token=stack.endpoint_token)
                sent = everything_payload(SAMPLE, PUBLIC_MODEL)
                reply = stack.chat(sent)
                if reply.status != 200:
                    raise RuntimeError(f"parameter run failed: {reply}")
                out["table"] = parameter_table(sent, middle.posts()[-1].body, stub.posts()[-1].body)
                out["client_sees"] = {"model": reply.body["model"], "usage": reply.body["usage"],
                                      "local_model": reply.body["hivemind"]["local_model"], "warnings": "warnings" in reply.body}
                native_style = {k: v for k, v in everything_payload(SAMPLE, PUBLIC_MODEL).items() if k != "max_tokens"}
                stack.chat(native_style)
                seen = stub.posts()[-1].body
                out["num_predict_only_in_options"] = {"asked": SAMPLE.num_predict, "max_tokens_at_producer": seen.get("max_tokens"),
                                                      "options_at_producer": seen.get("options")}
                out["routes"] = shield_routes(stack)
            finally:
                middle.close()
    finally:
        stub.close()
    return out


def register(stack: Stack, endpoint: str, local_name: str, handle: str, *, token: str | None = None) -> None:
    body = {"endpoint_url": endpoint, "models": [{"id": TIER, "local_name": local_name, "loaded": True}], "cost_per_1k": 0.4, "capacity_1k": 60.0,
            "execution_class": "t4"}
    if token:
        body["endpoint_token"] = token
    response = httpx.post(stack.gateway_url + "/v1/hivemind/producer/heartbeat", json=body,
                          headers={"Authorization": f"Bearer {stack.accounts[handle]['key']}"}, timeout=10.0)
    response.raise_for_status()


def shield_routes(stack: Stack) -> dict[str, int]:
    """Status of the model-server routes the loop also needs (load state, digest, unload), asked at the shield and at the gateway."""
    out = {}
    for where, base, headers in (("shield", stack.shield_url, {"Authorization": f"Bearer {stack.endpoint_token}"}),
                                 ("gateway", stack.gateway_url, stack.headers())):
        for method, path in (("GET", "/api/ps"), ("GET", "/api/tags"), ("POST", "/api/generate"), ("POST", "/api/chat")):
            response = httpx.request(method, base + path, headers=headers, json={} if method == "POST" else None, timeout=10.0)
            out[f"{where} {method} {path}"] = response.status_code
    return out


# ---------------------------------------------------------------------------------------------------------------------
# test 3: failures (CPU, stub model server)
# ---------------------------------------------------------------------------------------------------------------------


def _body(**extra: Any) -> dict[str, Any]:
    return {**openai_payload(SAMPLE, PUBLIC_MODEL), **extra}


def in_thread(call: Callable[[], Reply]) -> tuple[threading.Thread, list[Reply | BaseException]]:
    box: list[Reply | BaseException] = []

    def run() -> None:
        try:
            box.append(call())
        except BaseException as exc:  # noqa: BLE001 - the client's own failure is a result here
            box.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


def outcome(reply: Reply | BaseException) -> dict[str, Any]:
    if isinstance(reply, BaseException):
        return {"client_exception": type(reply).__name__}
    return {"status": reply.status, "code": reply.error_code, "seconds": round(reply.seconds, 2), "retry_after": reply.retry_after,
            **({"stream_error": reply.stream_error, "done_sent": reply.done, "pieces_received": reply.text.count("piece")} if reply.status == 200 else {})}


def charged(stack: Stack, before: Mapping[str, Any]) -> dict[str, Any]:
    after = stack.ledger()
    return {"charged_hmt": round(before["consumer"] - after["consumer"], 9), "producer_credit_hmt": round(after["producer"] - before["producer"], 9),
            "ledger_ok": ledger_ok(after)}


def scenario_kills(code_root: Path) -> dict[str, Any]:
    """The producer dies before a request, in the middle of a blocking one and of a streaming one; then it comes back."""
    stub = Recorder()
    out: dict[str, Any] = {}
    try:
        with Stack(stub.url, code_root=code_root) as stack:
            before = stack.ledger()
            out["healthy"] = {**outcome(stack.chat(_body())), **charged(stack, before)}

            stub.script.delay_s = 4.0
            before, seen = stack.ledger(), len(stub.posts())
            thread, box = in_thread(lambda: stack.chat(_body()))
            stub.wait_for_posts(seen + 1)
            time.sleep(1.0)
            stack.stop("shield", getattr(signal, "SIGKILL", signal.SIGTERM))
            thread.join(30)
            out["killed_mid_blocking"] = {**outcome(box[0]), **charged(stack, before), "model_server_noticed": stub.posts()[-1].client_gone_after_s is not None}

            before, beats = stack.ledger(), stack.heartbeats()
            out["killed_before"] = {**outcome(stack.chat(_body())), **charged(stack, before)}
            time.sleep(3 * stack.heartbeat_s)
            listed = httpx.get(stack.gateway_url + "/v1/models", headers=stack.headers(), timeout=10.0).json()
            out["dead_producer_still_advertised"] = {"heartbeats_accepted_while_dead": stack.heartbeats() - beats,
                                                     "in_model_list": PUBLIC_MODEL in [m["id"] for m in listed["data"]]}

            stub.script.delay_s = 0.0
            stack.start_shield()
            before = stack.ledger()
            out["recovered"] = {**outcome(stack.chat(_body())), **charged(stack, before)}

            stub.script.delay_s = 4.0
            before, seen = stack.ledger(), len(stub.posts())
            thread, box = in_thread(lambda: stack.chat(_body(stream=True)))
            stub.wait_for_posts(seen + 1)
            time.sleep(1.5)
            stack.stop("shield", getattr(signal, "SIGKILL", signal.SIGTERM))
            thread.join(30)
            after = stack.ledger()
            out["killed_mid_stream"] = {**outcome(box[0]), **charged(stack, before), "billed": after["usage"][-1]}
    finally:
        stub.close()
    return out


def scenario_overload(code_root: Path) -> dict[str, Any]:
    """Six requests at once for a shield that admits two (its default)."""
    stub = Recorder(script=StubScript(delay_s=3.0))
    try:
        with Stack(stub.url, code_root=code_root) as stack:
            before = stack.ledger()
            calls = [in_thread(lambda: stack.chat(_body())) for _ in range(6)]
            for thread, _ in calls:
                thread.join(60)
            replies = [outcome(box[0]) for _, box in calls]
            state = charged(stack, before)
            stub.script.delay_s = 0.0
            return {"requests": 6, "shield_limit": 2, "outcomes": sorted(replies, key=lambda r: (str(r.get("status")), r.get("seconds", 0))), **state,
                    "reached_model_server": len(stub.posts()), "next_request": outcome(stack.chat(_body()))}
    finally:
        stub.close()


def scenario_timeout(code_root: Path, *, producer_timeout_s: float | None, delay_s: float) -> dict[str, Any]:
    """A blocking request that takes longer than the gateway waits; one slot at the shield, so a slot that stays taken is visible."""
    stub = Recorder(script=StubScript(delay_s=delay_s))
    try:
        with Stack(stub.url, code_root=code_root, producer_timeout_s=producer_timeout_s, max_concurrent=1, heartbeat_s=10.0) as stack:
            before = stack.ledger()
            first = outcome(stack.chat(_body()))
            second = outcome(stack.chat(_body()))
            result = {"gateway_timeout_s": producer_timeout_s if producer_timeout_s is not None else "product default", "generation_s": delay_s,
                      "first": first, "retry_at_once": second, **charged(stack, before)}
            deadline = time.monotonic() + delay_s
            while not stub.posts()[0].ended and time.monotonic() < deadline:
                time.sleep(0.1)
            exchange = stub.posts()[0]
            result["model_server_ran_to_the_end"] = exchange.finished_work
            result["model_server_told_to_stop"] = exchange.client_gone_after_s is not None
            return result
    finally:
        stub.close()


def scenario_refusals(code_root: Path) -> dict[str, Any]:
    """Errors that are the request's fault, an expired heartbeat, and an unloaded model."""
    stub = Recorder()
    out: dict[str, Any] = {}
    try:
        with Stack(stub.url, code_root=code_root) as stack:
            before = stack.ledger()
            stub.script.status = 400
            out["model_server_says_400"] = {**outcome(stack.chat(_body())), **charged(stack, before)}
            stub.script.status = 200
            before = stack.ledger()
            big = _body(messages=[{"role": "user", "content": "x" * 1_200_000}])
            out["body_over_the_shield_limit"] = {**outcome(stack.chat(big)), **charged(stack, before)}
            stack.stop("agent")
            stack.offset_file.write_text("130")
            out["heartbeat_expired_130_s"] = outcome(stack.chat(_body()))
            stack.offset_file.write_text("0")
            stub.script.resident = ()
            stack.start_agent()
            before_beats = stack.heartbeats()
            deadline = time.monotonic() + 20
            while stack.heartbeats() <= before_beats and time.monotonic() < deadline:
                time.sleep(0.1)
            out["model_not_loaded"] = outcome(stack.chat(_body()))
    finally:
        stub.close()
    return out


def scenario_two_models_one_name(code_root: Path) -> dict[str, Any]:
    """Two producers advertise the same public name with different local models (the catalogue says one, #1307 says the other)."""
    stubs = [Recorder(script=StubScript(models=(name,), answer=f"served by {name}")) for name in ("qwen3.5:9b", "qwen3:8b")]
    try:
        with Stack(stubs[0].url, code_root=code_root, with_agent=False) as stack:
            for stub, name, handle in zip(stubs, ("qwen3.5:9b", "qwen3:8b"), ("dogfood_producer", "dogfood_producer_two"), strict=True):
                register(stack, stub.url, name, handle)
            replies = [stack.chat(_body()) for _ in range(6)]
            return {"requested": PUBLIC_MODEL, "returned_model_field": sorted({r.body["model"] for r in replies}),
                    "local_models": [r.body["hivemind"]["local_model"] for r in replies]}
    finally:
        for stub in stubs:
            stub.close()


def run_failures(code_root: Path = ROOT, *, long: bool = True) -> dict[str, Any]:
    """Every scenario in its own stack, at most four at a time (``long`` adds the two-minute run at the product's own time limit)."""
    jobs: dict[str, Callable[[], dict[str, Any]]] = {
        "kills": lambda: scenario_kills(code_root),
        "overload": lambda: scenario_overload(code_root),
        "short_timeout": lambda: scenario_timeout(code_root, producer_timeout_s=3.0, delay_s=8.0),
        "refusals": lambda: scenario_refusals(code_root),
        "two_models_one_name": lambda: scenario_two_models_one_name(code_root),
    }
    if long:
        jobs["default_timeout"] = lambda: scenario_timeout(code_root, producer_timeout_s=None, delay_s=135.0)
    out: dict[str, Any] = {}
    gate = threading.Semaphore(4)

    def run(name: str) -> None:
        with gate:
            try:
                out[name] = jobs[name]()
            except Exception as exc:  # noqa: BLE001 - a broken scenario is reported, it must not hide the others
                out[name] = {"scenario_error": f"{type(exc).__name__}: {exc}"}

    threads = [threading.Thread(target=run, args=(name,)) for name in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------------------------------
# prompt selection
# ---------------------------------------------------------------------------------------------------------------------


def choose(draws: Sequence[Mapping[str, Any]], *, longest: int = 2, by_hash: int = 8) -> list[Mapping[str, Any]]:
    """The frozen rule: the ``longest`` draws by stored prompt + completion tokens (one per task), then ``by_hash`` first attempts in salted-hash order."""
    picked: list[Mapping[str, Any]] = []
    for draw in sorted(draws, key=lambda d: (-(d["prompt_tokens"] + d["completion_tokens"]), d["task_id"], d["attempt"])):
        if len(picked) == longest:
            break
        if draw["task_id"] not in {p["task_id"] for p in picked}:
            picked.append(draw)
    rest = [d for d in draws if d["attempt"] == 1 and d["task_id"] not in {p["task_id"] for p in picked}]
    rest.sort(key=lambda d: sha256_text(SELECTION_SALT + d["task_id"]))
    return [*rest[:by_hash], *picked]


def load_draws(run_dir: Path, system: str) -> list[dict[str, Any]]:
    """Candidate 0 of every MAIN task (never an anchor), with the prompt rebuilt and checked against the draw's own hash."""
    tasks = [json.loads(line) for line in (run_dir / "tasks.frozen.jsonl").read_text().splitlines() if line.strip()]
    out = []
    for task_id in [t["id"] for t in tasks if t["set"] == "main"]:
        for attempt in (1, 2):
            prompt_file, draw_file = run_dir / "prompts" / task_id / f"a{attempt}.txt", run_dir / "draws" / task_id / f"a{attempt}-c0.json"
            if not (prompt_file.is_file() and draw_file.is_file()):
                continue
            user, draw = prompt_file.read_bytes().decode(), json.loads(draw_file.read_text())
            if prompt_hash(system, user) != draw["prompt_sha256"]:
                raise ValueError(f"{task_id} a{attempt}: the rebuilt prompt does not match the stored draw")
            out.append({"task_id": task_id, "attempt": attempt, "seed": draw["seed"], "temperature": draw["temperature"], "num_ctx": draw["num_ctx"],
                        "num_predict": draw["num_predict"], "prompt_sha256": draw["prompt_sha256"], "prompt_tokens": draw["tokens"]["prompt"],
                        "completion_tokens": draw["tokens"]["completion"], "stored_done_reason": draw["done_reason"],
                        "stored_text": draw["text"], "user": user})
    return out


PUBLIC_FIELDS = ("task_id", "attempt", "seed", "temperature", "num_ctx", "num_predict", "prompt_sha256", "prompt_tokens", "completion_tokens",
                 "stored_done_reason")


def public_selection(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**{k: r[k] for k in PUBLIC_FIELDS}, "stored_text_sha256": sha256_text(r["stored_text"])} for r in rows]


# ---------------------------------------------------------------------------------------------------------------------
# test 2: the T4
# ---------------------------------------------------------------------------------------------------------------------

FILLER = "Entry {i:04d}: the maintenance log records a routine check of unit {j} with no change needed.\n"
CODE_WORD = "ZEBRAFINCH-4417"


def long_prompt(entries: int = 250) -> str:
    """Synthetic: a code word first, then filler well over 4,096 tokens and under 8,192, then the question."""
    lines = "".join(FILLER.format(i=i, j=(i * 7) % 97) for i in range(entries))
    return f"The code word is {CODE_WORD}. Remember it.\n\n{lines}\nQuestion: what is the code word given in the first line? Answer with the code word only."


class Aborted(RuntimeError):
    """The run must stop: floor, foreign model, lost lease or time."""


@dataclass
class GpuGuard:
    """Polls free VRAM once a second and refuses further requests below the floor, near a foreign model or after the deadline."""

    ollama: str
    model: str
    deadline: float
    min_free_mib: int = 1 << 30
    max_used_mib: int = 0
    samples: int = 0
    stopped: threading.Event = field(default_factory=threading.Event)
    must_be_empty: tuple[str, ...] = ()  # other model servers on this card that must hold no model while we run

    def poll(self) -> tuple[int, int]:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"], check=True, capture_output=True,
                             text=True, timeout=20).stdout.split(",")
        free, used = int(out[0]), int(out[1])
        self.min_free_mib, self.max_used_mib, self.samples = min(self.min_free_mib, free), max(self.max_used_mib, used), self.samples + 1
        return free, used

    def watch(self) -> None:
        while not self.stopped.wait(1.0):
            try:
                self.poll()
            except (OSError, subprocess.SubprocessError, ValueError):
                continue
            if self.min_free_mib < VRAM_FLOOR_MIB:
                unload(self.ollama, self.model)
                return

    def loaded(self, server: str | None = None) -> list[dict[str, Any]]:
        return list(httpx.get((server or self.ollama) + "/api/ps", timeout=20, trust_env=False).json().get("models") or [])

    def check(self) -> None:
        if self.min_free_mib < VRAM_FLOOR_MIB:
            raise Aborted(f"free VRAM fell to {self.min_free_mib} MiB")
        if time.monotonic() > self.deadline:
            raise Aborted("time limit")
        foreign = [m["name"] for m in self.loaded() if m["name"] != self.model]
        foreign += [m["name"] for server in self.must_be_empty for m in self.loaded(server)]
        if foreign:
            raise Aborted(f"another model is loaded: {foreign}")


def unload(ollama: str, model: str) -> None:
    httpx.post(ollama + "/api/generate", json={"model": model, "keep_alive": 0}, timeout=60, trust_env=False)


def normalise(route: str, exchange: Exchange) -> dict[str, Any]:
    """The model server's own answer in one shape, whichever of its two endpoints was used."""
    r = exchange.response if isinstance(exchange.response, dict) else {}
    if route == "native":
        message = r.get("message") or {}
        return {"text": message.get("content") or "", "thinking": message.get("thinking") or "", "prompt_tokens": r.get("prompt_eval_count"),
                "completion_tokens": r.get("eval_count"), "finish": r.get("done_reason")}
    choice = (r.get("choices") or [{}])[0]
    message, usage = choice.get("message") or {}, r.get("usage") or {}
    return {"text": message.get("content") or "", "thinking": message.get("reasoning") or "", "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "finish": choice.get("finish_reason")}


class GpuRun:
    """Runs the arms in the frozen order and appends one JSON line per request to a private file."""

    def __init__(self, ollama: str, model: str, prompts: Sequence[Mapping[str, Any]], system: str, out: Path, guard: GpuGuard) -> None:
        self.ollama, self.model, self.prompts, self.system, self.out, self.guard = ollama, model, prompts, system, out, guard
        self.tap = Recorder(upstream=ollama)

    def record(self, row: Mapping[str, Any]) -> None:
        with self.out.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def direct(self, arm: str, item: str, route: str, body: Mapping[str, Any]) -> dict[str, Any]:
        self.guard.check()
        path = "/api/chat" if route == "native" else "/v1/chat/completions"
        t0 = time.monotonic()
        response = httpx.post(self.tap.url + path, json=dict(body), timeout=900, trust_env=False)
        wall = time.monotonic() - t0
        exchange = self.tap.posts()[-1]
        row = {"arm": arm, "item": item, "route": route, "status": response.status_code, "client_s": wall, "model_server_s": exchange.seconds,
               **normalise(route, exchange), "context": self.context(), "error": None if response.status_code == 200 else response.text[:300]}
        self.record(row)
        return row

    def through(self, arm: str, item: str, stack: Stack, body: Mapping[str, Any]) -> dict[str, Any]:
        self.guard.check()
        seen = len(self.tap.posts())
        reply = stack.chat(body)
        exchanges = self.tap.posts()[seen:]
        row: dict[str, Any] = {"arm": arm, "item": item, "route": "hivemind", "status": reply.status, "code": reply.error_code, "client_s": reply.seconds,
                               "reached_model_server": len(exchanges), "context": self.context()}
        if exchanges:
            row.update({"model_server_s": exchanges[-1].seconds, **normalise("openai", exchanges[-1]),
                        "sent_to_model_server": {k: v for k, v in (exchanges[-1].body or {}).items() if k != "messages"}})
        if reply.status == 200:
            row.update({"client_text_equals_model_server_text": reply.text == row["text"], "client_usage": reply.body.get("usage"),
                        "client_model": reply.body.get("model"), "charged_hmt": reply.body["hivemind"]["charged_hmt"],
                        "price_per_1k": reply.body["hivemind"]["price_per_1k"], "client_finish": reply.body["choices"][0].get("finish_reason")})
        self.record(row)
        return row

    def context(self) -> int | None:
        for m in self.guard.loaded():
            if m["name"] == self.model:
                return m.get("context_length")
        return None

    def fresh(self, arm: str, route: str, num_ctx: int = 8192) -> None:
        """Same state before every arm: model unloaded, loaded again by the loop's own warm-up request, over the arm's own route."""
        self.guard.check()
        unload(self.ollama, self.model)
        deadline = time.monotonic() + 60
        while self.guard.loaded() and time.monotonic() < deadline:
            time.sleep(0.5)
        warm = LoopRequest("Reply with OK.", "OK?", seed=20261221, num_predict=8, num_ctx=num_ctx)
        body = native_payload(warm, self.model) if route == "native" else gateway_body(openai_payload(warm, self.model, top_p=0.95), self.model)
        self.direct(f"{arm}:warmup", "warmup", route, body)

    def request(self, prompt: Mapping[str, Any], **changes: Any) -> LoopRequest:
        fields = {"system": self.system, "user": prompt["user"], "seed": prompt["seed"], "temperature": prompt["temperature"],
                  "num_ctx": prompt["num_ctx"], "num_predict": prompt["num_predict"], **changes}
        return LoopRequest(**fields)

    @staticmethod
    def item(prompt: Mapping[str, Any]) -> str:
        return f"{prompt['task_id']}:a{prompt['attempt']}"

    def probes(self) -> None:
        """Which settings does Ollama's own OpenAI endpoint honour? No HiveMind code in the path."""
        ask = LoopRequest("You are a helpful assistant.", "What is 17 + 25? Answer with the number only.", seed=1, num_predict=200)
        self.fresh("probe", "openai")
        base = gateway_body(openai_payload(ask, self.model, top_p=0.95, effort=None), self.model)
        self.direct("probe", "no_reasoning_setting", "openai", base)
        self.direct("probe", "think_false", "openai", {**base, "think": False})
        self.direct("probe", "reasoning_effort_none", "openai", {**base, "reasoning_effort": "none"})
        self.direct("probe", "options_num_ctx_8192", "openai", {**base, "reasoning_effort": "none", "options": {"num_ctx": 8192}})

    def native_arm(self, arm: str, prompts: Sequence[Mapping[str, Any]], num_ctx: int = 8192) -> None:
        self.fresh(arm, "native", num_ctx)
        for p in prompts:
            self.direct(arm, self.item(p), "native", native_payload(self.request(p, num_ctx=num_ctx), self.model))

    def openai_arm(self, arm: str, prompts: Sequence[Mapping[str, Any]], *, top_p: float | None) -> None:
        self.fresh(arm, "openai")
        for p in prompts:
            self.direct(arm, self.item(p), "openai", gateway_body(openai_payload(self.request(p), self.model, top_p=top_p), self.model))

    def hivemind_arm(self, arm: str, prompts: Sequence[Mapping[str, Any]], code_root: Path) -> None:
        self.fresh(arm, "openai")
        with Stack(self.tap.url, code_root=code_root, local_name=self.model, heartbeat_s=15.0) as stack:
            before = stack.ledger()
            for p in prompts:
                self.through(arm, self.item(p), stack, openai_payload(self.request(p), PUBLIC_MODEL, top_p=0.95))
            after = stack.ledger()
            self.record({"arm": f"{arm}:ledger", "item": "ledger", "before": before, "after": after, "ledger_ok": ledger_ok(after)})

    def long_arm(self, code_root: Path, arm: str = "long_hivemind", *, native_too: bool = True) -> None:
        """The synthetic prompt over 4,096 tokens: native with the loop's context, then through HiveMind with the same wish."""
        req = LoopRequest("You are a helpful assistant.", long_prompt(), seed=1, num_predict=40)
        if native_too:
            self.fresh("long_native", "native")
            self.direct("long_native", "synthetic_long", "native", native_payload(req, self.model))
        self.fresh(arm, "openai")
        with Stack(self.tap.url, code_root=code_root, local_name=self.model, heartbeat_s=15.0) as stack:
            self.through(arm, "synthetic_long", stack, openai_payload(req, PUBLIC_MODEL, top_p=0.95))


def load_lease_tool(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("gpu_lease_tool", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the lease tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_gpu(args: argparse.Namespace) -> dict[str, Any]:
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    system = args.system_file.read_bytes().decode()
    lease = load_lease_tool(args.lease_tool)
    holder = "hivemind-dogfood"
    started = time.time()
    guard = GpuGuard(args.ollama, args.model, time.monotonic() + args.max_minutes * 60, must_be_empty=tuple(args.must_be_empty))
    summary: dict[str, Any] = {"model": args.model, "ollama_version": httpx.get(args.ollama + "/api/version", timeout=10, trust_env=False).json()["version"]}
    if guard.loaded() or any(guard.loaded(server) for server in guard.must_be_empty):
        raise SystemExit("refused: a model is already loaded")
    free, _ = guard.poll()
    summary["free_mib_before"] = free
    if not lease.try_acquire(holder, "HiveMind dogfood parity (qwen3.5:9b, direct against gateway and shield)", int(args.max_minutes * 60 + 180), pid=os.getpid()):
        raise SystemExit(f"refused: the lease is held: {lease.status()}")
    summary["lease_acquired_at"] = time.time()
    threading.Thread(target=guard.watch, daemon=True).start()
    run = GpuRun(args.ollama, args.model, prompts, system, args.out, guard)
    head = prompts[:3]
    steps: list[tuple[str, Callable[[], None]]] = [
        ("probes", run.probes),
        ("A1", lambda: run.native_arm("A1", prompts)),
        ("A2", lambda: run.native_arm("A2", prompts)),
        ("B", lambda: run.openai_arm("B", prompts, top_p=0.95)),
        ("C_fix", lambda: run.hivemind_arm("C_fix", prompts, args.fix_root)),
        ("C_main", lambda: run.hivemind_arm("C_main", head, args.main_root)),
        ("long", lambda: run.long_arm(args.fix_root)),
        ("B_no_top_p", lambda: run.openai_arm("B_no_top_p", head, top_p=None)),
        ("A_ctx4096", lambda: run.native_arm("A_ctx4096", head, num_ctx=4096)),
    ]
    if args.amendment_1:  # a private model server whose default context is the loop's 8,192
        steps = [
            ("D_native", lambda: run.native_arm("D_native", head)),
            ("D_hivemind", lambda: run.hivemind_arm("D_hivemind", prompts, args.fix_root)),
            ("D_long", lambda: run.long_arm(args.fix_root, "D_long", native_too=False)),
        ]
    done: list[str] = []
    try:
        for name, step in steps:
            step()
            done.append(name)
    except (Aborted, httpx.HTTPError, RuntimeError, TimeoutError) as exc:
        summary["stopped"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            unload(args.ollama, args.model)
        finally:
            guard.stopped.set()
            time.sleep(3)
            summary["free_mib_after_unload"] = guard.poll()[0]
            lease.release(holder)
    ended = time.time()
    summary.update({"arms_completed": done, "started": started, "ended": ended, "gpu_minutes": round((ended - summary["lease_acquired_at"]) / 60, 2),
                    "min_free_vram_mib": guard.min_free_mib, "peak_used_vram_mib": guard.max_used_mib, "vram_samples": guard.samples})
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------


def first_difference(a: str, b: str) -> int | None:
    """Index of the first different character, ``None`` when equal."""
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def compare(rows: Sequence[Mapping[str, Any]], left: str, right: str, only: set[str] | None = None) -> dict[str, Any]:
    """Text equality of two arms on the items both have (``only`` restricts it to items that passed the control)."""
    a = {r["item"]: r for r in rows if r["arm"] == left}
    b = {r["item"]: r for r in rows if r["arm"] == right}
    items = [i for i in a if i in b and (only is None or i in only)]
    detail = []
    for i in items:
        x, y = a[i], b[i]
        detail.append({"item": i, "equal": x["text"] == y["text"], "first_difference": first_difference(x["text"], y["text"]),
                       "prompt_tokens": [x["prompt_tokens"], y["prompt_tokens"]], "completion_tokens": [x["completion_tokens"], y["completion_tokens"]],
                       "finish": [x["finish"], y["finish"]]})
    return {"left": left, "right": right, "n": len(items), "equal": sum(d["equal"] for d in detail), "detail": detail}


def analyse(rows: Sequence[Mapping[str, Any]], prompts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The frozen analysis: control first; a prompt whose two direct runs differ supports no claim about a route."""
    stored = [{"arm": "stored", "item": f"{p['task_id']}:a{p['attempt']}", "text": p["stored_text"], "prompt_tokens": p["prompt_tokens"],
               "completion_tokens": p["completion_tokens"], "finish": p["stored_done_reason"]} for p in prompts]
    everything = [*rows, *stored]
    control = compare(everything, "A1", "A2")
    stable = {d["item"] for d in control["detail"] if d["equal"]}
    out: dict[str, Any] = {"control_A1_A2": control, "stable_items": len(stable),
                           "stored_vs_A1": compare(everything, "stored", "A1")}
    for left, right in (("A1", "B"), ("B", "C_fix"), ("A1", "C_fix"), ("A1", "C_main"), ("B", "B_no_top_p"), ("A1", "A_ctx4096"), ("A_ctx4096", "B"),
                        ("A1", "D_native"), ("A1", "D_hivemind")):
        out[f"{left}_vs_{right}"] = compare(everything, left, right, stable)
    out["metering"] = [metering_row(r) for r in rows if r.get("route") == "hivemind" and r["status"] == 200]
    out["thinking_chars"] = {arm: [len(r["thinking"]) for r in rows if r["arm"] == arm and "thinking" in r]
                             for arm in ("A1", "A2", "B", "C_fix", "C_main", "D_hivemind")}
    out["empty_answers"] = {arm: sum(1 for r in rows if r["arm"] == arm and r.get("text") == "") for arm in ("A1", "A2", "B", "C_fix", "C_main")}
    out["context"] = {arm: sorted({r["context"] for r in rows if r["arm"] == arm and r.get("context")})
                      for arm in ("A1", "A2", "B", "C_fix", "C_main", "A_ctx4096", "long_native", "long_hivemind", "D_native", "D_hivemind", "D_long")}
    out["overhead_ms"] = [round((r["client_s"] - r["model_server_s"]) * 1000, 1) for r in rows if r.get("route") == "hivemind" and r["status"] == 200]
    out["ledger"] = {r["arm"].split(":")[0]: {"ledger_ok": r["ledger_ok"], "conservation_error": r["after"]["conservation_error"],
                                              "charged_hmt": round(r["before"]["consumer"] - r["after"]["consumer"], 9)}
                     for r in rows if r["item"] == "ledger"}
    out["probes"] = [{"item": r["item"], "status": r["status"], "thinking_chars": len(r["thinking"]), "completion_tokens": r["completion_tokens"],
                      "finish": r["finish"], "context": r["context"]} for r in rows if r["arm"] == "probe"]
    out["long_prompt"] = [{"arm": r["arm"], "status": r["status"], "prompt_tokens": r.get("prompt_tokens"), "context": r["context"],
                           "code_word_found": CODE_WORD in (r.get("text") or ""), "error": r.get("error"), "code": r.get("code")}
                          for r in rows if r["item"] == "synthetic_long"]
    out["requests"] = [public_row(r) for r in rows if r["item"] != "ledger"]
    return out


def metering_row(r: Mapping[str, Any]) -> dict[str, Any]:
    usage = r["client_usage"]
    expected = round(r["price_per_1k"] * (r["prompt_tokens"] + r["completion_tokens"]) / 1000.0, 9)
    return {"arm": r["arm"], "item": r["item"], "model_server": [r["prompt_tokens"], r["completion_tokens"]],
            "gateway": [usage["prompt_tokens"], usage["completion_tokens"]],
            "equal": [r["prompt_tokens"], r["completion_tokens"]] == [usage["prompt_tokens"], usage["completion_tokens"]],
            "charged_hmt": r["charged_hmt"], "charge_matches": abs(expected - r["charged_hmt"]) < 1e-6}


def public_row(r: Mapping[str, Any]) -> dict[str, Any]:
    """A request without any text: hashes, counts and times only."""
    keep = ("arm", "item", "route", "status", "code", "prompt_tokens", "completion_tokens", "finish", "context", "client_usage", "charged_hmt",
            "client_text_equals_model_server_text", "sent_to_model_server", "error")
    out = {k: r[k] for k in keep if k in r}
    out.update({f"{k}_sha256": sha256_text(r[k]) for k in ("text", "thinking") if k in r})
    out.update({k: round(r[k], 3) for k in ("client_s", "model_server_s") if k in r})
    return out


def build_receipt(args: argparse.Namespace) -> dict[str, Any]:
    """One sealed JSON document out of the parts. ``args.meta`` holds what only the operator knows (commits, versions, notes)."""

    def load(path: Path) -> Any:
        return json.loads(path.read_text())

    rows = [json.loads(line) for path in args.rows for line in path.read_text().splitlines()]
    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    receipt = {
        "schema": "hivemind.dogfood_parity.v1",
        **load(args.meta),
        "inputs_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (
            ("protocol", args.protocol), ("tool", Path(__file__)), ("private_prompts", args.prompts), ("system_prompt", args.system_file),
            *((f"private_rows_{i + 1}", path) for i, path in enumerate(args.rows)))},
        "selection": public_selection(prompts),
        "gpu_runs": [load(path) for path in args.gpu_summary],
        "gpu": analyse(rows, prompts),
        "cpu_stub": {"parameters_main": load(args.params_main), "parameters_fix": load(args.params_fix), "failures_main": load(args.failures)},
    }
    receipt["receipt_sha256"] = seal(receipt)
    return receipt


# ---------------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------------


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gateway = sub.add_parser("serve-gateway", help="internal: the gateway child process")
    gateway.add_argument("--db", required=True)
    gateway.add_argument("--port", type=int, required=True)
    gateway.add_argument("--accounts-out", required=True)
    gateway.add_argument("--clock-offset-file", required=True)
    gateway.add_argument("--producer-timeout-s", type=float)
    for name in ("params", "failures"):
        cpu = sub.add_parser(name)
        cpu.add_argument("--code-root", type=Path, default=ROOT, help="checkout whose gateway, shield and agent are tested")
        cpu.add_argument("--out", type=Path, required=True)
    pick = sub.add_parser("select")
    pick.add_argument("--run-dir", type=Path, required=True)
    pick.add_argument("--system-file", type=Path, required=True)
    pick.add_argument("--private-out", type=Path, required=True, help="prompts and stored answers: never commit this file")
    pick.add_argument("--public-out", type=Path, required=True)
    gpu = sub.add_parser("gpu")
    gpu.add_argument("--ollama", default="http://127.0.0.1:11434")
    gpu.add_argument("--model", default="qwen3.5:9b")
    gpu.add_argument("--prompts", type=Path, required=True)
    gpu.add_argument("--system-file", type=Path, required=True)
    gpu.add_argument("--main-root", type=Path, required=True)
    gpu.add_argument("--fix-root", type=Path, required=True)
    gpu.add_argument("--lease-tool", type=Path, required=True)
    gpu.add_argument("--max-minutes", type=float, default=36.0)
    gpu.add_argument("--amendment-1", action="store_true", help="run the arms of amendment 1 instead (--ollama is then a private server)")
    gpu.add_argument("--must-be-empty", action="append", default=[], metavar="URL", help="another model server that must hold no model (repeat)")
    gpu.add_argument("--out", type=Path, required=True, help="private JSON lines with the texts: never commit this file")
    gpu.add_argument("--summary-out", type=Path, required=True)
    check = sub.add_parser("receipt", help="analyse the rows and seal everything into one document without any prompt or answer")
    for name in ("prompts", "system-file", "protocol", "meta", "params-main", "params-fix", "failures", "out"):
        check.add_argument(f"--{name}", type=Path, required=True)
    check.add_argument("--rows", type=Path, action="append", required=True)
    check.add_argument("--gpu-summary", type=Path, action="append", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve-gateway":
        return serve_gateway(args)
    if args.command == "params":
        write_json(args.out, run_params(args.code_root))
    elif args.command == "failures":
        write_json(args.out, run_failures(args.code_root))
    elif args.command == "select":
        rows = choose(load_draws(args.run_dir, args.system_file.read_bytes().decode()))
        args.private_out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        write_json(args.public_out, public_selection(rows))
    elif args.command == "gpu":
        write_json(args.summary_out, run_gpu(args))
    elif args.command == "receipt":
        write_json(args.out, build_receipt(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
