# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Real backends for :class:`hivemind.jepa.junior_companion_t4.JuniorCompanionT4` (replacing the test mocks).

Stdlib only at import time: no torch, no CUDA, no network, no environment changes. Every side effect happens in a
method call. Pieces:

* :func:`nvidia_free_mib` and :class:`VramWatch` (``nvidia-smi`` polling in a thread, minimum kept, a callback below
  the floor);
* :class:`OllamaHTTP`: ``/api/ps``, ``/api/generate`` (top-level ``think`` and ``options.num_gpu``), unload of *our*
  models only (``keep_alive: 0``), on the local Ollama;
* :class:`SharedLeases`: the cross-project lease ``/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py`` **and**
  the HiveMind lease ``scripts/t4_gpu_lease.py`` (both, as GWAYA v3/v3b do), released in ``release``;
* :class:`JudgeProcess`: the JEPA-X^2 DPO v4 judge in a **separate process** (``scripts/junior_judge_worker.py`` under
  the transformers/NF4 venv), JSON lines over pipes; ``unload`` ends the process so the CUDA context is freed;
* :class:`GwayaRunner`: GWAYA-Lite solve + judge A, i.e. the v3/v3b runner's ``verify_arm`` (E16 loop k=3, repairs=3,
  judge A need=1) through the v3b ``ArmClient`` (think, num_gpu);
* :class:`FrontierStub`: records the escalated task; **no frontier call** in the first test;
* :class:`RealBackend`: the composite with the scheduler's ``BACKEND_METHODS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
SHARED_LEASE_CLI = Path("/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py")
JUDGE_PYTHON = Path("/mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11")
JUDGE_WORKER = SCRIPTS / "junior_judge_worker.py"
JUDGE_BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
#: The held-out and inner-val scorers both used ``max(1024, RECIPE max_len=512)`` = 1024 tokens with truncation
#: refused (train_jepa_x2_nearmiss_dpo_t4.py). Serving uses the same scorer; candidates longer than
#: SERVE_MAX_TOKENS (the owner's 512) are refused before scoring (abstain -> escalate). Scores of anything that fits
#: are identical under both caps because nothing is truncated.
SCORER_MAX_LEN = 1024
SERVE_MAX_TOKENS = 512
OLLAMA_URL = "http://127.0.0.1:11434"
LEASE_HOLDER = "junior-companion"


# ----------------------------------------------------------------------------------------------- VRAM


def nvidia_free_mib(timeout: float = 20.0) -> int | None:
    """Free memory of GPU 0 in MiB, or None when nvidia-smi fails (callers then refuse)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=timeout, check=True).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class VramWatch:
    """Poll free VRAM in a thread; keep the minimum per phase; call ``on_breach`` once when below ``floor_mib``.

    Detection only (one sample late): see plan section 3 rule 8. ``None`` readings count as a breach (fail closed).
    """

    def __init__(self, floor_mib: int, on_breach: Callable[[int | None], None], *, period_s: float = 0.25,
                 free_fn: Callable[[], int | None] = nvidia_free_mib) -> None:
        self.floor_mib, self.on_breach, self.period_s, self.free_fn = int(floor_mib), on_breach, period_s, free_fn
        self.phase = "start"
        self.min_by_phase: dict[str, int | None] = {}
        self.samples = 0
        self.breach: dict[str, Any] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_phase(self, name: str) -> None:
        self.phase = name

    def sample(self) -> int | None:
        free = self.free_fn()
        self.samples += 1
        cur = self.min_by_phase.get(self.phase, "unset")
        if free is None:
            self.min_by_phase.setdefault(self.phase, None)
        elif cur == "unset" or cur is None or free < cur:
            self.min_by_phase[self.phase] = free
        if (free is None or free < self.floor_mib) and self.breach is None:
            self.breach = {"phase": self.phase, "free_mib": free, "t": time.time()}
            self.on_breach(free)
        return free

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.period_s)

    def __enter__(self) -> "VramWatch":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)


# ----------------------------------------------------------------------------------------------- Ollama


class OllamaError(RuntimeError):
    pass


class OllamaHTTP:
    """Minimal local Ollama client. ``unload`` refuses a model this client did not load."""

    def __init__(self, base_url: str = OLLAMA_URL, timeout_s: float = 1500.0,
                 opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        if not base_url.startswith(("http://127.0.0.1", "http://localhost")):
            raise ValueError("only the local Ollama is allowed")
        self.base_url, self.timeout_s, self.opener = base_url.rstrip("/"), timeout_s, opener
        self.ours: set[str] = set()

    def _request(self, method: str, path: str, body: Mapping[str, Any] | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with self.opener(req, timeout=timeout or self.timeout_s) as resp:
                return json.loads(resp.read().decode() or "{}")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise OllamaError(f"{method} {path}: {type(exc).__name__}: {exc}") from exc

    def ps(self) -> list[str]:
        return [str(m.get("name") or m.get("model")) for m in self._request("GET", "/api/ps", timeout=30).get("models", [])]

    def generate(self, model: str, prompt: str, *, num_gpu: int, think: bool | None = False, num_ctx: int = 4096,
                 num_predict: int = 512, temperature: float = 0.0, seed: int = 0, keep_alive: Any = "10m") -> dict:
        body: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False, "keep_alive": keep_alive,
                                "options": {"num_gpu": int(num_gpu), "num_ctx": int(num_ctx), "num_predict": int(num_predict),
                                            "temperature": float(temperature), "seed": int(seed)}}
        if think is not None:
            body["think"] = bool(think)
        self.ours.add(model)  # from the first request on, a resident copy is ours to unload
        d = self._request("POST", "/api/generate", body)
        if "error" in d:
            raise OllamaError(f"generate {model}: {str(d['error'])[:200]}")
        return d

    def unload(self, model: str, wait_s: float = 30.0) -> bool:
        if model not in self.ours:
            raise OllamaError(f"refusing to unload {model}: not loaded by this client")
        self._request("POST", "/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            if model not in self.ps():
                self.ours.discard(model)
                return True
            time.sleep(0.5)
        return False

    def foreign(self) -> list[str]:
        return [m for m in self.ps() if m not in self.ours]


# ----------------------------------------------------------------------------------------------- leases


def _load_t4_lease_module() -> Any:
    spec = importlib.util.spec_from_file_location("junior_t4_gpu_lease", SCRIPTS / "t4_gpu_lease.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class SharedLeases:
    """Both T4 leases (cross-project ``gpu_lease.py`` and HiveMind ``t4_gpu_lease``); all-or-nothing."""

    def __init__(self, holder: str = LEASE_HOLDER, purpose: str = "junior companion", ttl_s: int = 7200,
                 python: str = sys.executable, run: Callable[..., Any] = subprocess.run, hm_lease: Any = None) -> None:
        self.holder, self.purpose, self.ttl_s, self.python, self.run = holder, purpose, int(ttl_s), python, run
        self._hm_cls = hm_lease
        self.hm: Any = None
        self.shared = False

    def _cli(self, *args: str) -> Any:
        return self.run([self.python, str(SHARED_LEASE_CLI), *args], capture_output=True, text=True)

    def acquire(self, info: Mapping[str, Any] | None = None) -> bool:
        got = self._cli("acquire", "--holder", self.holder, "--purpose", self.purpose, "--ttl", str(self.ttl_s),
                        "--pid", str(os.getpid()))
        if got.returncode != 0:
            return False
        self.shared = True
        cls = self._hm_cls or _load_t4_lease_module().Lease
        self.hm = cls()
        if not self.hm.try_acquire({"holder": self.holder, "pid": os.getpid(), **dict(info or {})}):
            self.hm = None
            self.release()
            return False
        return True

    def release(self) -> None:
        if self.hm is not None:
            self.hm.release()
            self.hm = None
        if self.shared:
            self._cli("release", "--holder", self.holder)
            self.shared = False

    def held(self) -> bool:
        got = self._cli("status")
        try:
            st = json.loads(got.stdout)
        except ValueError:
            return False
        return self.hm is not None and not st.get("free", True) and st.get("holder") == self.holder


# ----------------------------------------------------------------------------------------------- judge process


class JudgeError(RuntimeError):
    pass


class JudgeProcess:
    """Client of ``scripts/junior_judge_worker.py`` (transformers + PEFT on NF4, one base, one adapter per domain)."""

    def __init__(self, adapters: Mapping[str, str | Path], *, python: Path = JUDGE_PYTHON, worker: Path = JUDGE_WORKER,
                 base_model: str = JUDGE_BASE_MODEL, max_len: int = SCORER_MAX_LEN, serve_max_tokens: int | None = SERVE_MAX_TOKENS,
                 load_timeout_s: float = 900.0, popen: Callable[..., Any] = subprocess.Popen) -> None:
        self.adapters = {str(k): str(v) for k, v in adapters.items()}
        self.python, self.worker, self.base_model = Path(python), Path(worker), base_model
        self.max_len, self.serve_max_tokens, self.load_timeout_s, self.popen = int(max_len), serve_max_tokens, load_timeout_s, popen
        self.proc: Any = None
        self.loaded: dict[str, Any] | None = None

    def cmd(self) -> list[str]:
        c = [str(self.python), "-u", str(self.worker), "--base", self.base_model, "--max-len", str(self.max_len)]
        for dom, path in sorted(self.adapters.items()):
            c += ["--adapter", f"{dom}={path}"]
        return c

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(REPO_ROOT / "src"), TOKENIZERS_PARALLELISM="false")
        return env

    def _read(self, timeout_s: float) -> dict:
        # The worker answers one JSON line per request; stderr goes to the parent's stderr (log file).
        result: dict[str, Any] = {}

        def reader() -> None:
            line = self.proc.stdout.readline()
            result["line"] = line

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            self.kill()
            raise JudgeError(f"judge worker silent for {timeout_s:.0f} s; killed")
        line = result.get("line") or ""
        if not line:
            rc = self.proc.poll()
            raise JudgeError(f"judge worker exited (rc={rc})")
        msg = json.loads(line)
        if msg.get("event") == "error":
            raise JudgeError(str(msg.get("error"))[:300])
        return msg

    def load(self) -> dict:
        if self.proc is not None:
            raise JudgeError("judge already running")
        t0 = time.monotonic()
        self.proc = self.popen(self.cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self.env(),
                               start_new_session=True)
        msg = self._read(self.load_timeout_s)
        if msg.get("event") != "loaded":
            self.kill()
            raise JudgeError(f"unexpected first message from judge worker: {msg}")
        msg["load_wall_s"] = round(time.monotonic() - t0, 3)
        self.loaded = msg
        return msg

    def request(self, payload: Mapping[str, Any], timeout_s: float = 120.0) -> dict:
        if self.proc is None:
            raise JudgeError("judge not loaded")
        self.proc.stdin.write(json.dumps(dict(payload)) + "\n")
        self.proc.stdin.flush()
        return self._read(timeout_s)

    def score(self, prompt: str, code: str, domain: str, *, serve_cap: bool = True) -> dict:
        """``{"ok": True, "score", "n_tokens", "s"}`` or ``{"ok": False, "reason"}`` (too long, unknown domain)."""
        if domain not in self.adapters:
            return {"ok": False, "reason": f"no adapter for domain {domain!r}"}
        cap = self.serve_max_tokens if serve_cap else None
        return self.request({"op": "score", "domain": domain, "prompt": prompt, "code": code, "cap_tokens": cap})

    def stats(self) -> dict:
        return self.request({"op": "stats"})

    def unload(self, timeout_s: float = 60.0) -> int | None:
        if self.proc is None:
            return None
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=timeout_s)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.kill()
        rc = self.proc.poll()
        self.proc = None
        return rc

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                self.proc.kill()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass


# ----------------------------------------------------------------------------------------------- GWAYA


def load_gwaya_runner_modules() -> Any:
    """The v3b runner module (which loads v3, v2, v1, stage A, the property layer); imported, never edited."""
    path = SCRIPTS / "autoresearch_verify" / "gw_h1_h2" / "run_gwh12_verifier_v3b_14b.py"
    spec = importlib.util.spec_from_file_location("junior_gwaya_v3b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def make_problem(v3b: Any, task: Mapping[str, Any]) -> Any:
    """``e15_data.Problem`` from a request record: visible = first assert, hidden = all asserts (MBPP style)."""
    data = v3b.data
    p = data.Problem(key=task["task_id"], source=f"junior-{task['domain']}", task_id=task["task_id"], user_text=task["prompt"],
                     visible_tests=[task["visible_assert"]], all_tests=list(task["hidden_asserts"]), setup=task.get("setup", ""),
                     entry_point=task["entry_point"])
    p.messages = data.build_messages(task["prompt"], task["visible_assert"])
    return p


@dataclass
class GwayaRunner:
    """One GWAYA verify_arm per task (E16 loop + judge A), remembered so ``gwaya_verify`` returns its verdict.

    The hidden-test result is kept for scoring only (``hidden``); the scheduler never sees it.
    """

    ollama: OllamaHTTP
    num_gpu: int = 999
    think: bool | None = False
    v3b: Any = None
    rows: dict[str, dict] = field(default_factory=dict)
    #: generation limit per draw. None = the v3b/stage A loop's own NUM_PREDICT (512, used by the first quantum run).
    #: Amendment 4 (owner, 23 Dec 2026): 2048 for the bio run and later runs; nothing else in the request changes.
    num_predict: int | None = None

    def __post_init__(self) -> None:
        if self.v3b is None:
            self.v3b = load_gwaya_runner_modules()

    def _client(self, model: str) -> Any:
        v3b = self.v3b
        arm = v3b.Arm(model, "junior", self.think, (self.num_gpu,))
        raw = v3b.oll.Client(timeout=v3b.CLIENT_TIMEOUT_S)
        self.ollama.ours.add(model)
        ac = v3b.ArmClient(raw, arm, self.num_gpu)
        if self.num_predict is not None:
            base_body, n = ac.body, int(self.num_predict)

            def body(messages: list, options: dict | None, keep_alive: Any) -> dict:
                b = base_body(messages, options, keep_alive)
                b["options"]["num_predict"] = n  # overrides the loop's 512; think, num_ctx, seeds, temperatures unchanged
                return b

            ac.body = body
        return ac

    def generate(self, model: str, task: Mapping[str, Any]) -> list[str]:
        v3b = self.v3b
        aclient = self._client(model)
        tier = v3b.stage_a.Tier(aclient, "7b")  # the tier name only picks the model, which ArmClient overrides
        t0 = time.monotonic()
        row = v3b.v2.verify_arm(tier, make_problem(v3b, task), v3b.stage_a.BASE_K, v3b.stage_a.BASE_REPAIRS, False, v3b.NEED)
        row["wall_s"] = round(time.monotonic() - t0, 3)
        row["gen"] = aclient.snapshot()
        self.rows[task["task_id"]] = row
        return [row["code"]] if row.get("accepted") else []

    def verify(self, task: Mapping[str, Any], code: str) -> str:
        row = self.rows.get(task["task_id"]) or {}
        if not row.get("accepted") or row.get("code") != code:
            return "FAILED"
        return str(row["a"][0])  # layer.VERIFIED == "VERIFIED", else AUDITED / FAILED / ...

    def hidden(self, task_id: str) -> bool | None:
        row = self.rows.get(task_id) or {}
        return bool(row["hidden"]) if row.get("accepted") else None

    def assert_split(self, task: Mapping[str, Any]) -> dict | None:
        """Amendment 4: run the accepted code against the visible assert and against **each** hidden assert separately,
        in the same GWAYA sandbox and with the same call as the whole-set hidden verdict (``stage_a.Tier.attempt``).
        CPU only; scoring only (the scheduler never sees it). Stored in the row as ``per_assert``. None if no code."""
        row = self.rows.get(task["task_id"]) or {}
        if not row.get("accepted"):
            return None
        if "per_assert" not in row:
            sa = self.v3b.stage_a
            setup = task.get("setup", "")

            def one(t: str) -> dict:
                g = sa.gate_mod.gate(row["code"], [t], setup, sa.gl.GATE_TIMEOUT_S, sa.gl.GATE_MEM_MB, True)
                return {"pass": bool(g.accepted), "verdict": str(g.verdict)}

            vis = one(task["visible_assert"])
            hid = [one(t) for t in task["hidden_asserts"]]
            row["per_assert"] = {"visible": vis["pass"], "hidden": [h["pass"] for h in hid],
                                 "verdicts": [vis["verdict"]] + [h["verdict"] for h in hid]}
        return row["per_assert"]

    def length_stops(self, task_ids: Sequence[str]) -> dict:
        """Generation calls cut by num_predict (``done_reason == "length"``), summed over the given tasks' rows."""
        calls = stops = all_cut = 0
        for i in task_ids:
            g = (self.rows.get(i) or {}).get("gen") or {}
            c, s = int(g.get("calls", 0) or 0), int(g.get("length_stops", 0) or 0)
            calls, stops, all_cut = calls + c, stops + s, all_cut + (c > 0 and s == c)
        return {"calls": calls, "length_stops": stops, "tasks_every_draw_cut": all_cut, "num_predict": self.num_predict}


# ----------------------------------------------------------------------------------------------- frontier


@dataclass
class FrontierStub:
    """First test: an escalation is recorded, no frontier model is called."""

    records: list[dict] = field(default_factory=list)

    def solve(self, task: Mapping[str, Any], reason: str) -> dict:
        rec = {"task_id": task["task_id"], "reason": reason, "frontier_called": False, "t": time.time()}
        self.records.append(rec)
        return rec


# ----------------------------------------------------------------------------------------------- judge prompt


def judge_prompt(request: str, reference_code: str, entry_point: str) -> str:
    """The judge's conditioning text, in the template of the DPO v4 data (val_pairs / task banks):
    ``<request>`` + ````\n```python\n```` + the ``def`` line of the requested function (signature only; the request
    already states it). The mean log-prob is conditioned on this, as in training and in the inner-val calibration."""
    import re

    m = re.search(rf"^def {re.escape(entry_point)}\(.*$", reference_code, re.M)
    if m is None:
        raise ValueError(f"no `def {entry_point}(` line in the reference")
    return request.rstrip() + "\n```python\n" + m.group(0).rstrip() + "\n"


# ----------------------------------------------------------------------------------------------- composite


@dataclass
class RealBackend:
    """Implements ``junior_companion_t4.BACKEND_METHODS`` with the pieces above.

    ``route`` is the request's **declared** domain (fixed in the pre-registration); the JX-H4 router's choice is
    recorded alongside by the measurement harness, never used to decide.
    """

    ollama: OllamaHTTP
    leases: SharedLeases
    gwaya: GwayaRunner
    judge: JudgeProcess
    frontier: FrontierStub
    domains: Mapping[str, str]  # prompt -> declared domain
    #: request prompt -> judge prompt (``judge_prompt``); the 512-token cap applies to judge prompt + code
    judge_prompts: Mapping[str, str] = field(default_factory=dict)
    free_fn: Callable[[], int | None] = nvidia_free_mib
    judge_refusals: list[dict] = field(default_factory=list)

    def free_mib(self) -> int | None:
        return self.free_fn()

    def lease_acquire(self, holder: Mapping[str, Any]) -> bool:
        return self.leases.acquire(holder)

    def lease_release(self) -> None:
        self.leases.release()

    def ollama_resident(self) -> list[str]:
        return self.ollama.ps()

    def ollama_load(self, model: str) -> None:
        self.ollama.generate(model, "Reply OK.", num_gpu=self.gwaya.num_gpu, think=self.gwaya.think, num_predict=4)

    def ollama_unload(self, model: str) -> None:
        if not self.ollama.unload(model):
            raise OllamaError(f"{model} still resident after unload")

    def generate(self, model: str, task: Mapping[str, Any]) -> list[str]:
        return self.gwaya.generate(model, task)

    def gwaya_verify(self, task: Mapping[str, Any], code: str) -> str:
        return self.gwaya.verify(task, code)

    def judge_load(self) -> None:
        self.judge.load()

    def judge_unload(self) -> None:
        self.judge.unload()

    def judge_score(self, prompt: str, code: str, domain: str | None = None) -> float:
        dom = domain or self.route(prompt)
        res = self.judge.score(self.judge_prompts.get(prompt, prompt), code, dom)
        if not res.get("ok"):
            # a candidate the evaluated scorer cannot take (too long): it gets -inf, i.e. never above a threshold
            self.judge_refusals.append({"domain": dom, "reason": res.get("reason")})
            return float("-inf")
        return float(res["score"])

    def route(self, prompt: str) -> str:
        return self.domains.get(prompt, "")

    def frontier_solve(self, task: Mapping[str, Any], reason: str) -> Any:
        return self.frontier.solve(task, reason)


def router_domains(prompts: Sequence[str]) -> list[dict]:
    """JX-H4 router's domain for each prompt (report only). Needs the router's CPU deps; errors become ``error``."""
    try:
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        import gwaya_arms  # noqa: PLC0415

        router = gwaya_arms.Router()
        return [gwaya_arms.safe_route(router, p) for p in prompts]
    except Exception as exc:  # noqa: BLE001  report only
        return [{"error": f"{type(exc).__name__}: {exc}"} for _ in prompts]
