#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Judge replay diagnostic for the junior companion (owner, 24 Dec 2026). **Reported only.**

Pre-registration: ``docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md``, "Diagnostics D1-D2". Post hoc, on requests
the three first-test runs already used: no verdict, threshold or rule changes.

Candidates: for each of the three sealed first-test receipts (quantum run 1, quantum run 2, bio), the first
visible-passing candidate (``gwaya_rows[task]["code"]``) of every request whose GWAYA row is ``accepted``, with its GWAYA
status and reason (VERIFIED / AUDITED), its hidden verdict and how the real run handled it (junior / judge_veto /
gwaya_rejected). Each one is scored by the DPO v4 judge of its domain, with the judge prompt the real runner used and
**no serving cap** (``serve_cap=False``): anything up to the scorer's 1024 tokens is scored, anything longer is refused,
nothing is truncated.

    python scripts/junior_judge_replay.py --dry-run                        # CPU: candidates and token-free checks
    python scripts/junior_judge_replay.py --owner-t4-go --hard-stop-utc 2026-12-24T18:00:00+00:00 --receipt OUT.json
    python scripts/junior_judge_replay.py --analyze OUT.json [--markdown]  # CPU: the three analyses of a receipt

GPU phase (only with ``--owner-t4-go --hard-stop-utc ... --receipt <new path>``): both T4 leases as the first-test runner
takes them, never evicting an Ollama model this run did not load, admission ``free - need >= 4,300 MiB``, free VRAM polled
4x/s (a reading under the floor kills the judge process at once), one synthetic probe of 960-1024 tokens per adapter before
any candidate, every score appended to a ``.jsonl`` checkpoint so that a rerun scores only what is missing. The judge is
unloaded and the leases are released in a ``finally``.

Exit codes: 0 = receipt sealed, COMPLETE. 1 = receipt sealed, ABORTED (VRAM floor or headroom guard). 2 = refused
(inputs, arguments, existing receipt). 3 = interrupted after the judge was loaded (hard stop, lease lost, foreign model,
judge error): no receipt, checkpoint kept, the same command resumes. 75 = never started (lease held by someone else,
foreign Ollama model, free VRAM or RAM short): nothing loaded, nothing written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Callable, Mapping, NamedTuple, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa import junior_companion_backends as jb  # noqa: E402
from hivemind.jepa.junior_companion_t4 import FLOOR_MIB, FOOTPRINTS  # noqa: E402
import junior_companion_first_test as ft  # noqa: E402  seal, wilson, the frozen request set and its sha256

UTC = timezone.utc  # noqa: UP017  py3.10 venv
SCHEMA = "hivemind.junior_companion.judge_replay/1"
ANALYSIS_SCHEMA = "hivemind.junior_companion.judge_replay.analysis/1"
PREREG = "docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md, Diagnostics D1-D2 (24 Dec 2026)"
JUDGE_KEY = "judge:jepax2-dpo-v4-quantum+bio"
ARTIFACTS = ROOT / "artifacts/experiments"
E2E_DIR = Path("/mnt/disks/disk-socrateai-local-1/agora_control/verified_runs/junior_e2e")
MEASURE_DIR = Path("/mnt/disks/disk-socrateai-local-1/agora_control/verified_runs/junior_t4_measure/run_20261223T161119")
MEASURE_RECEIPT_SHA256 = "1b533169440b19c869cea6331ed6d44d8e8369fe9a5ac48a17453c97fae66296"
HF_CACHE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct"
#: the synthetic probe must be scored, so it stays at or under the scorer's 1024 tokens
PROBE_MIN_TOKENS, PROBE_MAX_TOKENS = 960, jb.SCORER_MAX_LEN
PROBE_PROMPT = "Write `probe(n)` that returns the list of the first n squares.\n```python\ndef probe(n):\n"
MIN_RAM_AVAILABLE_GB = 10.0
#: free VRAM needed before the load: the scheduler's admission for the judge (7,000 MiB budget + 1,000 MiB, its peak near
#: 1,024 tokens being unmeasured) plus 1,000 MiB, so that a start that is admitted also has PROBE_HEADROOM_MIB left after
#: a load of up to 6,000 MiB (measured: 5,675 to 5,947 MiB).
ADMISSION_MIB = FOOTPRINTS[JUDGE_KEY].admission_mib() + 1_000
#: extra guards above the 4,300 MiB floor (the floor watch itself only detects, one sample late). After the load, the
#: first ~1,000-token forward pass is attempted only with this much headroom: about 2.8x what the 632-token probe of the
#: T4 measurement took (1,070 MiB).
PROBE_HEADROOM_MIB = 3_000
#: before every later candidate; candidates are never longer than the probe, which has already been scored by then
GUARD_MIB = 1_000
AUROC_MIN_PER_CLASS = 5
FREE_BACK_WAIT_S = 30.0


class Refused(RuntimeError):
    """An input or an argument is not what this diagnostic was written for: exit 2, nothing done."""


class NotStarted(RuntimeError):
    """Nothing was loaded (lease refused, foreign model, free VRAM or RAM short): exit 75, nothing written."""


class Interrupted(RuntimeError):
    """Stopped after the judge was loaded, for a reason that is not VRAM: no receipt, the checkpoint allows a resume."""


class VramAbort(RuntimeError):
    """Free VRAM under the floor or under the headroom guard: the judge is unloaded and the receipt is sealed ABORTED."""


class Source(NamedTuple):
    """One sealed first-test receipt. ``artifact`` is the committed copy, byte-identical to ``original`` (same sha256)."""

    run: str
    domain: str
    artifact: str
    original: str
    file_sha256: str
    receipt_sha256: str
    n_candidates: int


SOURCES: tuple[Source, ...] = (
    Source("quantum_run1", "quantum", "E_JUNIOR_FIRST_TEST_QUANTUM_RUN1_2026-12-23.json", "junior_first_test_quantum.json",
           "367086dc97ca73f7a595b6cb30f821fbc2ef1b5cbbe3a89c58a4271530668816",
           "e23b0bceaa21389965df287a9297a99376f9f310e58aa17aa3db8fb4818bc486", 27),
    Source("quantum_run2", "quantum", "E_JUNIOR_FIRST_TEST_QUANTUM_RUN2_2026-12-24.json", "junior_first_test_quantum_run2.json",
           "fa9ecc882a8357f92ec8751fe61be1351ad18a7935723c14707762f21cb588f4",
           "580978ca5b316eeff4de97260bc441e8da26e125574fb3c29d20e50e08807a04", 38),
    Source("bio", "bio", "E_JUNIOR_FIRST_TEST_BIO_2026-12-24.json", "junior_first_test_bio.json",
           "ceaab77849705bd5013bce1b7c5b21a12109f2c0286577867888d996ef568869",
           "84a61b8b7cf57efd5e6fcebfaf17d9a15022678abaa3055c133adef9fb970d06", 40),
)
#: sealed inner-val recalibration receipts of measurement run 20261223T161119 (``receipt_sha256``). The bio p080 one is
#: UNCALIBRATED, so bio has two usable thresholds (p060, p070) and quantum three.
CAL_SHA256: dict[str, dict[str, str]] = {
    "quantum": {"p060": "4854d05a768abd26e500a0633f355285aae95fa83e5ef0803bb39838e92aea9b",
                "p070": "71e40729ac91d74be81ff4d3348cba147bcd5674f92e9eeb151c8e5f7a2c56af",
                "p080": "96b2b5ad99e7a301b2d2a546e890bea6931bb6170ed74caa40fb5bf48519716d"},
    "bio": {"p060": "e94741e52517ef8eb8864bc21989659c4d6c36eef316053a1262403848053706",
            "p070": "f2dd23bc4e639a1f5a5fe9daf8272a8e95774ac01cbf59322c7f2515a5adce5c",
            "p080": "7864d1d173bd46727e6aa9d747463244911712fd5aee07618274b83bf5261cd4"},
}


def now() -> datetime:
    return datetime.now(UTC)


def iso(t: datetime | None = None) -> str:
    return (t or now()).strftime("%Y-%m-%dT%H:%M:%S+00:00")  # "+00:00", never "Z" (py3.10 fromisoformat)


def parse_utc(text: str) -> datetime:
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise Refused("--hard-stop-utc needs an explicit +00:00 offset")
    return t.astimezone(UTC)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError):
        return None
    return None


def sealed_json(path: Path, want: str, what: str) -> dict:
    """A sealed receipt whose seal is ``want``; anything else is refused."""
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"{what}: cannot read {path}: {type(exc).__name__}: {exc}") from exc
    if rec.get("receipt_sha256") != want or ft.seal(rec)["receipt_sha256"] != want:
        raise Refused(f"{what}: {path} is not the sealed receipt {want[:12]}")
    return rec


# ------------------------------------------------------------------------------------------- inputs


def source_path(src: Source, source_dir: Path | None) -> Path:
    return (Path(source_dir) / src.original) if source_dir else (ARTIFACTS / src.artifact)


def load_source(src: Source, path: Path) -> dict:
    """The run's receipt, only if the file has its pinned sha256, its seal holds and it scored the frozen request set."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise Refused(f"{src.run}: cannot read {path}: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != src.file_sha256:
        raise Refused(f"{src.run}: {path} does not have its sha256 {src.file_sha256[:12]}")
    rec = json.loads(raw)
    if rec.get("receipt_sha256") != src.receipt_sha256 or ft.seal(rec)["receipt_sha256"] != src.receipt_sha256:
        raise Refused(f"{src.run}: the seal of {path} is not {src.receipt_sha256[:12]}")
    if rec.get("requests_sha256") != ft.REQUESTS_SHA256:
        raise Refused(f"{src.run}: the receipt was not scored on the frozen request set")
    if rec.get("complete") is not True or rec.get("domain_filter") != src.domain:
        raise Refused(f"{src.run}: not a complete {src.domain} run")
    return rec


def load_requests() -> dict:
    try:
        return ft.load_requests()
    except SystemExit as exc:  # the first-test loader's refusal, turned into this script's exit 2
        raise Refused(str(exc)) from exc


def handled_of(outcome: Mapping[str, Any]) -> str:
    if outcome["handled_by"] == "junior":
        return "junior"
    if outcome["reason"] in ("judge_veto", "gwaya_rejected"):
        return str(outcome["reason"])
    raise Refused(f"{outcome['task_id']}: unexpected outcome {outcome['reason']!r}")


def refusal_tokens(rec: Mapping[str, Any]) -> dict[str, int]:
    """Task id -> token count of the real run's length refusal.

    The receipt lists the refusals in scoring order (task order, one VERIFIED candidate per task) without task ids. A
    refusal always ends as a veto, so when the receipt has as many refusals as vetoes they are the same tasks, in order;
    otherwise nothing is matched.
    """
    vetoes = [o["task_id"] for o in rec["outcomes"] if o["reason"] == "judge_veto"]
    refusals = list(rec.get("judge_refusals") or [])
    if len(vetoes) != len(refusals):
        return {}
    out: dict[str, int] = {}
    for tid, ref in zip(vetoes, refusals):
        m = re.match(r"too_long: (\d+) > \d+ tokens", str(ref.get("reason")))
        if m is None:
            return {}
        out[tid] = int(m.group(1))
    return out


def d1_split(rec: Mapping[str, Any]) -> dict[str, int]:
    """Diagnostic D1: the requests GWAYA rejected (no VERIFIED candidate), split by what the first candidate was.

    G0: no draw passed the visible assert (no accepted candidate). G1: a draw passed the visible assert, it was not
    VERIFIED, and that first candidate passes all hidden asserts. G2: the same, but it fails a hidden assert.
    """
    g = {"gwaya_rejected": 0, "G0": 0, "G1": 0, "G2": 0}
    for o in rec["outcomes"]:
        row = rec["gwaya_rows"][o["task_id"]]
        if row.get("accepted") and row["a"][0] == "VERIFIED":
            continue
        g["gwaya_rejected"] += 1
        g["G0" if not row.get("accepted") else ("G1" if row["hidden"] else "G2")] += 1
    if g["gwaya_rejected"] != sum(o["reason"] == "gwaya_rejected" for o in rec["outcomes"]):
        raise Refused("the GWAYA rows and the outcomes disagree on the rejected requests")
    return g


def build_candidates(recs: Mapping[str, Mapping[str, Any]], tasks: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Every accepted first candidate of the three runs, in task order, with the judge prompt the real runner used."""
    by_id = {t["task_id"]: t for t in tasks}
    out: list[dict] = []
    for src in SOURCES:
        rec = recs[src.run]
        tokens = refusal_tokens(rec)
        n = 0
        for o in rec["outcomes"]:
            tid = o["task_id"]
            row = rec["gwaya_rows"][tid]
            if not row.get("accepted"):
                continue
            task = by_id[tid]
            status, handled = str(row["a"][0]), handled_of(o)
            if (task["domain"] != src.domain or (status == "VERIFIED") != (handled != "gwaya_rejected")
                    or bool(row["hidden"]) != bool(o["hidden_correct"])):
                raise Refused(f"{src.run}:{tid}: the GWAYA row and the outcome disagree")
            # exactly the runner's call: RealBackend.judge_prompts[prompt] = judge_prompt(prompt, reference, entry point)
            prompt = jb.judge_prompt(task["prompt"], task["reference_code"], task["entry_point"])
            out.append({"key": f"{src.run}:{tid}", "run": src.run, "domain": src.domain, "task_id": tid,
                        "gwaya_status": status, "gwaya_reason": str(row["a"][1]), "hidden": bool(row["hidden"]),
                        "handled": handled, "real_refusal_n_tokens": tokens.get(tid), "prompt_sha256": sha256_text(prompt),
                        "code_sha256": sha256_text(row["code"]), "judge_prompt": prompt, "code": row["code"]})
            n += 1
        if n != src.n_candidates:
            raise Refused(f"{src.run}: {n} accepted candidates, expected {src.n_candidates}")
    return out


def public(cand: Mapping[str, Any]) -> dict:
    """A candidate without its texts (they stay in the pinned source receipts)."""
    return {k: v for k, v in cand.items() if k not in ("judge_prompt", "code")}


def load_thresholds(cal_dir: Path, pins: Mapping[str, Mapping[str, str]] | None = None) -> dict:
    """``{domain: {tag: {status, threshold, ...}}}`` from the pinned sealed inner-val recalibration receipts."""
    out: dict[str, dict] = {}
    for dom, tags in (CAL_SHA256 if pins is None else pins).items():
        out[dom] = {}
        for tag, want in tags.items():
            rec = sealed_json(Path(cal_dir) / f"junior_judge_calibration_{dom}_{tag}.json", want, f"calibration {dom} {tag}")
            if rec.get("source") != "inner_val" or rec.get("domain") != dom:
                raise Refused(f"calibration {dom} {tag}: not an inner_val receipt of that domain")
            cal = (rec.get("calibration") or {}) if rec.get("status") == "CALIBRATED" else {}
            out[dom][tag] = {"status": rec.get("status"), "receipt_sha256": want, "threshold": cal.get("threshold"),
                             "target_precision": rec.get("target_precision"), "achieved_precision": cal.get("achieved_precision"),
                             "n_accepted": cal.get("n_accepted"), "n_items": rec.get("n_items")}
    return out


def inner_val_tokens(cal_dir: Path) -> dict:
    """Length of the inner-validation items the thresholds were fitted on (stored token counts; nothing is tokenised)."""
    out = {}
    for dom in CAL_SHA256:
        try:
            rec = json.loads((Path(cal_dir) / f"junior_judge_calibration_{dom}.json").read_text(encoding="utf-8"))
            n = [int(i["n_tokens"]) for i in rec["item_scores"]]
            out[dom] = {"n_items": len(n), "max_n_tokens": max(n), "n_over_512": sum(x > jb.SERVE_MAX_TOKENS for x in n),
                        "receipt_sha256": rec.get("receipt_sha256"), "sealed": ft.seal(rec)["receipt_sha256"] == rec.get("receipt_sha256")}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            out[dom] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def run_meta(src: Source, rec: Mapping[str, Any], thresholds: Mapping[str, Any] | None) -> dict:
    """What the real run used and got: its threshold (and tag), its figures, its D1 split."""
    cal = (rec.get("calibrations") or {}).get(src.domain) or {}
    tag = (rec.get("calibration_tags") or {}).get(src.domain)
    if tag is None:  # run 1 predates the tag field; its receipt records the target precision (0.60 -> p060)
        tag = "p%03d" % round(100 * float(cal["target_precision"]))
    if thresholds is not None and (thresholds.get(src.domain, {}).get(tag) or {}).get("threshold") != cal.get("threshold"):
        raise Refused(f"{src.run}: the run's threshold is not the {tag} calibration receipt's")
    a = rec["metrics"]["all"]
    return {"domain": src.domain, "n_requests": a["n"], "threshold_tag": tag, "threshold": cal.get("threshold"),
            "serve_cap": jb.SERVE_MAX_TOKENS, "num_predict": rec.get("num_predict") or 512,
            "real": {"junior": a["junior"], "correct": a["junior_correct"], "wrong": a["junior_wrong"]},
            "decision": rec["metrics"]["decision"], "n_judge_refusals": len(rec.get("judge_refusals") or []),
            "d1": d1_split(rec), "file_sha256": src.file_sha256, "receipt_sha256": src.receipt_sha256}


def load_adapters(measure_receipt: Path, want: str | None = None) -> dict:
    """The adapters of the sealed COMPLETE T4 measurement (what the real runs served), their files re-hashed."""
    meas = sealed_json(measure_receipt, want or MEASURE_RECEIPT_SHA256, "T4 measurement receipt")
    if meas.get("status") != "COMPLETE":
        raise Refused("the T4 measurement receipt is not COMPLETE")
    out = {}
    for dom in ("quantum", "bio"):
        j = meas["judges"][dom]
        adir = Path(j["adapter_dir"])
        try:
            got = {name: sha256_file(adir / name) for name in j["adapter_sha256"]}
        except OSError as exc:
            raise Refused(f"{dom}: cannot read the adapter in {adir}: {exc}") from exc
        if got != j["adapter_sha256"]:
            raise Refused(f"{dom}: the adapter files in {adir} are not the measured ones")
        out[dom] = {"adapter_dir": str(adir), "adapter_sha256": dict(j["adapter_sha256"]), "seed": j.get("seed")}
    return out


# ------------------------------------------------------------------------------------------- probe


def probe_code(n_lines: int) -> str:
    return "".join(f"    v{i} = {i} * {i}  # square of {i}\n" for i in range(n_lines)) + "    return [v for v in range(n)]\n"


def build_probe(count_tokens: Callable[[str], int], lo: int = PROBE_MIN_TOKENS, hi: int = PROBE_MAX_TOKENS,
                max_lines: int = 2048) -> tuple[str, str, int]:
    """The longest synthetic candidate of at most ``hi`` tokens (judge prompt + code), by bisection on its line count.

    It must reach ``lo`` tokens, so that it measures the VRAM near the scorer's limit, and stay at or under ``hi``, so
    that it is really scored (the T4 measurement's 1,112-token probe was refused and never scored).
    """
    def n(lines: int) -> int:
        return int(count_tokens(PROBE_PROMPT + probe_code(lines)))

    a, b = 0, max_lines  # n(a) <= hi < n(b)
    if n(a) > hi or n(b) <= hi:
        raise RuntimeError(f"probe search bounds do not bracket {hi} tokens")
    while b - a > 1:
        mid = (a + b) // 2
        if n(mid) <= hi:
            a = mid
        else:
            b = mid
    code = probe_code(a)
    tokens = n(a)
    if not lo <= tokens <= hi:
        raise RuntimeError(f"the probe has {tokens} tokens, outside {lo}-{hi}")
    return PROBE_PROMPT, code, tokens


# ------------------------------------------------------------------------------------------- checkpoint


class Checkpoint:
    """Append-only JSON lines: a header (what is scored), then one line per score or refusal, per probe, per attempt.

    A rerun reads it back and scores only the candidates that have no line. A header that differs (other receipts,
    other adapters, other candidates) is refused.
    """

    def __init__(self, path: Path, header: Mapping[str, Any]) -> None:
        self.path, self.header = Path(path), json.loads(json.dumps(header))
        self.scores: dict[str, dict] = {}
        self.probes: list[dict] = []
        self.attempts: list[dict] = []
        if not self.path.exists():
            return
        try:
            lines = [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except ValueError as exc:
            raise Refused(f"{self.path}: unreadable checkpoint line ({exc}); not resuming") from exc
        if not lines or lines[0].get("header") != self.header:
            raise Refused(f"{self.path} belongs to other inputs (header differs); not resuming")
        for ln in lines[1:]:
            if ln.get("event") == "attempt":
                self.attempts.append(ln)
            elif ln.get("event") == "probe":
                self.probes.append(ln)
            else:
                self.scores[ln["key"]] = ln

    def _append(self, obj: Mapping[str, Any]) -> None:
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            if new:
                fh.write(json.dumps({"header": self.header}, sort_keys=True) + "\n")
            fh.write(json.dumps(dict(obj), sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def add_score(self, rec: Mapping[str, Any]) -> None:
        self._append(rec)
        self.scores[rec["key"]] = dict(rec)

    def add_probe(self, rec: Mapping[str, Any]) -> None:
        self._append({"event": "probe", **rec})
        self.probes.append({"event": "probe", **rec})

    def add_attempt(self, rec: Mapping[str, Any]) -> None:
        self._append({"event": "attempt", **rec})
        self.attempts.append({"event": "attempt", **rec})


def checkpoint_header(candidates: Sequence[Mapping[str, Any]], adapters: Mapping[str, Any]) -> dict:
    digest = sha256_text(json.dumps([[c["key"], c["prompt_sha256"], c["code_sha256"]] for c in candidates]))
    return {"schema": SCHEMA, "requests_sha256": ft.REQUESTS_SHA256, "sources": {s.run: s.receipt_sha256 for s in SOURCES},
            "measure_receipt_sha256": MEASURE_RECEIPT_SHA256, "scorer_max_len": jb.SCORER_MAX_LEN,
            "adapters": {d: a["adapter_sha256"] for d, a in sorted(adapters.items())},
            "n_candidates": len(candidates), "candidates_sha256": digest}


# ------------------------------------------------------------------------------------------- GPU phase


class Replay:
    """One attempt: lease, admission, judge load, probe, scores of the candidates the checkpoint lacks, unload, release."""

    def __init__(self, candidates: Sequence[Mapping[str, Any]], checkpoint: Checkpoint, hard_stop: datetime, *, leases: Any,
                 ollama: Any, judge_factory: Callable[[], Any], free_fn: Callable[[], int | None] | None = None,
                 ram_fn: Callable[[], float | None] | None = None, clock: Callable[[], datetime] = now,
                 sleep: Callable[[float], None] = time.sleep, watch_period_s: float = 0.25,
                 log: Callable[[str], None] = print) -> None:
        self.candidates, self.ckpt, self.hard_stop = list(candidates), checkpoint, hard_stop
        self.leases, self.ollama, self.judge_factory = leases, ollama, judge_factory
        self.free_fn, self.ram_fn = free_fn or jb.nvidia_free_mib, ram_fn or mem_available_gb
        self.clock, self.sleep, self.log = clock, sleep, log
        self.judge: Any = None
        self.events: list[dict] = []
        self.watch = jb.VramWatch(FLOOR_MIB, self._breach, period_s=watch_period_s, free_fn=self.free_fn)

    def pending(self) -> list[Mapping[str, Any]]:
        return [c for c in self.candidates if c["key"] not in self.ckpt.scores]

    # -------------------------------------------------- safety
    def _breach(self, free: int | None) -> None:
        """Floor watch callback (its thread): end the judge process at once, which frees its CUDA context."""
        self.events.append({"event": "floor_breach", "free_mib": free, "phase": self.watch.phase, "t": iso(self.clock())})
        if self.judge is not None:
            self.judge.kill()

    def floor(self, where: str, guard_mib: int = 0) -> int:
        free = self.watch.sample()  # a synchronous reading too: reserved VRAM stays visible after a forward pass
        if self.watch.breach is not None or free is None:
            raise VramAbort(f"free VRAM under the {FLOOR_MIB} MiB floor ({self.watch.breach}) at: {where}")
        if free < FLOOR_MIB + guard_mib:
            raise VramAbort(f"headroom guard: {free} MiB free < {FLOOR_MIB} + {guard_mib} MiB at: {where}")
        return free

    def check(self, where: str, guard_mib: int = GUARD_MIB) -> int:
        free = self.floor(where, guard_mib)
        if self.clock() >= self.hard_stop:
            raise Interrupted(f"hard stop reached before: {where}")
        foreign = self.ollama.foreign()
        if foreign:
            raise Interrupted(f"model(s) this run did not load are resident ({foreign}) before: {where}; not evicting")
        if not self.leases.held():
            raise Interrupted(f"T4 lease no longer held before: {where}")
        return free

    def admit(self) -> tuple[int, float]:
        """The first-test runner's refusals, before anything is loaded: foreign model, free VRAM under need, RAM."""
        try:
            foreign = self.ollama.foreign()
        except jb.OllamaError as exc:
            raise NotStarted(f"cannot list Ollama's resident models ({exc}); not loading blind") from exc
        if foreign:
            raise NotStarted(f"model(s) resident at start ({foreign}); not evicting")
        free, need = self.free_fn(), ADMISSION_MIB
        if free is None or free - need < FLOOR_MIB:
            raise NotStarted(f"admission refused: {free} MiB free - {need} MiB needed < {FLOOR_MIB} MiB floor")
        ram = self.ram_fn()
        if ram is None or ram < MIN_RAM_AVAILABLE_GB:
            raise NotStarted(f"RAM available {ram} GB < {MIN_RAM_AVAILABLE_GB} GB")
        if self.clock() >= self.hard_stop:
            raise NotStarted("hard stop already reached")
        return free, ram

    # -------------------------------------------------- phases
    def probe(self) -> None:
        self.watch.set_phase("probe_tokens")
        prompt, code, _ = build_probe(lambda text: int(self.judge.request({"op": "tokens", "text": text})["n_tokens"]))
        for k, dom in enumerate(sorted({c["domain"] for c in self.candidates})):
            # the first forward pass near the scorer's limit needs real headroom; the second reuses what the first reserved
            before = self.check(f"probe ({dom})", PROBE_HEADROOM_MIB if k == 0 else GUARD_MIB)
            self.watch.set_phase(f"probe:{dom}")
            res = self.judge.score(prompt, code, dom, serve_cap=False)
            after = self.watch.sample()
            self.ckpt.add_probe({"domain": dom, "n_tokens": res.get("n_tokens"), "ok": bool(res.get("ok")),
                                 "score": res.get("score"), "s": res.get("s"), "reason": res.get("reason"),
                                 "first_forward_pass": k == 0, "free_mib_before": before, "free_mib_after": after,
                                 "min_free_mib": self.watch.min_by_phase.get(f"probe:{dom}"), "t": iso(self.clock())})
            if not res.get("ok"):
                raise Interrupted(f"the {dom} probe was not scored: {res.get('reason')}")

    def score(self, pending: Sequence[Mapping[str, Any]]) -> int:
        n = 0
        for c in pending:
            self.check(f"candidate {c['key']}")
            self.watch.set_phase(f"score:{c['run']}")
            res = self.judge.score(c["judge_prompt"], c["code"], c["domain"], serve_cap=False)
            after = self.watch.sample()
            # a refusal (over the scorer's 1024 tokens) is deterministic: it is recorded and not tried again
            self.ckpt.add_score({"key": c["key"], "prompt_sha256": c["prompt_sha256"], "code_sha256": c["code_sha256"],
                                 "ok": bool(res.get("ok")), "score": res.get("score"), "n_tokens": res.get("n_tokens"),
                                 "s": res.get("s"), "reason": res.get("reason"), "free_mib_after": after, "t": iso(self.clock())})
            n += 1
        self.floor("end of scoring")
        return n

    def wait_free_back(self, target: int | None) -> dict:
        t0, free = time.monotonic(), self.free_fn()
        while target is not None and (free is None or free < target) and time.monotonic() - t0 < FREE_BACK_WAIT_S:
            self.sleep(1.0)
            free = self.free_fn()
        return {"free_mib": free, "back": target is None or (free is not None and free >= target),
                "waited_s": round(time.monotonic() - t0, 1)}

    def run(self) -> dict:
        """Returns the attempt's record (already appended to the checkpoint). Raises :class:`NotStarted` only."""
        pending = self.pending()
        if not self.leases.acquire({"purpose": "junior judge replay (diagnostic D2, reported only)"}):
            raise NotStarted("T4 lease(s) refused (held by someone else)")
        att: dict[str, Any] = {"started_utc": iso(self.clock()), "hard_stop_utc": iso(self.hard_stop), "n_pending": len(pending)}
        status, why = "COMPLETE", None
        try:
            att["free_before_load_mib"], att["ram_available_gb"] = self.admit()
            with self.watch:
                self.watch.set_phase("load")
                self.judge = self.judge_factory()
                att["loaded"] = self.judge.load()
                att["free_after_load_mib"] = self.check("after the judge load", PROBE_HEADROOM_MIB)
                self.log(f"{iso(self.clock())} judge loaded, {att['free_after_load_mib']} MiB free; probe")
                self.probe()
                self.log(f"{iso(self.clock())} scoring {len(pending)} candidate(s)")
                self.score(pending)
                att["torch"] = self.judge.stats()
        except NotStarted:
            raise  # nothing was loaded; the finally below releases the leases
        except VramAbort as exc:
            status, why = "ABORTED", str(exc)
        except Interrupted as exc:
            status, why = "INTERRUPTED", str(exc)
        except Exception as exc:  # noqa: BLE001  judge or backend failure: fail closed; a floor breach makes it final
            floor = self.watch.breach is not None
            status = "ABORTED" if floor else "INTERRUPTED"
            why = (f"free VRAM under the {FLOOR_MIB} MiB floor ({self.watch.breach}); " if floor else "") + f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if self.judge is not None:
                    att["unload_rc"] = self.judge.unload()
                    self.judge = None
                    att["after_unload"] = self.wait_free_back(att.get("free_before_load_mib"))
            finally:
                self.leases.release()
        mins = {k: v for k, v in self.watch.min_by_phase.items() if k != "start"}
        att.update(status=status, why=why, finished_utc=iso(self.clock()), n_scored=len(pending) - len(self.pending()),
                   min_free_by_phase_mib=mins, floor_breach=self.watch.breach, vram_samples=self.watch.samples, events=self.events)
        self.ckpt.add_attempt(att)
        self.log(f"{iso(self.clock())} attempt {status}: {att['n_scored']} of {len(pending)} pending candidate(s) scored")
        return att


# ------------------------------------------------------------------------------------------- analysis (pure)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """Exact AUROC (Mann-Whitney, ties count one half); None when a class is empty."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def kept(row: Mapping[str, Any], threshold: float | None) -> bool:
    """Scored (so at most 1024 tokens) and at or above the threshold."""
    return bool(row.get("ok")) and row.get("score") is not None and threshold is not None and float(row["score"]) >= float(threshold)


#: what-if policies of analysis (c): name -> (rule, accepts(row, threshold)). All at serve cap 1024.
POLICIES: dict[str, tuple[str, Callable[[Mapping[str, Any], float | None], bool]]] = {
    "cap1024_verified_only": (
        "VERIFIED and judge score >= threshold, serve cap 1024 (the run's own rule with the cap raised)",
        lambda r, t: r["gwaya_status"] == "VERIFIED" and kept(r, t)),
    "cap1024_judge_on_verified_and_audited": (
        "VERIFIED or AUDITED, and judge score >= threshold, serve cap 1024 (the run's rule extended to AUDITED candidates)",
        lambda r, t: r["gwaya_status"] in ("VERIFIED", "AUDITED") and kept(r, t)),
    "verified_alone_or_audited_judged": (
        "VERIFIED (GWAYA alone: no judge, any length), or AUDITED and judge score >= threshold (serve cap 1024)",
        lambda r, t: r["gwaya_status"] == "VERIFIED" or (r["gwaya_status"] == "AUDITED" and kept(r, t))),
}


def policy_row(junior: int, correct: int, n_requests: int, wrong_ids: Sequence[str] | None = None) -> dict:
    wrong = junior - correct
    out = {"junior": junior, "correct": correct, "wrong": wrong, "wrong_rate": wrong / junior if junior else None,
           "wrong_wilson95": ft.wilson(wrong, junior), "correct_share_of_requests": correct / n_requests if n_requests else None}
    if wrong_ids is not None:
        out["wrong_task_ids"] = list(wrong_ids)
    return out


def _what_if(rows: Sequence[Mapping[str, Any]], threshold: float | None, n_requests: int) -> dict:
    out = {}
    for name, (rule, accepts) in POLICIES.items():
        acc = [r for r in rows if accepts(r, threshold)]
        out[name] = {"rule": rule, **policy_row(len(acc), sum(r["hidden"] for r in acc), n_requests,
                                                [r["task_id"] for r in acc if not r["hidden"]])}
    return out


def _summary(values: Sequence[float]) -> dict | None:
    return {"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)} if values else None


def _status_group(rows: Sequence[Mapping[str, Any]], tags: Mapping[str, float], run_tag: str) -> dict:
    pos = [float(r["score"]) for r in rows if r.get("ok") and r["hidden"]]
    neg = [float(r["score"]) for r in rows if r.get("ok") and not r["hidden"]]
    few = min(len(pos), len(neg)) < AUROC_MIN_PER_CLASS
    return {"n": len(rows), "n_correct": sum(r["hidden"] for r in rows), "n_wrong": sum(not r["hidden"] for r in rows),
            "n_scored_correct": len(pos), "n_scored_wrong": len(neg), "n_not_scored": len(rows) - len(pos) - len(neg),
            "auroc": auroc(pos, neg),
            "auroc_note": (f"too few: {len(pos)} correct and {len(neg)} wrong scored, a class has fewer than "
                           f"{AUROC_MIN_PER_CLASS} items" if few else None),
            "kept_by_threshold_tag": {t: {"threshold": v, "run_tag": t == run_tag, "correct_kept": sum(s >= v for s in pos),
                                          "wrong_kept": sum(s >= v for s in neg)} for t, v in sorted(tags.items())},
            "scores_correct": _summary(pos), "scores_wrong": _summary(neg)}


def analyze(rows: Sequence[Mapping[str, Any]], thresholds: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]]) -> dict:
    """The three analyses of Diagnostic D2, from the scored rows alone. Reported only: no verdict."""
    lo, hi = jb.SERVE_MAX_TOKENS, jb.SCORER_MAX_LEN
    out: dict[str, Any] = {"schema": ANALYSIS_SCHEMA, "reported_only": True, "notes": [
        "Reported only: post hoc, on requests the three runs already used. No verdict, threshold or rule changes.",
        f"Scores of candidates over {lo} tokens extrapolate in length: no inner-validation item is longer than {lo} tokens.",
        "wrong = fails the hidden verdict (all hidden asserts together), the original false-accept definition; the "
        "Amendment 4 CORRECTABLE class is not computed for candidates the runs did not hand out.",
        f"An AUROC with a class under {AUROC_MIN_PER_CLASS} scored items is flagged 'too few'.",
    ], "by_run": {}}
    for run, meta in runs.items():
        rr = [r for r in rows if r["run"] == run]
        thr, tag, n_req = meta["threshold"], meta["threshold_tag"], meta["n_requests"]
        tags = {t: float(v["threshold"]) for t, v in (thresholds.get(meta["domain"]) or {}).items() if v.get("threshold") is not None}
        if thr is not None:
            tags.setdefault(tag, float(thr))
        scored = [r for r in rr if r.get("ok")]
        # (a) candidates the 512 cap refuses or would refuse, scored here: kept or vetoed on score, and the hidden verdict
        too_long = [{"task_id": r["task_id"], "gwaya_status": r["gwaya_status"], "gwaya_reason": r["gwaya_reason"],
                     "handled": r["handled"], "n_tokens": r["n_tokens"], "real_refusal_n_tokens": r.get("real_refusal_n_tokens"),
                     "score": r["score"], "threshold_tag": tag, "threshold": thr, "kept_on_score": kept(r, thr),
                     "hidden": r["hidden"]} for r in scored if lo < int(r["n_tokens"]) <= hi]
        capped = [x for x in too_long if x["handled"] == "judge_veto"]
        a = {"too_long": too_long,
             "over_scorer_max": [{"task_id": r["task_id"], "gwaya_status": r["gwaya_status"], "handled": r["handled"],
                                  "n_tokens": r.get("n_tokens"), "reason": r.get("reason"), "hidden": r["hidden"]}
                                 for r in rr if r.get("ok") is False],
             "length_cap_vetoes": {"in_run": sum(r["handled"] == "judge_veto" for r in rr), "scored_here": len(capped),
                                   "kept_on_score": sum(x["kept_on_score"] for x in capped),
                                   "kept_correct": sum(x["kept_on_score"] and x["hidden"] for x in capped),
                                   "kept_wrong": sum(x["kept_on_score"] and not x["hidden"] for x in capped),
                                   "vetoed_on_score_correct": sum(not x["kept_on_score"] and x["hidden"] for x in capped),
                                   "vetoed_on_score_wrong": sum(not x["kept_on_score"] and not x["hidden"] for x in capped)}}
        # (b) does the score separate correct from wrong, among AUDITED and among VERIFIED candidates?
        statuses = ["AUDITED", "VERIFIED"] + sorted({r["gwaya_status"] for r in rr} - {"AUDITED", "VERIFIED"})
        b = {s: _status_group([r for r in rr if r["gwaya_status"] == s], tags, tag) for s in statuses}
        # (c) what-if policies next to the real run
        real = meta["real"]
        c = {"threshold_tag": tag, "threshold": thr, "n_requests": n_req,
             "policies": {"real_run": {"rule": f"as scored: VERIFIED and judge score >= threshold, serve cap {lo}",
                                       **policy_row(real["junior"], real["correct"], n_req)}, **_what_if(rr, thr, n_req)},
             "other_threshold_tags": {t: {"threshold": v, "policies": _what_if(rr, v, n_req)} for t, v in sorted(tags.items()) if t != tag}}
        # does the replay reproduce what the run did with the candidates its judge saw?
        ver = [r for r in rr if r["gwaya_status"] == "VERIFIED"]
        vetoes = [r for r in ver if r["handled"] == "judge_veto"]
        n_tok = [int(r["n_tokens"]) for r in rr if r.get("n_tokens") is not None]
        secs = [float(r["s"]) for r in scored if r.get("s") is not None]
        out["by_run"][run] = {
            "domain": meta["domain"], "n_candidates": len(rr), "n_scored": len(scored),
            "n_refused_over_scorer_max": sum(r.get("ok") is False for r in rr), "n_missing": sum(r.get("ok") is None for r in rr),
            "tokens": {"max": max(n_tok) if n_tok else None, "n_over_512": sum(x > lo for x in n_tok), "n_over_1024": sum(x > hi for x in n_tok)},
            "latency_s": {"mean": sum(secs) / len(secs) if secs else None, "max": max(secs) if secs else None},
            "a_too_long": a, "b_by_gwaya_status": b, "c_what_if": c,
            "consistency": {
                "junior_answers_in_run": sum(r["handled"] == "junior" for r in ver),
                "junior_answers_not_reproduced": [r["task_id"] for r in ver if r["handled"] == "junior"
                                                  and not (kept(r, thr) and int(r["n_tokens"]) <= lo)],
                "vetoes_in_run": len(vetoes),
                "vetoes_not_reproduced": [r["task_id"] for r in vetoes if kept(r, thr) and int(r["n_tokens"]) <= lo],
                "veto_token_counts_differ": [r["task_id"] for r in vetoes if r.get("real_refusal_n_tokens") is not None
                                             and r.get("n_tokens") != r["real_refusal_n_tokens"]]}}
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        if r.get("ok"):
            groups.setdefault((r["domain"], r["prompt_sha256"], r["code_sha256"]), []).append(float(r["score"]))
    dup = [g for g in groups.values() if len(g) > 1]
    out["determinism"] = {"identical_inputs_scored_more_than_once": len(dup),
                          "max_abs_score_difference": max((max(g) - min(g) for g in dup), default=None)}
    return out


def _f(x: Any, nd: int = 3) -> str:
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _ci(w: Sequence[float] | None) -> str:
    return "–" if not w else f"{100 * w[0]:.1f}–{100 * w[1]:.1f} %"


def render_markdown(an: Mapping[str, Any]) -> str:
    """The analysis as tables. Reported only."""
    out = ["# Judge replay (Diagnostic D2): reported only, no verdict", ""] + [f"* {n}" for n in an["notes"]] + [""]
    for run, r in an["by_run"].items():
        c = r["c_what_if"]
        out += [f"## {run} ({r['domain']}; run threshold {c['threshold_tag']} = {_f(c['threshold'])})", "",
                f"{r['n_candidates']} candidates, {r['n_scored']} scored, {r['n_refused_over_scorer_max']} over 1024 tokens (refused), "
                f"{r['n_missing']} missing. Tokens: max {_f(r['tokens']['max'])}, {r['tokens']['n_over_512']} over 512.", "",
                "### (a) Candidates of 513–1024 tokens", "", "| request | GWAYA | real run | tokens | score | kept on score | hidden |",
                "|---|---|---|---|---|---|---|"]
        out += [f"| `{x['task_id']}` | {x['gwaya_status']} | {x['handled']} | {x['n_tokens']} | {_f(x['score'])} | "
                f"{'kept' if x['kept_on_score'] else 'vetoed'} | {'correct' if x['hidden'] else 'wrong'} |" for x in r["a_too_long"]["too_long"]]
        v = r["a_too_long"]["length_cap_vetoes"]
        out += ["", f"Length-cap vetoes of the run: {v['in_run']}; scored here {v['scored_here']}; kept on score {v['kept_on_score']} "
                    f"({v['kept_correct']} correct, {v['kept_wrong']} wrong).", "",
                "### (b) Judge score against the hidden verdict, by GWAYA status", "",
                "| GWAYA | correct | wrong | not scored | AUROC | note | kept at each threshold (correct / wrong) |", "|---|---|---|---|---|---|---|"]
        for s, g in r["b_by_gwaya_status"].items():
            ks = "; ".join(f"{t}{'*' if k['run_tag'] else ''}: {k['correct_kept']} / {k['wrong_kept']}" for t, k in g["kept_by_threshold_tag"].items())
            out.append(f"| {s} | {g['n_correct']} | {g['n_wrong']} | {g['n_not_scored']} | {_f(g['auroc'])} | {g['auroc_note'] or ''} | {ks} |")
        out += ["", "`*` = the threshold the run used.", "", f"### (c) What-if, run threshold, {c['n_requests']} requests", "",
                "| policy | junior answers | correct | wrong | wrong rate | Wilson 95 % |", "|---|---|---|---|---|---|"]
        for name, p in c["policies"].items():
            rate = "–" if p["wrong_rate"] is None else f"{100 * p['wrong_rate']:.1f} %"
            out.append(f"| {name} | {p['junior']} | {p['correct']} | {p['wrong']} | {rate} | {_ci(p['wrong_wilson95'])} |")
        out += [""] + [f"* `{name}`: {p['rule']}" for name, p in c["policies"].items()] + [""]
        k = r["consistency"]
        out += [f"Replay against the run: {k['junior_answers_in_run']} junior answers, not reproduced {k['junior_answers_not_reproduced']}; "
                f"{k['vetoes_in_run']} vetoes, not reproduced {k['vetoes_not_reproduced']}, token counts differing {k['veto_token_counts_differ']}.", ""]
    d = an["determinism"]
    out.append(f"Identical inputs scored more than once: {d['identical_inputs_scored_more_than_once']}; "
               f"largest score difference {_f(d['max_abs_score_difference'], 6)}.")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------- receipt


def merged_rows(candidates: Sequence[Mapping[str, Any]], ckpt: Checkpoint) -> list[dict]:
    rows = []
    for c in candidates:
        s = ckpt.scores.get(c["key"]) or {}
        if s and (s.get("prompt_sha256"), s.get("code_sha256")) != (c["prompt_sha256"], c["code_sha256"]):
            raise Refused(f"{c['key']}: the checkpoint line was scored on other inputs")
        rows.append({**public(c), "ok": s.get("ok"), "score": s.get("score"), "n_tokens": s.get("n_tokens"), "s": s.get("s"),
                     "reason": s.get("reason"), "free_mib_after": s.get("free_mib_after")})
    return rows


def vram_summary(ckpt: Checkpoint) -> dict:
    """Free VRAM over all attempts: before / after the load, minimum during the probes and during scoring, after unload."""
    loads = [a for a in ckpt.attempts if a.get("free_after_load_mib") is not None]
    by_phase: dict[str, int] = {}
    for a in ckpt.attempts:
        for ph, v in (a.get("min_free_by_phase_mib") or {}).items():
            if v is not None:
                by_phase[ph] = min(v, by_phase.get(ph, v))

    def low(prefix: str) -> int | None:
        vals = [v for ph, v in by_phase.items() if ph.startswith(prefix)]
        return min(vals) if vals else None

    overall = min(by_phase.values()) if by_phase else None
    before = loads[-1]["free_before_load_mib"] if loads else None
    return {"floor_mib": FLOOR_MIB, "admission_mib": ADMISSION_MIB, "probe_headroom_mib": PROBE_HEADROOM_MIB, "guard_mib": GUARD_MIB,
            "free_before_load_mib": before, "free_after_load_mib": loads[-1]["free_after_load_mib"] if loads else None,
            "min_free_probe_mib": low("probe:"), "min_free_scoring_mib": low("score:"), "min_free_overall_mib": overall,
            "judge_peak_mib": (before - overall) if before is not None and overall is not None else None,
            "free_after_unload_mib": ((ckpt.attempts[-1].get("after_unload") or {}).get("free_mib") if ckpt.attempts else None),
            "min_free_by_phase_mib": by_phase,
            "floor_breach": next((a["floor_breach"] for a in ckpt.attempts if a.get("floor_breach")), None)}


def receipt_body(status: str, why: str | None, candidates: Sequence[Mapping[str, Any]], ckpt: Checkpoint,
                 runs: Mapping[str, Any], thresholds: Mapping[str, Any], adapters: Mapping[str, Any],
                 inner_val: Mapping[str, Any], sources: Mapping[str, str]) -> dict:
    rows = merged_rows(candidates, ckpt)
    return {"schema": SCHEMA, "status": status, "why": why, "reported_only": True, "preregistration": PREREG,
            "started_utc": ckpt.attempts[0]["started_utc"] if ckpt.attempts else None, "finished_utc": iso(),
            "requests_sha256": ft.REQUESTS_SHA256, "sources": dict(sources), "measure_receipt_sha256": MEASURE_RECEIPT_SHA256,
            "adapters": dict(adapters),
            "scorer": {"fn": "heldout_adapter_gate.completion_mean_logp", "base_model": jb.JUDGE_BASE_MODEL,
                       "max_len": jb.SCORER_MAX_LEN, "refuse_truncation": True, "serve_cap": None},
            "thresholds": dict(thresholds), "inner_val_tokens": dict(inner_val), "runs": dict(runs),
            "attempts": ckpt.attempts, "probes": ckpt.probes, "vram": vram_summary(ckpt),
            "checkpoint": {"path": str(ckpt.path), "sha256": sha256_file(ckpt.path) if ckpt.path.exists() else None},
            "candidates": rows, "analysis": analyze(rows, thresholds, runs)}


def write_sealed(path: Path, payload: Mapping[str, Any]) -> dict:
    sealed = ft.seal(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:  # never overwrite a receipt
        fh.write(json.dumps(sealed, indent=1, sort_keys=True) + "\n")
    return sealed


# ------------------------------------------------------------------------------------------- CLI


def dry_run(a: argparse.Namespace, recs: Mapping[str, Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]]) -> dict:
    """Candidates and token-free checks. No GPU, no lease, no Ollama call, no tokenizer."""
    out: dict[str, Any] = {"dry_run": True, "reported_only": True, "preregistration": PREREG, "requests_sha256": ft.REQUESTS_SHA256}
    out["sources"] = {s.run: {"path": str(source_path(s, a.source_dir)), "file_sha256": s.file_sha256,
                              "receipt_sha256": s.receipt_sha256, "pinned": True} for s in SOURCES}
    if E2E_DIR.is_dir():  # read only: the originals are the same bytes as the committed copies
        out["originals_match"] = {s.run: (E2E_DIR / s.original).is_file() and sha256_file(E2E_DIR / s.original) == s.file_sha256
                                  for s in SOURCES}
    counts: dict[str, Any] = {}
    for s in SOURCES:
        rr = [c for c in candidates if c["run"] == s.run]
        by = {}
        for st in sorted({c["gwaya_status"] for c in rr}):
            g = [c for c in rr if c["gwaya_status"] == st]
            by[st] = {"n": len(g), "hidden_correct": sum(c["hidden"] for c in g), "hidden_wrong": sum(not c["hidden"] for c in g)}
        counts[s.run] = {"candidates": len(rr), "by_gwaya_status": by,
                         "by_handled": {h: sum(c["handled"] == h for c in rr) for h in ("junior", "judge_veto", "gwaya_rejected")},
                         "real_length_refusals_matched": sum(c["real_refusal_n_tokens"] is not None for c in rr),
                         "d1": d1_split(recs[s.run])}
    out["counts"] = counts
    out["n_candidates"] = len(candidates)
    seen: dict[tuple, int] = {}
    for c in candidates:
        k = (c["domain"], c["prompt_sha256"], c["code_sha256"])
        seen[k] = seen.get(k, 0) + 1
    out["identical_inputs_in_two_runs"] = sum(v > 1 for v in seen.values())
    ok = True
    thresholds = None
    try:
        thresholds = load_thresholds(a.calibration_dir)
        out["thresholds"] = {d: {t: v["threshold"] for t, v in tags.items()} for d, tags in thresholds.items()}
        out["inner_val_tokens"] = inner_val_tokens(a.calibration_dir)
    except Refused as exc:
        ok, out["thresholds_error"] = False, str(exc)
    try:
        out["runs"] = {s.run: {k: v for k, v in run_meta(s, recs[s.run], thresholds).items() if k not in ("d1",)} for s in SOURCES}
    except Refused as exc:
        ok, out["runs_error"] = False, str(exc)
    try:
        out["adapters"] = load_adapters(a.measure_receipt)
    except Refused as exc:
        ok, out["adapters_error"] = False, str(exc)
    out["judge_python"] = {"path": str(jb.JUDGE_PYTHON), "exists": jb.JUDGE_PYTHON.exists()}
    out["judge_worker"] = {"path": str(jb.JUDGE_WORKER), "exists": jb.JUDGE_WORKER.exists()}
    out["hf_cache_base_model"] = HF_CACHE.is_dir()
    if a.receipt:
        ck = a.checkpoint or checkpoint_path(a.receipt)
        out["receipt"] = {"path": str(a.receipt), "exists": a.receipt.exists(), "checkpoint": str(ck), "checkpoint_exists": ck.exists()}
        ok = ok and not a.receipt.exists()
    out["admission"] = {"need_mib": ADMISSION_MIB, "floor_mib": FLOOR_MIB,
                        "probe_headroom_mib": PROBE_HEADROOM_MIB, "guard_mib": GUARD_MIB, "min_ram_gb": MIN_RAM_AVAILABLE_GB}
    out["plan"] = ["both T4 leases; refuse (exit 75) on a foreign Ollama model, free VRAM under need + floor, RAM under 10 GB",
                   "judge load (NF4 base + quantum and bio adapters), free VRAM before / after",
                   f"one synthetic probe of {PROBE_MIN_TOKENS}-{PROBE_MAX_TOKENS} tokens per adapter (scored: at most {PROBE_MAX_TOKENS})",
                   f"{len(candidates)} candidates scored with serve_cap=False, each appended to the checkpoint",
                   "unload, leases released (finally); sealed receipt with the three analyses (reported only)"]
    out["ready"] = bool(ok and out["judge_python"]["exists"] and out["judge_worker"]["exists"] and out["hf_cache_base_model"])
    out["candidates"] = [{**public(c), "judge_prompt_chars": len(c["judge_prompt"]), "code_chars": len(c["code"])} for c in candidates]
    return out


def checkpoint_path(receipt: Path) -> Path:
    return receipt.with_name(receipt.stem + ".scores.jsonl")


def analyze_receipt(path: Path) -> dict:
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
    if rec.get("schema") != SCHEMA or ft.seal(rec)["receipt_sha256"] != rec.get("receipt_sha256"):
        raise Refused(f"{path} is not a sealed judge-replay receipt")
    an = analyze(rec["candidates"], rec["thresholds"], rec["runs"])
    an["receipt"] = {"path": str(path), "receipt_sha256": rec["receipt_sha256"], "status": rec["status"]}
    if rec["status"] != "COMPLETE":
        an["notes"].append(f"The receipt is {rec['status']} ({rec.get('why')}): the tables cover the scored candidates only.")
    return an


def real_run(a: argparse.Namespace, recs: Mapping[str, Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]]) -> int:
    if not (a.owner_t4_go and a.hard_stop_utc and a.receipt):
        raise Refused("a real run needs --owner-t4-go, --hard-stop-utc and --receipt")
    if a.receipt.exists():
        raise Refused(f"the receipt {a.receipt} exists; a sealed receipt is never overwritten")
    hard_stop = parse_utc(a.hard_stop_utc)
    if hard_stop <= now():
        raise Refused("the hard stop is in the past")
    thresholds = load_thresholds(a.calibration_dir)
    runs = {s.run: run_meta(s, recs[s.run], thresholds) for s in SOURCES}
    adapters = load_adapters(a.measure_receipt)
    ckpt = Checkpoint(a.checkpoint or checkpoint_path(a.receipt), checkpoint_header(candidates, adapters))
    merged_rows(candidates, ckpt)  # refuses a checkpoint line scored on other inputs, before any GPU step
    sources = {s.run: {"path": str(source_path(s, a.source_dir)), "file_sha256": s.file_sha256, "receipt_sha256": s.receipt_sha256}
               for s in SOURCES}
    status, why = "COMPLETE", None
    replay = Replay(candidates, ckpt, hard_stop, ollama=jb.OllamaHTTP(),
                    leases=jb.SharedLeases(purpose="junior judge replay (diagnostic)",
                                           ttl_s=int((hard_stop - now()).total_seconds()) + 600),
                    judge_factory=lambda: jb.JudgeProcess({d: v["adapter_dir"] for d, v in adapters.items()},
                                                          load_timeout_s=min(900.0, max(60.0, (hard_stop - now()).total_seconds()))),
                    log=lambda s: print(s, flush=True))
    if replay.pending():  # every candidate already in the checkpoint: seal from it, no GPU step
        try:
            att = replay.run()
        except NotStarted as exc:
            print(f"NOT STARTED (retry later): {exc}", flush=True)
            return 75
        status, why = att["status"], att["why"]
        if status == "INTERRUPTED":
            print(f"INTERRUPTED: {why}; {len(ckpt.scores)} of {len(candidates)} candidates in {ckpt.path}; "
                  "no receipt written, the same command resumes", flush=True)
            return 3
    sealed = write_sealed(a.receipt, receipt_body(status, why, candidates, ckpt, runs, thresholds, adapters,
                                                  inner_val_tokens(a.calibration_dir), sources))
    print(json.dumps({"status": status, "why": why, "n_scored": sum(bool(r["ok"]) for r in sealed["candidates"]),
                      "n_candidates": len(candidates), "vram": {k: v for k, v in sealed["vram"].items() if k != "min_free_by_phase_mib"},
                      "receipt_sha256": sealed["receipt_sha256"]}, indent=1))
    return 0 if status == "COMPLETE" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="list the candidates and run the token-free checks (CPU only)")
    ap.add_argument("--analyze", type=Path, metavar="RECEIPT", help="print the three analyses of a sealed replay receipt (CPU only)")
    ap.add_argument("--markdown", action="store_true", help="with --analyze: tables instead of JSON")
    ap.add_argument("--source-dir", type=Path, default=None,
                    help=f"read the three first-test receipts from this directory under their original names (e.g. {E2E_DIR}); "
                         "default: the byte-identical copies committed under artifacts/experiments")
    ap.add_argument("--calibration-dir", type=Path, default=MEASURE_DIR)
    ap.add_argument("--measure-receipt", type=Path, default=MEASURE_DIR / "junior_t4_measure_receipt.json")
    ap.add_argument("--owner-t4-go", action="store_true", help="owner go for the GPU phase (required for a real run)")
    ap.add_argument("--hard-stop-utc", help="e.g. 2026-12-24T18:00:00+00:00 (required for a real run)")
    ap.add_argument("--receipt", type=Path, help="new path of the sealed receipt (required for a real run)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="scores .jsonl (default: next to the receipt, <stem>.scores.jsonl)")
    a = ap.parse_args(argv)
    try:
        if a.analyze:
            an = analyze_receipt(a.analyze)
            print(render_markdown(an) if a.markdown else json.dumps(an, indent=1, sort_keys=True))
            return 0
        tasks = load_requests()["tasks"]
        recs = {s.run: load_source(s, source_path(s, a.source_dir)) for s in SOURCES}
        candidates = build_candidates(recs, tasks)
        if a.dry_run:
            rep = dry_run(a, recs, candidates)
            print(json.dumps(rep, indent=1, sort_keys=True))
            return 0 if rep["ready"] else 3
        return real_run(a, recs, candidates)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
