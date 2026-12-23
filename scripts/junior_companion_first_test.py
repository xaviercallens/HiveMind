#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Junior companion, first test on NEW quantum and bio requests (pre-registration:
``docs/E_JUNIOR_COMPANION_FIRST_TEST_PREREGISTRATION.md``). Scored once.

Runs :class:`JuniorCompanionT4` (generator qwen3.5:9b, GWAYA-Lite + judge A, DPO v4 judges per domain, frontier stub)
on the frozen request set, in batches of 20, and scores every outcome against the hidden asserts.

    python scripts/junior_companion_first_test.py --dry-run          # CPU, fake backend, exercises the pipeline
    python scripts/junior_companion_first_test.py --owner-t4-go --hard-stop-utc ... --calibration-dir DIR --receipt OUT

A real run refuses unless: the request file has its frozen sha256, both calibration receipts exist, are sealed, are
``inner_val`` and name the registered adapters, and the T4 measurement receipt is COMPLETE.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa import junior_companion_backends as jb  # noqa: E402
from hivemind.jepa.junior_companion_t4 import JudgeCalibration, JuniorCompanionT4  # noqa: E402

UTC = timezone.utc  # noqa: UP017
SCHEMA = "hivemind.junior_companion.first_test/1"
REQUESTS = ROOT / "artifacts/experiments/E_JUNIOR_FIRST_TEST_REQUESTS_2026-12-23.json"
REQUESTS_SHA256 = "628ed626e9c7b317e3604fa0b57a53e899cc48f6bef02bf55e5b9c331998fb8c"  # frozen 23 Dec (prereg section 9)
BATCH = 20
#: decision rule (pre-registered): PASS iff JACS >= 0.20 and junior false-accept <= 0.10, with >= 10 junior answers;
#: fewer junior answers -> INCONCLUSIVE. Wilson 95 % bounds are reported, never gate.
JACS_MIN, FALSE_ACCEPT_MAX, MIN_JUNIOR = 0.20, 0.10, 10


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if not n:
        return None
    ph, z2 = k / n, z * z
    mid, half = ph + z2 / (2 * n), z * math.sqrt(ph * (1 - ph) / n + z2 / (4 * n * n))
    return [(mid - half) / (1 + z2 / n), (mid + half) / (1 + z2 / n)]


def seal(payload: Mapping[str, Any]) -> dict:
    out = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def load_requests(path: Path = REQUESTS, want: str = REQUESTS_SHA256) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise SystemExit(f"{path} does not have its frozen sha256 {want}")
    return json.loads(raw)


def load_calibration(path: Path) -> JudgeCalibration | None:
    rec = json.loads(path.read_text())
    if seal(rec)["receipt_sha256"] != rec["receipt_sha256"] or rec.get("source") != "inner_val":
        raise SystemExit(f"{path}: not a sealed inner_val calibration receipt")
    return JudgeCalibration(**rec["calibration"]) if rec.get("status") == "CALIBRATED" else None


def score(outcomes: Sequence[Any], tasks: Sequence[Mapping[str, Any]], hidden: Mapping[str, bool | None],
          wall: Mapping[str, float]) -> dict:
    by_id = {t["task_id"]: t for t in tasks}

    done = {o.task_id for o in outcomes}

    def block(ids: list[str]) -> dict:
        ids = [i for i in ids if i in done]
        n = len(ids)
        oc = [o for o in outcomes if o.task_id in ids]
        junior = [o for o in oc if o.handled_by == "junior"]
        correct = [o for o in junior if hidden.get(o.task_id) is True]
        wrong = [o for o in junior if hidden.get(o.task_id) is not True]
        verified_any = [i for i in ids if hidden.get(i) is not None and any(v == "VERIFIED" for v in
                                                                            next(o for o in oc if o.task_id == i).gwaya)]
        gw_alone_false = sum(1 for i in verified_any if hidden.get(i) is not True)
        lat = sorted(wall.get(i, 0.0) for i in ids)
        reasons: dict[str, int] = {}
        for o in oc:
            reasons[o.reason] = reasons.get(o.reason, 0) + 1
        return {"n": n, "junior": len(junior), "junior_correct": len(correct), "junior_wrong": len(wrong),
                "jacs": len(correct) / n if n else None, "jacs_wilson95": wilson(len(correct), n),
                "false_accept_rate": len(wrong) / len(junior) if junior else None,
                "false_accept_wilson95": wilson(len(wrong), len(junior)),
                "escalated_share": (n - len(junior)) / n if n else None,
                "control_gwaya_alone": {"verified": len(verified_any), "false": gw_alone_false,
                                        "jacs": (len(verified_any) - gw_alone_false) / n if n else None},
                "latency_s": {"mean": sum(lat) / n if n else None, "median": lat[n // 2] if n else None,
                              "max": lat[-1] if n else None},
                "reasons": reasons}

    out = {"all": block(list(by_id))}
    for dom in sorted({t["domain"] for t in tasks}):
        out[dom] = block([i for i, t in by_id.items() if t["domain"] == dom])
    a = out["all"]
    if a["junior"] < MIN_JUNIOR:
        out["decision"] = "INCONCLUSIVE"
    else:
        out["decision"] = "PASS" if (a["jacs"] >= JACS_MIN and a["false_accept_rate"] <= FALSE_ACCEPT_MAX) else "FAIL"
    out["rule"] = f"PASS iff JACS >= {JACS_MIN} and false-accept <= {FALSE_ACCEPT_MAX} with >= {MIN_JUNIOR} junior answers"
    return out


class TimedBackend:
    """Wraps a backend to time each task's generation + verification (wall clock)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.wall = inner, {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def generate(self, model: str, task: Mapping[str, Any]) -> list[str]:
        t0 = time.monotonic()
        try:
            return self.inner.generate(model, task)
        finally:
            self.wall[task["task_id"]] = self.wall.get(task["task_id"], 0.0) + time.monotonic() - t0


def run(tasks: list[dict], backend: Any, calibrations: Mapping[str, JudgeCalibration | None],
        hidden_fn: Any, batch: int = BATCH, hard_stop: datetime | None = None) -> dict:
    tb = TimedBackend(backend)
    outcomes, batches = [], []
    for k in range(0, len(tasks), batch):
        if hard_stop is not None and datetime.now(UTC) >= hard_stop:
            batches.append({"first": k, "stopped": "hard stop reached; no further batch started"})
            break
        t0 = time.monotonic()
        jc = JuniorCompanionT4(tb, calibrations=dict(calibrations))
        res = jc.run_batch(tasks[k:k + batch])
        outcomes += res["outcomes"]
        batches.append({"first": k, "n": res["n_tasks"], "gpu_error": res["gpu_error"], "judge_error": res["judge_error"],
                        "min_free_mib_seen": res["min_free_mib_seen"], "wall_s": round(time.monotonic() - t0, 1)})
        infra = res["gpu_error"] or res["judge_error"]
        # amortise the batch's judge phase and loads over its tasks
        gen = sum(tb.wall.get(t["task_id"], 0.0) for t in tasks[k:k + batch])
        extra = max(0.0, batches[-1]["wall_s"] - gen) / max(1, res["n_tasks"])
        for t in tasks[k:k + batch]:
            tb.wall[t["task_id"]] = tb.wall.get(t["task_id"], 0.0) + extra
        if infra:  # lease / floor / Ollama / judge failure: the batch escalated for infrastructure reasons
            batches.append({"first": k + batch, "stopped": f"infrastructure error in batch {k // batch}: {infra}"})
            break
    hidden = {t["task_id"]: hidden_fn(t["task_id"]) for t in tasks}
    metrics = score(outcomes, tasks, hidden, tb.wall)
    infra_errors = [b for b in batches if b.get("gpu_error") or b.get("judge_error")]
    if len(outcomes) != len(tasks) or infra_errors:
        metrics["decision"] = "ABORTED"  # incomplete or infrastructure-escalated: metrics are report-only
        metrics["report_only"] = True
    return {"complete": len(outcomes) == len(tasks), "batches": batches, "metrics": metrics,
            "outcomes": [{"task_id": o.task_id, "domain": next(t["domain"] for t in tasks if t["task_id"] == o.task_id),
                          "handled_by": o.handled_by, "reason": o.reason, "judge": o.judge, "gwaya": o.gwaya,
                          "hidden_correct": hidden[o.task_id], "wall_s": round(tb.wall.get(o.task_id, 0.0), 2)} for o in outcomes]}


class DryBackend:
    """CPU fake: 'generates' the reference for even tasks and the near-miss for odd ones; GWAYA = visible-assert check."""

    def __init__(self, tasks: list[dict]) -> None:
        self.tasks = {t["task_id"]: t for t in tasks}
        self.domains = {t["prompt"]: t["domain"] for t in tasks}
        self.res: list[str] = []
        self.hid: dict[str, bool] = {}
        self.frontier = jb.FrontierStub()

    @staticmethod
    def _passes(code: str, tests: Sequence[str]) -> bool:
        ns: dict[str, Any] = {}
        try:
            exec(code, ns)  # noqa: S102  dry run on our own frozen reference / near-miss code only
            for t in tests:
                exec(t, ns)  # noqa: S102
            return True
        except Exception:  # noqa: BLE001
            return False

    def free_mib(self): return 14_912 - 6_293 * bool(self.res)
    def lease_acquire(self, h): return True
    def lease_release(self): pass
    def ollama_resident(self): return list(self.res)
    def ollama_load(self, m): self.res.append(m)
    def ollama_unload(self, m): self.res.remove(m)
    def judge_load(self): pass
    def judge_unload(self): pass
    def judge_score(self, p, c, domain=None): return 0.0
    def route(self, p): return self.domains.get(p, "")
    def frontier_solve(self, t, r): return self.frontier.solve(t, r)

    def generate(self, m, task):
        t = self.tasks[task["task_id"]]
        code = t["reference_code"] if int(hashlib.sha256(t["task_id"].encode()).hexdigest(), 16) % 2 == 0 else t["wrong_code"]
        self.hid[t["task_id"]] = self._passes(code, t["hidden_asserts"])
        return [code]

    def gwaya_verify(self, task, code):
        return "VERIFIED" if self._passes(code, [self.tasks[task["task_id"]]["visible_assert"]]) else "FAILED"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--requests", type=Path, default=REQUESTS)
    ap.add_argument("--calibration-dir", type=Path)
    ap.add_argument("--calibration-tag", default="p060", help="owner decision 2026-12-23: precision 0.60 per domain; '' = original 0.90 receipts")
    ap.add_argument("--measure-receipt", type=Path)
    ap.add_argument("--owner-t4-go", action="store_true")
    ap.add_argument("--hard-stop-utc")
    ap.add_argument("--receipt", type=Path)
    ap.add_argument("--domain", choices=("quantum", "bio"), default=None, help="owner decision 2026-12-23: run each domain separately")
    a = ap.parse_args(argv)
    req = load_requests(a.requests)
    tasks = req["tasks"]
    if a.domain:
        tasks = [t for t in tasks if t["domain"] == a.domain]
    if a.dry_run:
        be = DryBackend(tasks)
        cal = JudgeCalibration(threshold=-1.0, target_precision=0.9, achieved_precision=0.9, n_items=0, n_clusters=0,
                               n_accepted=0, items_sha256="dry")
        out = run(tasks, be, {"quantum": cal, "bio": None}, lambda i: be.hid.get(i))
        print(json.dumps({"dry_run": True, "metrics": out["metrics"], "batches": out["batches"]}, indent=1, default=str))
        return 0
    if not (a.owner_t4_go and a.hard_stop_utc and a.calibration_dir and a.measure_receipt and a.receipt):
        print("REFUSED: a real run needs --owner-t4-go, --hard-stop-utc, --calibration-dir, --measure-receipt, --receipt",
              file=sys.stderr)
        return 2
    meas = json.loads(a.measure_receipt.read_text())
    if seal(meas)["receipt_sha256"] != meas["receipt_sha256"] or meas.get("status") != "COMPLETE":
        print("REFUSED: the T4 measurement receipt is not a sealed COMPLETE receipt", file=sys.stderr)
        return 2
    if a.receipt.exists():
        print("REFUSED: the first test is scored once; receipt exists", file=sys.stderr)
        return 2
    sfx = f"_{a.calibration_tag}" if a.calibration_tag else ""
    cals = {d: load_calibration(a.calibration_dir / f"junior_judge_calibration_{d}{sfx}.json") for d in ("quantum", "bio")}
    adapters = {d: meas["judges"][d]["adapter_dir"] for d in ("quantum", "bio")}
    ollama = jb.OllamaHTTP()
    gw = jb.GwayaRunner(ollama=ollama)
    hard_stop = datetime.fromisoformat(a.hard_stop_utc.replace("Z", "+00:00"))
    backend = jb.RealBackend(ollama=ollama, leases=jb.SharedLeases(purpose="junior companion first test",
                                                                   ttl_s=int((hard_stop - datetime.now(UTC)).total_seconds()) + 600),
                             gwaya=gw, judge=jb.JudgeProcess(adapters), frontier=jb.FrontierStub(),
                             domains={t["prompt"]: t["domain"] for t in tasks},
                             judge_prompts={t["prompt"]: jb.judge_prompt(t["prompt"], t["reference_code"], t["entry_point"])
                                            for t in tasks})
    started = datetime.now(UTC)
    out = run(tasks, backend, cals, gw.hidden, hard_stop=hard_stop)
    body = {"schema": SCHEMA, "started_utc": started.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
            "requests_sha256": REQUESTS_SHA256,
            "domain_filter": a.domain,
            "measure_receipt_sha256": meas["receipt_sha256"],
            "calibrations": {d: (c.__dict__ if c else None) for d, c in cals.items()},
            "generator": "qwen3.5:9b", "frontier": "stub (records only, no call)", "router_report": jb.router_domains([t["prompt"] for t in tasks]),
            "judge_refusals": backend.judge_refusals, "gwaya_rows": gw.rows, **out}
    sealed = seal(body)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    with a.receipt.open("x") as fh:
        fh.write(json.dumps(sealed, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"decision": out["metrics"]["decision"], "receipt_sha256": sealed["receipt_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
