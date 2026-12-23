#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""T4 measurement for the junior companion (owner go 23 Dec 2026: "lance la préparation et la mesure après 16:11").

Plan section 9 items 1-5, all under both T4 leases, free VRAM >= 4,300 MiB (polled 4x/s; a breach kills the judge
process / unloads our Ollama model at once), never evicting a model this run did not load, hard stop.

  (a+d) judge: one process (NF4 Qwen2.5-Coder-7B-Instruct + quantum seed-3 and bio seed-1 DPO v4 adapters): load time,
        peak / steady free VRAM, synthetic ~512- and ~1024-token probes, per-candidate latency, and the inner-val
        calibration of both judges (threshold at target precision 0.90, inner-val only), sealed receipts;
  (b)   qwen3.5:9b (think false, num_gpu 999, ctx 4096): load and decode speed, min free VRAM;
  (c)   three swap cycles generator <-> judge; after each unload free VRAM must come back to >= 14,000 MiB.

    python scripts/junior_companion_t4_measure.py --dry-run --out-dir /tmp/x
    python scripts/junior_companion_t4_measure.py --owner-t4-go --hard-stop-utc 2026-12-23T18:30:00+00:00 --out-dir DIR

The dry run checks every input (registries, adapter hashes, inner-val item hashes, judge venv, HF cache, Ollama tag,
nvidia-smi, leases) and prints the plan; it loads no model and takes no lease.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa import junior_companion_backends as jb  # noqa: E402
from hivemind.jepa.junior_companion_t4 import FLOOR_MIB, FOOTPRINTS, calibrate_threshold  # noqa: E402

UTC = timezone.utc  # noqa: UP017  py3.10 venv
SCHEMA = "hivemind.junior_companion_t4.measure/1"
CAL_SCHEMA = "hivemind.junior_companion_t4.judge_calibration/1"
DPO_V4 = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/dpo_v4_20261223")
REGISTRIES = {
    "quantum": ROOT / "artifacts/experiments/E_JEPAX2_DPO_V4_QUANTUM_ADAPTER_REGISTRY_2026-12-23.json",
    "bio": ROOT / "artifacts/experiments/E_JEPAX2_DPO_V4_BIO_ADAPTER_REGISTRY_2026-12-23.json",
}
FINAL_SHA = {"quantum": "993cebdf2379ee80192d258e771dc9fae57b4eea97f9959ab7b8c41f2b56a768",
             "bio": "79aece5e8149eef90fda43125b4895a7b3bd571bc49a877c95d9ea4218440bf5"}
GENERATOR = "qwen3.5:9b"
GEN_NUM_GPU, GEN_CTX = 999, 4096
JUDGE_KEY = "judge:jepax2-dpo-v4-quantum+bio"
TARGET_PRECISION = 0.90
#: a domain's judge stays uncalibrated if the served adapter does not reproduce its receipt's inner-val AUROC
AUROC_REPRO_TOL = 0.02
SWAP_CYCLES = 3
SWAP_FREE_BACK_MIB = 14_000
FREE_BACK_WAIT_S = 120.0
MIN_FREE_START_MIB = 14_000
MIN_RAM_AVAILABLE_GB = 10.0
RAM_WAIT_S = 1800.0
PROBE_TOKENS = (512, 1024)
DECODE_PROMPT = ("Write a Python function `bell_counts(shots)` that returns the ideal measurement counts of the Bell state "
                 "(|00> + |11>)/sqrt(2) for an even number of shots, as a dict {'00': n, '11': n}. Explain briefly.")
HF_CACHE = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct"


class Abort(RuntimeError):
    pass


class NotStarted(Abort):
    """Nothing was loaded (lease refused, foreign model or too little free VRAM at start): no receipt, exit 75, retry."""


def now() -> datetime:
    return datetime.now(UTC)


def iso(t: datetime | None = None) -> str:
    return (t or now()).strftime("%Y-%m-%dT%H:%M:%S+00:00")  # "+00:00", never "Z" (py3.10 fromisoformat)


def seal(payload: Mapping[str, Any]) -> dict:
    out = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def write_sealed(path: Path, payload: Mapping[str, Any]) -> dict:
    sealed = seal(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:  # never overwrite a receipt
        fh.write(json.dumps(sealed, indent=1, sort_keys=True) + "\n")
    return sealed


def mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except (OSError, ValueError):
        return None
    return None


# ------------------------------------------------------------------------------------------- inputs


def items_sha256(items: list[dict]) -> str:
    """Same formula as train_jepa_x2_nearmiss_dpo_t4.items_sha256."""
    return hashlib.sha256(json.dumps([[i["cluster"], i["prompt"], i["code"], i["label"]] for i in items]).encode()).hexdigest()


def judge_inputs(domain: str, dpo_dir: Path = DPO_V4, registry: Path | None = None) -> dict:
    """Serving seed by the frozen rule, its registered adapter (hashes re-verified), its inner-val items (hash checked)."""
    from hivemind.jepa.dpo_v4_adapter_registration import choose_serving_seed
    from hivemind.jepa.heldout_adapter_gate import heldout_items, load_promotable_adapter

    run = dpo_dir / domain
    final = json.loads((run / "final.json").read_text())
    if final.get("receipt_sha256") != FINAL_SHA[domain] or final.get("verdict") != "MET":
        raise Abort(f"{domain}: final.json is not the registered MET receipt")
    seed = choose_serving_seed(final)
    sdir = run / seed
    adapters = [p for p in sdir.iterdir() if p.is_dir() and p.name.endswith("_adapter")]
    if len(adapters) != 1:
        raise Abort(f"{domain}/{seed}: expected one adapter directory, found {adapters}")
    entry = load_promotable_adapter(registry or REGISTRIES[domain], adapters[0])
    rows = [json.loads(line) for line in (sdir / "val_pairs.jsonl").read_text().splitlines() if line.strip()]
    items = heldout_items(rows)
    inner = final["inner_val_non_gating"][seed]
    if items_sha256(items) != inner["items_sha256"] or len(items) != inner["n_items"]:
        raise Abort(f"{domain}/{seed}: inner-val items differ from the receipt ({items_sha256(items)[:12]})")
    return {"domain": domain, "seed": seed, "adapter_dir": str(adapters[0]), "adapter_sha256": entry["adapter_sha256"],
            "final_receipt_sha256": final["receipt_sha256"], "receipt_inner_auroc": inner["selected_auroc"],
            "items": items, "items_sha256": inner["items_sha256"]}


def auroc(items: list[dict], scores: list[float]) -> float:
    from hivemind.jepa.honest_auroc import exact_auroc

    return float(exact_auroc([s for s, i in zip(scores, items) if i["label"] == 1],
                             [s for s, i in zip(scores, items) if i["label"] == 0]))


def calibration_payload(inp: Mapping[str, Any], scored: list[dict]) -> dict:
    items = inp["items"]
    ok = [r.get("ok") for r in scored]
    out: dict[str, Any] = {"schema": CAL_SCHEMA, "domain": inp["domain"], "seed": inp["seed"], "adapter_dir": inp["adapter_dir"],
                           "adapter_sha256": inp["adapter_sha256"], "final_receipt_sha256": inp["final_receipt_sha256"],
                           "items_sha256": inp["items_sha256"], "n_items": len(items), "source": "inner_val",
                           "scorer": {"fn": "heldout_adapter_gate.completion_mean_logp", "max_len": jb.SCORER_MAX_LEN,
                                      "refuse_truncation": True, "serve_max_tokens": jb.SERVE_MAX_TOKENS},
                           "target_precision": TARGET_PRECISION, "auroc_repro_tol": AUROC_REPRO_TOL,
                           "item_scores": [{"cluster": i["cluster"], "label": i["label"], "score": r.get("score"),
                                            "n_tokens": r.get("n_tokens"), "ok": r.get("ok")} for i, r in zip(items, scored)],
                           "n_over_serve_cap": sum(1 for r in scored if (r.get("n_tokens") or 0) > jb.SERVE_MAX_TOKENS)}
    if not all(ok):
        out.update(calibration=None, status="UNCALIBRATED", why=f"{ok.count(False)} item(s) not scored")
        return out
    scores = [float(r["score"]) for r in scored]
    rep = auroc(items, scores)
    out["reproduced_auroc"] = rep
    out["receipt_auroc"] = inp["receipt_inner_auroc"]
    if abs(rep - float(inp["receipt_inner_auroc"])) > AUROC_REPRO_TOL:
        out.update(calibration=None, status="UNCALIBRATED", why="served adapter does not reproduce the receipt's inner-val AUROC")
        return out
    cal = calibrate_threshold(scores, [i["label"] for i in items], [i["cluster"] for i in items], source="inner_val",
                              target_precision=TARGET_PRECISION)
    if cal is None:
        out.update(calibration=None, status="UNCALIBRATED", why=f"no threshold reaches precision {TARGET_PRECISION} with the minimum sizes")
    else:
        out.update(calibration=cal.__dict__, status="CALIBRATED")
    return out


# ------------------------------------------------------------------------------------------- run


class Measure:
    def __init__(self, out_dir: Path, hard_stop: datetime, *, ollama: Any, leases: Any, judge_factory: Callable[[], Any],
                 inputs: Mapping[str, dict], free_fn: Callable[[], int | None] = jb.nvidia_free_mib,
                 ram_fn: Callable[[], float | None] = mem_available_gb, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], datetime] = now, watch_period_s: float = 0.25, log: Callable[[str], None] = print) -> None:
        self.out_dir, self.hard_stop = Path(out_dir), hard_stop
        self.ollama, self.leases, self.judge_factory, self.inputs = ollama, leases, judge_factory, inputs
        self.free_fn, self.ram_fn, self.sleep, self.clock, self.log = free_fn, ram_fn, sleep, clock, log
        self.judge: Any = None
        self.gen_loaded = False
        self.watch = jb.VramWatch(FLOOR_MIB, self._breach, period_s=watch_period_s, free_fn=free_fn)
        self.r: dict[str, Any] = {"schema": SCHEMA, "started_utc": iso(clock()), "hard_stop_utc": iso(hard_stop),
                                  "floor_mib": FLOOR_MIB, "generator": GENERATOR, "num_gpu": GEN_NUM_GPU, "num_ctx": GEN_CTX,
                                  "judges": {d: {k: v for k, v in i.items() if k != "items"} for d, i in inputs.items()},
                                  "phases": {}, "events": []}

    # -------------------------------------------------- safety
    def _breach(self, free: int | None) -> None:
        self.r["events"].append({"event": "floor_breach", "free_mib": free, "phase": self.watch.phase, "t": iso(self.clock())})
        if self.judge is not None:
            self.judge.kill()
        if self.gen_loaded:
            try:
                self.ollama.unload(GENERATOR)
            except Exception:  # noqa: BLE001
                pass

    def check(self, where: str) -> None:
        self.watch.sample()  # synchronous reading too, so a breach right after a load is never missed
        if self.watch.breach is not None:
            raise Abort(f"free VRAM below the {FLOOR_MIB} MiB floor ({self.watch.breach}) before {where}")
        if self.clock() >= self.hard_stop:
            raise Abort(f"hard stop reached before {where}")
        foreign = self.ollama.foreign()
        if foreign:
            raise Abort(f"model(s) this run did not load are resident ({foreign}) before {where}; not evicting")
        if not self.leases.held():
            raise Abort(f"T4 lease no longer held before {where}")

    def admit(self, name: str) -> int:
        free = self.free_fn()
        need = FOOTPRINTS[name].admission_mib()
        if free is None or free - need < FLOOR_MIB:
            raise Abort(f"admission refused for {name}: {free} MiB free - {need} MiB < {FLOOR_MIB} MiB floor")
        return free

    def wait_ram(self, where: str) -> float | None:
        end = time.monotonic() + RAM_WAIT_S
        while True:
            gb = self.ram_fn()
            if gb is not None and gb >= MIN_RAM_AVAILABLE_GB:
                return gb
            if time.monotonic() >= end or self.clock() >= self.hard_stop:
                raise Abort(f"RAM available {gb} GB < {MIN_RAM_AVAILABLE_GB} GB before {where}")
            self.sleep(30)

    def wait_free_back(self, label: str) -> dict:
        t0 = time.monotonic()
        free = self.free_fn()
        while (free is None or free < SWAP_FREE_BACK_MIB) and time.monotonic() - t0 < FREE_BACK_WAIT_S:
            self.sleep(2)
            free = self.free_fn()
        ok = free is not None and free >= SWAP_FREE_BACK_MIB
        return {"label": label, "free_mib": free, "ok": ok, "waited_s": round(time.monotonic() - t0, 1)}

    # -------------------------------------------------- pieces
    def judge_load(self, phase: str) -> dict:
        self.check(f"{phase}: judge load")
        ram = self.wait_ram(f"{phase}: judge load")
        before = self.admit(JUDGE_KEY)
        self.watch.set_phase(f"{phase}:judge_load")
        self.judge = self.judge_factory()
        msg = self.judge.load()
        self.check(f"{phase}: after judge load")
        return {"free_before_mib": before, "ram_available_gb": round(ram, 2) if ram is not None else None, "loaded": msg}

    def judge_unload(self, phase: str) -> dict:
        self.watch.set_phase(f"{phase}:judge_unload")
        rc = self.judge.unload() if self.judge is not None else None
        self.judge = None
        return {"rc": rc, **self.wait_free_back(f"{phase}:after_judge_unload")}

    def gen_call(self, phase: str, num_predict: int) -> dict:
        self.check(f"{phase}: generator")
        # admission only for a load; a further call on the resident generator is checked by the floor watch
        before = self.free_fn() if self.gen_loaded else self.admit(GENERATOR)
        self.watch.set_phase(f"{phase}:gen")
        self.gen_loaded = True
        d = self.ollama.generate(GENERATOR, DECODE_PROMPT, num_gpu=GEN_NUM_GPU, think=False, num_ctx=GEN_CTX,
                                 num_predict=num_predict, temperature=0.0, seed=0, keep_alive="10m")
        ev_n, ev_ns = int(d.get("eval_count") or 0), int(d.get("eval_duration") or 0)
        self.check(f"{phase}: after generator call")
        return {"free_before_mib": before, "load_s": round(int(d.get("load_duration") or 0) / 1e9, 3),
                "eval_count": ev_n, "tok_per_s": round(ev_n / (ev_ns / 1e9), 2) if ev_ns else None,
                "prompt_eval_count": d.get("prompt_eval_count"), "thinking_chars": len(str(d.get("thinking") or "")),
                "done_reason": d.get("done_reason")}

    def gen_unload(self, phase: str) -> dict:
        self.watch.set_phase(f"{phase}:gen_unload")
        ok = self.ollama.unload(GENERATOR)
        self.gen_loaded = not ok
        if not ok:
            raise Abort(f"{GENERATOR} still resident after unload")
        return self.wait_free_back(f"{phase}:after_gen_unload")

    def probe_text(self, target: int) -> tuple[str, str]:
        prompt = "Write `probe(n)` that returns the list of the first n squares.\n```python\ndef probe(n):\n"
        lines, code = [], ""
        for i in range(4000):
            lines.append(f"    v{i} = {i} * {i}  # square of {i}\n")
            if i % 8 == 7:
                code = "".join(lines) + "    return [v for v in range(n)]\n"
                if self.judge.request({"op": "tokens", "text": prompt + code})["n_tokens"] >= target - 8:
                    break
        return prompt, code

    # -------------------------------------------------- phases
    def phase_a_d(self) -> None:
        ph: dict[str, Any] = {}
        self.r["phases"]["a_d_judge"] = ph
        ph["load"] = self.judge_load("a")
        for target in PROBE_TOKENS:
            self.check(f"a: probe {target}")
            self.watch.set_phase(f"a:probe_{target}")
            prompt, code = self.probe_text(target)
            res = self.judge.score(prompt, code, "quantum", serve_cap=False)
            ph[f"probe_{target}"] = {"n_tokens": res.get("n_tokens"), "s": res.get("s"), "ok": res.get("ok")}
        for dom, inp in self.inputs.items():
            self.watch.set_phase(f"d:score_{dom}")
            scored, t0 = [], time.monotonic()
            for k, it in enumerate(inp["items"]):
                if k % 16 == 0:
                    self.check(f"d: {dom} item {k}")
                scored.append(self.judge.score(it["prompt"], it["code"], dom, serve_cap=False))
            secs = [r["s"] for r in scored if r.get("ok")]
            ph[f"latency_{dom}"] = {"n": len(scored), "wall_s": round(time.monotonic() - t0, 2),
                                    "mean_s": round(sum(secs) / len(secs), 4) if secs else None,
                                    "max_s": max(secs) if secs else None}
            cal = calibration_payload(inp, scored)
            cal["measured_utc"] = iso(self.clock())
            sealed = write_sealed(self.out_dir / f"junior_judge_calibration_{dom}.json", cal)
            ph[f"calibration_{dom}"] = {"status": sealed["status"], "receipt_sha256": sealed["receipt_sha256"],
                                        "threshold": (sealed.get("calibration") or {}).get("threshold"),
                                        "reproduced_auroc": sealed.get("reproduced_auroc"), "receipt_auroc": sealed.get("receipt_auroc"),
                                        "n_over_serve_cap": sealed["n_over_serve_cap"]}
        ph["torch"] = self.judge.stats()
        ph["unload"] = self.judge_unload("a")
        ph["min_free_by_subphase_mib"] = {k: v for k, v in self.watch.min_by_phase.items() if k.startswith(("a:", "d:"))}
        free0 = ph["load"]["free_before_mib"]
        mins = [v for v in ph["min_free_by_subphase_mib"].values() if v is not None]
        ph["judge_peak_mib"] = (free0 - min(mins)) if mins and free0 is not None else None
        steady = [self.watch.min_by_phase.get(f"d:score_{d}") for d in self.inputs]
        ph["judge_steady_peak_mib"] = (free0 - min(s for s in steady if s is not None)) if any(s is not None for s in steady) else None

    def phase_b(self) -> None:
        ph: dict[str, Any] = {}
        self.r["phases"]["b_generator"] = ph
        ph["first_call"] = self.gen_call("b", 256)
        ph["second_call"] = self.gen_call("b2", 256)
        ph["unload"] = self.gen_unload("b")
        mins = [v for k, v in self.watch.min_by_phase.items() if k.startswith("b") and v is not None]
        ph["min_free_mib"] = min(mins) if mins else None
        ph["generator_peak_mib"] = (ph["first_call"]["free_before_mib"] - ph["min_free_mib"]) if mins else None

    def phase_c(self) -> None:
        cycles: list[dict] = []
        self.r["phases"]["c_swap_cycles"] = cycles
        for i in range(1, SWAP_CYCLES + 1):
            c: dict[str, Any] = {"cycle": i}
            cycles.append(c)
            c["gen"] = self.gen_call(f"c{i}", 32)
            c["gen_unload"] = self.gen_unload(f"c{i}")
            if not c["gen_unload"]["ok"]:
                raise Abort(f"cycle {i}: free VRAM did not come back to {SWAP_FREE_BACK_MIB} MiB after the generator")
            t0 = time.monotonic()
            c["judge_load"] = self.judge_load(f"c{i}")
            items = next(iter(self.inputs.values()))["items"][:3]
            dom = next(iter(self.inputs))
            c["judge_scores_ok"] = [bool(self.judge.score(it["prompt"], it["code"], dom, serve_cap=False).get("ok")) for it in items]
            c["judge_unload"] = self.judge_unload(f"c{i}")
            c["judge_cycle_wall_s"] = round(time.monotonic() - t0, 2)
            if not c["judge_unload"]["ok"]:
                raise Abort(f"cycle {i}: free VRAM did not come back to {SWAP_FREE_BACK_MIB} MiB after the judge")

    def run(self) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        status, why = "COMPLETE", None
        if not self.leases.acquire({"purpose": "junior companion T4 measurement"}):
            raise NotStarted("T4 lease(s) refused")
        try:
            foreign = self.ollama.foreign()
            if foreign:
                raise NotStarted(f"model(s) resident at start ({foreign}); not evicting")
            free = self.free_fn()
            self.r["free_at_start_mib"] = free
            if free is None or free < MIN_FREE_START_MIB:
                raise NotStarted(f"free VRAM {free} MiB < {MIN_FREE_START_MIB} MiB at start")
            with self.watch:
                for name, fn in (("a_d", self.phase_a_d), ("b", self.phase_b), ("c", self.phase_c)):
                    self.log(f"{iso(self.clock())} phase {name}")
                    fn()
        except NotStarted:
            raise  # the finally below releases the leases; nothing measured, no receipt
        except Abort as exc:
            status, why = "ABORTED", str(exc)
        except Exception as exc:  # noqa: BLE001  backend failure: fail closed, still seal what was measured
            status, why = "ABORTED", f"{type(exc).__name__}: {exc}"
        finally:
            if self.judge is not None:
                self.judge.kill()
                self.judge = None
            if self.gen_loaded:
                try:
                    self.ollama.unload(GENERATOR)
                except Exception:  # noqa: BLE001
                    pass
            self.leases.release()
        self.r.update(status=status, why=why, finished_utc=iso(self.clock()), free_at_end_mib=self.free_fn(),
                      min_free_by_phase_mib=dict(self.watch.min_by_phase), floor_breach=self.watch.breach,
                      vram_samples=self.watch.samples)
        mins = [v for v in self.watch.min_by_phase.values() if v is not None]
        self.r["min_free_overall_mib"] = min(mins) if mins else None
        return write_sealed(self.out_dir / "junior_t4_measure_receipt.json", self.r)


# ------------------------------------------------------------------------------------------- CLI


def parse_utc(text: str) -> datetime:
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise SystemExit("--hard-stop-utc needs an explicit +00:00 offset")
    return t.astimezone(UTC)


def dry_run(inputs: Mapping[str, dict], ollama: jb.OllamaHTTP) -> dict:
    out: dict[str, Any] = {"judges": {d: {k: v for k, v in i.items() if k != "items"} | {"n_items": len(i["items"])}
                                      for d, i in inputs.items()}}
    out["judge_python"] = {"path": str(jb.JUDGE_PYTHON), "exists": jb.JUDGE_PYTHON.exists()}
    probe = subprocess.run([str(jb.JUDGE_PYTHON), "-c", "import torch, transformers, peft, bitsandbytes; "
                            "print(torch.__version__, transformers.__version__, peft.__version__, bitsandbytes.__version__)"],
                           capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    out["judge_venv_versions"] = probe.stdout.strip() or probe.stderr.strip()[-300:]
    out["hf_cache_base_model"] = HF_CACHE.is_dir()
    out["judge_worker_cmd"] = jb.JudgeProcess({d: i["adapter_dir"] for d, i in inputs.items()}).cmd()
    try:
        tags = [m.get("name") for m in ollama._request("GET", "/api/tags", timeout=30).get("models", [])]  # noqa: SLF001
        out["ollama_has_generator"] = GENERATOR in tags
        out["ollama_resident"] = ollama.ps()
    except jb.OllamaError as exc:
        out["ollama_error"] = str(exc)
    out["free_vram_mib"] = jb.nvidia_free_mib()
    out["ram_available_gb"] = mem_available_gb()
    lease = subprocess.run([sys.executable, str(jb.SHARED_LEASE_CLI), "status"], capture_output=True, text=True)
    out["shared_lease"] = json.loads(lease.stdout) if lease.stdout.strip().startswith("{") else lease.stdout
    out["footprints_used"] = {k: FOOTPRINTS[k].__dict__ for k in (GENERATOR, JUDGE_KEY)}
    out["plan"] = ["(a+d) judge load, probes 512/1024 tokens, inner-val scoring + calibration of both domains, sealed receipts",
                   "(b) qwen3.5:9b two decode calls (think false, num_gpu 999, ctx 4096), unload",
                   f"(c) {SWAP_CYCLES} swap cycles, free VRAM back to >= {SWAP_FREE_BACK_MIB} MiB after every unload"]
    out["ready"] = bool(out["judge_python"]["exists"] and out["hf_cache_base_model"] and out.get("ollama_has_generator") is True
                        and probe.returncode == 0)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--owner-t4-go", action="store_true", help="owner go of 23 Dec 2026 (required for a real run)")
    ap.add_argument("--hard-stop-utc", help="e.g. 2026-12-23T18:30:00+00:00 (required for a real run)")
    a = ap.parse_args(argv)
    try:
        inputs = {d: judge_inputs(d) for d in ("quantum", "bio")}
    except Exception as exc:  # noqa: BLE001
        print(f"REFUSED: inputs: {exc}", file=sys.stderr)
        return 2
    ollama = jb.OllamaHTTP()
    if a.dry_run:
        rep = dry_run(inputs, ollama)
        print(json.dumps(rep, indent=1, sort_keys=True, default=str))
        return 0 if rep["ready"] else 3
    if not a.owner_t4_go or not a.hard_stop_utc:
        print("REFUSED: a real run needs --owner-t4-go and --hard-stop-utc", file=sys.stderr)
        return 2
    hard_stop = parse_utc(a.hard_stop_utc)
    if hard_stop <= now():
        print("REFUSED: hard stop is in the past", file=sys.stderr)
        return 2
    if a.out_dir.exists() and (a.out_dir / "junior_t4_measure_receipt.json").exists():
        print("REFUSED: a receipt already exists in --out-dir", file=sys.stderr)
        return 2
    ttl = int((hard_stop - now()).total_seconds()) + 600
    leases = jb.SharedLeases(purpose="junior companion T4 measurement", ttl_s=ttl)
    adapters = {d: i["adapter_dir"] for d, i in inputs.items()}
    m = Measure(a.out_dir, hard_stop, ollama=ollama, leases=leases, judge_factory=lambda: jb.JudgeProcess(adapters),
                inputs=inputs, log=lambda s: print(s, flush=True))
    try:
        rec = m.run()
    except NotStarted as exc:
        print(f"NOT STARTED (retry later): {exc}", flush=True)
        return 75
    print(json.dumps({k: rec[k] for k in ("status", "why", "min_free_overall_mib", "receipt_sha256")}, indent=1))
    return 0 if rec["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
