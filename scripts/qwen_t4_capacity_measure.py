#!/usr/bin/env python3
"""Capacity measurement of larger Qwen models on the T4 (owner, 2026-12-22: "va sur les derniers Qwen 3.8 ou 4 si la T4 le permet").

Measures only capacity and speed (VRAM, RAM, tokens/s) through the local Ollama API. It is NOT a quality evaluation and
gives no verdict on any pre-registered gate. Rules kept:
  * >= 4,300 MiB free VRAM at all times (AGENTS.md section 1). The first trial of each model offloads a conservative
    number of layers; the second trial is chosen from the measured per-layer cost with a 700 MiB margin. A watcher
    thread unloads the model at once if free VRAM drops under the floor + 200 MiB.
  * never evicts a model loaded by someone else: refuses to start if `ollama ps` is not empty.
  * unloads its own model after each trial (keep_alive 0).
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:11434"
FLOOR_MIB = 4300
ABORT_MIB = FLOOR_MIB + 200
MARGIN_MIB = 700
PROMPTS = [
    "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals given as a list of "
    "[start, end] pairs and returns them sorted. Include a short docstring.",
    "Write a Rust function `fn is_balanced(s: &str) -> bool` that checks whether the brackets (), [], {} in `s` are balanced.",
]


def post(path: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path: str, timeout: float = 15) -> dict:
    with urllib.request.urlopen(API + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gpu_mib() -> tuple[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def ram_available_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def loaded() -> list[dict]:
    return get("/api/ps").get("models", [])


def unload(model: str) -> None:
    try:
        post("/api/generate", {"model": model, "keep_alive": 0}, timeout=120)
    except Exception:  # noqa: BLE001 - best effort, checked below
        pass
    for _ in range(60):
        if not loaded():
            return
        time.sleep(2)


class Watch(threading.Thread):
    """Polls free VRAM; unloads the model at once if the floor is approached."""

    def __init__(self, model: str):
        super().__init__(daemon=True)
        self.model, self.min_free, self.max_used, self.aborted, self._halt = model, 10**9, 0, False, threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                used, free = gpu_mib()
            except Exception:  # noqa: BLE001
                time.sleep(1)
                continue
            self.min_free, self.max_used = min(self.min_free, free), max(self.max_used, used)
            if free < ABORT_MIB and not self.aborted:
                self.aborted = True
                unload(self.model)
            time.sleep(0.5)

    def stop(self) -> None:
        self._halt.set()


def trial(model: str, num_gpu: int, num_ctx: int, num_predict: int, timeout: float) -> dict:
    used0, free0 = gpu_mib()
    ram0 = ram_available_mib()
    w = Watch(model)
    w.start()
    rec: dict = {"model": model, "num_gpu": num_gpu, "num_ctx": num_ctx, "vram_used_before_mib": used0, "gens": []}
    try:
        opts = {"num_gpu": num_gpu, "num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0, "seed": 1}
        for p in PROMPTS:
            t0 = time.monotonic()
            r = post("/api/generate", {"model": model, "prompt": p, "stream": False, "options": opts, "keep_alive": "5m"}, timeout)
            ev, evd = r.get("eval_count", 0), r.get("eval_duration", 0)
            pe, ped = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0)
            rec["gens"].append({
                "wall_s": round(time.monotonic() - t0, 1), "load_s": round(r.get("load_duration", 0) / 1e9, 1),
                "eval_tokens": ev, "eval_tok_per_s": round(ev / (evd / 1e9), 2) if evd else None,
                "prompt_tokens": pe, "prompt_tok_per_s": round(pe / (ped / 1e9), 1) if ped else None,
                "response_chars": len(r.get("response", "")), "thinking_chars": len(r.get("thinking", "") or ""),
            })
            if w.aborted:
                break
        ps = loaded()
        rec["ollama_ps"] = [{k: m.get(k) for k in ("name", "size", "size_vram", "context_length")} for m in ps]
    except Exception as e:  # noqa: BLE001 - recorded, never hidden
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
    finally:
        rec["ram_available_min_mib"] = min(ram0, ram_available_mib())
        unload(model)
        w.stop()
        w.join(timeout=5)
        rec.update(vram_max_used_mib=w.max_used, vram_min_free_mib=w.min_free, floor_abort=w.aborted,
                   floor_respected=w.min_free >= FLOOR_MIB, model_vram_mib=max(0, w.max_used - used0))
    return rec


def next_layers(rec: dict, total_free_mib: int) -> int | None:
    """Layer count for the second trial from the measured cost of the first (linear in layers, fixed part ignored = conservative upward)."""
    n, cost = rec["num_gpu"], rec["model_vram_mib"]
    if n <= 0 or cost <= 0 or rec.get("error") or rec.get("floor_abort"):
        return None
    per_layer = cost / n
    budget = total_free_mib - FLOOR_MIB - MARGIN_MIB
    return int(budget // per_layer)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["qwen2.5-coder:14b:30", "qwen3.8:27b:14"],
                    help="model:first_num_gpu (the last ':' separates the first-trial layer count)")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=160)
    ap.add_argument("--deadline-s", type=float, default=2400)
    ap.add_argument("--request-timeout-s", type=float, default=900)
    a = ap.parse_args()
    t_end = time.monotonic() + a.deadline_s
    out = Path(a.out)
    res: dict = {"schema": "agora.qwen_capacity_measure/1", "started_utc": time.strftime("%FT%TZ", time.gmtime()),
                 "floor_mib": FLOOR_MIB, "note": "capacity and speed only; not a quality evaluation", "trials": []}
    if loaded():
        res["refused"] = "an Ollama model is loaded by someone else; no eviction"
        out.write_text(json.dumps(res, indent=1))
        return 3
    used, free = gpu_mib()
    res["gpu_before"] = {"used_mib": used, "free_mib": free}
    if used > 600:
        res["refused"] = f"GPU not idle ({used} MiB used)"
        out.write_text(json.dumps(res, indent=1))
        return 3
    tags = {m["name"] for m in get("/api/tags").get("models", [])}
    for spec in a.models:
        model, first = spec.rsplit(":", 1)
        if model not in tags:
            res["trials"].append({"model": model, "skipped": "not installed"})
            continue
        if time.monotonic() > t_end:
            res["trials"].append({"model": model, "skipped": "deadline"})
            continue
        size_mib = next((m.get("size", 0) for m in get("/api/tags")["models"] if m["name"] == model), 0) // 2**20
        if size_mib > free - FLOOR_MIB - MARGIN_MIB and not res.get("partial_offload_honoured"):
            # A model larger than the budget is only tried once a smaller one has shown that `num_gpu` is honoured
            # (otherwise Ollama would fill the GPU and break the floor).
            res["trials"].append({"model": model, "skipped": "num_gpu not shown to be honoured; not loaded, to protect the VRAM floor"})
            continue
        r1 = trial(model, int(first), a.num_ctx, a.num_predict, a.request_timeout_s)
        res["trials"].append(r1)
        ps = (r1.get("ollama_ps") or [{}])[0]
        if ps.get("size") and ps.get("size_vram") is not None and ps["size_vram"] < 0.9 * ps["size"] and not r1.get("floor_abort"):
            res["partial_offload_honoured"] = True
        out.write_text(json.dumps(res, indent=1))
        n2 = next_layers(r1, free)
        if n2 is None or n2 <= int(first) or time.monotonic() > t_end:
            continue
        r2 = trial(model, n2, a.num_ctx, a.num_predict, a.request_timeout_s)
        r2["chosen_from_first_trial"] = True
        res["trials"].append(r2)
        out.write_text(json.dumps(res, indent=1))
    res["finished_utc"] = time.strftime("%FT%TZ", time.gmtime())
    res["floor_respected_all"] = all(t.get("floor_respected", True) for t in res["trials"])
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
