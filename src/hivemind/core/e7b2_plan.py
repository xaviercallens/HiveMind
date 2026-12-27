# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-2 helpers (pure CPU): measured-time plan and the primary A-vs-B statistic.

Pre-registration: docs/E7B2_PLANNED_SCALE_PREREGISTRATION.md (proposal, §3-§5). The step times are the
E7b-1 measurements on the T4 (120M parameters); other model sizes are scaled by the harness's analytic
FLOPs per token and are flagged as scaled, not measured.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from hivemind.core import e7b1_harness as H

# E7b-1 (120M, 32,768 tokens/step): A and B 3.3 s/step (57 min per 1,016-step run); C 30 min per run.
MEASURED_S_PER_STEP = {"A": 3.3, "B": 3.3, "C": 1800.0 / 1016.0}
ASSUMED_EVAL_OVERHEAD = 0.05  # same assumption as H.estimate_hours; not measured
DEFAULT_DELTA = 0.02  # proposal: margin on the log-perplexity difference A - B (about 2 % in perplexity)
SEEDS_REQUIRED = 3


def _gflop_per_token(cfg: H.HarnessConfig) -> dict[str, float]:
    est = H.estimate_hours(cfg, 1.0)["per_arm"]
    return {a: v["gflop_per_token"] for a, v in est.items()}


def plan_hours(cfg: H.HarnessConfig, arms: Iterable[str], seeds: Sequence[int]) -> dict[str, Any]:
    """T4 hours for `arms` x `seeds` at `cfg.tokens_per_run`, from the E7b-1 measured step times,
    scaled by analytic FLOPs per token when `cfg.model` differs from the 120M model."""
    arms = tuple(arms)
    base = _gflop_per_token(dataclasses.replace(H.PREREG_PROFILE, model=H.ModelConfig()))
    mine = _gflop_per_token(cfg)
    scale = {a: mine[a] / base[a] for a in H.ARMS}
    steps = cfg.total_steps
    per_run, total = {}, 0.0
    for arm in arms:
        if arm not in H.ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        # the measured step is for 32,768 tokens; a step of another size scales linearly
        s_step = MEASURED_S_PER_STEP[arm] * scale[arm] * cfg.tokens_per_step / 32768
        hours = steps * s_step / 3600
        per_run[arm] = {"s_per_step": s_step, "steps": steps, "hours_per_run": hours, "runs": len(seeds)}
        total += hours * len(seeds)
    measured = scale == dict.fromkeys(H.ARMS, 1.0) and cfg.tokens_per_step == 32768
    return {"basis": "measured E7b-1 T4 step times" if measured else "E7b-1 step times scaled by analytic FLOPs/token (not measured)",
            "tokens_per_run": cfg.tokens_per_run, "steps_per_run": steps, "per_arm": per_run,
            "flops_scale_vs_120m": scale, "train_hours": total,
            "total_hours_with_assumed_eval_overhead": total * (1 + ASSUMED_EVAL_OVERHEAD),
            "assumed_eval_overhead": ASSUMED_EVAL_OVERHEAD}


# ----------------------------------------------------------------------------- primary statistic


def primary_statistic(nll_a: dict[int, np.ndarray], nll_b: dict[int, np.ndarray], *, delta: float = DEFAULT_DELTA,
                      resamples: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Per-seed d_s = mean(nll_A - nll_B) over the same test sequences (terminal KV), with paired
    bootstrap CIs over sequences, plus the seed-mean. Negative = A better."""
    seeds = sorted(set(nll_a) & set(nll_b))
    if not seeds:
        raise ValueError("no seed has both arms")
    diffs = {}
    for s in seeds:
        a, b = np.asarray(nll_a[s], float), np.asarray(nll_b[s], float)
        if a.shape != b.shape:
            raise ValueError(f"seed {s}: A and B were scored on different test sets")
        diffs[s] = a - b
    out: dict[str, Any] = {"seeds": seeds, "delta": delta, "n_sequences": int(next(iter(diffs.values())).shape[0]),
                           "per_seed": {}}
    for k, s in enumerate(seeds):
        d = diffs[s]
        lo, hi = H.bootstrap_ci(lambda idx, d=d: d[idx].mean(1), d.shape[0], resamples, seed + k)
        out["per_seed"][str(s)] = {"d": float(d.mean()), "ci95": [lo, hi],
                                   "passes": bool(d.mean() <= -delta and hi < 0)}
    mean_d = np.mean([diffs[s] for s in seeds], axis=0)
    lo, hi = H.bootstrap_ci(lambda idx: mean_d[idx].mean(1), mean_d.shape[0], resamples, seed + 99)
    out["seed_mean"] = {"d": float(mean_d.mean()), "ci95": [lo, hi]}
    ds = [out["per_seed"][str(s)]["d"] for s in seeds]
    out["seed_sd"] = float(np.std(ds, ddof=1)) if len(ds) > 1 else None
    return out


def primary_verdict(stat: dict[str, Any], *, seeds_required: int = SEEDS_REQUIRED) -> dict[str, Any]:
    """§5 verdict. MET: all `seeds_required` seeds pass and the seed-mean CI is below 0. NOT_MET: no
    seed passes. INCONCLUSIVE: otherwise. With fewer seeds than required (stage 1), MET is impossible:
    the result is an early stop (K1) -- NOT_MET if none passes, INCONCLUSIVE if some pass or all pass
    and stage 2 is still owed."""
    passes = [v["passes"] for v in stat["per_seed"].values()]
    n = len(passes)
    if n >= seeds_required:
        if all(passes) and stat["seed_mean"]["ci95"][1] < 0:
            verdict = "MET"
        elif not any(passes):
            verdict = "NOT_MET"
        else:
            verdict = "INCONCLUSIVE"
        return {"verdict": verdict, "early_stop": False, "seeds_run": n}
    if not any(passes):
        return {"verdict": "NOT_MET", "early_stop": True, "seeds_run": n}
    if all(passes):
        return {"verdict": None, "early_stop": False, "seeds_run": n, "next": "run stage 2 (seed 3 for A and B)"}
    return {"verdict": "INCONCLUSIVE", "early_stop": True, "seeds_run": n}


def load_terminal_nll(runs_dir: str | Path, arm: str) -> dict[int, np.ndarray]:
    """Per-sequence terminal-KV NLL of a looped arm from verified `eval_<arm>_seed<s>.json` receipts."""
    out = {}
    for p in sorted(Path(runs_dir).glob(f"eval_{arm}_seed*.json")):
        if not H.verify_receipt(p):
            raise ValueError(f"receipt {p.name} fails its hash check")
        body = json.loads(p.read_text())
        out[int(body["seed"])] = np.asarray(body["nll"]["terminal"], float)
    return out
