# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Quantified, reproducible decision for one model target (see docs/MODEL_TARGETS_PROTOCOL.md).

Input JSON::

    {"name": "rust_verus", "bar": 80.0, "metric": "composite_v2",
     "scores": [[...per-task scores for seed 1...], [...seed 2...], ...],       # >= 5 seeds, >= 12 tasks
     "baseline": [[...], ...]}                                                  # optional, same shape, paired

Metric: per seed, mean over tasks; the reported value is the mean over seeds. The 95 % interval resamples
TASKS (the same task indices for every seed), 10,000 times, so the uncertainty reflects the task set, not
just the seeds. With a baseline the paired difference is also reported and must be > 0 for MET.

Decision:
- HOLD       : fewer than 5 seeds or fewer than 12 tasks, or ragged input. No claim is made.
- MET        : lower 95 % bound >= bar (and, with a baseline, lower bound of the paired delta > 0).
- NOT_MET    : upper 95 % bound < bar.
- UNCERTAIN  : the interval straddles the bar. Report it as such; do not round it to a pass.

The output carries a SHA-256 receipt of the input and the result, so a reader can recompute it.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

MIN_SEEDS = 5
MIN_TASKS = 12
N_BOOT = 10_000
BOOT_SEED = 20261219


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _check_matrix(name: str, m: Any) -> list[list[float]]:
    if not isinstance(m, list) or not m or not all(isinstance(r, list) for r in m):
        raise ValueError(f"{name}: expected a non-empty list of seed rows")
    width = len(m[0])
    if any(len(r) != width for r in m):
        raise ValueError(f"{name}: ragged rows (seeds must share the same task list)")
    return [[float(x) for x in r] for r in m]


def _seed_means(m: list[list[float]], idx: list[int]) -> list[float]:
    return [_mean([r[i] for i in idx]) for r in m]


def _interval(m: list[list[float]], rng: random.Random, n_tasks: int) -> tuple[float, float]:
    stats = []
    all_idx = list(range(n_tasks))
    for _ in range(N_BOOT):
        idx = [rng.choice(all_idx) for _ in all_idx]
        stats.append(_mean(_seed_means(m, idx)))
    stats.sort()
    return stats[int(0.025 * N_BOOT)], stats[int(0.975 * N_BOOT) - 1]


def evaluate(spec: dict[str, Any]) -> dict[str, Any]:
    bar = float(spec["bar"])
    scores = _check_matrix("scores", spec["scores"])
    n_seeds, n_tasks = len(scores), len(scores[0])
    out: dict[str, Any] = {"name": spec.get("name", ""), "metric": spec.get("metric", ""), "bar": bar,
                           "n_seeds": n_seeds, "n_tasks": n_tasks, "n_boot": N_BOOT, "boot_seed": BOOT_SEED}
    if n_seeds < MIN_SEEDS or n_tasks < MIN_TASKS:
        out.update(status="HOLD", reason=f"need >= {MIN_SEEDS} seeds and >= {MIN_TASKS} tasks")
        return _seal(out, spec)
    rng = random.Random(BOOT_SEED)
    point = _mean(_seed_means(scores, list(range(n_tasks))))
    lo, hi = _interval(scores, rng, n_tasks)
    out.update(mean=round(point, 4), ci95=[round(lo, 4), round(hi, 4)])
    if "baseline" in spec and spec["baseline"] is not None:
        base = _check_matrix("baseline", spec["baseline"])
        if len(base) != n_seeds or len(base[0]) != n_tasks:
            raise ValueError("baseline must have the same shape as scores (paired)")
        diff = [[s - b for s, b in zip(rs, rb)] for rs, rb in zip(scores, base)]
        rng2 = random.Random(BOOT_SEED + 1)
        dlo, dhi = _interval(diff, rng2, n_tasks)
        dpt = _mean(_seed_means(diff, list(range(n_tasks))))
        out.update(baseline_mean=round(_mean(_seed_means(base, list(range(n_tasks)))), 4),
                   paired_delta=round(dpt, 4), paired_delta_ci95=[round(dlo, 4), round(dhi, 4)])
        if dlo <= 0:
            out.update(status="UNCERTAIN" if dhi > 0 else "NOT_MET",
                       reason="paired delta lower bound is not above 0")
            return _seal(out, spec)
    if lo >= bar:
        out.update(status="MET", reason="lower 95 % bound reaches the bar")
    elif hi < bar:
        out.update(status="NOT_MET", reason="upper 95 % bound is below the bar")
    else:
        out.update(status="UNCERTAIN", reason="the 95 % interval straddles the bar")
    return _seal(out, spec)


def _seal(out: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps({"spec": spec, "result": out}, sort_keys=True, separators=(",", ":")).encode()
    out["receipt_sha256"] = hashlib.sha256(body).hexdigest()
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: evaluate_model_target.py SPEC.json", file=sys.stderr)
        return 2
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    print(json.dumps(evaluate(spec), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
