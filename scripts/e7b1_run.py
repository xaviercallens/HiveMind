# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-1 launcher: prepare the corpus, print the plan, run 3 arms x 3 seeds, or a CPU smoke.

Pre-registration: docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md (§4-6, Amendment 1).
Open choices: docs/E7B1_HARNESS_OWNER_CHOICES.md. A GPU run needs the owner's "go" (§6).

    # corpus (CPU, once)
    PYTHONPATH=src python scripts/e7b1_run.py prepare-corpus --train-tokens 100000000 \
        --out /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus
    # time estimate
    PYTHONPATH=src python scripts/e7b1_run.py plan --tokens-per-run 100000000
    # GPU run (T4; owner "go" only)
    PYTHONPATH=src python scripts/e7b1_run.py run --tokens-per-run 100000000 \
        --corpus /mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1/corpus
    # CPU smoke (tiny model, a few steps, no GPU)
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/e7b1_run.py smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import importlib.util
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hivemind.core import e7b1_corpus as corpus_mod
from hivemind.core import e7b1_harness as H
from hivemind.core import e7b2_plan

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e7b1")
LEASE_MODULE = Path("/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py")
LEASE_HOLDER = "hivemind-e7b1"
LEASE_TTL_S = 7200
CONTEXT_MARGIN_MIB = 512
TFLOPS_ASSUMPTIONS = (12.0, 18.0, 25.0)  # achieved fp16 on a T4 (65 TFLOPS peak): pessimistic / central / optimistic


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain")) if run("rev-parse", "HEAD") != "unknown" else None}


def prereg_info() -> dict:
    path = ROOT / H.PREREG_RELPATH
    return {"path": H.PREREG_RELPATH, "sha256": H.sha256_file(path), "amendment_1_present":
            "Amendment 1 (2026-12-20)" in path.read_text()}


# ----------------------------------------------------------------------------- GPU governance


class GpuGuard:
    """Shared T4 lease for the whole run + >= 4,300 MiB free VRAM (AGENTS.md §1)."""

    def __init__(self, device: torch.device, min_free_mib: int, purpose: str) -> None:
        self.device, self.min_free_mib, self.purpose = device, min_free_mib, purpose
        self.lease = None
        self.min_free_seen: float | None = None
        self.max_reserved = 0
        self.free_at_start_mib: float | None = None

    def __enter__(self) -> "GpuGuard":
        spec = importlib.util.spec_from_file_location("gpu_lease", LEASE_MODULE)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {LEASE_MODULE}")
        self.lease = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.lease)
        if not self.lease.try_acquire(LEASE_HOLDER, self.purpose, ttl_s=LEASE_TTL_S):
            raise RuntimeError(f"GPU lease busy: {self.lease.status()}")
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            used_by_others = total - free
            self.free_at_start_mib = free / H.MIB
            # 512 MiB margin: the CUDA context and kernels sit outside the caching allocator's cap.
            allowed = total - used_by_others - (self.min_free_mib + CONTEXT_MARGIN_MIB) * H.MIB
            if allowed <= 0:
                raise RuntimeError(f"only {free / H.MIB:.0f} MiB free; need > {self.min_free_mib} MiB headroom")
            torch.cuda.set_per_process_memory_fraction(allowed / total, self.device)
            self.check()
        except BaseException:
            self.lease.release(LEASE_HOLDER)
            raise
        return self

    def refresh(self) -> None:
        if not self.lease.try_acquire(LEASE_HOLDER, self.purpose, ttl_s=LEASE_TTL_S):
            raise RuntimeError("lost the GPU lease")

    def check(self, _step: int | None = None) -> None:
        self.max_reserved = max(self.max_reserved, torch.cuda.max_memory_reserved(self.device))
        free, _ = torch.cuda.mem_get_info(self.device)
        free_mib = free / H.MIB
        self.min_free_seen = free_mib if self.min_free_seen is None else min(self.min_free_seen, free_mib)
        if free_mib < self.min_free_mib:
            raise RuntimeError(f"free VRAM {free_mib:.0f} MiB < {self.min_free_mib} MiB (AGENTS.md guard)")

    def __exit__(self, *exc) -> None:
        if self.lease is not None:
            self.lease.release(LEASE_HOLDER)


class RunWindow:
    """Daily UTC window `HH:MM-HH:MM` (Amendment 2: 07:00-16:30). `check()` raises `HardStop`
    at or after the stop time; the caller checkpoints and writes an ABORTED receipt."""

    def __init__(self, spec: str, now: datetime.datetime | None = None) -> None:
        try:
            start_s, stop_s = spec.split("-")
            self.start = datetime.time.fromisoformat(start_s)
            self.stop = datetime.time.fromisoformat(stop_s)
        except ValueError as exc:
            raise SystemExit(f"--window-utc must look like 07:00-16:30, got {spec!r}") from exc
        if not self.start < self.stop:
            raise SystemExit("--window-utc must start before it stops (same UTC day)")
        self.spec = spec
        now = now or datetime.datetime.now(datetime.timezone.utc)
        self.deadline = datetime.datetime.combine(now.date(), self.stop, tzinfo=datetime.timezone.utc)
        self.opens = datetime.datetime.combine(now.date(), self.start, tzinfo=datetime.timezone.utc)

    def inside(self, now: datetime.datetime | None = None) -> bool:
        now = now or datetime.datetime.now(datetime.timezone.utc)
        return self.opens <= now < self.deadline

    def hours_left(self, now: datetime.datetime | None = None) -> float:
        now = now or datetime.datetime.now(datetime.timezone.utc)
        return max(0.0, (self.deadline - now).total_seconds() / 3600)

    def check(self, *_args) -> None:
        if datetime.datetime.now(datetime.timezone.utc) >= self.deadline:
            raise H.HardStop(f"hard stop at {self.deadline.isoformat()} (window {self.spec} UTC)")


def _hooks(*fns):
    fns = [f for f in fns if f is not None]
    if not fns:
        return None

    def run(*args):
        for f in fns:
            f(*args)

    return run


# ----------------------------------------------------------------------------- commands


def cmd_prepare(args: argparse.Namespace) -> int:
    out = H.check_output_dir(args.out)
    manifest = corpus_mod.build_corpus(out, args.train_tokens, seq_len=args.seq_len,
                                       test_per_domain=args.test_per_domain, val_per_domain=args.val_per_domain,
                                       max_docs_per_source=args.max_docs_per_source)
    print(json.dumps({k: manifest[k] for k in ("train_tokens", "vocab_size", "stats", "files")}, indent=1))
    return 0


MODEL_SIZES = {  # §4.1: 120M-350M. "120m" is the harness default; "350m" is not memory-tested on the T4.
    "120m": H.ModelConfig(),
    "350m": H.ModelConfig(hidden_size=2048, intermediate_size=6144, num_attention_heads=32, num_key_value_heads=32),
}


def config_from_args(args: argparse.Namespace, tokens_per_run: int | None) -> H.HarnessConfig:
    """Profile + optional E7b-2 overrides (`--model-size`, `--micro-batch`, `--grad-accum`). Tokens per step
    must stay 32,768 unless the owner changes the pre-registration."""
    over: dict = {}
    if tokens_per_run is not None:
        over["tokens_per_run"] = tokens_per_run
    if getattr(args, "model_size", None):
        over["model"] = MODEL_SIZES[args.model_size]
    if getattr(args, "micro_batch", None):
        over["micro_batch"] = args.micro_batch
    if getattr(args, "grad_accum", None):
        over["grad_accum"] = args.grad_accum
    cfg = H.profile(args.profile, **over)
    if args.profile == "prereg" and cfg.tokens_per_step != H.PREREG_PROFILE.tokens_per_step:
        raise SystemExit(f"tokens per step is {cfg.tokens_per_step}; the plan keeps {H.PREREG_PROFILE.tokens_per_step} "
                         "(micro-batch x grad-accum x seq-len)")
    return cfg


def parse_arms_seeds(arms: str, seeds: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    arm_t = tuple(a for a in arms.split(",") if a)
    if not arm_t or any(a not in H.ARMS for a in arm_t):
        raise SystemExit(f"--arms must be a comma list from {H.ARMS}, got {arms!r}")
    try:
        seed_t = tuple(int(x) for x in seeds.split(",") if x)
    except ValueError as exc:
        raise SystemExit(f"--seeds must be a comma list of integers, got {seeds!r}") from exc
    if not seed_t or len(set(seed_t)) != len(seed_t):
        raise SystemExit("--seeds must be non-empty and without repeats")
    return arm_t, seed_t


def plan_report(cfg: H.HarnessConfig) -> dict:
    from transformers import Qwen2ForCausalLM  # noqa: F401  (import before the meta-device context: a lazy first import inside it fails)

    with torch.device("meta"):
        counts = {arm: H.param_counts(H.build_arm_model(arm, cfg, 1, "meta")) for arm in H.ARMS}
    return {"profile": cfg.profile, "tokens_per_run": cfg.tokens_per_run, "tokens_per_step": cfg.tokens_per_step,
            "steps_per_run": cfg.total_steps, "params": counts,
            "estimates": [H.estimate_hours(cfg, t) for t in TFLOPS_ASSUMPTIONS]}


def cmd_plan(args: argparse.Namespace) -> int:
    cfg = config_from_args(args, args.tokens_per_run)
    report = plan_report(cfg)
    arms, seeds = parse_arms_seeds(args.arms, args.seeds)
    report["measured_plan"] = {"arms": arms, "seeds": seeds, **e7b2_plan.plan_hours(cfg, arms, seeds)}
    print(json.dumps(report, indent=1))
    return 0


def cmd_analyze_e7b2(args: argparse.Namespace) -> int:
    """E7b-2 primary statistic from finished eval receipts (CPU only)."""
    a, b = (e7b2_plan.load_terminal_nll(args.runs, arm) for arm in ("A", "B"))
    stat = e7b2_plan.primary_statistic(a, b, delta=args.delta, resamples=args.resamples)
    print(json.dumps({"statistic": stat, "verdict": e7b2_plan.primary_verdict(stat)}, indent=1))
    return 0


def run_experiment(cfg: H.HarnessConfig, corpus_dir: Path, out_dir: Path, device: torch.device, *,
                   arms: tuple[str, ...] = H.ARMS, seeds: tuple[int, ...] = H.SEEDS, smoke: bool = False,
                   guard: GpuGuard | None = None, max_steps: int | None = None,
                   window: RunWindow | None = None) -> dict:
    """Run every (seed, arm), resuming finished ones from their receipts. A `HardStop` from the
    window writes RECEIPT_E7B1_ABORTED_<utc>.json (status aborted, resumable, no verdict)."""
    try:
        return _run_experiment(cfg, corpus_dir, out_dir, device, arms=arms, seeds=seeds, smoke=smoke, guard=guard,
                               max_steps=max_steps, window=window)
    except H.HardStop as stop:
        out_dir = H.check_output_dir(out_dir)
        done = sorted(p.name for p in out_dir.glob("eval_*_seed*.json"))
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        receipt = {"experiment": "E7b-1", "status": "ABORTED_HARD_STOP", "resumable": True, "verdict": None,
                   "reason": str(stop), "window_utc": window.spec if window else None,
                   "completed_eval_receipts": done, "config_sha256": cfg.sha256(), "git": git_info(),
                   "prereg": prereg_info(), "note": "aborted run: not a verdict; rerun the same command to resume"}
        H.write_receipt(out_dir / f"RECEIPT_E7B1_ABORTED_{stamp}.json", receipt)
        return receipt


def _run_experiment(cfg: H.HarnessConfig, corpus_dir: Path, out_dir: Path, device: torch.device, *,
                    arms: tuple[str, ...], seeds: tuple[int, ...], smoke: bool, guard: GpuGuard | None,
                    max_steps: int | None, window: RunWindow | None) -> dict:
    out_dir = H.check_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = corpus_mod.verify_corpus(corpus_dir)
    if manifest["vocab_size"] != cfg.model.vocab_size or manifest["seq_len"] != cfg.seq_len:
        raise ValueError("corpus vocab/seq_len do not match the harness config")
    stream = H.TrainStream(Path(corpus_dir) / "train.bin", manifest["train_dtype"])
    if len(stream) < cfg.total_steps * cfg.tokens_per_step:
        raise ValueError(f"corpus has {len(stream)} training tokens; a run needs {cfg.total_steps * cfg.tokens_per_step}")
    test, domains = H.load_eval_split(corpus_dir, "test")
    common = {"experiment": "E7b-1", "smoke": smoke, "prereg": prereg_info(), "git": git_info(),
              "config": cfg.to_json(), "config_sha256": cfg.sha256(),
              "corpus": {"dir": str(corpus_dir), "manifest_sha256": manifest["manifest_sha256"],
                         "corpus": manifest.get("corpus")},
              "host": socket.gethostname(), "torch": torch.__version__, "device": str(device),
              "amendment_1": "all arms trained and evaluated with domain=None; domain used only for the breakdown"}
    evals: dict[str, dict[int, dict]] = {a: {} for a in arms}
    seed_receipts = {}
    for seed in seeds:
        summaries = {}
        for arm in arms:
            eval_path = out_dir / f"eval_{arm}_seed{seed}.json"
            if eval_path.exists() and H.verify_receipt(eval_path):
                evals[arm][seed] = json.loads(eval_path.read_text())
                summaries[arm] = evals[arm][seed]["train"]
                continue
            if window is not None:
                window.check()
            if guard is not None:
                guard.refresh()
            probe = H.build_arm_model(arm, cfg, seed, device)
            g0 = H.g0_preflight(probe, cfg, device)
            del probe
            if not g0["pass"]:
                raise RuntimeError(f"G0 preflight failed for arm {arm} seed {seed}: {g0}")
            model, summary = H.train_arm(arm, seed, cfg, stream, out_dir / f"run_{arm}_seed{seed}", device,
                                         max_steps=max_steps, on_checkpoint=guard.refresh if guard else None,
                                         on_step=_hooks(guard.check if guard else None,
                                                        window.check if window else None))
            result = H.evaluate_arm(model, arm, cfg, test, domains, device,
                                    check=_hooks(guard.check if guard else None,
                                                 window.check if window else None))
            result.update({"train": summary, "g0_preflight": g0, "seed": seed})
            H.write_receipt(eval_path, {**common, **result})
            evals[arm][seed] = json.loads(eval_path.read_text())
            summaries[arm] = summary
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        seed_path = out_dir / f"RECEIPT_E7B1_SEED{seed}.json"
        seed_receipts[seed] = H.write_receipt(seed_path, {
            **common, "seed": seed, "arms": {a: {"train": summaries[a],
                                                 "eval_receipt": f"eval_{a}_seed{seed}.json",
                                                 "eval_receipt_sha256": H.sha256_file(out_dir / f"eval_{a}_seed{seed}.json"),
                                                 "by_domain": evals[a][seed]["by_domain"]} for a in arms},
            "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
    if set(arms) != set(H.ARMS):
        return {"partial": True, "seed_receipts": seed_receipts}
    final = summarise(cfg, evals, seeds, guard, device)
    final.update({**common, "seed_receipts": {str(s): {"file": f"RECEIPT_E7B1_SEED{s}.json", "sha256": h}
                                              for s, h in seed_receipts.items()}})
    if smoke:
        final["smoke_computed_verdict"] = final["gates"]["verdict"]
        final["verdict"] = None
        final["note"] = "smoke run: tiny model, a few CPU steps, random-quality numbers; no verdict"
    else:
        final["verdict"] = final["gates"]["verdict"]
    H.write_receipt(out_dir / "RECEIPT_E7B1_FINAL.json", final)
    return final


def summarise(cfg: H.HarnessConfig, evals: dict, seeds: tuple[int, ...], guard: GpuGuard | None,
              device: torch.device) -> dict:
    nll = {a: {s: {m: np.asarray(v) for m, v in evals[a][s]["nll"].items()} for s in seeds} for a in H.ARMS}
    stats = H.compute_statistics(nll, cfg.bootstrap_resamples)
    gpu = device.type == "cuda"
    key = "kv_bytes_allocated" if gpu else "cache_nbytes"
    ctx = H.G3_CONTEXT if H.G3_CONTEXT in cfg.memory_contexts else cfg.memory_contexts[len(cfg.memory_contexts) // 2]
    memory = {}
    for arm in ("A", "B"):
        ratios = []
        for s in seeds:
            rows = {r["mode"]: r[key] for r in evals[arm][s]["kv_memory"] if r["context"] == ctx}
            ratios.append((rows["full"], rows["terminal"]))
        full, term = min(ratios, key=lambda ft: ft[0] / ft[1])  # worst seed
        memory[arm] = {"full": full, "terminal": term}

    def lat(arm: str, mode: str, batch: int, field: str) -> float:
        return float(np.mean([r[field] for s in seeds for r in evals[arm][s]["latency"]
                              if r["mode"] == mode and r["batch"] == batch]))

    b_small, b_big = cfg.latency_batches[0], cfg.latency_batches[-1]
    latency = {"A_terminal_b1": lat("A", "terminal", b_small, "ms_per_token"),
               "C_full_b1": lat("C", "full", b_small, "ms_per_token"),
               "A_terminal_b4_tps": lat("A", "terminal", b_big, "tokens_per_s"),
               "C_full_b4_tps": lat("C", "full", b_big, "tokens_per_s")}
    g0 = [evals[a][s]["g0_preflight"]["pass"] for a in H.ARMS for s in seeds]
    min_free = guard.min_free_seen if guard is not None else None
    vram = None if guard is None else {"min_free_mib_seen": guard.min_free_seen,
                                       "free_mib_at_start": guard.free_at_start_mib,
                                       "max_memory_reserved_mib": guard.max_reserved / H.MIB,
                                       "sampled": "after every optimiser step and every evaluation measurement"}
    gates = H.evaluate_gates(stats, g0, memory, latency, min_free, gpu)
    by_domain = {a: {s: evals[a][s]["by_domain"] for s in seeds} for a in H.ARMS}
    residual = {a: {s: evals[a][s].get("residual_curve") for s in seeds} for a in ("A", "B")}
    return {"statistics": stats, "gates": gates, "memory_at_context": ctx, "memory_bytes": memory,
            "memory_measure": key, "vram_guard": vram, "latency": latency, "by_domain": by_domain, "residual_curves": residual,
            "downstream_probes": "not measured (owner choice O-11); G1 downstream clause not applied",
            "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}


def cmd_run(args: argparse.Namespace) -> int:
    if args.tokens_per_run is None:
        raise SystemExit("--tokens-per-run is required: the pre-registration's >= 100M tokens and the 3.5 h cap "
                         "conflict (Amendment 2 recommends 33,300,000; docs/E7B1_HARNESS_OWNER_CHOICES.md, O-1)")
    cfg = config_from_args(args, args.tokens_per_run)
    arms, seeds = parse_arms_seeds(args.arms, args.seeds)
    central = H.estimate_hours(cfg, TFLOPS_ASSUMPTIONS[1], arms=arms, seeds=len(seeds))["total_hours"]
    if central > args.max_estimated_hours and not args.owner_approved_over_budget:
        raise SystemExit(f"estimated {central:.1f} h (at {TFLOPS_ASSUMPTIONS[1]} TFLOPS) exceeds "
                         f"--max-estimated-hours {args.max_estimated_hours}; pass --owner-approved-over-budget "
                         "only with the owner's written approval")
    out = H.check_output_dir(args.out)
    window = RunWindow(args.window_utc) if args.window_utc else None
    manifest = corpus_mod.verify_corpus(args.corpus)
    need = cfg.total_steps * cfg.tokens_per_step
    if manifest["train_tokens"] < need or manifest["vocab_size"] != cfg.model.vocab_size \
            or manifest["seq_len"] != cfg.seq_len:
        raise SystemExit(f"corpus does not fit the config (needs {need} tokens, vocab {cfg.model.vocab_size}, "
                         f"seq_len {cfg.seq_len})")
    report = {"plan": plan_report(cfg), "central_estimate_hours": central, "arms": arms, "seeds": seeds,
              "out": str(out), "corpus": str(Path(args.corpus).resolve()),
              "corpus_manifest_sha256": manifest["manifest_sha256"], "corpus_train_tokens": manifest["train_tokens"],
              "tokens_needed_per_run": need, "orthoinj_variant_A": cfg.orthoinj_variant,
              "injection_B": cfg.arm_b_injection, "config_sha256": cfg.sha256()}
    if window is not None:
        report["window"] = {"spec_utc": window.spec, "inside_now": window.inside(),
                            "hours_left_today": round(window.hours_left(), 2)}
    if args.dry_run:
        print(json.dumps(report, indent=1, default=str))
        print("dry run: all checks passed; no GPU, no lease, nothing written", file=sys.stderr)
        return 0
    if window is not None:
        if not window.inside():
            raise SystemExit(f"outside the run window {window.spec} UTC; not starting")
        if central > window.hours_left() and not args.allow_window_overrun:
            raise SystemExit(f"central estimate {central:.1f} h > {window.hours_left():.1f} h left in the window; "
                             "pass --allow-window-overrun to start anyway (the hard stop still applies)")
    if not torch.cuda.is_available():
        raise SystemExit("run needs CUDA (the T4); use `smoke` on CPU")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False  # T4 has no TF32; keep fp32 paths exact
    with GpuGuard(device, cfg.min_free_vram_mib, "E7b-1 looped KV (3 arms x 3 seeds)") as guard:
        final = run_experiment(cfg, Path(args.corpus), out, device, arms=arms, seeds=seeds, guard=guard,
                               window=window)
    print(json.dumps({"status": final.get("status", "COMPLETED"), "verdict": final.get("verdict"),
                      "gates": final.get("gates")}, indent=1, default=str))
    return 3 if final.get("status") == "ABORTED_HARD_STOP" else 0


def cmd_smoke(args: argparse.Namespace) -> int:
    device = torch.device("cpu")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = H.check_output_dir(Path(args.out) / "smoke" / stamp)
    cfg = H.profile("smoke")
    corpus_dir = out / "corpus"
    t0 = time.monotonic()
    try:
        if args.synthetic:
            raise FileNotFoundError("synthetic requested")
        corpus_mod.build_corpus(corpus_dir, cfg.tokens_per_run + cfg.tokens_per_step, seq_len=cfg.seq_len,
                                test_per_domain=8, val_per_domain=4, max_docs_per_source=300)
    except FileNotFoundError as exc:
        print(f"[smoke] local sources unavailable ({exc}); using a synthetic corpus", file=sys.stderr)
        corpus_mod.write_synthetic_corpus(corpus_dir, cfg.model.vocab_size, cfg.seq_len,
                                          cfg.tokens_per_run + cfg.tokens_per_step, 8)
    final = run_experiment(cfg, corpus_dir, out, device, smoke=True)
    print(json.dumps({"out": str(out), "wall_s": round(time.monotonic() - t0, 1),
                      "smoke_computed_verdict": final["smoke_computed_verdict"], "gates": final["gates"],
                      "statistics": {k: final["statistics"][k] for k in ("delta_kv_A", "delta_kv_B", "g1_diff_ci95",
                                                                         "g2_log_ppl_diff_ci95")}},
                     indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare-corpus")
    p.add_argument("--out", default=str(DATA_ROOT / "corpus"))
    p.add_argument("--train-tokens", type=int, required=True)
    p.add_argument("--seq-len", type=int, default=H.PREREG_PROFILE.seq_len)
    p.add_argument("--test-per-domain", type=int, default=128)
    p.add_argument("--val-per-domain", type=int, default=64)
    p.add_argument("--max-docs-per-source", type=int, default=None)
    p.set_defaults(func=cmd_prepare)
    p = sub.add_parser("plan")
    p.add_argument("--profile", default="prereg")
    p.add_argument("--tokens-per-run", type=int, default=H.PREREG_PROFILE.tokens_per_run)
    p.add_argument("--arms", default=",".join(H.ARMS))
    p.add_argument("--seeds", default=",".join(map(str, H.SEEDS)))
    p.add_argument("--model-size", choices=sorted(MODEL_SIZES), default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser("run")
    p.add_argument("--profile", default="prereg")
    p.add_argument("--tokens-per-run", type=int, default=None)
    p.add_argument("--corpus", default=str(DATA_ROOT / "corpus"))
    p.add_argument("--out", default=str(DATA_ROOT / "runs"))
    p.add_argument("--arms", default=",".join(H.ARMS))
    p.add_argument("--seeds", default=",".join(map(str, H.SEEDS)))
    p.add_argument("--model-size", choices=sorted(MODEL_SIZES), default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--max-estimated-hours", type=float, default=3.5)
    p.add_argument("--owner-approved-over-budget", action="store_true")
    p.add_argument("--window-utc", default=None, help="daily run window, e.g. 07:00-16:30 (hard stop)")
    p.add_argument("--allow-window-overrun", action="store_true",
                   help="start even if the central estimate exceeds the time left in the window")
    p.add_argument("--dry-run", action="store_true", help="validate everything and print the plan; no GPU")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("analyze-e7b2")
    p.add_argument("--runs", required=True, help="directory with eval_A/B_seed*.json receipts")
    p.add_argument("--delta", type=float, default=e7b2_plan.DEFAULT_DELTA)
    p.add_argument("--resamples", type=int, default=10_000)
    p.set_defaults(func=cmd_analyze_e7b2)
    p = sub.add_parser("smoke")
    p.add_argument("--out", default=str(DATA_ROOT))
    p.add_argument("--synthetic", action="store_true", help="skip local sources, use random tokens")
    p.set_defaults(func=cmd_smoke)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
