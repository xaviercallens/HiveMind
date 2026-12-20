#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E-JEPAX-BQ: seeded re-score of a JEPA-X sci checkpoint, with no training.

Pre-registered in docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md. Reproduces the warm-baseline evaluation of
`jepa_x_v2_autonomous_improvement_loop.run_v2_improvement_for_sci_domain` (same backbone, ker(V_0) calibration,
checkpoint loading, 8 test tasks, 8 samples, 4 repair samples, latent retrieval), then repeats the two-turn
evaluation under several `torch.manual_seed` values. Reports the published composite (local projects at 1.0, as the
loop hard-codes it), the corrected composite (the actual `spec['local_checks']` result) and the model-dependent part.

X3-0 (docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md): for quantum it also reports `composite_x3_0`, where the 15 points
are the oracle sample pass rate (see quantum_x3_oracle.py). `--task-bank x3` scores the 48-task held-out bank; the
file-presence composite is not reported there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(SCRIPTS.parent / "src") not in sys.path:
    sys.path.insert(0, str(SCRIPTS.parent / "src"))


def local_pass_rate(local_checks) -> float | None:
    """Actual pass rate of a domain's local-project checks (None when the structure is not understood)."""
    if isinstance(local_checks, dict):
        for key in ("pytest_passed", "passed", "ok", "all_passed"):
            if key in local_checks and isinstance(local_checks[key], bool):
                return 1.0 if local_checks[key] else 0.0
        for key in ("pass_rate", "local_project_pass_rate"):
            if isinstance(local_checks.get(key), (int, float)):
                return float(local_checks[key])
        vals = [v for v in local_checks.values() if isinstance(v, dict)]
        if vals:
            rates = [local_pass_rate(v) for v in vals]
            rates = [r for r in rates if r is not None]
            return sum(rates) / len(rates) if rates else None
    if isinstance(local_checks, list) and local_checks:
        rates = [local_pass_rate(v) for v in local_checks]
        rates = [r for r in rates if r is not None]
        return sum(rates) / len(rates) if rates else None
    return None


def composite(t1: float, t2: float, sym: float, local: float) -> float:
    import jepa_x_v2_autonomous_improvement_loop as loop

    return loop.compute_v2_composite_score(oracle_passk_turn1=t1, oracle_passk_turn2_repair=t2, sym_r5=sym,
                                           local_project_pass_rate=local)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True, choices=["bio", "quantum", "phys"])
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--repair-samples", type=int, default=4)
    ap.add_argument("--min-free-vram-mib", type=int, default=11800)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--task-bank", choices=["legacy", "x3"], default="legacy",
                    help="x3: the X3-0 bank of 48 held-out quantum tasks (quantum only)")
    args = ap.parse_args(argv)
    x3 = args.task_bank == "x3"
    if x3 and args.domain != "quantum":
        ap.error("--task-bank x3 is for --domain quantum only")
    x3o = None
    if args.domain == "quantum":
        import quantum_x3_oracle as x3o

        x3o.probe_toolchain()  # fail closed before any GPU work

    import torch

    import jepa_x_v2_autonomous_improvement_loop as loop
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        load_run7_backbone,
        wrap_backbone_thin_projected_lora,
    )
    from run_jepa_leanlm_run8_overnight_limits_t4 import load_disjoint_lambada_calibration
    from run_jepa_leanlm_scaleup_run5_t4 import check_vram_guard, evict_local_ollama_if_loaded, load_wikitext2_disjoint_prose
    import run_jepa_x_sci_specialist_p0_t4 as sci_t

    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")
    t_start = time.time()
    evict_local_ollama_if_loaded()
    loop.wait_for_polite_t4_window(min_free_mib=args.min_free_vram_mib, max_wait_s=7200.0, label=f"rescore_{args.domain}")
    check_vram_guard(f"rescore_{args.domain}_start")

    spec = loop._load_v2_domain_spec(args.domain, seed=20261203)
    test_tasks = [t for t in spec["tasks"] if t.split == "test"]
    actual_local = local_pass_rate(spec.get("local_checks"))
    verify_fn = spec["verify_fn"]
    if x3:
        from quantum_x3_task_bank import QUANTUM_X3_TASKS

        test_tasks, verify_fn = list(QUANTUM_X3_TASKS), x3o.verify_x3_task

    d0_wiki, _d_wiki_test, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada_eval, _ = load_lambada_prose_eval(n_eval=128)
    d0_lambada_cal, _ = load_disjoint_lambada_calibration(eval_passages=d_lambada_eval, n_cal=128)
    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=True)
    lora_modules = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, list(d0_wiki) + list(d0_lambada_cal), lora_modules,
                                                      eval_batch_size=2)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("lora_state_dict") or {}
    loaded = 0
    with torch.no_grad():
        for k, m in lora_modules.items():
            m.set_v0(v0_map[k])
            if k in sd:
                m.lora_A.copy_(sd[k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                m.lora_B.copy_(sd[k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
                m.project_in_place()
                loaded += 1
            m.active = True
    if loaded == 0:
        raise SystemExit("no LoRA module matched the checkpoint: refusing to score the bare backbone")
    model.eval()

    retr = sci_t.eval_latent_retrieval_and_rankme(model, tok, spec["eval_128"], spec["symmetry_fn"], eval_bs=2)
    sym = float(retr["symmetry_renamed_pure_latent"]["recall_at_5"])
    per_seed = []
    for s in args.seeds:
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        ev = loop.eval_compiler_loop_two_turn(model, tok, test_tasks, verify_fn, domain=args.domain,
                                              num_samples=args.num_samples, repair_samples=args.repair_samples,
                                              label=f"rescore_{args.domain}_seed{s}")
        t1, t2 = float(ev["summary"]["turn1_pass_at_k"]), float(ev["summary"]["turn2_repair_pass_at_k"])
        per_seed.append({
            "seed": s, "turn1_pass_at_k": t1, "turn2_repair_pass_at_k": t2,
            "solved_turn1": [p["task_id"] for p in ev.get("per_task", []) if p.get("turn1_passed")],
            "solved_turn2": [p["task_id"] for p in ev.get("per_task", []) if p.get("turn2_repair_passed")],
            "composite_published": None if x3 else composite(t1, t2, sym, 1.0),
            "composite_corrected": (None if x3 or actual_local is None else composite(t1, t2, sym, actual_local)),
            "model_dependent_of_85": round(40 * t1 + 30 * t2 + 15 * sym, 2),
        })
        if x3o is not None:
            rate = x3o.sample_pass_rate(ev.get("per_task", []), args.num_samples)
            per_seed[-1]["oracle_sample_pass_rate"] = rate
            per_seed[-1]["composite_x3_0"] = x3o.x3_composite(t1, t2, sym, rate)
            per_seed[-1]["turn1_n_passed"] = {p["task_id"]: p["turn1_n_passed"] for p in ev.get("per_task", [])}
        print(json.dumps(per_seed[-1]), flush=True)
        args.out.write_text(json.dumps({"partial": True, "per_seed": per_seed}, indent=1), encoding="utf-8")

    pub = [r["composite_published"] for r in per_seed if r["composite_published"] is not None]
    target = None if x3 else {"bio": 94.0, "quantum": 51.0, "phys": 85.0}[args.domain]
    pub_mean = round(sum(pub) / len(pub), 2) if pub else None
    x3_vals = [r.get("composite_x3_0") for r in per_seed]
    x3_mean = None if any(v is None for v in x3_vals) else round(sum(x3_vals) / len(x3_vals), 2)
    if not x3:
        verdict = "MET_AND_STABLE" if pub_mean >= target else "NOT_MET"
    else:
        complete = x3_mean is not None and len(args.seeds) >= 5 and len(test_tasks) >= x3o.MIN_TASKS
        verdict = "BASELINE_RECORDED" if complete else "NOT_RUN"
    receipt = {
        "schema": "hivemind.jepa_x.rescore.v1",
        "experiment_id": "E-JEPAX3-X3-0" if x3 else "E-JEPAX-BQ",
        "preregistration": ("docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md" if x3
                            else "docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md"),
        "task_bank": args.task_bank,
        "composite_x3_0_mean": x3_mean,
        "domain": args.domain,
        "checkpoint": str(args.checkpoint),
        "lora_modules_loaded": loaded,
        "n_test_tasks": len(test_tasks),
        "num_samples": args.num_samples,
        "repair_samples": args.repair_samples,
        "sym_r5": sym,
        "rankme": retr.get("rankme"),
        "local_checks_actual_pass_rate": actual_local,
        "local_checks_raw": spec.get("local_checks"),
        "per_seed": per_seed,
        "composite_published_mean": pub_mean,
        "composite_published_range": [min(pub), max(pub)] if pub else None,
        "target_mean_ge": target,
        "verdict": verdict,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    args.out.write_text(json.dumps(receipt, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("domain", "task_bank", "composite_published_mean", "composite_x3_0_mean",
                                              "local_checks_actual_pass_rate", "verdict")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
