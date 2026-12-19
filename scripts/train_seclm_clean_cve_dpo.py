#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""SecLM CVE DPO refresh on a CLEAN training split, with validation selection and a generation guard.

Why (audit 13-18 Dec): the published CVE reward AUROC of SecLM 7B (0.9375) fell to **0.926** [0.897, 0.951] on the 145 test
pairs that have no near-duplicate in the training split, and the 7B model had been refined after a first look at the test
pairs. Christmas target: >= 0.94 on those 145 pairs. This stage:

  * removes from the TRAIN split every pair whose prompt or chosen code is >= 0.7 similar (char 5-gram Jaccard) to any
    VALIDATION or TEST pair, so the model cannot be rewarded for having seen a copy of a held-out item;
  * trains token-level DPO (reference = the base model, adapters off, exactly as the published metric defines the
    implicit reward) with a chosen-NLL anchor of 1.0 and a small lr, which the 18 Dec pass-rate checks showed is what
    keeps generation from regressing;
  * selects on the 200 VALIDATION pairs (never the test pairs);
  * scores the test pairs once: all 200 and the 145 clean ones, with a paired pair-bootstrap delta against the start;
  * guards generation: real ASan/PoC Pass@8 on the SecLM test tasks, start vs trained.

``--build-clean-cache`` does the CPU-only dedup (a few minutes) and writes the index lists the training run reads.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import rescore_cve_dpo_dedup as cve

CKPT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
START_CKPT = "jepa_seclm_7b_nf4_p0.pt"
SIM = 0.7
SEED = 20261219
SELECT_MARGIN = 0.003
PROSE_DELTA_MAX = 0.005
TARGET_CLEAN_AUROC = 0.94
GENERATION_TOLERANCE_TASKS = 1  # trained may solve at most this many fewer of the 8 test tasks than the start


def build_clean_cache(out: Path, sim: float = SIM) -> dict[str, Any]:
    """CPU only. Train indices to drop, and the indices of the clean test pairs (same definition as the 13 Dec audit)."""
    from run_jepa_leanlm_run7_t4 import load_cybernative_cve_dpo_splits

    tr, va, te = load_cybernative_cve_dpo_splits(n_val=200, n_test=200, seed=20261201)
    tr_p = [cve.shingles(r["prompt"]) for r in tr]
    tr_c = [cve.shingles(r["chosen"]) for r in tr]
    drop: set[int] = set()
    for held in (va, te):
        for r in held:
            p, c = cve.shingles(r["prompt"]), cve.shingles(r["chosen"])
            for i in range(len(tr)):
                if i not in drop and (cve.jaccard(p, tr_p[i]) >= sim or cve.jaccard(c, tr_c[i]) >= sim):
                    drop.add(i)
    prof = cve.near_duplicate_profile(tr, te)  # against the ORIGINAL train, as in the 13 Dec audit
    te_clean = [i for i, p in enumerate(prof) if p["max_prompt_jaccard"] < sim and p["max_chosen_jaccard"] < sim]
    summary = {"schema": "hivemind.jepa_x2.seclm_clean_cve_cache/1", "sim_threshold": sim, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "train_dropped": sorted(drop), "n_train_dropped": len(drop), "n_train_clean": len(tr) - len(drop), "test_clean_idx": te_clean,
               "n_test_clean": len(te_clean)}
    out.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}), flush=True)
    return summary


def aurocs_np(rc: np.ndarray, rr: np.ndarray) -> float:
    """Unpaired AUROC as published: P(reward of a chosen > reward of a rejected), ties count 0.5."""
    d = rc[:, None] - rr[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def paired_delta_ci(rc0: np.ndarray, rr0: np.ndarray, rc1: np.ndarray, rr1: np.ndarray, *, n_boot: int = 10_000, seed: int = SEED) -> dict[str, Any]:
    """AUROC of model 1 minus model 0 on the same resampled pairs (pair bootstrap) with a 95 % CI."""
    rng = np.random.default_rng(seed)
    n = len(rc0)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[b] = aurocs_np(rc1[idx], rr1[idx]) - aurocs_np(rc0[idx], rr0[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"point": round(aurocs_np(rc1, rr1) - aurocs_np(rc0, rr0), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def auroc_with_ci(rc: np.ndarray, rr: np.ndarray, *, n_boot: int = 10_000, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(rc)
    vals = np.array([aurocs_np(rc[i], rr[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"n_pairs": n, "auroc": round(aurocs_np(rc, rr), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "pair_accuracy": round(float((rc > rr).mean()), 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clean-cache", type=Path, default=Path("/mnt/disks/disk-socrateai-local-1/hivemind_work/jepax_bq/seclm_clean_cache.json"))
    ap.add_argument("--build-clean-cache", action="store_true")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--sft-anchor", type=float, default=1.0)
    ap.add_argument("--skip-generation-check", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=CKPT_DIR / "x2_seclm_clean")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.build_clean_cache:
        build_clean_cache(args.clean_cache)
        return 0
    return run_training(args)


def run_training(args: argparse.Namespace) -> int:
    import torch
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        DPO_BETA,
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        completion_logprob_stats,
        compute_dpo_loss_from_logprobs,
        load_cybernative_cve_dpo_splits,
        load_run7_backbone,
        measure_max_p0_annihilation,
        precompute_cve_reference_logprobs,
        wrap_backbone_thin_projected_lora,
    )
    from run_jepa_leanlm_run8_overnight_limits_t4 import (
        load_disjoint_lambada_calibration,
    )
    from run_jepa_leanlm_scaleup_run5_t4 import (
        check_vram_guard,
        load_wikitext2_disjoint_prose,
    )
    from run_jepa_seclm_p0_t4 import (
        eval_asan_poc_passk,
        eval_texts_nll_per_item,
        evict_vram,
    )
    from seclm_cve_oracle_verifier import SECURITY_BENCHMARK_TASKS

    if not args.clean_cache.is_file():
        raise FileNotFoundError(f"missing {args.clean_cache}; run with --build-clean-cache first")
    cache = json.loads(args.clean_cache.read_text(encoding="utf-8"))
    tr_all, va, te = load_cybernative_cve_dpo_splits(n_val=200, n_test=200, seed=20261201)
    drop = set(cache["train_dropped"])
    tr = [r for i, r in enumerate(tr_all) if i not in drop]
    te_clean = cache["test_clean_idx"]
    if len(va) < 12 or len(te_clean) < 100:
        raise RuntimeError("validation or clean-test set too small")
    check_vram_guard("seclm_clean_cve")
    t_all = time.perf_counter()
    d0_wiki, d_wiki_test, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    lamb_eval, _ = load_lambada_prose_eval(n_eval=128)
    lamb_cal, _ = load_disjoint_lambada_calibration(eval_passages=lamb_eval, n_cal=128)
    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=True)
    lora = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, list(d0_wiki) + list(lamb_cal), lora, eval_batch_size=2)
    params = [p for m in lora.values() for p in (m.lora_A, m.lora_B)]

    def set_adapter(state: dict[str, Any] | None) -> int:
        n = 0
        with torch.no_grad():
            for k, m in lora.items():
                m.set_v0(v0_map[k])
                if state is not None and k in state:
                    m.lora_A.copy_(state[k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                    m.lora_B.copy_(state[k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
                    m.project_in_place()
                    n += 1
                m.active = state is not None
        return n

    def snapshot() -> dict[str, Any]:
        return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in lora.items()}

    def rewards(items: list[dict[str, str]], ref: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
        """Implicit DPO rewards beta * (log pi - log pi_ref) of chosen and rejected, the published metric's definition."""
        model.eval()
        pc, pr = [], []
        with torch.no_grad():
            for s in range(0, len(items), 2):
                sub = items[s : s + 2]
                prs = [r["prompt"] for r in sub]
                cs, _ = completion_logprob_stats(model, tok, prs, [r["chosen"] for r in sub])
                rs, _ = completion_logprob_stats(model, tok, prs, [r["rejected"] for r in sub])
                pc += cs.cpu().tolist()
                pr += rs.cpu().tolist()
        return (np.array([DPO_BETA * (a - b) for a, b in zip(pc, ref["chosen_sum"])]),
                np.array([DPO_BETA * (a - b) for a, b in zip(pr, ref["rejected_sum"])]))

    ck = torch.load(CKPT_DIR / START_CKPT, map_location="cpu", weights_only=False)
    start_state = ck["lora_state_dict"]
    ref_va = precompute_cve_reference_logprobs(model, tok, va, lora, batch_size=2)  # base model, adapters off
    ref_te = precompute_cve_reference_logprobs(model, tok, te, lora, batch_size=2)
    set_adapter(None)
    base_wiki = eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2)
    base_lamb = eval_texts_nll_per_item(model, tok, lamb_eval, batch_size=2)
    matched = set_adapter(start_state)
    if matched == 0:
        raise RuntimeError("no adapter module matched the SecLM checkpoint")
    test_tasks = [t for t in SECURITY_BENCHMARK_TASKS if t.split == "test"]
    gen_start = None
    if not args.skip_generation_check:
        torch.manual_seed(1)
        gen_start = eval_asan_poc_passk(model, tok, test_tasks, num_samples=8, label="seclm_start")["summary"]
    va0c, va0r = rewards(va, ref_va)
    te0c, te0r = rewards(te, ref_te)
    best_val = aurocs_np(va0c, va0r)
    history = [{"step": 0, "val_auroc": round(best_val, 4)}]
    best_state, best_step = snapshot(), 0
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    rng = random.Random(SEED)
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            item = tr[rng.randrange(len(tr))]
            pr, ch, rj = [item["prompt"]], [item["chosen"]], [item["rejected"]]
            with torch.no_grad():
                for m in lora.values():
                    m.active = False
                ref_cs, _ = completion_logprob_stats(model, tok, pr, ch)
                ref_rs, _ = completion_logprob_stats(model, tok, pr, rj)
                for m in lora.values():
                    m.active = True
            pol_cs, pol_cm = completion_logprob_stats(model, tok, pr, ch)
            pol_rs, _ = completion_logprob_stats(model, tok, pr, rj)
            loss, _ = compute_dpo_loss_from_logprobs(pol_cs, pol_rs, ref_cs, ref_rs, pol_cm, beta=DPO_BETA, sft_anchor=args.sft_anchor)
            (loss / 2.0).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        for m in lora.values():
            m.project_in_place()
        if step % args.eval_every == 0 or step == args.steps:
            evict_vram()
            vc, vr = rewards(va, ref_va)
            v = aurocs_np(vc, vr)
            history.append({"step": step, "val_auroc": round(v, 4), "val_pair_acc": round(float((vc > vr).mean()), 4), "loss": round(float(loss.detach()), 4)})
            print(f"[seclm_clean] step {step} val AUROC {v:.4f} (best {best_val:.4f})", flush=True)
            if v > best_val + SELECT_MARGIN:
                best_val, best_state, best_step = v, snapshot(), step
            model.train()
    set_adapter(best_state)
    intr = float(measure_max_p0_annihilation(lora, v0_map))
    wd = ld = None
    if best_step > 0:
        wd = float(sum(a - b for a, b in zip(eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2), base_wiki)) / len(base_wiki))
        ld = float(sum(a - b for a, b in zip(eval_texts_nll_per_item(model, tok, lamb_eval, batch_size=2), base_lamb)) / len(base_lamb))
    gate_zero_forget = bool(intr < 1e-5 and (best_step == 0 or (wd <= PROSE_DELTA_MAX and ld <= PROSE_DELTA_MAX)))
    te1c, te1r = rewards(te, ref_te)
    clean = np.array(te_clean)
    gen_trained = None
    if not args.skip_generation_check:
        torch.manual_seed(1)
        gen_trained = eval_asan_poc_passk(model, tok, test_tasks, num_samples=8, label="seclm_trained")["summary"]
    res: dict[str, Any] = {
        "schema": "hivemind.jepa_x2.seclm_clean_cve/1", "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED, "lr": args.lr, "sft_anchor": args.sft_anchor, "steps": args.steps, "sim_threshold": SIM,
        "n_train_clean": len(tr), "n_train_dropped": len(drop), "n_val": len(va), "n_test": len(te), "n_test_clean": len(clean),
        "history": history, "selected_step": best_step, "p0_annihilation": intr, "wiki_delta": wd, "lambada_delta": ld,
        "zero_forget_gate": gate_zero_forget, "adapter_modules_matched": matched,
        "test_all_200": {"start": auroc_with_ci(te0c, te0r), "trained": auroc_with_ci(te1c, te1r), "delta": paired_delta_ci(te0c, te0r, te1c, te1r)},
        "test_clean_145": {"start": auroc_with_ci(te0c[clean], te0r[clean]), "trained": auroc_with_ci(te1c[clean], te1r[clean]),
                           "delta": paired_delta_ci(te0c[clean], te0r[clean], te1c[clean], te1r[clean])},
        "generation_asan_poc": {"start": gen_start, "trained": gen_trained},
        "per_pair_test_rewards": {"start_chosen": te0c.round(4).tolist(), "start_rejected": te0r.round(4).tolist(),
                                  "trained_chosen": te1c.round(4).tolist(), "trained_rejected": te1r.round(4).tolist()},
    }
    ok_gen = (args.skip_generation_check or (gen_trained["solved_tasks"] >= gen_start["solved_tasks"] - GENERATION_TOLERANCE_TASKS))
    tc = res["test_clean_145"]
    res["verdict"] = {
        "target_clean_auroc_ge_0.94": bool(tc["trained"]["auroc"] >= TARGET_CLEAN_AUROC),
        "delta_ci_lo_gt_0": bool(tc["delta"]["ci95"][0] > 0),
        "zero_forget": gate_zero_forget, "generation_not_regressed": bool(ok_gen), "state_selected": best_step > 0,
    }
    res["verdict"]["usable"] = bool(res["verdict"]["state_selected"] and gate_zero_forget and ok_gen and res["verdict"]["delta_ci_lo_gt_0"])
    if res["verdict"]["usable"]:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        outp = args.out_dir / "jepa_seclm_clean_cve_dpo_7b_p0.pt"
        torch.save({"lora_state_dict": best_state, "source": "x2_seclm_clean_cve", "selected_step": best_step, "start_checkpoint": START_CKPT}, outp)
        res["checkpoint"] = str(outp)
    res["elapsed_seconds"] = round(time.perf_counter() - t_all, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"event": "seclm_clean_done", "verdict": res["verdict"], "clean_145": tc["trained"], "delta": tc["delta"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
