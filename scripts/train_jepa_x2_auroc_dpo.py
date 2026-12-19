#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""AUROC-oriented preference training for Rust / Bio / Quantum specialists (Agora Hermes wave 3, JEPA-X²).

Honest R0 (PR #1180) showed that none of the warm-start adapters separates oracle-verified code from oracle-rejected
near-misses better than the base model (paired delta -0.020, +0.056, -0.003). This stage trains on exactly that contrast:

  * pairs = (oracle-verified candidate, oracle-rejected near-miss) for the SAME task, built from TRAIN tasks only;
  * loss = DPO against the start checkpoint as frozen reference (+ the small chosen-NLL anchor of Run 7);
  * selection = AUROC of mean token log-probability on the VALIDATION tasks (>= 12), never the test tasks;
  * gate = prose-NLL drift <= +0.005 and ||BAV0^T|| < 1e-5, as everywhere else in JEPA-X;
  * test = the 8 historical tasks scored ONCE (task-cluster bootstrap CI, paired delta vs start and vs base), plus the
    12 new test tasks of the B2 banks as a report-only extension.

``--build-cache-only`` builds and oracle-labels every candidate set on CPU (no model) so that GPU time is never spent
labelling; training refuses to start without the cache.
"""

from __future__ import annotations

import argparse
import hashlib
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

import build_jepa_x2_oracle_candidates as cb

CKPT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
DEFAULT_CACHE = Path("/mnt/disks/disk-socrateai-local-1/hivemind_work/jepax_bq/x2_dpo_cache")
START = {"rust_verus": "jepa_rustlm_7b_nf4_p0.pt", "bio": "jepa_bio_v2_7b_p0.pt", "quantum": "jepa_quantumlm_7b_nf4_p0.pt",
         "quantum_combo": "jepa_quantumlm_7b_nf4_p0.pt"}
AGORA_Q_DIR = Path("/mnt/disks/disk-socrateai-local-1/agora_control/quantum_repo_w17/solvers/quantumlm_loop")
EVAL_DEDUP_JACCARD = 0.85
SPLITS = ("train", "val", "test", "ext")
OPTIONAL_SPLITS = ("agora",)  # report-only blind test of the Agora/Alice & Bob line (quantum_combo only)
SEED = 20261218
MIN_VAL_TASKS = 12
PAIRS_PER_TASK = 10
SELECT_MARGIN = 0.005  # a validation AUROC must beat the best so far by more than this
PROSE_DELTA_MAX = 0.005


def agora_quantum_tasks(qv: Any, eval_refs: list[str]) -> dict[str, list[Any]]:
    """Agora's held-out-style Quantum tasks (same schema as ours) as QuantumBenchmarkTask, checked with OUR oracle.

    A task is kept only if its reference passes and its wrong code fails the local oracle (invalid tasks are dropped and
    counted), and, for the splits that train, only if its reference is < 0.85 similar (char 5-gram Jaccard) to every
    reference of OUR val/test/ext tasks (no leakage into our blind sets). Their test_ext/validation tasks are kept as
    their own blind sets and are never used for training.
    """
    out: dict[str, list[Any]] = {"train": [], "val": [], "agora": []}
    eval_sh = [cb.shingles(r) for r in eval_refs]
    dropped = {"invalid_oracle": 0, "leaks_into_our_eval": 0}
    for fname, split_map in (("amendment_q1_tasks.json", {"train": "train", "validation": "val", "test_ext": "agora"}),
                             ("ood_w5_tasks.json", {"validation": "val", "test_ext": "agora"})):
        for r in json.loads((AGORA_Q_DIR / "tasks" / fname).read_text(encoding="utf-8")):
            bucket = split_map.get(r["split"])
            if bucket is None:
                continue
            task = qv.QuantumBenchmarkTask(task_id=f"agora_{r['task_id']}", split=bucket, category=r["domain"], title=r.get("title", ""),
                                           prompt=r["prompt"], reference_code=r["reference_code"], wrong_code=r["wrong_code"],
                                           test_harness=r["test_harness"])
            if not (qv.verify_quantum_task(task, task.reference_code).get("passed") and not qv.verify_quantum_task(task, task.wrong_code).get("passed")):
                dropped["invalid_oracle"] += 1
                continue
            if bucket == "train":
                sh = cb.shingles(task.reference_code)
                if any(cb.jaccard(sh, e) >= EVAL_DEDUP_JACCARD for e in eval_sh):
                    dropped["leaks_into_our_eval"] += 1
                    continue
            out[bucket].append(task)
    out["dropped"] = [dropped]  # type: ignore[assignment]
    return out


def agora_shard_pairs(blocked_refs: list[str], skip_task_ids: set[str]) -> list[dict[str, str]]:
    """Agora's Python 2-turn triples (chosen = oracle-verified on the other machine, rejected = failed turn 1) as DPO pairs.

    Alice & Bob SDK items need a provider that is not installed here, so the labels are the other machine's
    (``source = agora_shard``, external oracle). Dropped: shard items whose task is one of Agora's own tasks (already
    counted), and any item whose chosen code is >= 0.85 similar to a reference we hold out.
    """
    blocked = [cb.shingles(r) for r in blocked_refs]
    pairs: list[dict[str, str]] = []
    for f in sorted((AGORA_Q_DIR / "shards").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("language", "python") != "python" or not r.get("oracle_verified"):
                continue
            rej = r.get("rejected_turn1_code") or r.get("rejected_hard_negative")
            if not rej or not r.get("chosen_code") or r["task_id"] in skip_task_ids or f"agora_{r['task_id']}" in skip_task_ids:
                continue
            sh = cb.shingles(r["chosen_code"])
            if any(cb.jaccard(sh, b) >= EVAL_DEDUP_JACCARD for b in blocked):
                continue
            pairs.append({"task_id": f"shard_{r['task_id']}", "prompt": r["prompt"], "chosen": r["chosen_code"], "rejected": rej,
                          "source": "agora_shard", "wave": r.get("wave", f.stem)})
    return pairs


def domain_tasks(domain: str) -> dict[str, Any]:
    """Task lists per split plus the oracle functions. Test = the 8 historical tasks of R0; ext = the new B2 test tasks."""
    if domain == "rust_verus":
        import rust_verus_b2_task_bank as bank
        import rust_verus_oracle_verifier as rv

        orig, b2 = rv.VERUS_BENCHMARK_TASKS, bank.VERUS_B2_TASKS
        return {
            "train": [t for t in orig if t.split == "train"], "val": [t for t in b2 if t.split == "val"],
            "test": [t for t in orig if t.split == "test"], "ext": [t for t in b2 if t.split == "test"], "kind": "rust",
        }
    if domain == "quantum":
        import quantum_b2_task_bank as bank
        import quantumlm_oracle_verifier as qv

        orig, b2 = qv.QUANTUM_BENCHMARK_TASKS, bank.QUANTUM_B2_TASKS
        return {
            "train": [t for t in orig if t.split == "train"], "val": [t for t in b2 if t.split == "val"],
            "test": [t for t in orig if t.split == "test"], "ext": [t for t in b2 if t.split == "test"],
            "kind": "python", "verify": qv.verify_quantum_task,
        }
    if domain == "quantum_combo":
        import quantum_b2_task_bank as bank
        import quantumlm_oracle_verifier as qv

        orig, b2 = qv.QUANTUM_BENCHMARK_TASKS, bank.QUANTUM_B2_TASKS
        ours = {"train": [t for t in orig if t.split == "train"], "val": [t for t in b2 if t.split == "val"],
                "test": [t for t in orig if t.split == "test"], "ext": [t for t in b2 if t.split == "test"]}
        ag = agora_quantum_tasks(qv, [t.reference_code for k in ("val", "test", "ext") for t in ours[k]])
        return {
            "train": ours["train"] + ag["train"], "val": ours["val"] + ag["val"], "test": ours["test"], "ext": ours["ext"],
            "agora": ag["agora"], "kind": "python", "verify": qv.verify_quantum_task, "agora_dropped": ag["dropped"][0],
            "shard_blocked_refs": [t.reference_code for k in ("val", "test", "ext") for t in ours[k]]
                                  + [t.reference_code for t in ag["val"] + ag["agora"]],
            "shard_skip_ids": {t.task_id for t in ag["train"] + ag["val"] + ag["agora"]},
        }
    if domain == "bio":
        import biolm_b2_task_bank as bank
        import biolm_oracle_verifier as bv

        orig, b2 = bv.BIO_BENCHMARK_TASKS, bank.BIO_B2_TASKS
        return {
            "train": [t for t in orig if t.split == "train"] + [t for t in b2 if t.split == "train"],
            "val": [t for t in b2 if t.split == "validation"], "test": [t for t in orig if t.split == "test"],
            "ext": [t for t in b2 if t.split == "test_ext"], "kind": "python", "verify": bv.verify_biolm_code_task,
        }
    raise ValueError(f"unknown domain {domain!r}")


def build_split_candidates(domain: str, split: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Oracle-labelled candidates for one split. Train tasks keep everything; the other splits are deduplicated vs train."""
    tasks = cfg[split]
    if cfg["kind"] == "rust":
        return cb.rust_candidates_for(tasks, cfg["train"], dedup=(split != "train"))
    return cb.python_candidates_for(tasks, cfg["train"], cfg["verify"], dedup=(split != "train"))


def cache_path(cache_dir: Path, domain: str, split: str) -> Path:
    return cache_dir / f"{domain}_{split}.json"


def build_cache(domains: list[str], cache_dir: Path) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for d in domains:
        cfg = domain_tasks(d)
        if "shard_blocked_refs" in cfg:
            sp = agora_shard_pairs(cfg["shard_blocked_refs"], cfg["shard_skip_ids"])
            (cache_dir / f"{d}_shard_pairs.json").write_text(json.dumps({"n": len(sp), "pairs": sp}) + "\n", encoding="utf-8")
            summary[f"{d}/shard_pairs"] = {"n": len(sp), "agora_dropped": cfg["agora_dropped"]}
            print(f"cache {d}/shard_pairs: {summary[f'{d}/shard_pairs']}", flush=True)
        for split in (*SPLITS, *[s for s in OPTIONAL_SPLITS if s in cfg]):
            rows = build_split_candidates(d, split, cfg)
            pos, neg = sum(r["passed"] for r in rows), sum(not r["passed"] for r in rows)
            sha = hashlib.sha256(json.dumps([[r["task_id"], r["body"], r["passed"]] for r in rows]).encode()).hexdigest()
            cache_path(cache_dir, d, split).write_text(json.dumps({"tasks": len(cfg[split]), "sha256": sha, "rows": rows}) + "\n", encoding="utf-8")
            summary[f"{d}/{split}"] = {"tasks": len(cfg[split]), "n": len(rows), "pass": pos, "fail": neg, "sha256": sha[:16]}
            print(f"cache {d}/{split}: {summary[f'{d}/{split}']}", flush=True)
    return summary


def load_cache(cache_dir: Path, domain: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        p = cache_path(cache_dir, domain, split)
        if not p.is_file():
            raise FileNotFoundError(f"missing candidate cache {p}; run with --build-cache-only first")
        out[split] = json.loads(p.read_text(encoding="utf-8"))["rows"]
    for split in OPTIONAL_SPLITS:  # present only for quantum_combo
        p = cache_path(cache_dir, domain, split)
        if p.is_file():
            out[split] = json.loads(p.read_text(encoding="utf-8"))["rows"]
    sp = cache_dir / f"{domain}_shard_pairs.json"
    if sp.is_file():
        out["shard_pairs"] = json.loads(sp.read_text(encoding="utf-8"))["pairs"]
    return out


def make_pairs(train_rows: list[dict[str, Any]], *, per_task: int = PAIRS_PER_TASK, seed: int = SEED) -> list[dict[str, str]]:
    """(chosen = oracle-pass, rejected = oracle-fail) pairs within each train task, capped per task."""
    rng = random.Random(seed)
    pairs: list[dict[str, str]] = []
    for tid in sorted({r["task_id"] for r in train_rows}):
        pos = [r for r in train_rows if r["task_id"] == tid and r["passed"]]
        neg = [r for r in train_rows if r["task_id"] == tid and not r["passed"]]
        combos = [(p, n) for p in pos for n in neg]
        rng.shuffle(combos)
        pairs += [{"task_id": tid, "prompt": p["prompt"], "chosen": p["body"], "rejected": n["body"]} for p, n in combos[:per_task]]
    rng.shuffle(pairs)
    return pairs


LENGTH_MATCH_DEV = 0.15  # a pair is "length-matched" if the verified and the rejected body differ by at most 15 % in characters


def length_controlled(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """AUROC that cannot be explained by code length: only (verified, rejected) pairs of the SAME task are compared.

    ``within_task``: all same-task pairs. ``length_matched``: those whose character lengths differ by <= 15 %.
    (Audit 18 Dec: code length alone separates pass from fail with AUROC up to 0.68 in these candidate sets.)
    """
    def pair_auroc(pairs: list[tuple[float, float]]) -> float | None:
        return round(sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs), 4) if pairs else None

    allp, matched = [], []
    for tid in sorted({r["task_id"] for r in rows}):
        pos = [r for r in rows if r["task_id"] == tid and r["passed"]]
        neg = [r for r in rows if r["task_id"] == tid and not r["passed"]]
        for p_ in pos:
            for n_ in neg:
                allp.append((p_[key], n_[key]))
                if abs(len(p_["body"]) / max(1, len(n_["body"])) - 1.0) <= LENGTH_MATCH_DEV:
                    matched.append((p_[key], n_[key]))
    return {"within_task": pair_auroc(allp), "n_pairs": len(allp), "length_matched": pair_auroc(matched), "n_matched_pairs": len(matched)}


def val_auroc(rows: list[dict[str, Any]], key: str) -> float:
    return cb.auroc([r[key] for r in rows if r["passed"]], [r[key] for r in rows if not r["passed"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domains", nargs="+", default=["rust_verus", "quantum", "bio"], choices=sorted(START))
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--steps", type=int, default=60, help="optimizer steps per domain (2 pairs x 2 accumulation each)")
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-anchor", type=float, default=None,
                    help="weight of the chosen-NLL anchor (Run 7 default 0.1; the 18 Dec pass-rate check showed that 0.1 lets generation regress)")
    ap.add_argument("--gpu-budget-seconds", type=float, default=3600.0, help="per domain")
    ap.add_argument("--eval-only-dir", type=Path, default=None,
                    help="no training: score the checkpoints already saved here (jepa_<domain>_auroc_dpo_7b_p0.pt) with the length-controlled metrics")
    ap.add_argument("--compare-checkpoint", type=Path, default=None,
                    help="an already trained checkpoint to score on the same sets (e.g. the Quantum-only DPO) for a paired comparison")
    ap.add_argument("--out-dir", type=Path, default=CKPT_DIR / "x2_auroc_dpo")
    ap.add_argument("--checkpoint-every", type=int, default=0, help="resumable checkpoint every N steps (0 = off)")
    ap.add_argument("--resume-from", type=Path, default=None, help="resume a single domain from this checkpoint (same run only)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.build_cache_only:
        summary = build_cache(args.domains, args.cache_dir)
        args.out.write_text(json.dumps({"schema": "hivemind.jepa_x2.auroc_dpo_cache/1", "summary": summary}, indent=1) + "\n", encoding="utf-8")
        return 0
    return run_training(args)


def run_training(args: argparse.Namespace) -> int:
    import torch
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        completion_logprob_stats,
        compute_dpo_loss_from_logprobs,
        load_run7_backbone,
        measure_max_p0_annihilation,
        wrap_backbone_thin_projected_lora,
    )
    from run_jepa_leanlm_run8_overnight_limits_t4 import (
        load_disjoint_lambada_calibration,
    )
    from run_jepa_leanlm_scaleup_run5_t4 import (
        check_vram_guard,
        load_wikitext2_disjoint_prose,
    )
    from run_jepa_seclm_p0_t4 import eval_texts_nll_per_item, evict_vram

    caches = {d: load_cache(args.cache_dir, d) for d in args.domains}  # fail before touching the GPU
    check_vram_guard("x2_auroc_dpo")
    t_all = time.perf_counter()
    d0_wiki, d_wiki_test, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    lamb_eval, _ = load_lambada_prose_eval(n_eval=128)
    lamb_cal, _ = load_disjoint_lambada_calibration(eval_passages=lamb_eval, n_cal=128)
    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=True)
    lora = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, list(d0_wiki) + list(lamb_cal), lora, eval_batch_size=2)
    params = [p for m in lora.values() for p in (m.lora_A, m.lora_B)]

    def set_adapter(state: dict[str, Any] | None) -> int:
        """Load a lora_state_dict (None = adapters inactive = base model); returns modules matched."""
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

    def score(rows: list[dict[str, Any]], key: str) -> None:
        model.eval()
        with torch.no_grad():
            for s in range(0, len(rows), 2):
                sub = rows[s : s + 2]
                _, mean_lp = completion_logprob_stats(model, tok, [r["prompt"] for r in sub], [r["body"] for r in sub],
                                                      max_prompt_tokens=512, max_comp_tokens=288)
                for r, v in zip(sub, mean_lp.cpu().tolist()):
                    r[key] = float(v)

    set_adapter(None)
    base_wiki = eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2)
    base_lamb = eval_texts_nll_per_item(model, tok, lamb_eval, batch_size=2)
    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x2.auroc_dpo/1", "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED, "lr": args.lr, "beta": args.beta, "sft_anchor": args.sft_anchor, "steps": args.steps, "domains": {},
    }
    for domain in args.domains:
        t_dom = time.perf_counter()
        rows = caches[domain]
        n_val_tasks = len({r["task_id"] for r in rows["val"]})
        if n_val_tasks < MIN_VAL_TASKS:
            receipt["domains"][domain] = {"status": "REFUSED", "reason": f"only {n_val_tasks} validation tasks (< {MIN_VAL_TASKS})"}
            continue
        ck = torch.load(CKPT_DIR / START[domain], map_location="cpu", weights_only=False)
        start_state = ck["lora_state_dict"]
        eval_splits = tuple(s for s in ("val", "test", "ext", "agora") if s in rows)
        # base scores; start scores; optional comparison checkpoint; reference log-probs of the train pairs under the start adapter
        set_adapter(None)
        for sp in eval_splits:
            score(rows[sp], "base_score")
        matched = set_adapter(start_state)
        if matched == 0:
            raise RuntimeError(f"{domain}: no adapter module matched {START[domain]}")
        for sp in eval_splits:
            score(rows[sp], "start_score")
        if args.compare_checkpoint is not None:
            cmp_state = torch.load(args.compare_checkpoint, map_location="cpu", weights_only=False)["lora_state_dict"]
            if set_adapter(cmp_state) == 0:
                raise RuntimeError(f"no adapter module matched the comparison checkpoint {args.compare_checkpoint}")
            for sp in eval_splits:
                score(rows[sp], "cmp_score")
            set_adapter(start_state)  # the DPO reference must be the start checkpoint
        pairs = make_pairs(rows["train"]) + list(rows.get("shard_pairs", []))
        random.Random(SEED).shuffle(pairs)
        ref: list[tuple[float, float]] = []
        with torch.no_grad():
            for pr in pairs:
                cs, _ = completion_logprob_stats(model, tok, [pr["prompt"]], [pr["chosen"]], max_prompt_tokens=512, max_comp_tokens=288)
                rs, _ = completion_logprob_stats(model, tok, [pr["prompt"]], [pr["rejected"]], max_prompt_tokens=512, max_comp_tokens=288)
                ref.append((float(cs[0]), float(rs[0])))
        best_val = val_auroc(rows["val"], "start_score")
        history = [{"step": 0, "val_auroc": round(best_val, 4)}]
        best_state, best_step = snapshot(), 0
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        rng = random.Random(SEED)
        from hivemind.jepa import training_checkpoint as _tc
        fingerprint = _tc.run_fingerprint(script="train_jepa_x2_auroc_dpo", domain=domain, start=START[domain], lr=args.lr,
                                          beta=args.beta, sft_anchor=args.sft_anchor, steps=args.steps, eval_every=args.eval_every,
                                          seed=SEED, pairs=len(pairs), val=len(rows["val"]))
        ckpt_path = args.out_dir / f"resume_{domain}.pt"
        start_step = 1
        resumed = _tc.load_resume(args.resume_from or ckpt_path, fingerprint=fingerprint) if (args.checkpoint_every or args.resume_from) else None
        if resumed is not None:
            set_adapter(resumed["trainable"]["state"])
            opt.load_state_dict(resumed["optimizer"])
            _tc.restore_rng(rng, resumed["rng_state"])
            ex = resumed["extra"]
            best_val, best_step, best_state = ex["best_val"], ex["best_step"], ex["best_state"]
            history = list(resumed["history"])
            start_step = int(resumed["step"]) + 1
            print(f"[{domain}] resumed from step {resumed['step']}", flush=True)
        model.train()
        for step in range(start_step, args.steps + 1):
            if time.perf_counter() - t_dom > args.gpu_budget_seconds:
                history.append({"step": step, "stopped": "gpu budget"})
                break
            opt.zero_grad(set_to_none=True)
            for _ in range(2):  # accumulation
                idx = [rng.randrange(len(pairs)) for _ in range(2)]
                prs = [pairs[i]["prompt"] for i in idx]
                pol_cs, pol_cm = completion_logprob_stats(model, tok, prs, [pairs[i]["chosen"] for i in idx], max_prompt_tokens=512, max_comp_tokens=288)
                pol_rs, _ = completion_logprob_stats(model, tok, prs, [pairs[i]["rejected"] for i in idx], max_prompt_tokens=512, max_comp_tokens=288)
                ref_c = torch.tensor([ref[i][0] for i in idx], device=pol_cs.device, dtype=pol_cs.dtype)
                ref_r = torch.tensor([ref[i][1] for i in idx], device=pol_cs.device, dtype=pol_cs.dtype)
                dpo_kwargs = {} if args.sft_anchor is None else {"sft_anchor": args.sft_anchor}
                loss, _ = compute_dpo_loss_from_logprobs(pol_cs, pol_rs, ref_c, ref_r, pol_cm, beta=args.beta, **dpo_kwargs)
                (loss / 2.0).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for m in lora.values():
                m.project_in_place()
            if args.checkpoint_every and _tc.should_checkpoint(step, args.checkpoint_every, args.steps):
                _tc.save_resume(ckpt_path, step=step, fingerprint=fingerprint, trainable={"state": snapshot()}, optimizer=opt,
                                rng=rng, history=history, extra={"best_val": best_val, "best_step": best_step, "best_state": best_state})
            if step % args.eval_every == 0 or step == args.steps:
                evict_vram()
                score(rows["val"], "cur_score")
                v = val_auroc(rows["val"], "cur_score")
                history.append({"step": step, "val_auroc": round(v, 4), "dpo_loss": round(float(loss.detach()), 4)})
                print(f"[{domain}] step {step} val AUROC {v:.4f} (best {best_val:.4f})", flush=True)
                if v > best_val + SELECT_MARGIN:
                    best_val, best_state, best_step = v, snapshot(), step
                model.train()
        if args.eval_only_dir is not None:
            ck_e = torch.load(args.eval_only_dir / f"jepa_{domain}_auroc_dpo_7b_p0.pt", map_location="cpu", weights_only=False)
            best_state, best_step = ck_e["lora_state_dict"], int(ck_e.get("selected_step", 1))
        # restore the validation-best state, zero-forget gate, then the single test scoring
        set_adapter(best_state)
        intr = float(measure_max_p0_annihilation(lora, v0_map))
        if best_step > 0:
            wd = float(sum(a - b for a, b in zip(eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2), base_wiki)) / len(base_wiki))
            ld = float(sum(a - b for a, b in zip(eval_texts_nll_per_item(model, tok, lamb_eval, batch_size=2), base_lamb)) / len(base_lamb))
        else:
            wd = ld = None
        gate_ok = bool(intr < 1e-5 and (best_step == 0 or (wd <= PROSE_DELTA_MAX and ld <= PROSE_DELTA_MAX)))
        for sp in eval_splits:
            score(rows[sp], "best_score")
        dom: dict[str, Any] = {
            "status": "SELECTED" if (best_step > 0 and gate_ok) else "HOLD_NO_VALIDATION_GAIN" if best_step == 0 else "HOLD_ZERO_FORGET_FAILED",
            "start_checkpoint": START[domain], "adapter_modules_matched": matched, "n_pairs": len(pairs), "history": history,
            "selected_step": best_step, "val_tasks": n_val_tasks, "p0_annihilation": intr, "wiki_delta": wd, "lambada_delta": ld,
            "gpu_seconds": round(time.perf_counter() - t_dom, 1),
            "candidates": {sp: {"n": len(rows[sp]), "pass": sum(r["passed"] for r in rows[sp])} for sp in ("train", *eval_splits)},
            "extra_pairs_from_shards": len(rows.get("shard_pairs", [])),
        }
        for sp, label in (("test", "historical_test"), ("ext", "extended_test_report_only"), ("agora", "agora_blind_test_report_only")):
            if sp in rows and len({r["task_id"] for r in rows[sp]}) >= 2:
                dom[label] = {
                    "start_vs_base": cb.cluster_bootstrap(rows[sp], ["base_score", "start_score"], n_boot=10_000),
                    "trained_vs_start": cb.cluster_bootstrap(rows[sp], ["start_score", "best_score"], n_boot=10_000),
                    "trained_vs_base": cb.cluster_bootstrap(rows[sp], ["base_score", "best_score"], n_boot=10_000),
                }
                keys = ["base_score", "start_score", "best_score"] + (["cmp_score"] if args.compare_checkpoint is not None else [])
                dom[label]["length_audit"] = {
                    "length_only_auroc_chars": round(cb.auroc([len(r["body"]) for r in rows[sp] if r["passed"]], [len(r["body"]) for r in rows[sp] if not r["passed"]]), 4),
                    "length_controlled": {k: length_controlled(rows[sp], k) for k in keys},
                }
                dom[label]["scores"] = [{"task_id": r["task_id"], "kind": r["kind"], "passed": r["passed"], "chars": len(r["body"]),
                                         **{k: r[k] for k in keys}} for r in rows[sp]]
                if args.compare_checkpoint is not None:
                    dom[label]["trained_vs_compare"] = cb.cluster_bootstrap(rows[sp], ["cmp_score", "best_score"], n_boot=10_000)
                    dom[label]["compare_vs_start"] = cb.cluster_bootstrap(rows[sp], ["start_score", "cmp_score"], n_boot=10_000)
        if dom["status"] == "SELECTED" and args.eval_only_dir is None:  # eval-only never rewrites a checkpoint
            args.out_dir.mkdir(parents=True, exist_ok=True)
            outp = args.out_dir / f"jepa_{domain}_auroc_dpo_7b_p0.pt"
            torch.save({"lora_state_dict": best_state, "source": "x2_auroc_dpo", "domain": domain, "selected_step": best_step,
                        "start_checkpoint": START[domain]}, outp)
            dom["checkpoint"] = str(outp)
        receipt["domains"][domain] = dom
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**receipt, "partial": True}, indent=1, default=str) + "\n", encoding="utf-8")
        print(json.dumps({"event": "x2_domain_done", "domain": domain, "status": dom["status"], "selected_step": best_step,
                          "trained_vs_start": dom.get("historical_test", {}).get("trained_vs_start", {}).get("delta")}), flush=True)
    receipt["elapsed_seconds"] = round(time.perf_counter() - t_all, 1)
    args.out.write_text(json.dumps(receipt, indent=1, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
