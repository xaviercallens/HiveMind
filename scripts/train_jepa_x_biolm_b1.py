#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Amendment B1 (docs/E_JEPAX_BIO_QUANTUM_RESCORE_PREREGISTRATION.md): train BioLM with selection on validation only.

Reuses the v2 loop's components unchanged (backbone, ker(V_0) thin LoRA, compiler mining on train tasks, DPO/RFT step,
latent Stage-A, oracle GRPO round, zero-forget gate). Differences from the loop, all pre-registered:
  * train tasks = historical bio train tasks + B1 train tasks built by `build_biolm_b1_tasks.py`;
  * the best checkpoint is chosen on the B1 **validation** tasks; the 8 historical test tasks are never evaluated here;
  * local-project score = the real `run_local_genetic_project_tests()` result, not a constant;
  * budget: <= 4 iterations and <= 2.5 GPU-hours; no Hugging Face push.
The chosen checkpoint is then scored once, by `rescore_jepa_x_bio_quantum.py`, on the historical tests with 5 seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
for p in (SCRIPTS, SCRIPTS.parent / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-json", required=True, type=Path)
    ap.add_argument("--start-checkpoint", required=True, type=Path)
    ap.add_argument("--out-checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--gpu-budget-seconds", type=float, default=9000.0)
    ap.add_argument("--stage-a-steps", type=int, default=20)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--min-free-vram-mib", type=int, default=11800)
    ap.add_argument("--checkpoint-every", type=int, default=0, help="resumable checkpoint after every N iterations (0 = off)")
    ap.add_argument("--resume-from", type=Path, default=None, help="resume from this checkpoint (same run only)")
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    import biolm_oracle_verifier as bio_v
    import jepa_x_v2_autonomous_improvement_loop as loop
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        completion_logprob_stats,
        load_run7_backbone,
        measure_max_p0_annihilation,
        wrap_backbone_thin_projected_lora,
    )
    from run_jepa_leanlm_run8_overnight_limits_t4 import load_disjoint_lambada_calibration
    from run_jepa_leanlm_scaleup_run5_t4 import check_vram_guard, evict_local_ollama_if_loaded, load_wikitext2_disjoint_prose
    from run_jepa_seclm_p0_t4 import eval_texts_nll_per_item, evict_vram, paired_bootstrap_delta_ci
    import run_jepa_x_sci_specialist_p0_t4 as sci_t

    t_wall = time.time()
    payload = json.loads(args.tasks_json.read_text(encoding="utf-8"))

    def mk(t: dict) -> object:
        return bio_v.BioBenchmarkTask(task_id=t["task_id"], split=t["split"], category=t["category"], title=t["title"],
                                      prompt=t["prompt"], reference_code=t["reference_code"],
                                      wrong_code=t["wrong_code"], test_harness=t["test_harness"])

    b1 = [mk(t) for t in payload["tasks"]]
    b1_train = [t for t in b1 if t.split == "train"]
    val_tasks = [t for t in b1 if t.split == "validation"]
    ext_tasks = [t for t in b1 if t.split == "test_ext"]
    if not val_tasks:
        raise SystemExit("no validation task: refusing to train without a selection split")

    evict_local_ollama_if_loaded()
    loop.wait_for_polite_t4_window(min_free_mib=args.min_free_vram_mib, max_wait_s=7200.0, label="b1_bio")
    gpu_t0 = time.perf_counter()
    check_vram_guard("b1_bio_start")

    spec = loop._load_v2_domain_spec("bio", seed=20261203)
    hist_train = [t for t in spec["tasks"] if t.split == "train"]
    train_tasks = hist_train + b1_train
    verify = spec["verify_fn"]
    local = bio_v.run_local_genetic_project_tests()
    local_rate = 1.0 if local.get("pytest_passed") else 0.0
    enriched_pairs = list(spec["train_pairs"]) + loop.load_mined_local_pairs("bio")

    d0_wiki, d_wiki_test, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada_eval, _ = load_lambada_prose_eval(n_eval=128)
    d0_lambada_cal, _ = load_disjoint_lambada_calibration(eval_passages=d_lambada_eval, n_cal=128)
    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=True)
    eos = tok.eos_token or ""
    lora = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, list(d0_wiki) + list(d0_lambada_cal), lora, eval_batch_size=2)
    for m in lora.values():
        m.active = False
    base_wiki = eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2)
    base_lamb = eval_texts_nll_per_item(model, tok, d_lambada_eval, batch_size=2)
    ck = torch.load(args.start_checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("lora_state_dict") or {}
    with torch.no_grad():
        for k, m in lora.items():
            m.set_v0(v0_map[k])
            if k in sd:
                m.lora_A.copy_(sd[k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                m.lora_B.copy_(sd[k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
                m.project_in_place()
            m.active = True

    def val_score(tag: str) -> dict:
        torch.manual_seed(4242)
        torch.cuda.manual_seed_all(4242)
        ev = loop.eval_compiler_loop_two_turn(model, tok, val_tasks, verify, domain="bio", num_samples=args.num_samples,
                                              repair_samples=4, label=f"b1_val_{tag}")
        retr = sci_t.eval_latent_retrieval_and_rankme(model, tok, spec["eval_128"], spec["symmetry_fn"], eval_bs=2)
        sym = float(retr["symmetry_renamed_pure_latent"]["recall_at_5"])
        t1, t2 = float(ev["summary"]["turn1_pass_at_k"]), float(ev["summary"]["turn2_repair_pass_at_k"])
        return {"tag": tag, "val_turn1": t1, "val_turn2": t2, "sym_r5": sym,
                "val_composite": loop.compute_v2_composite_score(oracle_passk_turn1=t1, oracle_passk_turn2_repair=t2,
                                                                 sym_r5=sym, local_project_pass_rate=local_rate)}

    def snapshot() -> dict:
        return {k: {"lora_A": m.lora_A.detach().cpu().clone(), "lora_B": m.lora_B.detach().cpu().clone()} for k, m in lora.items()}

    def ext_scores(tag: str) -> list:
        """Extended-test pass rates over seeds 1..5 (report only; never used for selection)."""
        out = []
        for s in (1, 2, 3, 4, 5):
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            e = loop.eval_compiler_loop_two_turn(model, tok, ext_tasks, verify, domain="bio", num_samples=args.num_samples,
                                                 repair_samples=4, label=f"b1_ext_{tag}_seed{s}") if ext_tasks else None
            out.append({"seed": s, "turn1": e["summary"]["turn1_pass_at_k"] if e else None,
                        "turn2": e["summary"]["turn2_repair_pass_at_k"] if e else None})
        return out

    ext_start = ext_scores("start")  # the promotion rule compares the trained model with this start checkpoint
    print(json.dumps({"event": "b1_ext_start", "ext_start": ext_start}), flush=True)
    best = val_score("start")
    best["iteration"] = 0
    best_state = snapshot()
    history = [dict(best)]
    print(json.dumps({"event": "b1_start", **best}), flush=True)

    params = [p for m in lora.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=0.01)
    cont = [(tk.prompt, loop.format_task_continuation(tk.prompt, tk.reference_code, "bio", eos_token=eos))
            for tk in train_tasks if tk.reference_code]
    stop_reason = "max_iters"
    from hivemind.jepa import training_checkpoint as _tc
    fingerprint = _tc.run_fingerprint(script="train_jepa_x_biolm_b1", tasks_sha=payload.get("tasks_sha256"), start=str(args.start_checkpoint),
                                      max_iters=args.max_iters, stage_a=args.stage_a_steps, num_samples=args.num_samples, seed=20261213)
    ckpt_path = args.out.parent / "b1_resume.pt"
    start_iter = 1
    resumed = _tc.load_resume(args.resume_from or ckpt_path, fingerprint=fingerprint) if (args.checkpoint_every or args.resume_from) else None
    if resumed is not None:
        with torch.no_grad():
            for k, m in lora.items():
                m.lora_A.copy_(resumed["trainable"]["lora"][k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
                m.lora_B.copy_(resumed["trainable"]["lora"][k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
        opt.load_state_dict(resumed["optimizer"])
        ex = resumed["extra"]
        best, best_state, history = ex["best"], resumed["trainable"]["best_state"], list(resumed["history"])
        gpu_t0 = time.perf_counter() - float(ex.get("gpu_seconds_before", 0.0))
        start_iter = int(resumed["step"]) + 1
        print(f"resumed after iteration {resumed['step']}", flush=True)
    for it in range(start_iter, args.max_iters + 1):
        if time.perf_counter() - gpu_t0 >= args.gpu_budget_seconds:
            stop_reason = f"gpu budget reached before iteration {it}"
            break
        mine = loop.eval_compiler_loop_two_turn(model, tok, train_tasks, verify, domain="bio",
                                                num_samples=min(4, args.num_samples), repair_samples=2, label=f"b1_it{it}_train")
        rft, dpo = list(mine["mined_rft_positives"]), list(mine["mined_dpo_pairs"])
        solved = set(mine["summary"]["solved_turn2_ids"])
        for tk in train_tasks:
            if tk.task_id not in solved:
                good = loop.format_task_continuation(tk.prompt, tk.reference_code, "bio", eos_token=eos)
                bad = loop.format_task_continuation(tk.prompt, tk.wrong_code, "bio", eos_token=eos)
                rft.append((tk.prompt, good))
                dpo.append((tk.prompt, good, bad))
        dpo_stats = loop._dpo_and_rft_step_p0(model, tok, lora, opt, dpo_pairs=dpo, rft_positives=rft, beta_dpo=0.12,
                                              sft_w=0.10, max_prompt_tokens=512, max_comp_tokens=288,
                                              max_dpo_pairs=12, max_rft_positives=10)
        rng = random.Random(20261213 + 97 * it)
        model.train()
        for step in range(1, args.stage_a_steps + 1):
            if step % 2 == 1 and enriched_pairs:
                items = rng.sample(enriched_pairs, k=min(16, len(enriched_pairs)))
                va = [spec["symmetry_fn"](r["view_a"], step + i) if step % 2 == 0 else r["view_a"] for i, r in enumerate(items)]
                vb = [r["view_b"] for r in items]
                opt.zero_grad(set_to_none=True)
                za_l = sci_t._encode_chunked_nograd(model, tok, va, batch_size=1, max_len=128).detach().requires_grad_(True)
                zb_l = sci_t._encode_chunked_nograd(model, tok, vb, batch_size=1, max_len=128).detach().requires_grad_(True)
                labels = torch.arange(len(items), device=za_l.device)
                za, zb = F.normalize(za_l, dim=-1), F.normalize(zb_l, dim=-1)
                mu = torch.cat([za_l, zb_l], dim=0).mean(dim=0, keepdim=True)
                za_c, zb_c = F.normalize(za_l - mu, dim=-1), F.normalize(zb_l - mu, dim=-1)
                l_nce = 0.25 * (F.cross_entropy((za @ zb.T) / 0.08, labels) + F.cross_entropy((zb @ za.T) / 0.08, labels)
                                + F.cross_entropy((za_c @ zb_c.T) / 0.08, labels) + F.cross_entropy((zb_c @ za_c.T) / 0.08, labels))
                z_all = torch.cat([za_c, zb_c], dim=0)
                gram = z_all @ z_all.T
                off = (gram - torch.eye(gram.shape[0], device=gram.device)).pow(2).mean()
                (0.65 * l_nce + 1.65 * (z_all.mean(dim=0).pow(2).sum() + off)).backward()
                ga, gb = za_l.grad.detach(), zb_l.grad.detach()
                for st in range(len(items)):
                    (sci_t._encode_mean_raw(model, tok, va[st:st + 1], max_len=128, grad=True) * ga[st:st + 1]).sum().backward()
                    (sci_t._encode_mean_raw(model, tok, vb[st:st + 1], max_len=128, grad=True) * gb[st:st + 1]).sum().backward()
                if cont and step % 4 == 1:
                    p_, c_ = rng.choice(cont)
                    _, pol = completion_logprob_stats(model, tok, [p_], [c_], max_prompt_tokens=512, max_comp_tokens=288)
                    (0.12 * (-pol.mean())).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                for m in lora.values():
                    m.project_in_place()
        sci_t.train_stage_b_oracle_grpo_p0(model=model, tokenizer=tok, lora_modules=lora, v0_map=v0_map,
                                           train_tasks=train_tasks, verify_fn=verify, rounds=1, num_samples=args.num_samples,
                                           lr=6.0e-6, kl_beta=0.25, max_updates=10, max_prompt_tokens=512,
                                           max_comp_tokens=288, prioritize_positive_tasks=True, label=f"b1_it{it}")
        evict_vram()
        check_vram_guard(f"b1_it{it}_eval")
        intr = float(measure_max_p0_annihilation(lora, v0_map))
        wd = paired_bootstrap_delta_ci(eval_texts_nll_per_item(model, tok, d_wiki_test, batch_size=2), base_wiki)
        ld = paired_bootstrap_delta_ci(eval_texts_nll_per_item(model, tok, d_lambada_eval, batch_size=2), base_lamb)
        zero_forget = bool(intr < 1e-5 and wd["mean"] <= 0.005 and ld["mean"] <= 0.005)
        v = val_score(f"it{it}")
        v.update({"iteration": it, "zero_forget_ok": zero_forget, "wiki_delta": wd["mean"], "lambada_delta": ld["mean"],
                  "train_mine_t2": mine["summary"]["turn2_repair_pass_at_k"], "dpo": dpo_stats,
                  "gpu_seconds": round(time.perf_counter() - gpu_t0, 1)})
        improved = zero_forget and v["val_composite"] > best["val_composite"] + 0.05
        v["selected"] = improved
        history.append(v)
        print(json.dumps({"event": "b1_iteration", **{k: v[k] for k in ("iteration", "val_turn1", "val_turn2", "sym_r5", "val_composite", "zero_forget_ok", "selected", "gpu_seconds")}}), flush=True)
        if improved:
            best, best_state = v, snapshot()
        args.out.write_text(json.dumps({"partial": True, "history": history}, indent=1, default=str), encoding="utf-8")
        if args.checkpoint_every and _tc.should_checkpoint(it, args.checkpoint_every, args.max_iters):
            _tc.save_resume(ckpt_path, step=it, fingerprint=fingerprint,
                            trainable={"lora": snapshot(), "best_state": best_state}, optimizer=opt, rng=None,
                            history=history, extra={"best": best, "gpu_seconds_before": time.perf_counter() - gpu_t0})

    with torch.no_grad():
        for k, m in lora.items():
            m.lora_A.copy_(best_state[k]["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.copy_(best_state[k]["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    torch.save({"lora_state_dict": best_state, "source": "E-JEPAX-BQ amendment B1", "selected_iteration": best["iteration"],
                "start_checkpoint": str(args.start_checkpoint)}, args.out_checkpoint)
    ext = ext_scores("final")
    receipt = {"schema": "hivemind.jepa_x.biolm_b1_training.v1", "amendment": "B1", "tasks_sha256": payload.get("tasks_sha256"),
               "n_train_historical": len(hist_train), "n_train_b1": len(b1_train), "n_validation": len(val_tasks),
               "n_test_ext": len(ext_tasks), "local_checks": local, "history": history, "selected_iteration": best["iteration"],
               "selected_validation": best, "stop_reason": stop_reason, "extended_test_report_only": ext, "extended_test_start_report_only": ext_start,
               "out_checkpoint": str(args.out_checkpoint), "gpu_seconds": round(time.perf_counter() - gpu_t0, 1),
               "wall_seconds": round(time.time() - t_wall, 1), "hf_push": False,
               "note": "the 8 historical test tasks were not evaluated during training"}
    args.out.write_text(json.dumps(receipt, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"event": "b1_done", "selected_iteration": best["iteration"], "val_composite": best["val_composite"],
                      "stop_reason": stop_reason}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
