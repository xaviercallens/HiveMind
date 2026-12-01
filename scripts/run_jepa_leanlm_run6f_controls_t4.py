#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Run 6F: Long-Horizon NTP+InfoNCE+P0 Control (2,400s) & High-Resolution (L=256) Checkpoint Audit on Tesla T4.

Completes the Run 6 experimental matrix on `Qwen/Qwen2.5-Coder-1.5B-Instruct` (1.54B) with:
  1. The matched 2,400-step long-horizon `Run6F_Qwen15B_NTP_InfoNCE_P0_2400s` arm (exact Stage 6C split,
     6-layer o/gate/up rank-32 LoRA, shared SVD P_0, lr=1.8e-4, B_eff=8, eval every 400 steps),
     completing the 4-way long-horizon comparison against `NTP_Unproj`, `NTP_P0`, and `JEPA_InfoNCE_STP_Trap_P0`.
  2. High-resolution `VIEW_SEQ_LEN=256` latent evaluation (2.67x longer than Run 6's L=96 view window)
     across all saved 1.54B Instruct checkpoints (`Base`, `6C NTP_P0`, `6C JEPA_P0`, `6F NTP_InfoNCE_P0`,
     and the deepest completed `6E DeepWave` checkpoint), testing whether localized CyberNative CVE DPO
     security patches and full Lean 4 proofs gain latent discriminability without 96-token truncation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hivemind.jepa.latent_jepa_wsp_critic import (  # noqa: E402
    compute_payload_sha256,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (  # noqa: E402
    DEFAULT_DISK2_OUTPUT_DIR,
    TESLA_T4_FREE_VRAM_FLOOR_MIB,
    assign_deterministic_split,
)
from hivemind.jepa.nullspace_jepa_rescuer import (  # noqa: E402
    measure_rankme_and_cosine_isotropy,
)
from run_jepa_leanlm_overnight_run6_t4 import (  # noqa: E402
    ALL_DOMAINS,
    DOMAIN_WEIGHTS,
    LORA_ALPHA,
    LORA_RANK,
    QWEN25_CODER_15B_LOCAL_DIR,
    STAGE6B_LAYERS,
    STAGE6C_EVAL_EVERY,
    STAGE6C_FLAGSHIP_STEPS,
    STAGE6C_LR,
    calibrate_shared_p0_on_wikitext,
    encode_mean_pool,
    eval_retrieval_metrics,
    evaluate_model_snapshot,
    harvest_run6_massive_corpus,
    load_lambada_prose_eval,
    save_progress_atomic,
    train_arm_with_milestones,
    wrap_backbone_projected_lora,
)
from run_jepa_leanlm_scaleup_run5_t4 import (  # noqa: E402
    ProjectedLoRALinear,
    alpha_rename_lean4_signature,
    build_realistic_semantic_traps,
    check_vram_guard,
    compute_auroc,
    evict_local_ollama_if_loaded,
    load_wikitext2_disjoint_prose,
)

HIRES_VIEW_SEQ_LEN: int = 256
RUN6F_PROGRESS_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN6F_PROGRESS.json"
RUN6F_INFONCE_CKPT_PATH = DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6f_qwen25_15b_infonce_p0_2400s.pt"
RUN6F_DISK2_RECEIPT_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_LEANLM_RUN6F_CONTROLS_HIRES_RECEIPT.json"
RUN6F_REPO_RECEIPT_PATH = ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN6F_CONTROLS_HIRES_RECEIPT.json"


def find_latest_wave_checkpoint(output_dir: Path = DEFAULT_DISK2_OUTPUT_DIR) -> tuple[int, Path] | None:
    """Locate the highest-numbered completed Stage 6E DeepWave checkpoint on Disk 2."""
    best: tuple[int, Path] | None = None
    for p in sorted(output_dir.glob("jepa_leanlm_run6e_qwen25_15b_wave*.pt")):
        m = re.search(r"wave(\d+)\.pt$", p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if best is None or idx > best[0]:
            best = (idx, p)
    return best


def eval_trap_benchmark_at_len(
    model: nn.Module,
    tokenizer: Any,
    predictor: Any,
    val_traps: Sequence[tuple[str, str, str, str]],
    test_traps: Sequence[tuple[str, str, str, str]],
    *,
    view_seq_len: int = HIRES_VIEW_SEQ_LEN,
    enc_bs: int = 4,
) -> dict[str, Any]:
    """Evaluate threshold-free AUROC & val-tuned accuracy at a custom latent view sequence length."""
    def _score(
        tlist: Sequence[tuple[str, str, str, str]]
    ) -> tuple[list[float], list[float], dict[str, tuple[list[float], list[float]]]]:
        zc = encode_mean_pool(model, tokenizer, [t[0] for t in tlist], batch_size=enc_bs, max_length=view_seq_len)
        zv = encode_mean_pool(model, tokenizer, [t[1] for t in tlist], batch_size=enc_bs, max_length=view_seq_len)
        zt = encode_mean_pool(model, tokenizer, [t[2] for t in tlist], batch_size=enc_bs, max_length=view_seq_len)
        with torch.no_grad():
            pr = F.normalize(
                zc.to(predictor.w1.dtype) @ predictor.w1.T + predictor.b1.unsqueeze(0), p=2.0, dim=-1
            ).float()
            ev = ((pr - F.normalize(zv.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
            et = ((pr - F.normalize(zt.float(), p=2.0, dim=-1)) ** 2).sum(dim=-1).numpy().tolist()
        by_t: dict[str, tuple[list[float], list[float]]] = {}
        for i, (_, _, _, tt) in enumerate(tlist):
            by_t.setdefault(tt, ([], []))
            by_t[tt][0].append(float(et[i]))
            by_t[tt][1].append(float(ev[i]))
        return [float(x) for x in et], [float(x) for x in ev], by_t

    if not val_traps or not test_traps:
        return {"test_auroc": 0.5, "test_acc": 0.5, "auroc_by_type": {}, "view_seq_len": view_seq_len}

    v_trp, v_val, _ = _score(val_traps)
    cands = sorted(set(v_trp + v_val))
    best_th = float(np.median(cands))
    best_acc = -1.0
    for th in cands:
        acc = (sum(1 for x in v_trp if x >= th) + sum(1 for x in v_val if x < th)) / float(len(v_trp) + len(v_val))
        if acc > best_acc:
            best_acc, best_th = acc, float(th)

    t_trp, t_val, t_by = _score(test_traps)
    return {
        "view_seq_len": int(view_seq_len),
        "val_tuned_threshold": round(best_th, 5),
        "test_auroc": compute_auroc(t_trp, t_val),
        "test_acc": round(
            (sum(1 for x in t_trp if x >= best_th) + sum(1 for x in t_val if x < best_th))
            / float(len(t_trp) + len(t_val)),
            4,
        ),
        "energy_ratio": round(float(np.mean(t_trp) / max(float(np.mean(t_val)), 1e-8)), 4),
        "auroc_by_type": {tt: compute_auroc(tp, vp) for tt, (tp, vp) in sorted(t_by.items())},
    }


def evaluate_hires_latent_suite(
    *,
    model: nn.Module,
    tokenizer: Any,
    eval_lean4_256: Sequence[dict[str, Any]],
    eval_lean4_alpha_256: Sequence[str],
    pred_fit_lean4: Sequence[dict[str, Any]],
    pred_fit_code: Sequence[dict[str, Any]],
    lean_val_traps: Sequence[tuple[str, str, str, str]],
    lean_test_traps: Sequence[tuple[str, str, str, str]],
    sec_val_traps: Sequence[tuple[str, str, str, str]],
    sec_test_traps: Sequence[tuple[str, str, str, str]],
    view_seq_len: int = HIRES_VIEW_SEQ_LEN,
    enc_bs: int = 4,
) -> dict[str, Any]:
    """Run high-resolution (L=256) retrieval, RankMe, Lean 4 traps, and CyberNative CVE DPO traps."""
    z_fit_ctx = encode_mean_pool(
        model, tokenizer, [r["view_a"] for r in pred_fit_lean4], batch_size=enc_bs, max_length=view_seq_len
    )
    z_fit_tgt = encode_mean_pool(
        model, tokenizer, [r["view_b"] for r in pred_fit_lean4], batch_size=enc_bs, max_length=view_seq_len
    )
    pred_lean = fit_frozen_jepa_predictor_closed_form(z_fit_ctx, z_fit_tgt, ridge_lambda=1e-2)

    z_ev_ctx = encode_mean_pool(
        model, tokenizer, [r["view_a"] for r in eval_lean4_256], batch_size=enc_bs, max_length=view_seq_len
    )
    z_ev_alpha = encode_mean_pool(
        model, tokenizer, list(eval_lean4_alpha_256), batch_size=enc_bs, max_length=view_seq_len
    )
    z_ev_tgt = encode_mean_pool(
        model, tokenizer, [r["view_b"] for r in eval_lean4_256], batch_size=enc_bs, max_length=view_seq_len
    )
    iso = measure_rankme_and_cosine_isotropy(z_ev_ctx)
    ret_verb = eval_retrieval_metrics(
        [r["view_a"] for r in eval_lean4_256], [r["view_b"] for r in eval_lean4_256], z_ev_ctx, z_ev_tgt, pred_lean
    )
    ret_alpha = eval_retrieval_metrics(
        eval_lean4_alpha_256, [r["view_b"] for r in eval_lean4_256], z_ev_alpha, z_ev_tgt, pred_lean
    )
    lean_traps = eval_trap_benchmark_at_len(
        model, tokenizer, pred_lean, lean_val_traps, lean_test_traps, view_seq_len=view_seq_len, enc_bs=enc_bs
    )

    zc_code = encode_mean_pool(
        model, tokenizer, [r["view_a"] for r in pred_fit_code], batch_size=enc_bs, max_length=view_seq_len
    )
    zt_code = encode_mean_pool(
        model, tokenizer, [r["view_b"] for r in pred_fit_code], batch_size=enc_bs, max_length=view_seq_len
    )
    pred_code = fit_frozen_jepa_predictor_closed_form(zc_code, zt_code, ridge_lambda=1e-2)
    sec_traps = eval_trap_benchmark_at_len(
        model, tokenizer, pred_code, sec_val_traps, sec_test_traps, view_seq_len=view_seq_len, enc_bs=enc_bs
    )
    torch.cuda.empty_cache()

    return {
        "view_seq_len": int(view_seq_len),
        "rankme": round(float(iso.rankme), 3),
        "rankme_normalized": round(float(iso.normalized_rankme), 4),
        "retrieval_verbatim_256": ret_verb,
        "retrieval_alpha_renamed_256": ret_alpha,
        "lean4_semantic_traps_40": lean_traps,
        "code_security_dpo_traps_40": sec_traps,
    }


def load_lora_weights_into_modules(
    lora_modules: dict[str, ProjectedLoRALinear],
    ckpt_path: Path | None,
    v0_map: dict[str, torch.Tensor],
) -> tuple[float, dict[str, Any]]:
    """Load saved LoRA weights (or disable LoRA when ckpt_path is None) and measure max P_0 annihilation norm."""
    if ckpt_path is None:
        for mod in lora_modules.values():
            mod.active = False
        return 0.0, {"step": 0, "checkpoint_path": None}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lora_sd = ckpt.get("lora_state_dict") or {}
    max_annih = 0.0
    with torch.no_grad():
        for name, mod in lora_modules.items():
            mod.active = True
            if name in lora_sd:
                mod.lora_A.data.copy_(lora_sd[name]["lora_A"].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.data.copy_(lora_sd[name]["lora_B"].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
            avt = mod.lora_A.data @ v0_map[name].T
            prod = (mod.scale * mod.lora_B.data) @ avt
            max_annih = max(max_annih, float(torch.linalg.norm(prod).item()))
    meta = {
        "step": int(ckpt.get("step", 0)),
        "arm_name": str(ckpt.get("arm_name", ckpt_path.stem)),
        "objective": str(ckpt.get("objective", "")),
        "use_p0": bool(ckpt.get("use_p0", True)),
        "checkpoint_path": str(ckpt_path),
    }
    return max_annih, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STAGE6C_FLAGSHIP_STEPS, help="Training steps for NTP_InfoNCE_P0 arm.")
    parser.add_argument("--eval-every", type=int, default=STAGE6C_EVAL_EVERY, help="Evaluation cadence in steps.")
    parser.add_argument("--view-seq-len", type=int, default=HIRES_VIEW_SEQ_LEN, help="High-res latent view length.")
    parser.add_argument("--skip-train", action="store_true", help="Skip 2,400s NTP_InfoNCE_P0 training if ckpt exists.")
    args = parser.parse_args()

    t_global = time.perf_counter()
    print(
        f"=== [Run 6F] Qwen2.5-Coder-1.5B Long-Horizon NTP_InfoNCE_P0 ({args.steps}s) "
        f"& High-Res (L={args.view_seq_len}) Checkpoint Audit ===",
        flush=True,
    )

    # 1. Exact Run 6 corpus, deterministic split, prose banks, and trap suites
    all_records, sec_traps_raw, _ = harvest_run6_massive_corpus(force_rebuild=False)
    d0_texts, d_wiki_test, wiki_meta = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d_lambada, lambada_meta = load_lambada_prose_eval(n_eval=128)

    train_records: list[dict[str, Any]] = []
    eval_pools: dict[str, list[dict[str, Any]]] = {d: [] for d in ALL_DOMAINS}
    val_lean4: list[dict[str, Any]] = []
    for r in all_records:
        dom = r["domain"]
        sp = assign_deterministic_split(r["sig_sha256"], eval_fraction=0.06, holdout_fraction=0.02, seed=20261130)
        if sp == "eval" and dom in eval_pools:
            eval_pools[dom].append(r)
        elif sp == "holdout" and dom in ("lean4_mathlib", "lean4_frontier"):
            val_lean4.append(r)
        else:
            train_records.append(r)

    rng_s = random.Random(20261130)
    for dom in eval_pools:
        rng_s.shuffle(eval_pools[dom])
    rng_s.shuffle(val_lean4)

    eval_banks: dict[str, list[dict[str, Any]]] = {
        "lean4_mathlib": eval_pools["lean4_mathlib"][:128],
        "lean4_frontier": eval_pools["lean4_frontier"][:128],
        "math_reasoning": eval_pools["math_reasoning"][:96],
        "physics_chem_sci": eval_pools["physics_chem_sci"][:96],
        "bio_genomics": eval_pools["bio_genomics"][:96],
        "code_security": eval_pools["code_security"][:96],
    }
    eval_lean4_256 = eval_banks["lean4_mathlib"] + eval_banks["lean4_frontier"]
    eval_lean4_alpha_256 = [alpha_rename_lean4_signature(r["view_a"], i) for i, r in enumerate(eval_lean4_256)]

    train_lean4 = [r for r in train_records if r["domain"] in ("lean4_mathlib", "lean4_frontier")]
    train_code = [r for r in train_records if r["domain"] == "code_security"]
    rng_s.shuffle(train_lean4)
    rng_s.shuffle(train_code)
    pred_fit_lean4 = train_lean4[:512]
    pred_fit_code = train_code[:384]

    lean_donors = [{**r, "domain": "lean4_proof"} for r in train_lean4[512:2500]]
    lean_val_traps = build_realistic_semantic_traps(val_lean4[:64], lean_donors[:1000], count=40, seed=20261130)
    lean_test_traps = build_realistic_semantic_traps(eval_lean4_256[180:220], lean_donors[1000:], count=40, seed=20261201)

    train_sha_set = {r["sig_sha256"] for r in train_records}
    heldout_sec = [t for t in sec_traps_raw if t["sig_sha256"] not in train_sha_set]
    rng_s.shuffle(heldout_sec)
    sec_val_traps = [(t["sig"], t["valid"], t["trap"], f"real_cve_{t['lang'][:12]}") for t in heldout_sec[:40]]
    sec_test_traps = [(t["sig"], t["valid"], t["trap"], f"real_cve_{t['lang'][:12]}") for t in heldout_sec[40:80]]

    evict_local_ollama_if_loaded()
    vram_init = check_vram_guard("run6f_init")
    print(f"Initial Tesla T4 GPU state: {vram_init}", flush=True)

    # 2. Load Qwen2.5-Coder-1.5B-Instruct + exact 6-layer shared P_0
    tok15 = AutoTokenizer.from_pretrained(str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True)
    if tok15.pad_token is None:
        tok15.pad_token = tok15.eos_token
    mod15 = AutoModelForCausalLM.from_pretrained(
        str(QWEN25_CODER_15B_LOCAL_DIR), local_files_only=True, dtype=torch.float16
    ).to("cuda")
    for p in mod15.parameters():
        p.requires_grad_(False)
    lora15 = wrap_backbone_projected_lora(mod15, adapt_layers=STAGE6B_LAYERS, target_kind="o_gate_up")
    p0_15, v0_15, p0_stats_15 = calibrate_shared_p0_on_wikitext(mod15, tok15, d0_texts, lora15, eval_batch_size=2)
    print(f"Calibrated Qwen2.5-1.5B 6L shared P_0 | freeVRAM={check_vram_guard('6f_cal')['free_vram_mib']:.0f}MiB", flush=True)

    for m in lora15.values():
        m.active = False
    base_summary, base_raw, _ = evaluate_model_snapshot(
        model=mod15,
        tokenizer=tok15,
        eval_banks=eval_banks,
        eval_lean4_256=eval_lean4_256,
        eval_lean4_alpha_256=eval_lean4_alpha_256,
        pred_fit_lean4=pred_fit_lean4,
        pred_fit_code=pred_fit_code,
        d0_texts=d0_texts,
        d_wiki_test=d_wiki_test,
        d_lambada=d_lambada,
        lean_val_traps=lean_val_traps,
        lean_test_traps=lean_test_traps,
        sec_val_traps=sec_val_traps,
        sec_test_traps=sec_test_traps,
        base_raw_nll=None,
        eval_bs=2,
    )

    progress_state: dict[str, Any] = {"completed_arms": {}}
    if RUN6F_PROGRESS_PATH.is_file():
        try:
            progress_state = json.loads(RUN6F_PROGRESS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            progress_state = {"completed_arms": {}}

    # 3. Train matched 2,400-step long-horizon `Run6F_Qwen15B_NTP_InfoNCE_P0_2400s` control
    arm_name = f"Run6F_Qwen15B_NTP_InfoNCE_P0_{args.steps}s"
    if args.skip_train and arm_name in progress_state.get("completed_arms", {}) and RUN6F_INFONCE_CKPT_PATH.is_file():
        infonce_arm_result = progress_state["completed_arms"][arm_name]
        print(f"  [{arm_name}] [RESUMED from Disk 2 progress]", flush=True)
    else:
        print(f"\n=== [Run 6F Part 1] Training {arm_name} (exact Stage 6C hyperparams) ===", flush=True)
        infonce_arm_result = train_arm_with_milestones(
            model=mod15,
            tokenizer=tok15,
            lora_modules=lora15,
            p0_map=p0_15,
            v0_map=v0_15,
            backbone_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            arm_name=arm_name,
            objective="infonce",
            use_p0=True,
            seed=20261130,
            total_steps=args.steps,
            eval_every=args.eval_every,
            lr=STAGE6C_LR,
            micro_batch_size=4,
            grad_accum=2,
            train_records=train_records,
            eval_banks=eval_banks,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            d0_texts=d0_texts,
            d_wiki_test=d_wiki_test,
            d_lambada=d_lambada,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            base_raw_nll=base_raw,
            eval_bs=2,
            save_checkpoint_path=RUN6F_INFONCE_CKPT_PATH,
            progress_state=None,
            progress_key=None,
        )
        progress_state.setdefault("completed_arms", {})[arm_name] = infonce_arm_result
        save_progress_atomic(RUN6F_PROGRESS_PATH, progress_state)

    # 4. High-Resolution (L=256) Checkpoint Audit across Base + 6C + 6F + deepest 6E Wave
    print(f"\n=== [Run 6F Part 2] High-Resolution (VIEW_SEQ_LEN={args.view_seq_len}) Checkpoint Audit ===", flush=True)
    latest_wave = find_latest_wave_checkpoint(DEFAULT_DISK2_OUTPUT_DIR)
    audit_targets: list[tuple[str, Path | None]] = [
        ("Base_Qwen25_Coder_15B", None),
        ("Run6C_NTP_P0_2400s", DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6_qwen25_15b_ntp_p0.pt"),
        ("Run6C_JEPA_InfoNCE_STP_Trap_P0_2400s", DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run6_qwen25_15b_flagship.pt"),
        (arm_name, RUN6F_INFONCE_CKPT_PATH),
    ]
    if latest_wave is not None:
        w_idx, w_path = latest_wave
        audit_targets.append((f"Run6E_JEPA_P0_DeepWave{w_idx:02d}_Final", w_path))

    hires_results: dict[str, Any] = {}
    for label, ckpt_path in audit_targets:
        if ckpt_path is not None and not ckpt_path.is_file():
            print(f"  [Skip] Missing checkpoint for {label}: {ckpt_path}", flush=True)
            continue
        max_annih, ckpt_meta = load_lora_weights_into_modules(lora15, ckpt_path, v0_15)
        res = evaluate_hires_latent_suite(
            model=mod15,
            tokenizer=tok15,
            eval_lean4_256=eval_lean4_256,
            eval_lean4_alpha_256=eval_lean4_alpha_256,
            pred_fit_lean4=pred_fit_lean4,
            pred_fit_code=pred_fit_code,
            lean_val_traps=lean_val_traps,
            lean_test_traps=lean_test_traps,
            sec_val_traps=sec_val_traps,
            sec_test_traps=sec_test_traps,
            view_seq_len=args.view_seq_len,
            enc_bs=4,
        )
        res["max_p0_annihilation_frob_norm"] = float(f"{max_annih:.3e}")
        res["checkpoint_meta"] = ckpt_meta
        hires_results[label] = res
        print(
            f"  ==> [HiRes L={args.view_seq_len} | {label}] RankMe={res['rankme']:.1f} | "
            f"VerbR1/R5={res['retrieval_verbatim_256']['pure_latent']['recall_at_1']*100:.1f}%/"
            f"{res['retrieval_verbatim_256']['pure_latent']['recall_at_5']*100:.1f}% | "
            f"AlphaR1/R5={res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_1']*100:.1f}%/"
            f"{res['retrieval_alpha_renamed_256']['pure_latent']['recall_at_5']*100:.1f}% | "
            f"LeanTrapAUC={res['lean4_semantic_traps_40']['test_auroc']:.4f} | "
            f"SecDPO_AUC={res['code_security_dpo_traps_40']['test_auroc']:.4f} | P0err={max_annih:.2e}",
            flush=True,
        )

    del mod15, tok15, lora15, p0_15, v0_15
    gc.collect()
    torch.cuda.empty_cache()
    vram_final = check_vram_guard("run6f_final")
    total_elapsed = round(time.perf_counter() - t_global, 2)

    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa.run6f_controls_hires_receipt/1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": total_elapsed,
        "backbone": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_floor_mib": TESLA_T4_FREE_VRAM_FLOOR_MIB,
            "vram_init": vram_init,
            "vram_final": vram_final,
        },
        "corpus_reference": {
            "total_deduplicated_pairs": len(all_records),
            "train_pairs": len(train_records),
            "wikitext2_prose": wiki_meta,
            "lambada_prose": lambada_meta,
            "domain_sampling_weights": DOMAIN_WEIGHTS,
        },
        "p0_calibration": p0_stats_15,
        "base_reference_l96": base_summary,
        "long_horizon_infonce_p0_arm": infonce_arm_result,
        "hires_l256_checkpoint_audit": hires_results,
    }
    receipt["receipt_sha256"] = compute_payload_sha256(receipt)

    payload_str = json.dumps(receipt, indent=2, sort_keys=True)
    RUN6F_DISK2_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN6F_REPO_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RUN6F_DISK2_RECEIPT_PATH.write_text(payload_str, encoding="utf-8")
    RUN6F_REPO_RECEIPT_PATH.write_text(payload_str, encoding="utf-8")

    print(
        f"\n=== [Run 6F COMPLETE] elapsed={total_elapsed:.1f}s | audited={len(hires_results)} ckpts | "
        f"receipt_sha256={receipt['receipt_sha256']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
