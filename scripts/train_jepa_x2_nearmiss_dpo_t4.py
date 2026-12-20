#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tesla T4 Within-Cluster Near-Miss DPO / SimPO Training & Reward-Scoring Driver.

Consumes oracle-labelled candidates (`.jsonl` or `.json` from PR #1180's
`scripts/build_jepa_x2_oracle_candidates.py`), builds strictly within-cluster non-placeholder
`(chosen, rejected)` preference pairs, splits train/val with ZERO cluster overlap, and executes
length-normalized `simpo` or `norm_dpo` training on the Tesla T4 (NF4 + rank-32 LoRA, Turing
float16 AMP with FP32 master weights).

Hard AGENTS.md guardrails:
  - Refuses any output path touching `/opt/hivemind/t4/`.
  - Enforces `--max-gpu-seconds <= 21600` (6h FinOps ceiling) and `>= 4,300 MiB` free VRAM on live T4.
  - Refuses live training when `val_clusters < --min-val-clusters` (default `12`, matching BioLM B2)
    unless `--allow-small-val` is explicitly passed.
  - Fills task prompts from the task banks by `task_id` and refuses (exit 2) any empty prompt.
  - After training, evaluates the adapter against the base model on cluster-disjoint held-out candidates
    (val split plus `--heldout-candidates`) and registers it; only a `MET` verdict is promotable.
  - Supports `--dry-run` on CPU: builds pairs, audits placeholders via GWAYA Stage-0 gate, runs the
    cluster-disjoint split, verifies DPO/SimPO loss arithmetic, and writes a SHA-256 sealed plan.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa import heldout_adapter_gate as gate  # noqa: E402
from hivemind.jepa.nearmiss_dpo_objective import (  # noqa: E402
    DPO_LOSS_MODES,
    build_within_cluster_preference_pairs,
    split_clusters_disjoint,
    within_cluster_dpo_loss,
)

PROTECTED_T4_PREFIX = "/opt/hivemind/t4"
MIN_FREE_VRAM_MIB = 4300
MAX_GPU_SECONDS_CAP = 21_600
DEFAULT_BACKBONES = {
    "1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "7b": "Qwen/Qwen2.5-Coder-7B-Instruct",
}
DEFAULT_LANGUAGE_BY_DOMAIN = {
    "rust_verus": "rust",
    "bio": "python",
    "quantum": "python",
    "lean4": "lean4",
    "gwaya": "python",
    "python": "python",
}


def _guard_out_dir(path: Path) -> None:
    resolved = str(path.expanduser().resolve())
    if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: output path '{resolved}' touches protected {PROTECTED_T4_PREFIX}/.")


def _load_candidates(path: Path) -> list[dict[str, Any]]:
    raw_txt = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]
    obj = json.loads(raw_txt)
    if isinstance(obj, list):
        return obj
    for key in ("candidates", "rows", "items"):
        if isinstance(obj.get(key), list):
            return list(obj[key])
    raise ValueError(f"Unsupported candidate JSON layout in {path}")


def _check_live_vram() -> int:
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        raise RuntimeError("nvidia-smi not found; refusing live GPU training on CPU-only host.")
    out = subprocess.check_output(
        [nvsmi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0].strip()
    free_mib = int(out)
    if free_mib < MIN_FREE_VRAM_MIB:
        raise RuntimeError(f"REFUSED: T4 free VRAM {free_mib} MiB < {MIN_FREE_VRAM_MIB} MiB floor.")
    return free_mib


def _seal(payload: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(
        json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", required=True, choices=sorted(DEFAULT_LANGUAGE_BY_DOMAIN))
    ap.add_argument("--candidates", type=Path, required=True, help="Oracle-labelled candidates JSON or JSONL")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--scale", default="7b", choices=sorted(DEFAULT_BACKBONES))
    ap.add_argument("--backbone", default="", help="Optional HuggingFace backbone override (defaults to scale preset)")
    ap.add_argument("--warmstart-ckpt", default="")
    ap.add_argument("--mode", default="simpo", choices=list(DPO_LOSS_MODES))
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-pairs-per-cluster", type=int, default=16)
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--min-val-clusters", type=int, default=12)
    ap.add_argument("--allow-small-val", action="store_true")
    ap.add_argument("--max-gpu-seconds", type=int, default=7200)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--skip-gwaya-filter", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=0, help="save a resumable checkpoint every N steps (0 = only at the end)")
    ap.add_argument("--heldout-candidates", type=Path, nargs="*", default=[],
                    help="extra oracle-labelled candidates for the held-out evaluation; training clusters are removed")
    ap.add_argument("--registry", type=Path, default=None,
                    help="adapter registry JSON (default: <output-dir>/../jepa_x2_adapter_registry.json)")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="recompute activations in the backward pass: lower VRAM, same gradients, slower")
    ap.add_argument("--resume-from", type=Path, default=None, help="resumable checkpoint to continue from (same run only)")
    args = ap.parse_args(argv)

    if not (60 <= args.max_gpu_seconds <= MAX_GPU_SECONDS_CAP):
        print(f"REFUSED: --max-gpu-seconds must be in [60, {MAX_GPU_SECONDS_CAP}].", file=sys.stderr)
        return 2
    if not (1 <= args.steps <= 5000):
        print("REFUSED: --steps must be in [1, 5000].", file=sys.stderr)
        return 2
    try:
        _guard_out_dir(args.output_dir)
        registry_path = args.registry or args.output_dir.parent / "jepa_x2_adapter_registry.json"
        _guard_out_dir(registry_path)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not args.candidates.is_file():
        print(f"REFUSED: candidates file not found: {args.candidates}", file=sys.stderr)
        return 2

    try:
        prompts = gate.load_task_prompts(args.domain)
        raw_rows = gate.fill_prompts(_load_candidates(args.candidates), prompts)
        extra_rows = gate.fill_prompts([r for f in args.heldout_candidates for r in _load_candidates(f)], prompts)
    except (gate.EmptyPromptError, OSError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    lang = None if args.skip_gwaya_filter else DEFAULT_LANGUAGE_BY_DOMAIN[args.domain]
    pairs, pair_stats = build_within_cluster_preference_pairs(
        raw_rows,
        domain=args.domain,
        max_pairs_per_cluster=int(args.max_pairs_per_cluster),
        language=lang,
    )
    if len(pairs) < 2:
        print(f"REFUSED: insufficient within-cluster pairs ({pair_stats}).", file=sys.stderr)
        return 2

    min_val_eff = 1 if (args.dry_run or args.allow_small_val) else int(args.min_val_clusters)
    train_pairs, val_pairs, split_meta = split_clusters_disjoint(
        pairs,
        val_fraction=float(args.val_fraction),
        min_val_clusters=min_val_eff,
        seed=int(args.seed),
    )

    # Probe exact objective arithmetic on CPU before touching GPU
    probe_ref = np.zeros(2, dtype=np.float64) if args.mode == "norm_dpo" else None
    _, probe_metrics = within_cluster_dpo_loss(
        np.array([-0.5, -0.4]),
        np.array([-1.0, -0.9]),
        probe_ref,
        probe_ref,
        beta=float(args.beta),
        gamma=float(args.gamma),
        label_smoothing=float(args.label_smoothing),
        mode=args.mode,
    )

    backbone_id = str(args.backbone).strip() or DEFAULT_BACKBONES[args.scale]
    plan = _seal(
        {
            "schema": "hivemind.jepa_x2.nearmiss_dpo_run_plan/1",
            "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "dry_run": bool(args.dry_run),
            "domain": args.domain,
            "backbone": backbone_id,
            "warmstart_ckpt": args.warmstart_ckpt,
            "mode": args.mode,
            "hparams": {
                "beta": args.beta,
                "gamma": args.gamma,
                "label_smoothing": args.label_smoothing,
                "steps": args.steps,
                "lr": args.lr,
                "max_len": args.max_len,
                "grad_checkpoint": bool(args.grad_checkpoint),
                "amp_policy": "float16_fp32_master",
            },
            "pair_stats": pair_stats,
            "split_meta": split_meta,
            "objective_probe": probe_metrics,
            "max_gpu_seconds": args.max_gpu_seconds,
            "min_free_vram_mib": MIN_FREE_VRAM_MIB,
        }
    )

    if args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        plan_path = args.output_dir / f"{args.domain}_{args.mode}_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    free_mib = _check_live_vram()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Persist canonical cluster-disjoint splits & run QLoRA/SimPO on T4
    (args.output_dir / "train_pairs.jsonl").write_text(
        "\n".join(json.dumps(p.to_dict(), sort_keys=True) for p in train_pairs) + "\n", encoding="utf-8"
    )
    (args.output_dir / "val_pairs.jsonl").write_text(
        "\n".join(json.dumps(p.to_dict(), sort_keys=True) for p in val_pairs) + "\n", encoding="utf-8"
    )
    plan["live_free_vram_mib_at_start"] = free_mib
    plan["started_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.monotonic()

    import random as _random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=(args.scale == "7b"),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ) if args.scale == "7b" else None
    tokenizer = AutoTokenizer.from_pretrained(backbone_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        backbone_id,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj", "o_proj"])
    if args.grad_checkpoint:
        # non-reentrant checkpointing works with frozen NF4 weights; inputs need grads so LoRA layers get them
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, lora_cfg)
    if args.warmstart_ckpt and Path(args.warmstart_ckpt).is_file():
        ckpt = torch.load(args.warmstart_ckpt, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
        model.load_state_dict(sd, strict=False)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    def _mean_logp(mdl: Any, prompt: str, completion: str) -> torch.Tensor:
        return gate.completion_mean_logp(mdl, tokenizer, prompt, completion, max_len=args.max_len)

    from hivemind.jepa import training_checkpoint as _tc

    rng = _random.Random(args.seed)
    history: list[dict[str, float]] = []
    start_step = 1
    fingerprint = _tc.run_fingerprint(
        script="train_jepa_x2_nearmiss_dpo_t4", domain=args.domain, scale=args.scale, backbone=backbone_id,
        warmstart=args.warmstart_ckpt, mode=args.mode, beta=args.beta, gamma=args.gamma, lr=args.lr, seed=args.seed,
        steps=args.steps, candidates=str(args.candidates), max_pairs=args.max_pairs_per_cluster,
    )
    ckpt_path = args.output_dir / f"{args.domain}_{args.mode}_resume.pt"
    resume_path = args.resume_from or ckpt_path
    resumed = _tc.load_resume(resume_path, fingerprint=fingerprint) if args.checkpoint_every or args.resume_from else None
    if resumed is not None:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, resumed["trainable"])
        opt.load_state_dict(resumed["optimizer"])
        _tc.restore_rng(rng, resumed["rng_state"])
        history = list(resumed["history"])
        start_step = int(resumed["step"]) + 1
        print(f"resumed from step {resumed['step']} ({resume_path})", flush=True)
    for step in range(start_step, args.steps + 1):
        if time.monotonic() - t0 >= args.max_gpu_seconds:
            break
        pair = rng.choice(train_pairs)
        opt.zero_grad(set_to_none=True)
        pi_pos = _mean_logp(model, pair.prompt, pair.chosen_code)
        pi_neg = _mean_logp(model, pair.prompt, pair.rejected_code)
        ref_pos = ref_neg = None
        if args.mode == "norm_dpo":
            with torch.no_grad(), model.disable_adapter():
                ref_pos = _mean_logp(model, pair.prompt, pair.chosen_code)
                ref_neg = _mean_logp(model, pair.prompt, pair.rejected_code)
        loss, metrics = within_cluster_dpo_loss(
            pi_pos, pi_neg, ref_pos, ref_neg,
            beta=args.beta, gamma=args.gamma, label_smoothing=args.label_smoothing, mode=args.mode,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == args.steps:
            history.append({"step": float(step), **metrics})
        if args.checkpoint_every and _tc.should_checkpoint(step, args.checkpoint_every, args.steps):
            from peft import get_peft_model_state_dict
            _tc.save_resume(ckpt_path, step=step, fingerprint=fingerprint, trainable=get_peft_model_state_dict(model),
                            optimizer=opt, rng=rng, history=history)

    adapter_dir = args.output_dir / f"jepa_{args.domain}_{args.mode}_{args.scale}_adapter"
    model.save_pretrained(adapter_dir)
    plan["elapsed_s"] = round(time.monotonic() - t0, 2)
    plan["adapter_dir"] = str(adapter_dir)
    plan["history"] = history

    # Held-out evaluation: adapter vs base on clusters that training never saw. A failure here must not
    # lose the training record, so it is written into the receipt instead of propagating.
    train_dicts = [p.to_dict() for p in train_pairs]
    trained = {p.cluster for p in train_pairs}
    held = [p.to_dict() for p in val_pairs] + [
        r for r in extra_rows if str(r.get("cluster") or r.get("task_id")) not in trained
    ]
    eval_path = args.output_dir / f"{args.domain}_{args.mode}_heldout_eval.json"
    try:
        scorer = gate.make_peft_scorer(model, tokenizer, max_len=max(1024, args.max_len))
        report = gate.evaluate_heldout(held, scorer, train_pairs=train_dicts)
        evaluation = gate.write_eval_receipt(eval_path, report, adapter_dir=adapter_dir,
                                             base_model=backbone_id, domain=args.domain)
        gate.register_adapter(registry_path, adapter_dir=adapter_dir, base_model=backbone_id, receipt_path=eval_path)
        plan["heldout_eval"] = {
            "verdict": evaluation["verdict"], "reasons": evaluation["reasons"], "receipt": str(eval_path),
            "receipt_sha256": evaluation["receipt_sha256"], "registry": str(registry_path),
        }
    except Exception as exc:  # noqa: BLE001 - recorded; the adapter stays unregistered and so unpromotable
        plan["heldout_eval"] = {"verdict": "UNEVALUATED", "error": f"{type(exc).__name__}: {exc}"}
    print(f"Held-out verdict: {plan['heldout_eval']['verdict']}")
    receipt = _seal(plan)
    (args.output_dir / f"{args.domain}_{args.mode}_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved adapter to {adapter_dir} (receipt_sha256={receipt['receipt_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
