#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Held-out evaluation of a saved near-miss DPO adapter against its base model (adapter disabled).

Clusters present in ``--train-pairs`` are removed from the candidates before scoring. ``--dry-run`` is CPU only:
it reports sizes, the length-only AUROC and the cluster shortfall without loading any model.
Verdict and floors: :mod:`hivemind.jepa.heldout_adapter_gate`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hivemind.jepa import heldout_adapter_gate as gate  # noqa: E402
from hivemind.jepa.honest_auroc import exact_auroc  # noqa: E402
from train_jepa_x2_nearmiss_dpo_t4 import (  # noqa: E402
    DEFAULT_BACKBONES,
    _check_live_vram,
    _guard_out_dir,
    _load_candidates,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--domain", required=True, choices=sorted(gate.TASK_BANKS))
    ap.add_argument("--candidates", type=Path, required=True, nargs="+", help="oracle-labelled candidates or pairs")
    ap.add_argument("--train-pairs", type=Path, required=True, help="train_pairs.jsonl of the adapter's run")
    ap.add_argument("--adapter-dir", type=Path)
    ap.add_argument("--backbone", default=DEFAULT_BACKBONES["7b"])
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", type=Path, help="evaluation receipt path")
    ap.add_argument("--registry", type=Path, help="adapter registry JSON to update")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if not args.dry_run and not (args.adapter_dir and args.out and args.registry):
        ap.error("--adapter-dir, --out and --registry are required without --dry-run")
    try:
        for path in (args.out, args.registry):
            if path is not None:
                _guard_out_dir(path)
        train_pairs = _load_candidates(args.train_pairs)
        trained = {str(p["cluster"]) for p in train_pairs}
        rows = [r for path in args.candidates for r in _load_candidates(path)]
        held = [r for r in rows if str(r.get("cluster") or r.get("task_id")) not in trained]
        held = gate.fill_prompts(held, gate.load_task_prompts(args.domain))
        if args.dry_run:
            items = gate.heldout_items(held)
            pos = [len(i["code"]) for i in items if i["label"] == 1]
            neg = [len(i["code"]) for i in items if i["label"] == 0]
            n_clusters = len(gate._mixed_clusters(items))
            auc = exact_auroc(pos, neg) if pos and neg else None
            print(json.dumps({
                "domain": args.domain, "n_pos": len(pos), "n_neg": len(neg), "n_clusters": n_clusters,
                "length_only_auroc": None if auc is None else round(max(auc, 1.0 - auc), 4),
                "excluded_train_clusters": len({str(r.get("cluster") or r.get("task_id")) for r in rows} & trained),
                "shortfalls": gate.size_shortfalls(len(pos), len(neg), n_clusters),
                "more_clusters_needed": max(0, gate.MIN_CLUSTERS - n_clusters),
            }, indent=2))
            return 0

        gate.adapter_hashes(args.adapter_dir)  # fail before loading the model
        _check_live_vram()

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        model = AutoModelForCausalLM.from_pretrained(args.backbone, quantization_config=bnb,
                                                     torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        scorer = gate.make_peft_scorer(model, tokenizer, max_len=args.max_len)
        report = gate.evaluate_heldout(held, scorer, train_pairs=train_pairs, n_boot=args.n_boot)
        receipt = gate.write_eval_receipt(args.out, report, adapter_dir=args.adapter_dir,
                                          base_model=args.backbone, domain=args.domain)
        gate.register_adapter(args.registry, adapter_dir=args.adapter_dir, base_model=args.backbone,
                              receipt_path=args.out)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: receipt[k] for k in ("verdict", "reasons", "n_pos", "n_neg", "n_clusters")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
