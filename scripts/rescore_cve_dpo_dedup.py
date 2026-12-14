#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Re-score the CyberNative CVE DPO AUROC on a test subset with train near-duplicates removed (no training).

Audit 2026-12-13: the Run 7 CVE split (`load_cybernative_cve_dpo_splits`, seed 20261201) is disjoint only on the
exact `(lang, question)` text. On the 200 test pairs, 16 have secure code with character 5-gram Jaccard >= 0.9 to a
training pair and 51 have >= 0.7. This script:

1. rebuilds the split exactly and measures, for each test pair, the maximum Jaccard of its prompt and of its chosen
   code against every training pair (CPU);
2. loads a saved checkpoint the same way it was evaluated (same backbone, adapter layers and V0 calibration texts),
   re-scores all 200 test pairs and checks that the published AUROC is reproduced (|delta| <= 0.005);
3. scores the "clean" subset whose prompt and chosen-code Jaccard are both below the threshold (default 0.7), and the
   near-duplicate complement, with a bootstrap 95% CI.

Checkpoints are read only; nothing is trained or written to Disk 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CKPT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")

# name -> (checkpoint file, V0 calibration recipe, published dpo_reward_auroc, source receipt)
MODELS: dict[str, dict[str, Any]] = {
    "seclm_7b": {
        "ckpt": "jepa_seclm_7b_nf4_p0.pt",
        "v0": "wiki+lambada",
        "published_auroc": 0.9375,
        "source": "JEPA_SECLM_PHASE1_RECEIPT.json scales.7b.jepa_seclm_p0.cve_dpo_200",
    },
    "run7c_7b": {
        "ckpt": "jepa_leanlm_run7c_qwen25_7b_nf4_joint_infonce_dpo_p0.pt",
        "v0": "wiki",
        "published_auroc": 0.9741,
        "source": "JEPA_LEANLM_RUN7_3B_7B_CVE_DPO_RECEIPT.json stages.7c Joint_InfoNCE_CVE_DPO_P0 final",
    },
}


def shingles(text: str, k: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", text.lower())
    return {s[i : i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def near_duplicate_profile(train: Sequence[dict[str, str]], test: Sequence[dict[str, str]]) -> list[dict[str, float]]:
    """For each test pair, the max Jaccard of its prompt and of its chosen code against any training pair."""
    tr = [(shingles(r["prompt"]), shingles(r["chosen"])) for r in train]
    out = []
    for r in test:
        q, c = shingles(r["prompt"]), shingles(r["chosen"])
        out.append(
            {
                "item_id": r["item_id"],
                "max_prompt_jaccard": round(max(jaccard(q, x[0]) for x in tr), 4),
                "max_chosen_jaccard": round(max(jaccard(c, x[1]) for x in tr), 4),
            }
        )
    return out


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / float(max(1, len(pos) * len(neg)))


def subset_metrics(rc: Sequence[float], rr: Sequence[float], idx: Sequence[int], *, n_boot: int = 1000) -> dict[str, Any]:
    """Unpaired AUROC (as published), paired preference accuracy, and a pair-bootstrap 95% CI for the AUROC."""
    if not idx:
        return {"n_pairs": 0}
    c = [rc[i] for i in idx]
    r = [rr[i] for i in idx]
    rng = random.Random(20261213)
    boots = []
    for _ in range(n_boot):
        s = [rng.randrange(len(idx)) for _ in idx]
        boots.append(auroc([c[j] for j in s], [r[j] for j in s]))
    boots.sort()
    return {
        "n_pairs": len(idx),
        "dpo_reward_auroc": round(auroc(c, r), 4),
        "auroc_ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot) - 1], 4)],
        "pref_acc": round(sum(1 for a, b in zip(c, r) if a > b) / len(idx), 4),
    }


def score_model(name: str, spec: dict[str, Any], test: Sequence[dict[str, str]]) -> dict[str, Any]:
    import torch
    from run_jepa_leanlm_overnight_run6_t4 import load_lambada_prose_eval
    from run_jepa_leanlm_run7_t4 import (
        DPO_BETA,
        QWEN25_CODER_7B_LOCAL_DIR,
        STAGE7C_LAYERS,
        calibrate_thin_v0_on_wikitext_cpu_gram,
        completion_logprob_stats,
        load_run7_backbone,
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

    check_vram_guard(f"cve_dedup_{name}")
    ckpt = torch.load(CKPT_DIR / spec["ckpt"], map_location="cpu", weights_only=False)
    d0_wiki, _, _ = load_wikitext2_disjoint_prose(n_d0=128, n_eval=128)
    d0 = list(d0_wiki)
    if spec["v0"] == "wiki+lambada":
        lamb_eval, _ = load_lambada_prose_eval(n_eval=128)
        lamb_cal, _ = load_disjoint_lambada_calibration(eval_passages=lamb_eval, n_cal=128)
        d0 += list(lamb_cal)

    model, tok = load_run7_backbone(QWEN25_CODER_7B_LOCAL_DIR, load_in_4bit=True, enable_grad_ckpt=False)
    mods = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7C_LAYERS)
    v0_map, _ = calibrate_thin_v0_on_wikitext_cpu_gram(model, tok, d0, mods, eval_batch_size=2)
    ref = precompute_cve_reference_logprobs(model, tok, test, mods, batch_size=2)

    sd = ckpt["lora_state_dict"]
    matched = 0
    for mname, mod in mods.items():
        if mname not in sd:
            continue
        mod.set_v0(v0_map[mname])
        mod.lora_A.data.copy_(sd[mname]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
        mod.lora_B.data.copy_(sd[mname]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
        mod.project_in_place()
        mod.active = True
        matched += 1
    if matched == 0:
        raise RuntimeError(f"{name}: no adapter module matched the checkpoint")

    model.eval()
    pc, pr = [], []
    with torch.no_grad():
        for s in range(0, len(test), 2):
            sub = test[s : s + 2]
            prs = [r["prompt"] for r in sub]
            cs, _ = completion_logprob_stats(model, tok, prs, [r["chosen"] for r in sub])
            rs, _ = completion_logprob_stats(model, tok, prs, [r["rejected"] for r in sub])
            pc.extend(cs.cpu().tolist())
            pr.extend(rs.cpu().tolist())
    rc = [DPO_BETA * (a - b) for a, b in zip(pc, ref["chosen_sum"])]
    rr = [DPO_BETA * (a - b) for a, b in zip(pr, ref["rejected_sum"])]
    del model
    torch.cuda.empty_cache()
    return {"modules_matched": matched, "reward_chosen": rc, "reward_rejected": rr}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--profile-only", action="store_true", help="CPU near-duplicate profile only, no model.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts/experiments/E_JEPAX_CVE_DEDUP_RESCORE_2026-12-13.json")
    args = ap.parse_args(argv)

    from run_jepa_leanlm_run7_t4 import load_cybernative_cve_dpo_splits

    t0 = time.perf_counter()
    train, _val, test = load_cybernative_cve_dpo_splits(n_val=200, n_test=200, seed=20261201)
    prof = near_duplicate_profile(train, test)
    clean = [i for i, p in enumerate(prof) if p["max_prompt_jaccard"] < args.threshold and p["max_chosen_jaccard"] < args.threshold]
    dup = [i for i in range(len(test)) if i not in set(clean)]
    receipt: dict[str, Any] = {
        "schema": "hivemind.jepa_x.cve_dedup_rescore/1",
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": {"seed": 20261201, "n_train": len(train), "n_test": len(test)},
        "near_duplicate_rule": f"char 5-gram Jaccard vs every train pair; clean = prompt AND chosen < {args.threshold}",
        "near_duplicate_counts": {
            "chosen_ge_0.9": sum(p["max_chosen_jaccard"] >= 0.9 for p in prof),
            "chosen_ge_0.7": sum(p["max_chosen_jaccard"] >= 0.7 for p in prof),
            "prompt_ge_0.7": sum(p["max_prompt_jaccard"] >= 0.7 for p in prof),
            "clean": len(clean),
            "near_duplicate": len(dup),
        },
        "test_ids_sha256": hashlib.sha256("|".join(r["item_id"] for r in test).encode()).hexdigest(),
        "models": {},
    }
    print(json.dumps(receipt["near_duplicate_counts"]), flush=True)
    if not args.profile_only:
        for name in args.models:
            spec = MODELS[name]
            s = score_model(name, spec, test)
            rc, rr = s["reward_chosen"], s["reward_rejected"]
            full = subset_metrics(rc, rr, list(range(len(test))))
            reproduced = abs(full["dpo_reward_auroc"] - spec["published_auroc"]) <= 0.005
            receipt["models"][name] = {
                "checkpoint": spec["ckpt"],
                "published_auroc": spec["published_auroc"],
                "published_source": spec["source"],
                "modules_matched": s["modules_matched"],
                "all_200": full,
                "reproduced_published": reproduced,
                "clean_subset": subset_metrics(rc, rr, clean),
                "near_duplicate_subset": subset_metrics(rc, rr, dup),
            }
            print(f"{name}: {json.dumps(receipt['models'][name])}", flush=True)
    receipt["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"receipt -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
