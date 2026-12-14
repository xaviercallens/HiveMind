#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Lean 4 trap benchmark v3: one varied trap per held-out theorem, scored with JEPA-LeanLM v2 (CPU, 0 MiB VRAM).

Why (audit 2026-12-13): the 40-trap benchmark (`build_realistic_semantic_traps`) has 27 of its 40 traps equal to two
fixed strings, and Run 8's training hard negatives include `intro _; exact True.intro`, nearly the type-I template.
Its AUROC (0.9187 Run 8F, 0.9422 v2) therefore mostly measures recognition of those strings.

This benchmark:
- uses the same corpus, 85/15 split (seed 20261201) and closed-form ridge predictor as `benchmark_jepa_v2_vs_v1.py`,
  fitted on the train 85% only;
- builds one trap per held-out theorem (n = 238), rotating over four families, all derived from held-out text only:
    swap_nearest   proof of the most lexically similar *other* held-out theorem (hard negative)
    lemma_subst    one identifier of the proof replaced by an identifier taken from another held-out proof
    tactic_reverse the proof's tactic lines in reverse order (needs >= 2 lines)
    stmt_mutation  the valid proof paired with a mutated statement (= -> !=, <= -> <, + -> *, and -> or)
  If a family's transformation does nothing for a theorem, swap_nearest is used instead (recorded);
- refuses any trap equal to a fixed template of the old benchmark or of the Run 8 training negatives;
- reports overall and per-family AUROC (traps vs all valid pairs) with a pair-bootstrap 95% CI.

Energy = || P(z(sig)) - z(proof) ||^2 with P the ridge predictor, as in the published v2 benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FORBIDDEN_TRAPS = (
    "by\n  intro _\n  have h_triv : True := True.intro\n  exact h_triv",
    "by\n  have h_zero : (0 : Nat) + 0 = 0 := rfl\n  simpa using h_zero",
    ":= by\n  intro _\n  exact True.intro",
    ":= by trivial",
)
FAMILIES = ("swap_nearest", "lemma_subst", "tactic_reverse", "stmt_mutation")
STMT_SWAPS = ((" = ", " ≠ "), (" ≤ ", " < "), (" + ", " * "), (" ∧ ", " ∨ "), (" ≥ ", " > "))
IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_']*(?:\.[A-Za-z0-9_']+)+\b|\b[a-z][A-Za-z0-9]*_[A-Za-z0-9_']+\b")


def shingles(text: str, k: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", text)
    return {s[i : i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def build_traps(
    sigs: Sequence[str],
    proofs: Sequence[str],
    *,
    seed: int = 20261213,
    families: Sequence[str] = FAMILIES,
) -> list[dict[str, Any]]:
    """One trap per held-out theorem; returns dicts with family, trap signature and trap proof."""
    rng = random.Random(seed)
    n = len(sigs)
    sig_sh = [shingles(s) for s in sigs]
    idents = [sorted(set(IDENT_RE.findall(p))) for p in proofs]
    traps: list[dict[str, Any]] = []
    for i in range(n):
        fam = families[i % len(families)]
        t_sig, t_prf, used = sigs[i], None, fam
        if fam == "lemma_subst" and idents[i]:
            target = rng.choice(idents[i])
            pool = [x for j in range(n) if j != i for x in idents[j] if x not in idents[i]]
            if pool:
                cand = proofs[i].replace(target, rng.choice(pool), 1)
                t_prf = cand if cand != proofs[i] else None
        elif fam == "tactic_reverse":
            lines = [ln for ln in proofs[i].splitlines() if ln.strip()]
            body = [ln for ln in lines if ln.strip() not in (":= by", "by")]
            if len(body) >= 2 and body[::-1] != body:
                head = [ln for ln in lines if ln.strip() in (":= by", "by")][:1]
                t_prf = "\n".join(head + body[::-1])
        elif fam == "stmt_mutation":
            for a, b in STMT_SWAPS:
                if a in sigs[i]:
                    t_sig, t_prf = sigs[i].replace(a, b, 1), proofs[i]
                    break
        if t_prf is None or (t_sig == sigs[i] and t_prf == proofs[i]):
            used = "swap_nearest"
            t_sig = sigs[i]
            best_j, best = -1, -1.0
            for j in range(n):
                if j == i or proofs[j] == proofs[i] or sigs[j] == sigs[i]:
                    continue
                s = jaccard(sig_sh[i], sig_sh[j])
                if s > best:
                    best_j, best = j, s
            t_prf = proofs[best_j]
        if t_prf.strip() in {f.strip() for f in FORBIDDEN_TRAPS}:
            raise RuntimeError(f"trap {i} equals a forbidden template")
        traps.append({"index": i, "family": used, "planned_family": fam, "sig": t_sig, "proof": t_prf})
    return traps


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else (0.5 if p == q else 0.0)
    return wins / float(max(1, len(pos) * len(neg)))


def auroc_with_ci(trap_e: Sequence[float], valid_e: Sequence[float], *, n_boot: int = 1000) -> dict[str, Any]:
    rng = random.Random(20261213)
    boots = []
    for _ in range(n_boot):
        bt = [trap_e[rng.randrange(len(trap_e))] for _ in trap_e]
        bv = [valid_e[rng.randrange(len(valid_e))] for _ in valid_e]
        boots.append(auroc(bt, bv))
    boots.sort()
    return {
        "n_traps": len(trap_e),
        "n_valid": len(valid_e),
        "auroc": round(auroc(trap_e, valid_e), 4),
        "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot) - 1], 4)],
    }


def embed(texts: Sequence[str], url: str, *, batch_size: int = 8, max_chars: int = 900):
    import torch
    import torch.nn.functional as F

    out = []
    for s in range(0, len(texts), batch_size):
        sub = [t[:max_chars] if t and t.strip() else "theorem empty : True" for t in texts[s : s + batch_size]]
        req = urllib.request.Request(
            f"{url}/v1/embeddings",
            data=json.dumps({"model": "jepa-leanlm-v2-infonce:latest", "input": sub}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            rows = sorted(json.loads(resp.read().decode("utf-8"))["data"], key=lambda r: int(r.get("index", 0)))
        out.append(F.normalize(torch.tensor([r["embedding"] for r in rows], dtype=torch.float32), p=2.0, dim=-1))
    return torch.cat(out, dim=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embed-url", default="http://127.0.0.1:8096")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/experiments/E_JEPAX_LEAN_TRAP_V3_2026-12-13.json")
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    from hivemind.jepa.jepa_leanlm_server import (
        DEFAULT_DISK2_OUTPUT_DIR,
        harvest_user_and_frontier_lean4_index,
    )
    from hivemind.jepa.latent_jepa_wsp_critic import (
        fit_frozen_jepa_predictor_closed_form,
    )

    t0 = time.perf_counter()
    theorems = harvest_user_and_frontier_lean4_index()
    n = len(theorems)
    bank = torch.load(DEFAULT_DISK2_OUTPUT_DIR / "v2_release" / "jepa_leanlm_v2_index_bank.pt", map_location="cpu", weights_only=False)
    id_to_row = {str(iid): i for i, iid in enumerate(bank["item_ids"])}
    rows = [id_to_row[t.item_id] for t in theorems]
    z_ctx = F.normalize(bank["z_ctx_bank"][rows].to(torch.float64), p=2.0, dim=-1)
    z_tgt = F.normalize(bank["z_tgt_bank"][rows].to(torch.float64), p=2.0, dim=-1)

    idx = list(range(n))
    random.Random(20261201).shuffle(idx)
    split = max(2, int(n * 0.85))
    tr_idx, va_idx = idx[:split], idx[split:]
    pred = fit_frozen_jepa_predictor_closed_form(z_ctx[tr_idx], z_tgt[tr_idx], mode="linear", ridge_lambda=1e-2, seed=20261201)

    sigs = [theorems[i].theorem_signature for i in va_idx]
    proofs = [theorems[i].proof_term for i in va_idx]
    traps = build_traps(sigs, proofs)
    print(f"held-out theorems: {len(va_idx)} | trap families: "
          f"{ {f: sum(t['family'] == f for t in traps) for f in FAMILIES} }", flush=True)

    uniq = sorted(set(sigs) | set(proofs) | {t["sig"] for t in traps} | {t["proof"] for t in traps})
    print(f"embedding {len(uniq)} unique texts via {args.embed_url} ...", flush=True)
    emb = embed(uniq, args.embed_url).to(torch.float64)
    pos = {t: k for k, t in enumerate(uniq)}

    def energy(sig_list: Sequence[str], prf_list: Sequence[str]) -> list[float]:
        zc = emb[[pos[s] for s in sig_list]]
        zp = emb[[pos[p] for p in prf_list]]
        with torch.no_grad():
            pr = F.normalize(zc @ pred.w1.T + pred.b1.unsqueeze(0), p=2.0, dim=-1)
            return ((pr - zp) ** 2).sum(dim=-1).tolist()

    e_valid = energy(sigs, proofs)
    e_trap = energy([t["sig"] for t in traps], [t["proof"] for t in traps])
    result = {
        "schema": "hivemind.jepa_x.lean_trap_benchmark_v3/1",
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "encoder": "jepa-leanlm-v2-qwen25-1.5b-infonce-q8_0.gguf (Run 6F, mean pooling, CPU)",
        "predictor": "closed-form ridge (lambda 1e-2) fitted on the 85% train split only",
        "corpus_theorems": n,
        "held_out_theorems": len(va_idx),
        "family_counts": {f: sum(t["family"] == f for t in traps) for f in FAMILIES},
        "fallbacks_to_swap_nearest": sum(t["family"] != t["planned_family"] for t in traps),
        "forbidden_templates_checked": len(FORBIDDEN_TRAPS),
        "overall": auroc_with_ci(e_trap, e_valid),
        "by_family": {
            f: auroc_with_ci([e for e, t in zip(e_trap, traps) if t["family"] == f], e_valid)
            for f in FAMILIES
            if any(t["family"] == f for t in traps)
        },
        "trap_set_sha256": hashlib.sha256(
            json.dumps([[t["family"], t["sig"], t["proof"]] for t in traps], ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "caveat": "Held out from the ridge predictor; whether the Run 6F encoder saw these theorems in training is not verified.",
    }
    result["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("family_counts", "overall", "by_family")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
