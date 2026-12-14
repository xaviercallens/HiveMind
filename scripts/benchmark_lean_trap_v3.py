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


def filter_encoder_disjoint_run6f(
    theorems: Sequence[Any],
    indices: Sequence[int],
    *,
    eval_fraction: float = 0.06,
    holdout_fraction: float = 0.02,
    seed: int = 20261130,
) -> tuple[list[int], int]:
    """Keep only indices NOT assigned to Run 6F's train split (enforces encoder-disjoint evaluation)."""
    from hivemind.jepa.lean4_corpus_jepa_pipeline import assign_deterministic_split

    kept: list[int] = []
    excluded = 0
    for i in indices:
        sig = str(getattr(theorems[i], "theorem_signature", "")).strip()
        norm_key = re.sub(r"\s+", " ", sig).strip()
        sig_sha = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
        sp = assign_deterministic_split(
            sig_sha,
            eval_fraction=eval_fraction,
            holdout_fraction=holdout_fraction,
            seed=seed,
        )
        if sp == "train":
            excluded += 1
        else:
            kept.append(i)
    return kept, excluded


def embed_hf_mean_pool(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str = "cpu",
    batch_size: int = 8,
    max_length: int = 256,
    max_chars: int = 900,
):
    """L2-normalized masked mean-pool embeddings matching Run 6F/8F evaluation (CPU or CUDA)."""
    import torch
    import torch.nn.functional as F

    model.eval()
    dev = torch.device(device)
    chunks = []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            sub = [t[:max_chars] if t and t.strip() else "theorem empty : True" for t in texts[s : s + batch_size]]
            enc = tokenizer(
                sub,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            backbone = getattr(model, "model", model)
            out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            hidden = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            chunks.append(F.normalize(pooled, p=2.0, dim=-1).cpu())
    return torch.cat(chunks, dim=0)


def load_run8f_encoder(base_model: Path | str, ckpt_path: Path, *, device: str = "cuda"):
    """Load Qwen2.5-Coder-1.5B + Run 8F ThinProjectedLoRA checkpoint for Trap v3 evaluation."""
    import torch
    from run_jepa_leanlm_run7_t4 import (
        STAGE7A_LAYERS,
        load_run7_backbone,
        wrap_backbone_thin_projected_lora,
    )

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Run 8F checkpoint not found: {ckpt_path}")
    model, tok = load_run7_backbone(base_model, load_in_4bit=False, enable_grad_ckpt=False)
    if device == "cpu":
        model = model.to("cpu").float()
    else:
        model = model.to(device)
    lora_modules = wrap_backbone_thin_projected_lora(model, adapt_layers=STAGE7A_LAYERS)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("lora_state_dict") or {}
    loaded = 0
    with torch.no_grad():
        for k, mod in lora_modules.items():
            if k in sd:
                mod.lora_A.copy_(sd[k]["lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(sd[k]["lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.active = True
                loaded += 1
    if loaded == 0:
        raise RuntimeError(f"Run 8F checkpoint {ckpt_path} loaded 0 matching LoRA modules")
    model.eval()
    return model, tok, loaded


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--encoder-mode", choices=("ollama", "run8f"), default="ollama")
    ap.add_argument("--embed-url", default="http://127.0.0.1:8096")
    ap.add_argument("--run8f-ckpt", type=Path, default=None, help="Path to jepa_leanlm_run8f_15b_uniformity_dual_p0.pt")
    ap.add_argument("--base-model", type=str, default="", help="Local or HF model dir for --encoder-mode run8f")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument(
        "--encoder-disjoint-run6f",
        action="store_true",
        help="Exclude theorems assigned to Run 6F train split (seed=20261130) from held-out evaluation.",
    )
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

    idx = list(range(n))
    random.Random(20261201).shuffle(idx)
    split = max(2, int(n * 0.85))
    tr_idx, va_idx = idx[:split], idx[split:]
    excluded_run6f_train = 0
    if args.encoder_disjoint_run6f:
        va_idx, excluded_run6f_train = filter_encoder_disjoint_run6f(theorems, va_idx)
        if len(va_idx) < 4:
            raise RuntimeError(
                f"Too few encoder-disjoint held-out theorems remaining ({len(va_idx)}); supply a larger corpus."
            )

    sigs = [theorems[i].theorem_signature for i in va_idx]
    proofs = [theorems[i].proof_term for i in va_idx]
    traps = build_traps(sigs, proofs)
    print(f"held-out theorems: {len(va_idx)} | trap families: "
          f"{ {f: sum(t['family'] == f for t in traps) for f in FAMILIES} }", flush=True)

    uniq = sorted(set(sigs) | set(proofs) | {t["sig"] for t in traps} | {t["proof"] for t in traps})

    if args.encoder_mode == "run8f":
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        ckpt_path = args.run8f_ckpt or (DEFAULT_DISK2_OUTPUT_DIR / "jepa_leanlm_run8f_15b_uniformity_dual_p0.pt")
        from run_jepa_leanlm_run7_t4 import QWEN25_CODER_15B_LOCAL_DIR

        base_dir = Path(args.base_model) if args.base_model else QWEN25_CODER_15B_LOCAL_DIR
        model, tok, loaded_loras = load_run8f_encoder(base_dir, ckpt_path, device=dev)
        tr_sigs = [theorems[i].theorem_signature for i in tr_idx]
        tr_prfs = [theorems[i].proof_term for i in tr_idx]
        tr_uniq = sorted(set(tr_sigs) | set(tr_prfs))
        print(f"embedding {len(tr_uniq)} train + {len(uniq)} eval texts via Run 8F ({dev}, {loaded_loras} LoRA modules)...", flush=True)
        tr_emb = embed_hf_mean_pool(model, tok, tr_uniq, device=dev, batch_size=args.batch_size, max_length=args.max_length).to(torch.float64)
        tr_pos = {t: k for k, t in enumerate(tr_uniq)}
        z_ctx_tr = tr_emb[[tr_pos[s] for s in tr_sigs]]
        z_tgt_tr = tr_emb[[tr_pos[p] for p in tr_prfs]]
        pred = fit_frozen_jepa_predictor_closed_form(z_ctx_tr, z_tgt_tr, mode="linear", ridge_lambda=1e-2, seed=20261201)
        emb = embed_hf_mean_pool(model, tok, uniq, device=dev, batch_size=args.batch_size, max_length=args.max_length).to(torch.float64)
        encoder_label = f"Run8F_15B_HypersphericalUniformity_DualP0 ({ckpt_path.name}, mean pooling, {dev})"
        caveat = (
            "Encoder-disjoint held-out subset excluding Run 6F train split (seed=20261130)."
            if args.encoder_disjoint_run6f
            else "Held out from the ridge predictor; pass --encoder-disjoint-run6f to exclude Run 6/8 train split theorems."
        )
    else:
        bank = torch.load(DEFAULT_DISK2_OUTPUT_DIR / "v2_release" / "jepa_leanlm_v2_index_bank.pt", map_location="cpu", weights_only=False)
        id_to_row = {str(iid): i for i, iid in enumerate(bank["item_ids"])}
        rows = [id_to_row[t.item_id] for t in theorems]
        z_ctx = F.normalize(bank["z_ctx_bank"][rows].to(torch.float64), p=2.0, dim=-1)
        z_tgt = F.normalize(bank["z_tgt_bank"][rows].to(torch.float64), p=2.0, dim=-1)
        pred = fit_frozen_jepa_predictor_closed_form(z_ctx[tr_idx], z_tgt[tr_idx], mode="linear", ridge_lambda=1e-2, seed=20261201)
        print(f"embedding {len(uniq)} unique texts via {args.embed_url} ...", flush=True)
        emb = embed(uniq, args.embed_url).to(torch.float64)
        encoder_label = "jepa-leanlm-v2-qwen25-1.5b-infonce-q8_0.gguf (Run 6F, mean pooling, CPU)"
        caveat = (
            "Encoder-disjoint held-out subset excluding Run 6F train split (seed=20261130)."
            if args.encoder_disjoint_run6f
            else "Held out from the ridge predictor; Run 6F split-overlap audit confirmed ~92% overlap unless --encoder-disjoint-run6f is set."
        )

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
        "encoder_mode": args.encoder_mode,
        "encoder": encoder_label,
        "encoder_disjoint_run6f": bool(args.encoder_disjoint_run6f),
        "excluded_run6f_train_theorems": excluded_run6f_train,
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
        "caveat": caveat,
    }
    result["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("family_counts", "overall", "by_family")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
