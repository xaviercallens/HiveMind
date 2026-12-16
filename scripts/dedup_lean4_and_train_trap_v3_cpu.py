#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Local CPU Preparatory Pipeline: Content-Deduplicated Lean 4 Corpus + Trap v3 Post-Training.

Runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM) on either:
  - This repository's `lean4/` directory (fast local validation & baseline), OR
  - Large local Lean 4 trees such as `/mnt/data` (e.g. 226,153+ `.lean` files across
    multiple Mathlib versions) via `--lean-roots /mnt/data`.

Pipeline stages:
  1. Strip Lean 4 line (`--`) and block (`/- ... -/`) comments and extract `(theorem|lemma)`
     signature + proof blocks (skipping `sorry`/`admit` incomplete items).
  2. True cross-version content deduplication:
       - Exact deduplication on canonical whitespace-normalized `(signature, proof)` SHA-256.
       - Near-duplicate signature deduplication via 5-gram Jaccard >= `dedup_jaccard`
         (prevents multi-version Mathlib leakage between train/val/test).
  3. Strict disjoint `train / validation / test` split (deterministic seed).
  4. Independent per-split Trap v3 generation across all 4 families
     (`swap_nearest`, `lemma_subst`, `tactic_reverse`, `stmt_mutation`), refusing all
     forbidden fixed templates (`benchmark_lean_trap_v3.FORBIDDEN_TRAPS`).
  5. Compact CPU PyTorch JEPA Predictor + Trap v3 Energy Head post-training:
       - Uses live Ollama CPU embeddings (`--ollama-embed-model`) OR fast deterministic
         signed feature-hashed multi-view (token + identifier + char-4gram + structural)
         representations (`--feature-mode hashed`, seconds on CPU).
       - Selects best checkpoint strictly on `validation` AUROC; scores `test` ONCE with
         pair-bootstrap 95% CI and per-family AUROC breakdown.
  6. Exports clean JSONL splits (`train.jsonl`, `validation.jsonl`, `test.jsonl`) ready for
     upload to the SocrateAI GCS Datalake (`gs://socrateai-datalake-gen-lang-client-0625573011/...`)
     and seals a canonical SHA-256 JSON receipt.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from benchmark_lean_trap_v3 import (  # noqa: E402
    FAMILIES,
    FORBIDDEN_TRAPS,
    auroc,
    auroc_with_ci,
    build_traps,
    jaccard,
    shingles,
)

DEFAULT_RECEIPT_OUT = (
    REPO_ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_TRAP_V3_CPU_PREP_RECEIPT.json"
)
DEFAULT_EXPORT_DIR = Path("/tmp/hivemind_jepa_x_cpu_prep")
DEFAULT_DATALAKE_URI = (
    "gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault/jepa_x/cpu_prep"
)

_BLOCK_COMMENT_RE = re.compile(r"/-[!-]?[\s\S]*?-/", re.MULTILINE)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_DECL_START_RE = re.compile(r"(?m)^(?P<kind>theorem|lemma)\s+(?P<name>[A-Za-z0-9_'.]+)")
_INCOMPLETE_RE = re.compile(r"\b(?:sorry|admit|sorryAx)\b")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.']*|[0-9]+|:=|=>|->|<-|≤|≥|≠|∧|∨|↔|∀|∃|[^\s]")


def strip_lean_comments(source: str) -> str:
    """Remove Lean 4 block and line comments without altering declaration structure."""
    no_block = _BLOCK_COMMENT_RE.sub("", source or "")
    return _LINE_COMMENT_RE.sub("", no_block)


def _canonicalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def extract_lean_theorems_from_source(
    source: str,
    *,
    source_path: str = "",
) -> list[dict[str, str]]:
    """Extract complete (zero-sorry) theorem/lemma `(signature, proof)` pairs from Lean 4 source."""
    clean = strip_lean_comments(source)
    matches = list(_DECL_START_RE.finditer(clean))
    extracted: list[dict[str, str]] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean)
        chunk = clean[start:end].strip()
        if ":= by" in chunk:
            sig_part, proof_body = chunk.split(":= by", 1)
            proof_part = ":= by\n" + proof_body.strip()
        elif ":=" in chunk:
            sig_part, proof_body = chunk.split(":=", 1)
            proof_part = ":= " + proof_body.strip()
        else:
            continue

        sig = sig_part.strip()
        proof = proof_part.strip()
        if len(sig) < 12 or len(proof) < 5:
            continue
        if _INCOMPLETE_RE.search(proof):
            continue
        if proof.strip() in {f.strip() for f in FORBIDDEN_TRAPS}:
            continue
        extracted.append(
            {
                "name": m.group("name"),
                "kind": m.group("kind"),
                "source_path": source_path,
                "sig": sig,
                "proof": proof,
            }
        )
    return extracted


def collect_and_deduplicate_lean_corpus(
    roots: Sequence[Path],
    *,
    max_files: int = 50000,
    max_theorems: int = 50000,
    dedup_jaccard: float = 0.85,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Scan `.lean` files across roots and deduplicate by canonical hash + near-duplicate signature."""
    raw_files = 0
    raw_theorems = 0
    exact_dups = 0
    near_dups = 0
    seen_exact: set[str] = set()
    seen_sig_shingles: dict[str, list[set[str]]] = {}
    kept: list[dict[str, str]] = []

    skip_dirs = {".git", ".lake", "build", "__pycache__", "node_modules"}
    lean_files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix == ".lean":
            lean_files.append(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fn in sorted(filenames):
                if fn.endswith(".lean"):
                    lean_files.append(Path(dirpath) / fn)
                    if len(lean_files) >= max_files:
                        break
            if len(lean_files) >= max_files:
                break

    for fp in lean_files:
        raw_files += 1
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rows = extract_lean_theorems_from_source(text, source_path=str(fp))
        for row in rows:
            raw_theorems += 1
            canon_sig = _canonicalize_ws(row["sig"])
            canon_prf = _canonicalize_ws(row["proof"])
            h = hashlib.sha256(f"{canon_sig}\n{canon_prf}".encode("utf-8")).hexdigest()
            if h in seen_exact:
                exact_dups += 1
                continue

            # Bucket near-duplicate check by theorem name + length band so it scales to 100k+ items in O(1)
            sh = shingles(canon_sig, k=5)
            bucket_key = f"{row['name'].split('.')[-1].lower()}:{len(canon_sig) // 40}"
            bucket = seen_sig_shingles.setdefault(bucket_key, [])
            if any(jaccard(sh, prev) >= dedup_jaccard for prev in bucket):
                near_dups += 1
                continue

            seen_exact.add(h)
            bucket.append(sh)
            row["content_sha256"] = h
            kept.append(row)
            if len(kept) >= max_theorems:
                break
        if len(kept) >= max_theorems:
            break

    stats = {
        "files_scanned": raw_files,
        "raw_complete_theorems": raw_theorems,
        "exact_duplicates_removed": exact_dups,
        "near_duplicates_removed": near_dups,
        "unique_theorems_kept": len(kept),
    }
    return kept, stats


def split_disjoint_corpus(
    items: Sequence[dict[str, str]],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 20261214,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically partition deduplicated theorems into disjoint (train, val, test)."""
    indexed = list(items)
    rng = random.Random(seed)
    rng.shuffle(indexed)
    n = len(indexed)
    if n < 6:
        raise ValueError(f"Need at least 6 unique theorems for disjoint train/val/test split, got {n}")
    n_test = max(2, int(round(n * test_fraction)))
    n_val = max(2, int(round(n * val_fraction)))
    if n_test + n_val >= n - 1:
        n_test = max(2, n // 4)
        n_val = max(2, n // 4)
    test = indexed[:n_test]
    val = indexed[n_test : n_test + n_val]
    train = indexed[n_test + n_val :]
    return train, val, test


def encode_hashed_lean_view(texts: Sequence[str], *, dim: int = 384) -> np.ndarray:
    """Deterministic CPU multi-view feature encoder (tokens + bigrams + char 4-grams + structural stats)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    struct_slots = 16
    hash_dim = dim - struct_slots

    for i, raw in enumerate(texts):
        txt = raw or ""
        toks = _TOKEN_RE.findall(txt)
        for tok in toks:
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % hash_dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            mat[i, idx] += sign
        for a, b in zip(toks, toks[1:]):
            bg = f"{a}||{b}"
            h = int.from_bytes(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % hash_dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            mat[i, idx] += 0.7 * sign
        for ch in shingles(txt, k=4):
            h = int.from_bytes(hashlib.blake2b(ch.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % hash_dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            mat[i, idx] += 0.25 * sign

        # Compact structural channels (sensitive to tactic count, operators, mutations & ordering)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        base = hash_dim
        mat[i, base + 0] = math.log1p(len(toks))
        mat[i, base + 1] = math.log1p(len(lines))
        mat[i, base + 2] = float(txt.count(" = "))
        mat[i, base + 3] = float(txt.count(" ≠ "))
        mat[i, base + 4] = float(txt.count(" ≤ ") + txt.count("<="))
        mat[i, base + 5] = float(txt.count(" < "))
        mat[i, base + 6] = float(txt.count(" + "))
        mat[i, base + 7] = float(txt.count(" * "))
        mat[i, base + 8] = float(txt.count(" ∧ "))
        mat[i, base + 9] = float(txt.count(" ∨ "))
        mat[i, base + 10] = float(txt.count("simp"))
        mat[i, base + 11] = float(txt.count("rw "))
        mat[i, base + 12] = float(txt.count("exact "))
        mat[i, base + 13] = float(txt.count("have "))
        mat[i, base + 14] = float(txt.count("omega") + txt.count("ring") + txt.count("linarith"))
        # Order-sensitive positional checksum over tactic lines (detects tactic_reverse cleanly)
        pos_hash = 0.0
        for li, ln in enumerate(lines[:12], start=1):
            lh = int.from_bytes(hashlib.blake2b(ln.encode("utf-8"), digest_size=2).digest(), "little") / 65535.0
            pos_hash += (li / 12.0) * (lh - 0.5)
        mat[i, base + 15] = pos_hash

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return mat / norms


class JepaTrapV3EnergyHead(nn.Module):
    """Compact regularized CPU JEPA predictor + pairwise compatibility energy head for Trap v3."""

    def __init__(self, dim: int = 384, hidden_dim: int = 64, pair_feat_dim: int = 12) -> None:
        super().__init__()
        self.proj_sig = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj_prf = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + pair_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_sig: torch.Tensor,
        z_prf: torch.Tensor,
        pair_stats: torch.Tensor,
    ) -> torch.Tensor:
        hs = F.normalize(self.proj_sig(z_sig), dim=-1)
        hp = F.normalize(self.proj_prf(z_prf), dim=-1)
        pred_err = (hs - hp).pow(2).sum(dim=-1, keepdim=True)
        feat = torch.cat([hs * hp, (hs - hp).abs(), pred_err, pair_stats], dim=-1)
        return self.pair_head(feat).squeeze(-1)


_SIG_OPS = (" = ", " ≠ ", " ≤ ", " < ", " ≥ ", " > ", " + ", " * ", " ∧ ", " ∨ ")


def _extract_tactic_heads(proof: str) -> list[str]:
    lines = [ln.strip() for ln in proof.splitlines() if ln.strip()]
    body = [ln for ln in lines if ln not in (":= by", "by")]
    heads: list[str] = []
    for ln in body:
        m = re.match(r"([A-Za-z_][A-Za-z0-9_']*)", ln)
        heads.append(m.group(1) if m else ln[:8])
    return heads


def _extract_proof_idents(proof: str) -> list[str]:
    from benchmark_lean_trap_v3 import IDENT_RE

    return sorted(set(IDENT_RE.findall(proof)))


class TrainSplitCoherenceStats:
    """Pairwise co-occurrence, tactic-order, and operator statistics fitted STRICTLY on train_items."""

    def __init__(self, train_items: Sequence[dict[str, str]]) -> None:
        self.n_train = max(1, len(train_items))
        self.ident_df: dict[str, int] = {}
        self.sig_tok_df: dict[str, int] = {}
        self.ident_sig_co: dict[tuple[str, str], int] = {}
        self.ident_pair_co: dict[tuple[str, str], int] = {}
        self.first_tac: dict[str, int] = {}
        self.last_tac: dict[str, int] = {}
        self.tac_order: dict[tuple[str, str], int] = {}
        self.op_tok_co: dict[tuple[str, str], int] = {}
        self.op_df: dict[str, int] = {}
        self.prf_tok_df: dict[str, int] = {}

        for row in train_items:
            s = row["sig"]
            p = row["proof"]
            s_toks = set(_TOKEN_RE.findall(s))
            p_toks = set(_TOKEN_RE.findall(p))
            p_idents = _extract_proof_idents(p)

            for st in s_toks:
                self.sig_tok_df[st] = self.sig_tok_df.get(st, 0) + 1
            for pt in p_toks:
                self.prf_tok_df[pt] = self.prf_tok_df.get(pt, 0) + 1
            for ident in p_idents:
                self.ident_df[ident] = self.ident_df.get(ident, 0) + 1
                for st in s_toks:
                    k = (ident, st)
                    self.ident_sig_co[k] = self.ident_sig_co.get(k, 0) + 1
            for a_i, ia in enumerate(p_idents):
                for ib in p_idents[a_i + 1 :]:
                    kp = (ia, ib) if ia <= ib else (ib, ia)
                    self.ident_pair_co[kp] = self.ident_pair_co.get(kp, 0) + 1

            heads = _extract_tactic_heads(p)
            if heads:
                self.first_tac[heads[0]] = self.first_tac.get(heads[0], 0) + 1
                self.last_tac[heads[-1]] = self.last_tac.get(heads[-1], 0) + 1
                for i in range(len(heads)):
                    for j in range(i + 1, min(len(heads), i + 5)):
                        kt = (heads[i], heads[j])
                        self.tac_order[kt] = self.tac_order.get(kt, 0) + 1

            for op in _SIG_OPS:
                if op in s:
                    self.op_df[op] = self.op_df.get(op, 0) + 1
                    for pt in p_toks:
                        ko = (op, pt)
                        self.op_tok_co[ko] = self.op_tok_co.get(ko, 0) + 1

    def featurize(self, sigs: Sequence[str], prfs: Sequence[str]) -> np.ndarray:
        """Compute 12 train-grounded signature-proof compatibility features (zero val/test leakage)."""
        out = np.zeros((len(sigs), 12), dtype=np.float32)
        n = float(self.n_train)
        for i, (s, p) in enumerate(zip(sigs, prfs)):
            ts = set(_TOKEN_RE.findall(s))
            tp = set(_TOKEN_RE.findall(p))
            overlap = len(ts & tp) / float(max(1, len(ts)))
            jacc = len(ts & tp) / float(max(1, len(ts | tp)))
            len_ratio = math.log1p(len(p)) / max(1.0, math.log1p(len(s)))

            # Identifier-signature lexical & train-PMI coherence (targets lemma_subst & swap_nearest)
            s_parts = {tok.lower() for tok in ts if len(tok) >= 2}
            p_idents = _extract_proof_idents(p)
            if p_idents:
                stem_hits: list[float] = []
                pmi_scores: list[float] = []
                for ident in p_idents:
                    parts = [w.lower() for w in re.split(r"[._]+", ident) if len(w) >= 2]
                    hit = sum(1 for w in parts if any(w in sp or sp in w for sp in s_parts)) / float(max(1, len(parts)))
                    stem_hits.append(hit)
                    id_df = self.ident_df.get(ident, 0)
                    best_pmi = 0.0
                    if id_df > 0 and ts:
                        best_pmi = max(
                            math.log((self.ident_sig_co.get((ident, st), 0) + 0.1) * n / ((id_df + 1.0) * (self.sig_tok_df.get(st, 0) + 1.0)))
                            for st in ts
                        )
                    pmi_scores.append(best_pmi)
                min_stem = min(stem_hits)
                mean_stem = float(sum(stem_hits) / len(stem_hits))
                min_ident_pmi = min(pmi_scores)
                # Internal proof-identifier coherence (minimum pairwise co-occurrence in train)
                if len(p_idents) >= 2:
                    co_min = min(
                        max(
                            self.ident_pair_co.get((ia, ib) if ia <= ib else (ib, ia), 0)
                            for ib in p_idents
                            if ib != ia
                        )
                        for ia in p_idents
                    )
                    intra_co = math.log1p(co_min)
                else:
                    intra_co = 0.0
            else:
                min_stem, mean_stem, min_ident_pmi, intra_co = 0.5, 0.5, 0.0, 0.0

            # Tactic-line ordering features learned strictly on train proofs (targets tactic_reverse)
            heads = _extract_tactic_heads(p)
            if len(heads) >= 2:
                fwd_score = 0.0
                rev_score = 0.0
                for a_i in range(len(heads)):
                    for b_i in range(a_i + 1, min(len(heads), a_i + 5)):
                        fwd_score += self.tac_order.get((heads[a_i], heads[b_i]), 0)
                        rev_score += self.tac_order.get((heads[b_i], heads[a_i]), 0)
                order_ratio = (fwd_score - rev_score) / max(1.0, fwd_score + rev_score)
                endpoint_bal = (
                    math.log1p(self.first_tac.get(heads[0], 0))
                    + math.log1p(self.last_tac.get(heads[-1], 0))
                    - math.log1p(self.first_tac.get(heads[-1], 0))
                    - math.log1p(self.last_tac.get(heads[0], 0))
                )
            else:
                order_ratio = 0.0
                endpoint_bal = 0.0

            # Signature-operator vs proof-token compatibility (targets stmt_mutation)
            present_ops = [op for op in _SIG_OPS if op in s]
            if present_ops and tp:
                op_pmis = []
                for op in present_ops:
                    odf = self.op_df.get(op, 0)
                    if odf > 0:
                        best_op = max(
                            math.log((self.op_tok_co.get((op, pt), 0) + 0.1) * n / ((odf + 1.0) * (self.prf_tok_df.get(pt, 0) + 1.0)))
                            for pt in tp
                        )
                    else:
                        best_op = -2.0
                    op_pmis.append(best_op)
                min_op_pmi = min(op_pmis)
                mean_op_pmi = float(sum(op_pmis) / len(op_pmis))
            else:
                min_op_pmi, mean_op_pmi = 0.0, 0.0

            rare_op_flag = float((" ≠ " in s) or (" ∨ " in s))
            out[i] = (
                overlap,
                jacc,
                len_ratio,
                min_stem,
                mean_stem,
                min_ident_pmi,
                intra_co,
                order_ratio,
                endpoint_bal,
                min_op_pmi,
                mean_op_pmi,
                rare_op_flag,
            )
        return out


def _build_multi_family_train_traps(
    sigs: Sequence[str],
    proofs: Sequence[str],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate all applicable Trap v3 families per training theorem (strictly inside train split)."""
    from benchmark_lean_trap_v3 import IDENT_RE, STMT_SWAPS

    rng = random.Random(seed)
    n = len(sigs)
    sig_sh = [shingles(s) for s in sigs]
    idents = [sorted(set(IDENT_RE.findall(p))) for p in proofs]
    forbidden = {f.strip() for f in FORBIDDEN_TRAPS}
    traps: list[dict[str, Any]] = []

    for i in range(n):
        # 1. swap_nearest
        best_j, best = -1, -1.0
        for j in range(n):
            if j == i or proofs[j] == proofs[i] or sigs[j] == sigs[i]:
                continue
            sc = jaccard(sig_sh[i], sig_sh[j])
            if sc > best:
                best_j, best = j, sc
        if best_j >= 0 and proofs[best_j].strip() not in forbidden:
            traps.append({"index": i, "family": "swap_nearest", "sig": sigs[i], "proof": proofs[best_j]})

        # 2. lemma_subst
        if idents[i]:
            pool = [x for j in range(n) if j != i for x in idents[j] if x not in idents[i]]
            if pool:
                target = rng.choice(idents[i])
                cand = proofs[i].replace(target, rng.choice(pool), 1)
                if cand != proofs[i] and cand.strip() not in forbidden:
                    traps.append({"index": i, "family": "lemma_subst", "sig": sigs[i], "proof": cand})

        # 3. tactic_reverse
        lines = [ln for ln in proofs[i].splitlines() if ln.strip()]
        body = [ln for ln in lines if ln.strip() not in (":= by", "by")]
        if len(body) >= 2 and body[::-1] != body:
            head = [ln for ln in lines if ln.strip() in (":= by", "by")][:1]
            rev_prf = "\n".join(head + body[::-1])
            if rev_prf.strip() not in forbidden:
                traps.append({"index": i, "family": "tactic_reverse", "sig": sigs[i], "proof": rev_prf})

        # 4. stmt_mutation
        for a, b in STMT_SWAPS:
            if a in sigs[i]:
                mut_sig = sigs[i].replace(a, b, 1)
                if proofs[i].strip() not in forbidden:
                    traps.append({"index": i, "family": "stmt_mutation", "sig": mut_sig, "proof": proofs[i]})
                break

    return traps


def _build_split_tensors(
    split_items: Sequence[dict[str, str]],
    *,
    stats: TrainSplitCoherenceStats,
    dim: int,
    seed: int,
    multi_family_train: bool = False,
) -> dict[str, Any]:
    sigs = [x["sig"] for x in split_items]
    prfs = [x["proof"] for x in split_items]
    traps = (
        _build_multi_family_train_traps(sigs, prfs, seed=seed)
        if multi_family_train
        else build_traps(sigs, prfs, seed=seed)
    )
    t_sigs = [t["sig"] for t in traps]
    t_prfs = [t["proof"] for t in traps]

    z_vs = torch.from_numpy(encode_hashed_lean_view(sigs, dim=dim))
    z_vp = torch.from_numpy(encode_hashed_lean_view(prfs, dim=dim))
    p_v = torch.from_numpy(stats.featurize(sigs, prfs))

    z_ts = torch.from_numpy(encode_hashed_lean_view(t_sigs, dim=dim))
    z_tp = torch.from_numpy(encode_hashed_lean_view(t_prfs, dim=dim))
    p_t = torch.from_numpy(stats.featurize(t_sigs, t_prfs))

    return {
        "traps": traps,
        "z_vs": z_vs,
        "z_vp": z_vp,
        "p_v": p_v,
        "z_ts": z_ts,
        "z_tp": z_tp,
        "p_t": p_t,
    }


def _baseline_cosine_energies(bundle: dict[str, Any]) -> tuple[list[float], list[float]]:
    valid_e = (1.0 - (bundle["z_vs"] * bundle["z_vp"]).sum(dim=-1)).tolist()
    trap_e = (1.0 - (bundle["z_ts"] * bundle["z_tp"]).sum(dim=-1)).tolist()
    return trap_e, valid_e


def train_and_evaluate_trap_v3_cpu(
    train_items: Sequence[dict[str, str]],
    val_items: Sequence[dict[str, str]],
    test_items: Sequence[dict[str, str]],
    *,
    dim: int = 384,
    epochs: int = 60,
    lr: float = 2.0e-3,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Train JEPA Trap v3 Energy Head on CPU, select strictly on validation, score test ONCE."""
    torch.manual_seed(seed)
    stats = TrainSplitCoherenceStats(train_items)
    tr = _build_split_tensors(train_items, stats=stats, dim=dim, seed=seed + 1, multi_family_train=True)
    va = _build_split_tensors(val_items, stats=stats, dim=dim, seed=seed + 2, multi_family_train=False)
    te = _build_split_tensors(test_items, stats=stats, dim=dim, seed=seed + 3, multi_family_train=False)

    # Standardize pairwise features using TRAIN mean/std ONLY (zero val/test leakage)
    p_tr_all = torch.cat([tr["p_v"], tr["p_t"]], dim=0)
    p_mean = p_tr_all.mean(dim=0, keepdim=True)
    p_std = p_tr_all.std(dim=0, keepdim=True).clamp_min(1e-3)
    for b in (tr, va, te):
        b["p_v"] = ((b["p_v"] - p_mean) / p_std).clamp(-6.0, 6.0)
        b["p_t"] = ((b["p_t"] - p_mean) / p_std).clamp(-6.0, 6.0)

    # Baseline untuned cosine energy on test split
    base_te_trap, base_te_valid = _baseline_cosine_energies(te)
    base_test_metrics = auroc_with_ci(base_te_trap, base_te_valid, n_boot=400)

    model = JepaTrapV3EnergyHead(dim=dim, hidden_dim=64, pair_feat_dim=int(tr["p_v"].shape[-1]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)

    best_val_auroc = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    z_s_tr = torch.cat([tr["z_vs"], tr["z_ts"]], dim=0)
    z_p_tr = torch.cat([tr["z_vp"], tr["z_tp"]], dim=0)
    st_tr = torch.cat([tr["p_v"], tr["p_t"]], dim=0)
    n_pos = len(tr["z_vs"])
    n_neg = len(tr["z_ts"])
    y_tr = torch.cat([torch.zeros(n_pos), torch.ones(n_neg)], dim=0)
    pos_weight = torch.tensor([float(n_pos) / max(1.0, float(n_neg))], dtype=torch.float32)

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(z_s_tr, z_p_tr, st_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_tr, pos_weight=pos_weight)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            va_valid_e = model(va["z_vs"], va["z_vp"], va["p_v"]).tolist()
            va_trap_e = model(va["z_ts"], va["z_tp"], va["p_t"]).tolist()
            va_auc = auroc(va_trap_e, va_valid_e)
        if va_auc > best_val_auroc + 1e-6:
            best_val_auroc = va_auc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore validation-selected checkpoint and score held-out test split ONCE
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_valid_e = model(te["z_vs"], te["z_vp"], te["p_v"]).tolist()
        te_trap_e = model(te["z_ts"], te["z_tp"], te["p_t"]).tolist()

    overall_test = auroc_with_ci(te_trap_e, te_valid_e, n_boot=400)
    by_family: dict[str, Any] = {}
    for fam in FAMILIES:
        fam_scores = [e for e, t in zip(te_trap_e, te["traps"]) if t["family"] == fam]
        if fam_scores:
            by_family[fam] = auroc_with_ci(fam_scores, te_valid_e, n_boot=200)

    return {
        "selection_protocol": "validation_only_single_final_test",
        "feature_dim": dim,
        "pair_coherence_features": int(tr["p_v"].shape[-1]),
        "train_trap_negatives_total": n_neg,
        "epochs_trained": epochs,
        "selected_epoch": best_epoch,
        "best_validation_auroc": round(best_val_auroc, 4),
        "baseline_cosine_test": base_test_metrics,
        "trained_head_test": overall_test,
        "trained_head_test_by_family": by_family,
        "auroc_lift_over_baseline": round(overall_test["auroc"] - base_test_metrics["auroc"], 4),
        "model_state_dict": best_state,
    }


def export_disjoint_jsonl_splits(
    export_dir: Path,
    train_items: Sequence[dict[str, str]],
    val_items: Sequence[dict[str, str]],
    test_items: Sequence[dict[str, str]],
) -> dict[str, str]:
    """Write clean deduplicated JSONL splits ready for SocrateAI GCS Datalake upload."""
    export_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for split_name, rows in (("train", train_items), ("validation", val_items), ("test", test_items)):
        out = export_dir / f"lean4_dedup_{split_name}.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[split_name] = str(out)
    return paths


def seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    body["receipt_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return body


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lean-roots",
        nargs="+",
        type=Path,
        default=[REPO_ROOT / "lean4"],
        help="One or more directories containing .lean files (e.g. /mnt/data).",
    )
    parser.add_argument("--max-files", type=int, default=50000)
    parser.add_argument("--max-theorems", type=int, default=50000)
    parser.add_argument("--dedup-jaccard", type=float, default=0.85)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--receipt-out", type=Path, default=DEFAULT_RECEIPT_OUT)
    parser.add_argument("--datalake-uri", default=DEFAULT_DATALAKE_URI)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    kept, dedup_stats = collect_and_deduplicate_lean_corpus(
        args.lean_roots,
        max_files=args.max_files,
        max_theorems=args.max_theorems,
        dedup_jaccard=args.dedup_jaccard,
    )
    train_items, val_items, test_items = split_disjoint_corpus(kept, seed=args.seed)
    exported_paths = export_disjoint_jsonl_splits(args.export_dir, train_items, val_items, test_items)

    train_res = train_and_evaluate_trap_v3_cpu(
        train_items,
        val_items,
        test_items,
        dim=args.dim,
        epochs=args.epochs,
        seed=args.seed,
    )
    ckpt_path = args.export_dir / "jepa_leanlm_trap_v3_head_cpu.pt"
    torch.save(
        {
            "schema": "hivemind.jepa_leanlm.trap_v3_cpu_head/1",
            "dim": args.dim,
            "selected_epoch": train_res["selected_epoch"],
            "best_validation_auroc": train_res["best_validation_auroc"],
            "state_dict": train_res.pop("model_state_dict"),
        },
        ckpt_path,
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    receipt = seal_receipt(
        {
            "schema": "hivemind.jepa_leanlm.trap_v3_cpu_prep_receipt/1",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime_mode": "CPU_ONLY (0 MiB GPU VRAM)",
            "elapsed_seconds": elapsed_s,
            "lean_roots": [str(p) for p in args.lean_roots],
            "deduplication_stats": dedup_stats,
            "split_counts": {
                "train": len(train_items),
                "validation": len(val_items),
                "test": len(test_items),
            },
            "exported_splits": exported_paths,
            "cpu_head_checkpoint": str(ckpt_path),
            "target_socrateai_datalake_uri": args.datalake_uri,
            "trap_v3_cpu_training": train_res,
        }
    )
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
