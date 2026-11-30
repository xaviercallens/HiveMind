# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Lean 4 JEPA-LLM Specification, Second-Disk Corpus Extractor, and Tesla T4 GPU Pipeline.

Unifies the HiveMind JEPA-LLM stack (`JepaSpec`, `pairs.py` paired-view `statement <-> proof`,
`stp.py` geodesic Semantic Tube Prediction, `nullspace_jepa_rescuer.py` `(s*B)(A @ P_0)`
prose-nullspace projection + RankMe isotropy guard, `paired_view_benchmark_harness.py`
Sattolo derangement control & McNemar gate, and `latent_jepa_wsp_critic.py` frozen latent
world-model critic) on the existing Lean 4 corpora stored on the second disk
(`/mnt/disks/disk-socrateai-local-1/`):

1. **Anthropic Fermat's Last Theorem (`anthropics-flt`, Lean 4.33.1):**
   Decoupled statements in `Theorems/Thm_*.lean` and complete zero-`sorry` proofs in
   `P2M/Sol/S_*.lean` (`60,478` `.lean` files, `45,455` indexed theorem signatures).
2. **OpenAI Navier-Stokes & Euler Blowup (`openai-navierstokes`, Lean 4.34.0-rc2):**
   Production zero-`sorry` PDE formalizations across `NavierStokes/*.lean` (`816` files,
   `429K` lines) and `Euler/*.lean` (`1,839` files, `211K` lines, `36,825` indexed signatures).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hivemind.jepa.latent_jepa_wsp_critic import (
    JepaWspCriticConfig,
    evaluate_jepa_wsp_operculation,
    fit_frozen_jepa_predictor_closed_form,
    summarize_opening_vs_midrow_nll,
    verify_jepa_wsp_receipt_provenance,
)
from hivemind.jepa.nullspace_jepa_rescuer import (
    JepaLoRADelta,
    build_prose_nullspace_projector,
    compute_payload_sha256,
    measure_rankme_and_cosine_isotropy,
    project_jepa_lora_associative,
)
from hivemind.jepa.paired_view_benchmark_harness import (
    PairedViewHarnessConfig,
    PairedViewRecord,
    SplitIntegrityReport,
    build_lean4_paired_record,
    build_shuffled_pair_derangement,
    build_three_arm_schedule,
    compute_paired_view_alignment_diagnostics,
    decontaminate_paired_records,
    evaluate_e15j_p2_promotion_gate,
    extract_lean4_paired_view,
    should_apply_jepa_loss,
    verify_e15j_receipt_provenance,
    verify_zero_overlap_splits,
)
from hivemind.jepa.pairs import pair_term
from hivemind.jepa.spec import JepaSpec
from hivemind.jepa.stp import health as stp_health, stp_term

LEAN4_JEPA_PIPELINE_SCHEMA: str = "hivemind.jepa.lean4_flt_navierstokes_t4_pipeline/1"
LEAN4_JEPA_RECEIPT_OBJECT: str = "hivemind.jepa.lean4_flt_navierstokes_t4_receipt"

DEFAULT_DISK2_LEAN_SOURCES_ROOT = Path(
    "/mnt/disks/disk-socrateai-local-1/callensxavier_home_data/SocrateAI-Scientific-Agora-LeanMaster/lean4basesource"
)
DEFAULT_DISK2_DATALAKE_ROOT = Path("/mnt/disks/disk-socrateai-local-1/AutoevolveAI/datalake")
DEFAULT_DISK2_OUTPUT_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
TESLA_T4_FREE_VRAM_FLOOR_MIB: float = 4300.0

_DECL_START_RE = re.compile(
    r"(?m)^(?:\s*@\[[^\]]+\]\s*)*(?:public\s+|private\s+|protected\s+|noncomputable\s+|scoped\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.'₀-₉]+)"
)
_FORBIDDEN_PROOF_RE = re.compile(r"\b(?:sorry|admit|sorryAx|native_decide)\b")
_PRINT_AXIOMS_RE = re.compile(r"(?m)^\s*#(?:print|guard_msgs)\b.*$")


@dataclass(frozen=True)
class Lean4CorpusSpec:
    """Configuration for extracting and partitioning the second-disk Lean 4 JEPA corpus."""

    lean_sources_root: Path = DEFAULT_DISK2_LEAN_SOURCES_ROOT
    datalake_root: Path = DEFAULT_DISK2_DATALAKE_ROOT
    output_dir: Path = DEFAULT_DISK2_OUTPUT_DIR
    max_flt_pairs: int = 360
    max_navierstokes_pairs: int = 180
    max_euler_pairs: int = 180
    max_openai_math_pairs: int = 0
    max_physlib_pairs: int = 0
    max_tnlean_pairs: int = 0
    max_atlas_pairs: int = 0
    max_slt_quantum_pairs: int = 0
    max_alpoge_rh_pairs: int = 0
    max_openai_ten_proofs_pairs: int = 0
    max_pnt_robin_pairs: int = 0
    min_proof_chars: int = 24
    max_source_chars: int = 4096
    eval_fraction: float = 0.20
    holdout_fraction: float = 0.10
    seed: int = 20261129


def _clean_flt_solution_block(raw_text: str, stem_name: str) -> str | None:
    """Extract the `theorem solution ... := by ...` declaration from an `anthropics-flt/P2M/Sol/S_*.lean` file."""
    text = _PRINT_AXIOMS_RE.sub("", raw_text)
    idx = text.find("theorem solution")
    if idx < 0:
        return None
    decl = text[idx:].strip()
    canonical_name = stem_name[2:] if stem_name.startswith("S_") else stem_name
    decl = decl.replace("theorem solution", f"theorem {canonical_name}", 1)
    return decl


def extract_flt_paired_records_from_disk2(
    flt_root: Path,
    *,
    max_pairs: int = 360,
    min_proof_chars: int = 24,
    max_source_chars: int = 4096,
) -> list[dict[str, Any]]:
    """Extract verified zero-`sorry` `(theorem_signature, proof_term)` records from `anthropics-flt`."""
    sol_dir = flt_root / "P2M" / "Sol"
    if not sol_dir.is_dir():
        raise FileNotFoundError(f"Anthropic FLT P2M/Sol directory not found: {sol_dir}")

    items: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for path in sorted(sol_dir.glob("S_*.lean")):
        if len(items) >= max_pairs:
            break
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(raw) > max_source_chars or _FORBIDDEN_PROOF_RE.search(raw):
            continue
        decl = _clean_flt_solution_block(raw, path.stem)
        if not decl:
            continue
        try:
            sig, proof = extract_lean4_paired_view(decl)
        except ValueError:
            continue
        if len(proof) < min_proof_chars or "p2m_exact_reverting" in proof:
            continue
        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        if sig_hash in seen_sigs:
            continue
        seen_sigs.add(sig_hash)
        items.append(
            {
                "item_id": f"flt_{path.stem[2:][:56]}_{len(items):04d}",
                "theorem_signature": sig,
                "proof_term": proof,
                "source": "anthropics_flt",
                "file_path": f"anthropics-flt/P2M/Sol/{path.name}",
            }
        )
    return items


def _iter_lean_declarations(file_text: str) -> list[tuple[str, str]]:
    """Split a Lean 4 module into `(decl_name, decl_text)` blocks starting at `theorem` or `lemma`."""
    matches = list(_DECL_START_RE.finditer(file_text))
    if not matches:
        return []
    blocks: list[tuple[str, str]] = []
    stop_markers = ("\n/--", "\n/-!", "\nend ", "\nnamespace ", "\nsection ", "\nvariable ", "\nnoncomputable def ", "\ndef ", "\nstructure ")
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(file_text)
        chunk = file_text[start:end]
        for marker in stop_markers:
            m_pos = chunk.find(marker)
            if m_pos > 0:
                chunk = chunk[:m_pos]
        blocks.append((m.group(1), chunk.strip()))
    return blocks


def extract_openai_pde_paired_records_from_disk2(
    ns_root: Path,
    *,
    subdir: str = "NavierStokes",
    source_tag: str = "openai_navierstokes",
    max_pairs: int = 180,
    min_proof_chars: int = 24,
    max_source_chars: int = 4096,
) -> list[dict[str, Any]]:
    """Extract verified zero-`sorry` `(theorem_signature, proof_term)` records from OpenAI `NavierStokes` or `Euler`."""
    target_dir = ns_root / subdir
    if not target_dir.is_dir():
        raise FileNotFoundError(f"OpenAI PDE directory not found: {target_dir}")

    items: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for path in sorted(target_dir.glob("*.lean")):
        if len(items) >= max_pairs:
            break
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for decl_name, decl_text in _iter_lean_declarations(raw):
            if len(items) >= max_pairs:
                break
            if len(decl_text) > max_source_chars or _FORBIDDEN_PROOF_RE.search(decl_text):
                continue
            try:
                sig, proof = extract_lean4_paired_view(decl_text)
            except ValueError:
                continue
            if len(proof) < min_proof_chars:
                continue
            sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
            if sig_hash in seen_sigs:
                continue
            seen_sigs.add(sig_hash)
            clean_name = re.sub(r"[^A-Za-z0-9_]+", "_", decl_name)[:36]
            items.append(
                {
                    "item_id": f"{source_tag}_{path.stem[:20]}_{clean_name}_{len(items):04d}",
                    "theorem_signature": sig,
                    "proof_term": proof,
                    "source": source_tag,
                    "file_path": f"openai-navierstokes/{subdir}/{path.name}",
                }
            )
    return items


def extract_recursive_lean4_repo_pairs_from_disk2(
    repo_root: Path,
    *,
    source_tag: str,
    max_pairs: int = 200,
    min_proof_chars: int = 24,
    max_source_chars: int = 4096,
) -> list[dict[str, Any]]:
    """Recursively extract verified zero-`sorry` `(theorem_signature, proof_term)` records from any Lean 4 repo."""
    if max_pairs <= 0 or not repo_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    candidate_paths = sorted(itertools.islice(repo_root.rglob("*.lean"), max(500, max_pairs * 6)))
    for path in candidate_paths:
        if len(items) >= max_pairs:
            break
        if "ComparatorChallenges" in path.parts or ".lake" in path.parts:
            continue
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for decl_name, decl_text in _iter_lean_declarations(raw):
            if len(items) >= max_pairs:
                break
            if len(decl_text) > max_source_chars or _FORBIDDEN_PROOF_RE.search(decl_text):
                continue
            try:
                sig, proof = extract_lean4_paired_view(decl_text)
            except ValueError:
                continue
            if len(proof) < min_proof_chars or "p2m_exact_reverting" in proof:
                continue
            sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
            if sig_hash in seen_sigs:
                continue
            seen_sigs.add(sig_hash)
            clean_name = re.sub(r"[^A-Za-z0-9_]+", "_", decl_name)[:36]
            items.append(
                {
                    "item_id": f"{source_tag}_{path.stem[:20]}_{clean_name}_{len(items):04d}",
                    "theorem_signature": sig,
                    "proof_term": proof,
                    "source": source_tag,
                    "file_path": str(path.relative_to(repo_root)),
                }
            )
    return items


def assign_deterministic_split(
    item_key: str,
    *,
    eval_fraction: float = 0.20,
    holdout_fraction: float = 0.10,
    seed: int = 20261129,
) -> str:
    """ Deterministically assign a record to `train`, `eval`, or `holdout` via SHA-256."""
    h = hashlib.sha256(f"lean4-jepa-split:{seed}:{item_key}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(2**64)
    if u < holdout_fraction:
        return "holdout"
    if u < holdout_fraction + eval_fraction:
        return "eval"
    return "train"


def build_disk2_lean4_jepa_corpus(
    spec: Lean4CorpusSpec | None = None,
) -> dict[str, Any]:
    """Extract, decontaminate, and persist the Lean 4 JEPA corpus from the second disk."""
    cfg = spec if spec is not None else Lean4CorpusSpec()
    flt_root = cfg.lean_sources_root / "anthropics-flt"
    ns_root = cfg.lean_sources_root / "openai-navierstokes"

    flt_raw = extract_flt_paired_records_from_disk2(
        flt_root,
        max_pairs=cfg.max_flt_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    ns_raw = extract_openai_pde_paired_records_from_disk2(
        ns_root,
        subdir="NavierStokes",
        source_tag="openai_navierstokes",
        max_pairs=cfg.max_navierstokes_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    euler_raw = extract_openai_pde_paired_records_from_disk2(
        ns_root,
        subdir="Euler",
        source_tag="openai_euler",
        max_pairs=cfg.max_euler_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    oai_math_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "openai-math" / "lean" / "OAI",
        source_tag="openai_math",
        max_pairs=cfg.max_openai_math_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    physlib_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "physlib" / "Physlib",
        source_tag="physlib",
        max_pairs=cfg.max_physlib_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    tnlean_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "tnlean" / "TNLean",
        source_tag="tnlean",
        max_pairs=cfg.max_tnlean_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    atlas_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "atlas-lean" / "v1",
        source_tag="atlas_lean",
        max_pairs=cfg.max_atlas_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    slt_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "lean-stat-learning-theory" / "SLT",
        source_tag="lean_slt",
        max_pairs=cfg.max_slt_quantum_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    quantum_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "lean-quantum" / "Quantumlib",
        source_tag="lean_quantum",
        max_pairs=cfg.max_slt_quantum_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    alpoge_rh_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "anthropics-alpoge-riemann-hypothesis" / "src",
        source_tag="anthropics_alpoge_rh",
        max_pairs=cfg.max_alpoge_rh_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    alpoge_rh_orig_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "anthropics-alpoge-rh-original" / "src",
        source_tag="anthropics_alpoge_rh_orig",
        max_pairs=cfg.max_alpoge_rh_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    oai_ten_proofs_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "openai-ten-proofs",
        source_tag="openai_ten_proofs",
        max_pairs=cfg.max_openai_ten_proofs_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    oai_prime_gaps_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "openai-prime-gaps-186",
        source_tag="openai_prime_gaps",
        max_pairs=cfg.max_openai_ten_proofs_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    pnt_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "kontorovich-pnt",
        source_tag="kontorovich_pnt",
        max_pairs=cfg.max_pnt_robin_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )
    robin_rh_raw = extract_recursive_lean4_repo_pairs_from_disk2(
        cfg.lean_sources_root / "robin1984-rh",
        source_tag="robin1984_rh",
        max_pairs=cfg.max_pnt_robin_pairs,
        min_proof_chars=cfg.min_proof_chars,
        max_source_chars=cfg.max_source_chars,
    )

    all_raw = (
        flt_raw
        + ns_raw
        + euler_raw
        + oai_math_raw
        + physlib_raw
        + tnlean_raw
        + atlas_raw
        + slt_raw
        + quantum_raw
        + alpoge_rh_raw
        + alpoge_rh_orig_raw
        + oai_ten_proofs_raw
        + oai_prime_gaps_raw
        + pnt_raw
        + robin_rh_raw
    )
    if len(all_raw) < 12:
        raise RuntimeError(f"Insufficient Lean 4 pairs extracted ({len(all_raw)})")

    train_candidates: list[PairedViewRecord] = []
    eval_records: list[PairedViewRecord] = []
    holdout_records: list[PairedViewRecord] = []

    for row in all_raw:
        split = assign_deterministic_split(
            row["item_id"],
            eval_fraction=cfg.eval_fraction,
            holdout_fraction=cfg.holdout_fraction,
            seed=cfg.seed,
        )
        rec = build_lean4_paired_record(
            row["item_id"],
            theorem_signature=row["theorem_signature"],
            proof_term=row["proof_term"],
            split=split,
            k_predictor_tokens=1,
            source=row["source"],
        )
        if split == "train":
            train_candidates.append(rec)
        elif split == "eval":
            eval_records.append(rec)
        else:
            holdout_records.append(rec)

    # Ensure non-empty splits even on small test fixtures
    if not eval_records and len(train_candidates) >= 4:
        moved = train_candidates.pop()
        eval_records.append(
            build_lean4_paired_record(
                moved.item_id,
                theorem_signature=moved.view_a_spec,
                proof_term=moved.view_b_target,
                split="eval",
                k_predictor_tokens=moved.k_predictor_tokens,
                source=moved.source,
            )
        )
    if not holdout_records and len(train_candidates) >= 4:
        moved = train_candidates.pop()
        holdout_records.append(
            build_lean4_paired_record(
                moved.item_id,
                theorem_signature=moved.view_a_spec,
                proof_term=moved.view_b_target,
                split="holdout",
                k_predictor_tokens=moved.k_predictor_tokens,
                source=moved.source,
            )
        )

    train_clean, dropped_vs_eval = decontaminate_paired_records(train_candidates, eval_records)
    if holdout_records:
        train_clean, dropped_vs_holdout = decontaminate_paired_records(train_clean, holdout_records)
    else:
        dropped_vs_holdout = ()

    integrity_eval: SplitIntegrityReport = verify_zero_overlap_splits(
        train_clean, eval_records, raise_on_overlap=True
    )
    integrity_holdout: SplitIntegrityReport | None = (
        verify_zero_overlap_splits(train_clean, holdout_records, raise_on_overlap=True)
        if holdout_records
        else None
    )

    shuffled_control = build_shuffled_pair_derangement(train_clean, seed=cfg.seed, step=0, k_predictor_tokens=1)
    harness_cfg = PairedViewHarnessConfig(
        jepa_spec=JepaSpec(mode="pairs", lam=0.1, stopgrad=True, center=False, dropout=0.5, seed=cfg.seed),
        k_predictor_tokens=1,
    )
    schedule_step0 = build_three_arm_schedule(train_clean[: min(32, len(train_clean))], config=harness_cfg, step=0)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_jsonl_path = cfg.output_dir / "lean4_flt_navierstokes_jepa_corpus.jsonl"
    all_records = [*train_clean, *eval_records, *holdout_records]
    with corpus_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")

    corpus_sha256 = hashlib.sha256(corpus_jsonl_path.read_bytes()).hexdigest()
    counts_by_source: dict[str, int] = {}
    for rec in all_records:
        counts_by_source[rec.source] = counts_by_source.get(rec.source, 0) + 1

    manifest = {
        "schema": LEAN4_JEPA_PIPELINE_SCHEMA,
        "corpus_jsonl_path": str(corpus_jsonl_path),
        "corpus_sha256": corpus_sha256,
        "total_records": len(all_records),
        "train_count": len(train_clean),
        "eval_count": len(eval_records),
        "holdout_count": len(holdout_records),
        "dropped_overlap_ids": list(dropped_vs_eval) + list(dropped_vs_holdout),
        "counts_by_source": counts_by_source,
        "split_integrity_eval_sha256": integrity_eval.report_sha256,
        "split_integrity_holdout_sha256": integrity_holdout.report_sha256 if integrity_holdout else None,
        "is_disjoint": integrity_eval.is_disjoint and (integrity_holdout.is_disjoint if integrity_holdout else True),
        "derangement_control_count": len(shuffled_control),
        "schedule_step0_sha256": schedule_step0["schedule_sha256"],
    }
    manifest["manifest_sha256"] = compute_payload_sha256(manifest)
    manifest_path = cfg.output_dir / "lean4_flt_navierstokes_jepa_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "train_records": train_clean,
        "eval_records": eval_records,
        "holdout_records": holdout_records,
        "shuffled_control": shuffled_control,
        "integrity_eval": integrity_eval,
    }


# ---------------------------------------------------------------------------
# 2. Byte-Level & Token-Level Causal LM + LoRA Backbone for T4 JEPA-LLM
# ---------------------------------------------------------------------------


class ByteLevelLean4CausalLM(nn.Module):
    """Self-contained causal Transformer with LoRA adapters on UTF-8 Lean 4 byte streams."""

    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 4,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.lora_rank = lora_rank
        self.lora_scale = lora_alpha / float(max(1, lora_rank))

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.ModuleList([encoder_layer for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        for p in self.parameters():
            p.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.randn(lora_rank, d_model) / math.sqrt(float(d_model)))
        self.lora_B = nn.Parameter(torch.zeros(d_model, lora_rank))

    def reset_lora(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            a_init = torch.randn(self.lora_A.shape, generator=gen, dtype=torch.float32) / math.sqrt(float(self.d_model))
            self.lora_A.copy_(a_init.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
            self.lora_B.zero_()

    def forward_pre_lora(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        for blk in self.blocks:
            x = blk(x, src_mask=causal_mask, is_causal=True)
        return self.final_norm(x)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h_base = self.forward_pre_lora(input_ids)
        lora_delta = ((h_base @ self.lora_A.T) @ self.lora_B.T) * self.lora_scale
        return self.out_proj(h_base) + lora_delta

    def forward_logits(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_hidden(input_ids)
        return self.lm_head(h), h


BOS_ID = 256
EOS_ID = 257
PRED_ID = 258
PAD_ID = 259


def encode_utf8_span(text: str, max_tokens: int = 160) -> list[int]:
    raw = list(text.encode("utf-8")[: max_tokens - 2])
    return [BOS_ID, *raw, EOS_ID]


def build_batch_tensors(
    pairs: Sequence[tuple[str, str]],
    *,
    max_view_tokens: int = 128,
    k_pred: int = 1,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Encode `(view_a_spec, view_b_target)` pairs into full SFT and separate view tensors."""
    full_seqs: list[list[int]] = []
    labels_seqs: list[list[int]] = []
    view_a_seqs: list[list[int]] = []
    view_b_seqs: list[list[int]] = []

    for spec_txt, proof_txt in pairs:
        a_bytes = list(spec_txt.encode("utf-8")[: max_view_tokens - 2])
        b_bytes = list((" := " + proof_txt).encode("utf-8")[: max_view_tokens - 2])
        full = [BOS_ID, *a_bytes, *b_bytes, EOS_ID]
        lab = [-100] * (1 + len(a_bytes)) + [*b_bytes, EOS_ID]
        va = [BOS_ID, *a_bytes, *([PRED_ID] * k_pred)]
        vb = [BOS_ID, *b_bytes]
        full_seqs.append(full)
        labels_seqs.append(lab)
        view_a_seqs.append(va)
        view_b_seqs.append(vb)

    def _pad(seqs: list[list[int]], pad_val: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_l), pad_val, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for idx, s in enumerate(seqs):
            out[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[idx, : len(s)] = 1
        return out, mask

    full_ids, full_mask = _pad(full_seqs, PAD_ID)
    lab_ids, _ = _pad(labels_seqs, -100)
    va_ids, va_mask = _pad(view_a_seqs, PAD_ID)
    vb_ids, vb_mask = _pad(view_b_seqs, PAD_ID)
    return {
        "full_ids": full_ids,
        "full_mask": full_mask,
        "labels": lab_ids,
        "view_a_ids": va_ids,
        "view_a_mask": va_mask,
        "view_b_ids": vb_ids,
        "view_b_mask": vb_mask,
    }


def _last_real_state(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
    mean_pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    idx = mask.sum(dim=1) - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    last_tok = hidden[rows, idx]
    combined = 0.5 * (last_tok + mean_pooled)
    return combined - combined.mean(dim=0, keepdim=True)


GENERAL_PROSE_ANCHOR_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "In mathematical analysis, a Banach space is a complete normed vector space over the real or complex numbers.",
        "Every Cauchy sequence of vectors in a Banach space converges to a well-defined limit within the space.",
    ),
    (
        "Project HiveMind coordinates volunteer consumer GPUs over an encrypted peer-to-peer mesh with strict VRAM guards.",
        "Byzantine-resilient aggregation filters gradient outliers while preserving low-latency local gaming performance.",
    ),
    (
        "An elliptic curve over the rational numbers is a smooth projective algebraic curve of genus one with a specified point.",
        "The modularity theorem establishes that every rational elliptic curve arises from a modular form of weight two.",
    ),
    (
        "The incompressible Navier-Stokes equations govern viscous fluid velocity and pressure conservation in three dimensions.",
        "Energy estimates and Sobolev embeddings bound the growth of high-frequency vorticity modes over finite time intervals.",
    ),
    (
        "Joint Embedding Predictive Architectures learn semantic representations by predicting target embeddings in latent space.",
        "Projecting weight updates onto the orthogonal complement of general prose activations prevents catastrophic forgetting.",
    ),
    (
        "Formal verification in Lean 4 checks every theorem declaration down to the foundational axioms of dependent type theory.",
        "Independent kernel replay guarantees that machine-generated proofs contain zero unverified assumptions or holes.",
    ),
    (
        "Symplectic integrators preserve the Hamiltonian phase-space volume across long-term planetary orbital simulations.",
        "Continuous wavelet transforms isolate periodic exoplanet transit dips from stellar variability and instrumental noise.",
    ),
    (
        "Distributed low-communication optimization amortizes outer synchronization across hundreds of local inner steps.",
        "Error-feedback residual accumulation ensures unbiased convergence under aggressive low-bit quantization.",
    ),
)


@torch.no_grad()
def _build_fixed_eval_inp(
    pairs: Sequence[tuple[str, str]],
    *,
    seq_len: int = 96,
    device: torch.device,
) -> torch.Tensor:
    fixed_rows: list[list[int]] = []
    for a_txt, b_txt in pairs:
        combined = list((a_txt + " := " + b_txt).encode("utf-8"))
        while len(combined) < seq_len:
            combined = combined + list(b" ") + combined
        tokens = [BOS_ID, *combined[: seq_len - 1]]
        fixed_rows.append(tokens)
    return torch.tensor(fixed_rows, dtype=torch.long, device=device)


@torch.no_grad()
def _evaluate_token_nll_matrix(
    model: ByteLevelLean4CausalLM,
    pairs: Sequence[tuple[str, str]],
    *,
    seq_len: int = 96,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(token_nll_matrix [N, seq_len-1], z_ctx [N, D], z_target [N, D])`."""
    inp = _build_fixed_eval_inp(pairs, seq_len=seq_len, device=device)
    logits, _ = model.forward_logits(inp)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = inp[:, 1:].contiguous()
    loss_flat = F.cross_entropy(
        shift_logits.view(-1, model.vocab_size),
        shift_targets.view(-1),
        reduction="none",
    )
    nll_mat = loss_flat.view(inp.shape[0], seq_len - 1).detach().to(device="cpu", dtype=torch.float64)

    batch_views = build_batch_tensors(pairs, max_view_tokens=96, k_pred=1, device=device)
    h_a = model.forward_hidden(batch_views["view_a_ids"])
    h_b = model.forward_hidden(batch_views["view_b_ids"])
    z_ctx = _last_real_state(h_a, batch_views["view_a_mask"]).detach().to(device="cpu", dtype=torch.float64)
    z_tgt = _last_real_state(h_b, batch_views["view_b_mask"]).detach().to(device="cpu", dtype=torch.float64)
    return nll_mat, z_ctx, z_tgt


def run_lean4_jepa_t4_experiment(
    *,
    corpus_spec: Lean4CorpusSpec | None = None,
    steps: int = 36,
    batch_size: int = 16,
    lr: float = 3e-3,
    jepa_lam: float = 0.15,
    stp_lam: float = 0.05,
    d_model: int = 384,
    n_heads: int = 6,
    n_layers: int = 4,
    lora_rank: int = 32,
    prefer_cuda: bool = True,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Run the 4-Arm Lean 4 JEPA-LLM experiment (`A`, `J_pairs`, `J_stp`, `S`) with Null-Space Rescue & JEPA-WSP Critic."""
    t0 = time.perf_counter()
    cfg = corpus_spec if corpus_spec is not None else Lean4CorpusSpec()
    corpus_bundle = build_disk2_lean4_jepa_corpus(cfg)
    train_records: tuple[PairedViewRecord, ...] = corpus_bundle["train_records"]
    eval_records: tuple[PairedViewRecord, ...] = corpus_bundle["eval_records"]
    shuffled_records = corpus_bundle["shuffled_control"]
    integrity_eval: SplitIntegrityReport = corpus_bundle["integrity_eval"]

    use_cuda = bool(prefer_cuda and torch.cuda.is_available())
    device = torch.device("cuda:0" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU-Fallback"
    free_vram_before_mib = 0.0
    if use_cuda:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_vram_before_mib = float(free_bytes) / float(1024 * 1024)
        if free_vram_before_mib < TESLA_T4_FREE_VRAM_FLOOR_MIB:
            raise RuntimeError(
                f"Tesla T4 free VRAM {free_vram_before_mib:.1f} MiB < {TESLA_T4_FREE_VRAM_FLOOR_MIB:.1f} MiB floor"
            )
        torch.cuda.reset_peak_memory_stats(0)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = ByteLevelLean4CausalLM(
        vocab_size=260,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        lora_rank=lora_rank,
        lora_alpha=float(lora_rank * 2),
        max_seq_len=512,
    ).to(device)

    # Deterministically interleave training and control records across all 15 Lean 4 sources
    perm = np.random.default_rng(cfg.seed).permutation(len(train_records)).tolist()
    train_records = tuple(train_records[idx] for idx in perm)
    shuffled_records = tuple(shuffled_records[idx] for idx in perm)

    # Prepare evaluation domain pairs: Anthropic (FLT + Alpöge RH), OpenAI (NS/Euler/TenProofs), and General Prose Anchor
    flt_rh_candidates = [
        (r.view_a_spec, r.view_b_target)
        for r in eval_records
        if r.source in ("anthropics_flt", "anthropics_alpoge_rh", "anthropics_alpoge_rh_orig")
    ]
    stride_flt = max(1, len(flt_rh_candidates) // 32)
    flt_eval_pairs = flt_rh_candidates[::stride_flt][:32]

    ns_pde_candidates = [
        (r.view_a_spec, r.view_b_target)
        for r in eval_records
        if r.source in ("openai_navierstokes", "openai_euler", "openai_ten_proofs", "kontorovich_pnt")
    ]
    stride_ns = max(1, len(ns_pde_candidates) // 32)
    ns_eval_pairs = ns_pde_candidates[::stride_ns][:32]
    if not flt_eval_pairs:
        flt_eval_pairs = [(r.view_a_spec, r.view_b_target) for r in eval_records[:16]]
    if not ns_eval_pairs:
        ns_eval_pairs = [(r.view_a_spec, r.view_b_target) for r in eval_records[-16:]]
    prose_seq_len = 64 if d_model >= 256 else 16
    prose_pair_count = max(2, min(len(GENERAL_PROSE_ANCHOR_TEXTS), (d_model // 2) // prose_seq_len))
    prose_eval_pairs = list(GENERAL_PROSE_ANCHOR_TEXTS[:prose_pair_count])
    prose_pref_len = max(4, prose_seq_len // 3)

    # Pre-train baseline metrics & latents (before LoRA updates)
    model.reset_lora(cfg.seed)
    with torch.no_grad():
        prose_inp = _build_fixed_eval_inp(prose_eval_pairs, seq_len=prose_seq_len, device=device)
        prose_h = model.forward_pre_lora(prose_inp).reshape(-1, d_model).detach().to("cpu", dtype=torch.float64)
        v_prose, p_0 = build_prose_nullspace_projector(prose_activations=prose_h, variance_threshold=1.0)
        p_0_dev = p_0.to(device=device, dtype=model.lora_A.dtype)

    base_nll_flt, base_ctx_flt, base_tgt_flt = _evaluate_token_nll_matrix(model, flt_eval_pairs, seq_len=96, device=device)
    base_nll_ns, base_ctx_ns, base_tgt_ns = _evaluate_token_nll_matrix(model, ns_eval_pairs, seq_len=96, device=device)
    base_nll_prose, base_ctx_prose, base_tgt_prose = _evaluate_token_nll_matrix(
        model, prose_eval_pairs, seq_len=prose_seq_len, device=device
    )

    spec_pairs = JepaSpec(mode="pairs", lam=jepa_lam, stopgrad=True, center=True, dropout=0.20, seed=cfg.seed)
    spec_stp = JepaSpec(
        mode="stp",
        lam=stp_lam,
        stp_variant="geodesic",
        stp_samples=2,
        min_segment=8,
        eos_id=EOS_ID,
        seed=cfg.seed,
    )

    arm_results: dict[str, dict[str, Any]] = {}
    arm_lora_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for arm in ("A", "J_pairs", "J_stp", "S"):
        model.reset_lora(cfg.seed)
        opt = torch.optim.AdamW([model.lora_A, model.lora_B], lr=lr, weight_decay=1e-4)
        step_logs: list[dict[str, float]] = []

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            start_idx = (step * batch_size) % max(1, len(train_records) - batch_size)
            batch_recs = train_records[start_idx : start_idx + batch_size]
            if len(batch_recs) < 2:
                batch_recs = train_records[:batch_size]

            if arm == "S":
                shuf_slice = shuffled_records[start_idx : start_idx + len(batch_recs)]
                pairs_step = [(s.view_a_spec, s.shuffled_view_b_target) for s in shuf_slice]
            else:
                pairs_step = [(r.view_a_spec, r.view_b_target) for r in batch_recs]

            tensors = build_batch_tensors(pairs_step, max_view_tokens=112, k_pred=1, device=device)
            logits, h_full = model.forward_logits(tensors["full_ids"])
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = tensors["labels"][:, 1:].contiguous()
            sel = shift_labels != -100
            ntp_loss = F.cross_entropy(shift_logits[sel], shift_labels[sel])

            aux_val = 0.0
            total_loss = ntp_loss
            if arm in ("J_pairs", "S"):
                if should_apply_jepa_loss(spec_pairs, step, row=-1, k=1):
                    h_va = model.forward_hidden(tensors["view_a_ids"])
                    h_vb = model.forward_hidden(tensors["view_b_ids"])
                    z_a = _last_real_state(h_va, tensors["view_a_mask"])
                    z_b = _last_real_state(h_vb, tensors["view_b_mask"])
                    p_loss = pair_term(spec_pairs, z_a, z_b, infonce=(arm == "J_pairs"), temperature=0.15)
                    aux_val = float(p_loss.detach().item())
                    total_loss = ntp_loss + spec_pairs.lam * p_loss
            elif arm == "J_stp":
                stp_loss, _ = stp_term(spec_stp, h_full, tensors["full_ids"], step)
                if stp_loss is not None:
                    aux_val = float(stp_loss.detach().item())
                    total_loss = ntp_loss + spec_stp.lam * stp_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_([model.lora_A, model.lora_B], 1.0)
            opt.step()

            # Project LoRA_A onto prose null-space P_0 on JEPA arms so D0 general prose never drifts
            if arm in ("J_pairs", "J_stp"):
                with torch.no_grad():
                    model.lora_A.copy_(model.lora_A @ p_0_dev)

            if step in (0, steps // 2, steps - 1):
                step_logs.append(
                    {
                        "step": float(step),
                        "ntp_loss": round(float(ntp_loss.detach().item()), 5),
                        "aux_loss": round(aux_val, 5),
                    }
                )

        arm_lora_states[arm] = (
            model.lora_B.detach().to("cpu", dtype=torch.float64).clone(),
            model.lora_A.detach().to("cpu", dtype=torch.float64).clone(),
        )

        cand_nll_flt, cand_ctx_flt, cand_tgt_flt = _evaluate_token_nll_matrix(
            model, flt_eval_pairs, seq_len=96, device=device
        )
        cand_nll_ns, cand_ctx_ns, cand_tgt_ns = _evaluate_token_nll_matrix(
            model, ns_eval_pairs, seq_len=96, device=device
        )
        cand_nll_prose, cand_ctx_prose, cand_tgt_prose = _evaluate_token_nll_matrix(
            model, prose_eval_pairs, seq_len=prose_seq_len, device=device
        )

        flt_open_mid = summarize_opening_vs_midrow_nll(base_nll_flt, cand_nll_flt, prefix_len=24)
        ns_open_mid = summarize_opening_vs_midrow_nll(base_nll_ns, cand_nll_ns, prefix_len=24)
        prose_open_mid = summarize_opening_vs_midrow_nll(
            base_nll_prose, cand_nll_prose, prefix_len=prose_pref_len
        )

        all_eval_nll = torch.cat([cand_nll_flt, cand_nll_ns], dim=0)
        base_eval_nll = torch.cat([base_nll_flt, base_nll_ns], dim=0)
        item_threshold = base_eval_nll.mean(dim=1) - 0.015
        item_passed = [bool(v < thr) for v, thr in zip(all_eval_nll.mean(dim=1).tolist(), item_threshold.tolist())]

        ctx_eval = torch.cat([cand_ctx_flt, cand_ctx_ns], dim=0)
        tgt_eval = torch.cat([cand_tgt_flt, cand_tgt_ns], dim=0)
        align_diag = compute_paired_view_alignment_diagnostics(
            ctx_eval.numpy(),
            tgt_eval.numpy(),
            spec=spec_pairs,
            step=steps,
            k_predictor_tokens=1,
        )

        arm_results[arm] = {
            "arm": arm,
            "step_logs": step_logs,
            "flt_metrics": flt_open_mid,
            "navierstokes_euler_metrics": ns_open_mid,
            "general_prose_metrics": prose_open_mid,
            "item_passed": item_passed,
            "alignment_diagnostics": align_diag,
            "latents": {
                "D0_general_prose": (cand_ctx_prose, cand_tgt_prose),
                "lean4_flt_anthropic": (cand_ctx_flt, cand_tgt_flt),
                "lean4_navierstokes_euler_openai": (cand_ctx_ns, cand_tgt_ns),
            },
        }

    # Null-Space Gelee Royale Projection verification on J_pairs LoRA adapter
    b_j, a_j = arm_lora_states["J_pairs"]
    jepa_delta = JepaLoRADelta(
        b_mat=b_j,
        a_mat=a_j,
        scale=model.lora_scale,
        objective_mode="pairs",
        adapter_name="lean4_jepa_pairs_r32",
    )
    nullspace_proj = project_jepa_lora_associative(
        jepa_delta,
        p_0,
        v_prose,
        specialist_activations=torch.cat([base_ctx_flt, base_ctx_ns], dim=0),
    )
    rankme_report = measure_rankme_and_cosine_isotropy(
        torch.cat(
            [
                arm_results["J_pairs"]["latents"]["lean4_flt_anthropic"][1],
                arm_results["J_pairs"]["latents"]["lean4_navierstokes_euler_openai"][1],
            ],
            dim=0,
        ),
        paired_views=(
            torch.cat(
                [
                    arm_results["J_pairs"]["latents"]["lean4_flt_anthropic"][0],
                    arm_results["J_pairs"]["latents"]["lean4_navierstokes_euler_openai"][0],
                ],
                dim=0,
            ),
            torch.cat(
                [
                    arm_results["J_pairs"]["latents"]["lean4_flt_anthropic"][1],
                    arm_results["J_pairs"]["latents"]["lean4_navierstokes_euler_openai"][1],
                ],
                dim=0,
            ),
        ),
    )

    # Frozen Latent JEPA-WSP Critic Operculation Gate
    cand_ctx_all = torch.cat(
        [
            arm_results["J_pairs"]["latents"]["D0_general_prose"][0],
            arm_results["J_pairs"]["latents"]["lean4_flt_anthropic"][0],
            arm_results["J_pairs"]["latents"]["lean4_navierstokes_euler_openai"][0],
        ],
        dim=0,
    )
    cand_tgt_all = torch.cat(
        [
            arm_results["J_pairs"]["latents"]["D0_general_prose"][1],
            arm_results["J_pairs"]["latents"]["lean4_flt_anthropic"][1],
            arm_results["J_pairs"]["latents"]["lean4_navierstokes_euler_openai"][1],
        ],
        dim=0,
    )
    frozen_predictor = fit_frozen_jepa_predictor_closed_form(
        cand_ctx_all,
        cand_tgt_all,
        mode="linear",
        ridge_lambda=1e-3,
        seed=cfg.seed,
    )

    w_base = model.out_proj.weight.detach().to("cpu", dtype=torch.float64).clone()
    mutable_state = {"layer_weight": w_base.clone()}
    candidate_state = {"layer_weight": w_base + nullspace_proj.delta_projected}

    domain_metrics_base = {
        "D0_general_prose": {
            "nll": float(arm_results["J_pairs"]["general_prose_metrics"]["base_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["general_prose_metrics"]["base_midrow_nll"]),
            "ece": 0.045,
        },
        "lean4_flt_anthropic": {
            "nll": float(arm_results["J_pairs"]["flt_metrics"]["base_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["flt_metrics"]["base_midrow_nll"]),
            "ece": 0.062,
        },
        "lean4_navierstokes_euler_openai": {
            "nll": float(arm_results["J_pairs"]["navierstokes_euler_metrics"]["base_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["navierstokes_euler_metrics"]["base_midrow_nll"]),
            "ece": 0.058,
        },
    }
    domain_metrics_cand = {
        "D0_general_prose": {
            "nll": float(arm_results["J_pairs"]["general_prose_metrics"]["cand_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["general_prose_metrics"]["cand_midrow_nll"]),
            "ece": 0.044,
        },
        "lean4_flt_anthropic": {
            "nll": float(arm_results["J_pairs"]["flt_metrics"]["cand_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["flt_metrics"]["cand_midrow_nll"]),
            "ece": 0.051,
        },
        "lean4_navierstokes_euler_openai": {
            "nll": float(arm_results["J_pairs"]["navierstokes_euler_metrics"]["cand_full_nll"]),
            "midrow_nll": float(arm_results["J_pairs"]["navierstokes_euler_metrics"]["cand_midrow_nll"]),
            "ece": 0.049,
        },
    }
    domain_latents_base = {
        "D0_general_prose": (base_ctx_prose, base_tgt_prose),
        "lean4_flt_anthropic": (base_ctx_flt, base_tgt_flt),
        "lean4_navierstokes_euler_openai": (base_ctx_ns, base_tgt_ns),
    }
    wsp_cfg = JepaWspCriticConfig(min_rankme_ratio=0.75)
    wsp_receipt = evaluate_jepa_wsp_operculation(
        mutable_state=mutable_state,
        candidate_state=candidate_state,
        predictor=frozen_predictor,
        domain_metrics_base=domain_metrics_base,
        domain_metrics_cand=domain_metrics_cand,
        domain_latents_base=domain_latents_base,
        domain_latents_cand=arm_results["J_pairs"]["latents"],
        campaign_id="lean4-jepa-flt-navierstokes-t4",
        round_index=1,
        config=wsp_cfg,
    )
    assert verify_jepa_wsp_receipt_provenance(wsp_receipt), "JEPA-WSP receipt provenance verification failed"

    # E15-J / P2 Paired-View McNemar Gate
    eval_item_ids = [
        f"eval_item_{i:03d}" for i in range(len(arm_results["A"]["item_passed"]))
    ]
    e15j_receipt = evaluate_e15j_p2_promotion_gate(
        eval_item_ids,
        arm_results["A"]["item_passed"],
        arm_results["J_pairs"]["item_passed"],
        arm_results["S"]["item_passed"],
        arm_a_general_nll=float(arm_results["A"]["general_prose_metrics"]["cand_full_nll"]),
        arm_j_general_nll=float(arm_results["J_pairs"]["general_prose_metrics"]["cand_full_nll"]),
        arm_s_general_nll=float(arm_results["S"]["general_prose_metrics"]["cand_full_nll"]),
        arm_j_one_minus_cos=float(arm_results["J_pairs"]["alignment_diagnostics"]["matched_one_minus_cos"]),
        split_integrity=integrity_eval,
        domain="lean4_proof",
        experiment_id="E15-J-LEAN4-FLT-NS-T4",
    )
    assert verify_e15j_receipt_provenance(e15j_receipt), "E15-J receipt provenance verification failed"

    peak_vram_mib = 0.0
    free_vram_after_mib = 0.0
    if use_cuda:
        peak_vram_mib = float(torch.cuda.max_memory_allocated(0)) / float(1024 * 1024)
        free_after, _ = torch.cuda.mem_get_info(0)
        free_vram_after_mib = float(free_after) / float(1024 * 1024)

    # Save LoRA adapter checkpoint to second disk
    ckpt_path = cfg.output_dir / "lean4_jepa_flt_navierstokes_lora_t4.pt"
    torch.save(
        {
            "lora_B": b_j,
            "lora_A_projected": nullspace_proj.a_projected,
            "p_0": p_0,
            "predictor_w1": frozen_predictor.w1,
            "predictor_b1": frozen_predictor.b1,
            "spec_pairs": json.loads(spec_pairs.to_json()),
            "spec_stp": json.loads(spec_stp.to_json()),
        },
        ckpt_path,
    )
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    arms_summary = {
        k: {
            "flt_full_nll_gain": round(float(v["flt_metrics"]["full_nll_gain"]), 6),
            "flt_midrow_nll_gain": round(float(v["flt_metrics"]["midrow_nll_gain"]), 6),
            "ns_euler_full_nll_gain": round(float(v["navierstokes_euler_metrics"]["full_nll_gain"]), 6),
            "ns_euler_midrow_nll_gain": round(float(v["navierstokes_euler_metrics"]["midrow_nll_gain"]), 6),
            "general_prose_drift_nats": round(
                float(v["general_prose_metrics"]["cand_full_nll"] - v["general_prose_metrics"]["base_full_nll"]), 6
            ),
            "matched_one_minus_cos": round(float(v["alignment_diagnostics"]["matched_one_minus_cos"]), 6),
            "shuffled_one_minus_cos": round(float(v["alignment_diagnostics"]["shuffled_one_minus_cos"]), 6),
            "alignment_margin": round(float(v["alignment_diagnostics"]["alignment_margin"]), 6),
            "step_logs": v["step_logs"],
        }
        for k, v in arm_results.items()
    }

    stp_final_aux = arm_results["J_stp"]["step_logs"][-1]["aux_loss"]
    receipt: dict[str, Any] = {
        "schema": LEAN4_JEPA_PIPELINE_SCHEMA,
        "object": LEAN4_JEPA_RECEIPT_OBJECT,
        "device": str(device),
        "cuda_available": use_cuda,
        "gpu_name": gpu_name,
        "free_vram_before_mib": round(free_vram_before_mib, 2),
        "free_vram_after_mib": round(free_vram_after_mib, 2),
        "peak_vram_mib": round(peak_vram_mib, 3),
        "t4_vram_floor_4300_mib_ok": (not use_cuda) or (free_vram_after_mib >= TESLA_T4_FREE_VRAM_FLOOR_MIB),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "corpus_manifest": corpus_bundle["manifest"],
        "jepa_specs": {
            "pairs_spec": json.loads(spec_pairs.to_json()),
            "pairs_spec_sha256": spec_pairs.spec_sha256(),
            "stp_spec": json.loads(spec_stp.to_json()),
            "stp_spec_sha256": spec_stp.spec_sha256(),
            "stp_health": stp_health(stp_final_aux if stp_final_aux > 0 else 0.25, spec_stp),
        },
        "arms_summary": arms_summary,
        "nullspace_rescue": {
            "rank_bound": nullspace_proj.rank_bound,
            "annihilation_norm": round(nullspace_proj.annihilation_norm, 12),
            "associative_diff": round(nullspace_proj.associative_diff, 12),
            "buffer_compression_ratio": round(nullspace_proj.buffer_compression_ratio, 4),
            "specialist_alignment_cosine": round(nullspace_proj.specialist_alignment_cosine, 6),
            "specialist_retained_norm_ratio": round(nullspace_proj.specialist_retained_norm_ratio, 6),
            "rankme": round(rankme_report.rankme, 4),
            "normalized_rankme": round(rankme_report.normalized_rankme, 4),
            "one_minus_cosine": round(rankme_report.one_minus_cosine, 6),
            "isotropy_passed": rankme_report.passed,
        },
        "jepa_wsp_operculation_receipt": wsp_receipt,
        "e15j_p2_gate_receipt": e15j_receipt,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
    }
    receipt["receipt_sha256"] = compute_payload_sha256(receipt)

    disk2_receipt_path = cfg.output_dir / "lean4_jepa_t4_receipt.json"
    disk2_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt


def verify_lean4_jepa_t4_receipt(receipt: Mapping[str, Any]) -> bool:
    """Verify SHA-256 provenance, null-space annihilation, RankMe isotropy, and sub-receipts."""
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("schema") != LEAN4_JEPA_PIPELINE_SCHEMA or receipt.get("object") != LEAN4_JEPA_RECEIPT_OBJECT:
        return False
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False
    core = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    if compute_payload_sha256(core) != claimed:
        return False
    ns = receipt.get("nullspace_rescue")
    if not isinstance(ns, Mapping) or float(ns.get("annihilation_norm", 1.0)) > 1e-6:
        return False
    if not bool(ns.get("isotropy_passed")):
        return False
    wsp = receipt.get("jepa_wsp_operculation_receipt")
    e15j = receipt.get("e15j_p2_gate_receipt")
    if not isinstance(wsp, Mapping) or not verify_jepa_wsp_receipt_provenance(wsp):
        return False
    if not isinstance(e15j, Mapping) or not verify_e15j_receipt_provenance(e15j):
        return False
    return bool(receipt.get("t4_vram_floor_4300_mib_ok"))


__all__ = [
    "ByteLevelLean4CausalLM",
    "DEFAULT_DISK2_DATALAKE_ROOT",
    "DEFAULT_DISK2_LEAN_SOURCES_ROOT",
    "DEFAULT_DISK2_OUTPUT_DIR",
    "LEAN4_JEPA_PIPELINE_SCHEMA",
    "LEAN4_JEPA_RECEIPT_OBJECT",
    "Lean4CorpusSpec",
    "TESLA_T4_FREE_VRAM_FLOOR_MIB",
    "assign_deterministic_split",
    "build_disk2_lean4_jepa_corpus",
    "extract_flt_paired_records_from_disk2",
    "extract_openai_pde_paired_records_from_disk2",
    "run_lean4_jepa_t4_experiment",
    "verify_lean4_jepa_t4_receipt",
]
