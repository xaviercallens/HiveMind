# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-LeanLM Neuro-Symbolic Prover Engine & OpenAI/Ollama-Compatible FastAPI Endpoint.

Unifies the trained `JEPA-LeanMM` (`HiveLean-2026` `J_pairs` + `J_stp` + `(s*B)(A @ P_0)` null-space
adapter), the user's local research repositories on `socreateai-agora-hermes-node1`, and the local
Ollama `jepa-leanlm:latest` (`DeepSeek-Prover-V2-7B-GGUF:Q8_0`) model into a single sub-millisecond
retrieval, proof-synthesis, and tri-axial epistemic verification service (`http://127.0.0.1:8094`):

1. **String Theory & $K3 \\times T^2$ / Toric Vacua (`user_string_vacua_dualscale`)**:
   `SocrateAI-Scientific-DualScaleSimulator` (`Tadpole.lean`, `TDuality.lean`, `Moonshine.lean`, `K3Lattice.lean`, `VacuaFilter/*`).
2. **Astrophysics & $K3$ Fuzzy Dark Matter (`user_k3_darkmatter_swampland`)**:
   `SocrateAI-Scientific-Agora-K3-DarkMatter/lean4_formal_proofs/Agora` (`Swampland/LVS_Stability.lean`, `BimodalStability.lean`, `BlackHole/InformationConservation.lean`).
3. **Navier-Stokes & Fluid Mechanics (`user_navierstokes_mechanica`)**:
   `SocrateAI-Scientific-MechanicaFluidorum` (`DyadicShells.lean`, `LocalDualScale.lean`) + `openai-navierstokes` (`NavierStokes/`, `Euler/`).
4. **Open Mathematical Frontier (`anthropics_flt`, `anthropics_alpoge_rh`, `openai_navierstokes`, `openai_euler`)**:
   Anthropic Fermat's Last Theorem, Anthropic/Alpöge Riemann Hypothesis (`New/Main.lean`), and OpenAI PDE blowup suites.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import urllib.request

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
import torch.nn.functional as F

from hivemind.jepa.cascade_telemetry import (
    append_cascade_event,
    read_cascade_summary,
    resolve_cascade_log_path,
)
from hivemind.jepa.jepa_leanlm_integration import (
    JepaAlveoleIntegrationRouter,
    load_builtin_hivemind_lean4_theorems,
    validate_loopback_http_url,
)
from hivemind.jepa.jepa_x_specialist_router import (
    RECOMMENDED_VERIFIER_BY_DOMAIN,
    build_jepa_x_turn2_repair_messages,
    resolve_jepa_x_inference_route,
    summarize_registry_scorecard,
)
from hivemind.jepa.gwaya_jepa_x2_bridge import (
    evaluate_gwaya_domain_gate,
    evaluate_gwaya_stage0_gate,
    get_gwaya_sandbox_status,
    select_gwaya_jepa_x2_plan,
    summarize_gwaya_jepa_x2_models,
)
from hivemind.jepa.gwaya_lean4_hardened_gate import (
    evaluate_gwaya_lean4_hardened_gate,
)
from hivemind.jepa.gwaya_math_pot_gate import (
    audit_visible_test_depth,
    evaluate_gwaya_math_pot_gate,
)
from hivemind.jepa.jepa_x2_router import (
    JEPA_X2_OLLAMA_TAG,
    JEPA_X2_PUBLIC_MODEL_ID,
    route_jepa_x2_prompt,
    summarize_jepa_x2_models,
)
from hivemind.jepa.latent_jepa_wsp_critic import (
    compute_payload_sha256,
    fit_frozen_jepa_predictor_closed_form,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import (
    DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    DEFAULT_DISK2_OUTPUT_DIR,
    ByteLevelLean4CausalLM,
    _last_real_state,
    build_batch_tensors,
    extract_flt_paired_records_from_disk2,
    extract_openai_pde_paired_records_from_disk2,
    extract_recursive_lean4_repo_pairs_from_disk2,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import (
    audit_comparator_and_nanoda_safety,
    configure_disk2_cache_offload,
    split_lean4_header_and_body,
)
from hivemind.jepa.nullspace_jepa_rescuer import (
    NullspaceJepaRescueConfig,
    measure_rankme_and_cosine_isotropy,
)

JEPA_LEANLM_ENDPOINT_SCHEMA: str = "hivemind.jepa.jepa_leanlm_endpoint/1"
JEPA_LEANLM_V2_ENDPOINT_SCHEMA: str = "hivemind.jepa.jepa_leanlm_endpoint/2"
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434"
DEFAULT_V2_EMBED_URL: str = "http://127.0.0.1:8096"
DEFAULT_OLLAMA_MODEL: str = "jepa-leanlm:latest"
DEFAULT_V2_OLLAMA_MODEL: str = "jepa-leanlm:v2"
DEFAULT_V2_INFONCE_OLLAMA_MODEL: str = "jepa-leanlm-v2-infonce:latest"
DEFAULT_V2_BANK_PATH: Path = DEFAULT_DISK2_OUTPUT_DIR / "v2_release" / "jepa_leanlm_v2_index_bank.pt"
DEFAULT_DISK2_MATHLIB_ROOT: Path = Path("/mnt/disks/disk-socrateai-local-1/dualscale-lake-v434/packages/mathlib/Mathlib")
DEFAULT_MATHLIB_SUBDIRS: tuple[str, ...] = (
    "Combinatorics",
    "NumberTheory/DiophantineApproximation",
    "NumberTheory/LSeries",
    "Data/Fintype",
    "Data/Finset",
)
ZENODO_MONOGRAPH_V5_DOI: str = "10.5281/zenodo.24710551"

_EMBEDDED_THEOREM_DECL_RE = re.compile(
    r"(?:^|\n)\s*((?:@\[[^\]]+\]\s*)*(?:(?:public|private|protected|noncomputable|scoped)\s+)*(?:theorem|lemma)\s+[A-Za-z0-9_.'₀-₉]+[\s\S]*)",
)


def extract_requested_lean_signature(raw_prompt: str) -> str | None:
    """Extract an explicit Lean 4 `theorem`/`lemma` signature from prose, Markdown fences, or module headers.

    Prevents silent substitution of `hits[0]["theorem_signature"]` when the caller wraps a theorem inside
    natural-language instructions, `import Mathlib`, or ```lean4 code fences.
    """
    if not raw_prompt or not raw_prompt.strip():
        return None
    fenced = re.findall(r"```(?:lean4?|)\s*\n([\s\S]*?)```", raw_prompt, flags=re.IGNORECASE)
    candidates = [*fenced, raw_prompt]
    for block in candidates:
        cleaned_lines: list[str] = []
        for ln in block.splitlines():
            stripped = ln.strip()
            if stripped.startswith(("--", "import ", "public import ", "open ", "namespace ", "section ", "variable ")):
                continue
            cleaned_lines.append(ln)
        joined = "\n".join(cleaned_lines)
        m = _EMBEDDED_THEOREM_DECL_RE.search(joined)
        if m:
            decl = m.group(1).strip()
            if ":=" in decl:
                decl = decl.split(":=", 1)[0].strip()
            decl_norm = " ".join(decl.split())
            if ":" in decl_norm:
                return decl_norm
    return None


def harvest_mathlib_lean4_declarations(
    mathlib_root: Path = DEFAULT_DISK2_MATHLIB_ROOT,
    *,
    subdirs: Sequence[str] = DEFAULT_MATHLIB_SUBDIRS,
    max_theorems: int = 400,
) -> list[dict[str, str]]:
    """Harvest verified `theorem`/`lemma` declarations with exact `Mathlib.*` import paths from local Mathlib v4.34."""
    if not mathlib_root.is_dir() or max_theorems <= 0:
        return []
    decl_re = re.compile(
        r"(?:^|\n)\s*(?:@\[[^\]]+\]\s*)*(?:(?:public|private|protected|noncomputable|scoped)\s+)*"
        r"((?:theorem|lemma)\s+[A-Za-z0-9_.'₀-₉]+[^;\n]*?:=\s*(?:by\b[^\n]*(?:\n[ \t]+[^\n]+)*|[^\n]+))"
    )
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    search_dirs = [mathlib_root / sd for sd in subdirs if (mathlib_root / sd).exists()]
    if not search_dirs:
        search_dirs = [mathlib_root]

    for sdir in search_dirs:
        files = [sdir] if sdir.is_file() else sorted(sdir.rglob("*.lean"))
        for lf in files:
            try:
                text = lf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = lf.relative_to(mathlib_root)
            mod_import = "Mathlib." + ".".join(rel.with_suffix("").parts)
            for m in decl_re.finditer(text):
                chunk = m.group(1).strip()
                if ":=" not in chunk or "sorry" in chunk:
                    continue
                sig_part, prf_part = chunk.split(":=", 1)
                sig_clean = " ".join(sig_part.strip().split())
                prf_clean = ":= " + prf_part.strip()
                h = hashlib.sha256(sig_clean.encode("utf-8")).hexdigest()[:16]
                if h in seen or ":" not in sig_clean:
                    continue
                seen.add(h)
                rows.append(
                    {
                        "item_id": f"mathlib4_{h}",
                        "source": "mathlib4",
                        "file_path": f"{mod_import} ({rel.as_posix()})",
                        "theorem_signature": sig_clean,
                        "proof_term": prf_clean[:600],
                    }
                )
                if len(rows) >= max_theorems:
                    return rows
    return rows

def _load_user_local_research_roots() -> dict[str, Path]:
    roots: dict[str, Path] = {
        "user_string_vacua_dualscale": Path.home() / "DualScaleSimulator-wt-vacua-filter",
        "user_k3_darkmatter_swampland": Path.home() / "K3-DarkMatter-wt-zenodo-v2" / "lean4_formal_proofs",
        "user_navierstokes_mechanica": (
            DEFAULT_DISK2_LEAN_SOURCES_ROOT / "xaviercallens-mechanica-fluidorum"
        ),
    }
    private_cfg = Path.home() / ".config" / "hivemind" / "jepa_private_roots.json"
    if private_cfg.is_file():
        try:
            extra = json.loads(private_cfg.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                for key, val in extra.items():
                    if isinstance(key, str) and isinstance(val, str):
                        roots[key] = Path(val)
        except Exception:
            pass
    return roots


USER_LOCAL_RESEARCH_ROOTS: dict[str, Path] = _load_user_local_research_roots()

_IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9_₀-₉]{2,}")


@dataclass(frozen=True)
class IndexedLean4Theorem:
    """Single verified zero-`sorry` Lean 4 theorem entry in the `JEPA-LeanLM` index."""

    item_id: str
    source: str
    file_path: str
    theorem_signature: str
    proof_term: str
    identifiers: frozenset[str]


def _extract_identifiers(text: str) -> frozenset[str]:
    stop = {"theorem", "lemma", "by", "have", "exact", "intro", "rw", "simp", "fun", "let", "in", "forall"}
    return frozenset(
        tok.lower()
        for tok in _IDENT_TOKEN_RE.findall(text)
        if tok.lower() not in stop
    )


def harvest_user_and_frontier_lean4_index(
    *,
    research_roots: Mapping[str, Path] | None = None,
    lean_sources_root: Path = DEFAULT_DISK2_LEAN_SOURCES_ROOT,
    output_dir: Path = DEFAULT_DISK2_OUTPUT_DIR,
    max_per_user_repo: int = 300,
    max_per_frontier_repo: int = 120,
    include_builtin_hivemind_spec: bool = True,
    max_builtin_hivemind_spec: int = 160,
    mathlib_root: Path | None = None,
    max_mathlib_theorems: int = 400,
) -> list[IndexedLean4Theorem]:
    """Harvest zero-`sorry` theorems from built-in `HiveMindSpec.lean`, local user projects, and frontier Disk-2 corpora."""
    cache_cfg = configure_disk2_cache_offload(output_dir / "cache_offload", apply_to_os_environ=True)
    roots = dict(research_roots) if research_roots is not None else dict(USER_LOCAL_RESEARCH_ROOTS)

    raw_rows: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    if include_builtin_hivemind_spec and max_builtin_hivemind_spec > 0:
        for row in load_builtin_hivemind_lean4_theorems(max_theorems=max_builtin_hivemind_spec):
            sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
            if sig_hash in seen_sigs:
                continue
            seen_sigs.add(sig_hash)
            raw_rows.append(row)

    for tag, root_path in roots.items():
        if not root_path.is_dir():
            continue
        extracted = extract_recursive_lean4_repo_pairs_from_disk2(
            root_path,
            source_tag=tag,
            max_pairs=max_per_user_repo,
            min_proof_chars=10,
            max_source_chars=8192,
        )
        for row in extracted:
            sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
            if sig_hash in seen_sigs:
                continue
            seen_sigs.add(sig_hash)
            raw_rows.append(row)

    # Also include frontier reference theorems from Disk 2 (FLT, Alpöge RH, OpenAI NS/Euler, PNT+)
    if (lean_sources_root / "anthropics-flt").is_dir() and max_per_frontier_repo > 0:
        for row in extract_flt_paired_records_from_disk2(
            lean_sources_root / "anthropics-flt", max_pairs=max_per_frontier_repo
        ):
            sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
            if sig_hash not in seen_sigs:
                seen_sigs.add(sig_hash)
                raw_rows.append(row)

    if (lean_sources_root / "openai-navierstokes").is_dir() and max_per_frontier_repo > 0:
        for sub, tag in (("NavierStokes", "openai_navierstokes"), ("Euler", "openai_euler")):
            for row in extract_openai_pde_paired_records_from_disk2(
                lean_sources_root / "openai-navierstokes",
                subdir=sub,
                source_tag=tag,
                max_pairs=max_per_frontier_repo // 2,
            ):
                sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
                if sig_hash not in seen_sigs:
                    seen_sigs.add(sig_hash)
                    raw_rows.append(row)

    if (lean_sources_root / "anthropics-alpoge-riemann-hypothesis" / "src").is_dir() and max_per_frontier_repo > 0:
        for row in extract_recursive_lean4_repo_pairs_from_disk2(
            lean_sources_root / "anthropics-alpoge-riemann-hypothesis" / "src",
            source_tag="anthropics_alpoge_rh",
            max_pairs=max_per_frontier_repo,
        ):
            sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
            if sig_hash not in seen_sigs:
                seen_sigs.add(sig_hash)
                raw_rows.append(row)

    eff_mathlib = (
        mathlib_root
        if mathlib_root is not None
        else (DEFAULT_DISK2_MATHLIB_ROOT if lean_sources_root == DEFAULT_DISK2_LEAN_SOURCES_ROOT else None)
    )
    if eff_mathlib is not None and eff_mathlib.is_dir() and max_mathlib_theorems > 0:
        for row in harvest_mathlib_lean4_declarations(eff_mathlib, max_theorems=max_mathlib_theorems):
            sig_hash = hashlib.sha256(row["theorem_signature"].encode("utf-8")).hexdigest()
            if sig_hash not in seen_sigs:
                seen_sigs.add(sig_hash)
                raw_rows.append(row)

    indexed: list[IndexedLean4Theorem] = []
    for row in raw_rows:
        sig = str(row["theorem_signature"])
        prf = str(row["proof_term"])
        indexed.append(
            IndexedLean4Theorem(
                item_id=str(row["item_id"]),
                source=str(row["source"]),
                file_path=str(row["file_path"]),
                theorem_signature=sig,
                proof_term=prf,
                identifiers=_extract_identifiers(f"{sig} {prf} {row['file_path']}"),
            )
        )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        index_dir = output_dir
    except OSError:
        index_dir = cache_cfg.disk2_cache_root
    index_jsonl = index_dir / "jepa_leanlm_user_and_frontier_index.jsonl"
    with index_jsonl.open("w", encoding="utf-8") as fh:
        for item in indexed:
            fh.write(
                json.dumps(
                    {
                        "item_id": item.item_id,
                        "source": item.source,
                        "file_path": item.file_path,
                        "theorem_signature": item.theorem_signature,
                        "proof_term": item.proof_term,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return indexed


class JepaLeanLMEngine:
    """Hybrid Neuro-Symbolic `JEPA-LeanMM` Latent Retriever, Prover & Tri-Axial Verifier."""

    def __init__(
        self,
        *,
        indexed_theorems: Sequence[IndexedLean4Theorem] | None = None,
        checkpoint_path: Path = DEFAULT_DISK2_OUTPUT_DIR / "lean4_jepa_flt_navierstokes_lora_t4.pt",
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 4,
        lora_rank: int = 32,
        prefer_cuda: bool = False,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        v2_ollama_model: str = DEFAULT_V2_OLLAMA_MODEL,
        v2_embed_url: str = DEFAULT_V2_EMBED_URL,
        v2_embed_model: str = DEFAULT_V2_INFONCE_OLLAMA_MODEL,
        v2_bank_path: Path | None = DEFAULT_V2_BANK_PATH,
        allow_non_loopback_ollama: bool = False,
        semantic_router: JepaAlveoleIntegrationRouter | None = None,
    ) -> None:
        self.ollama_url = validate_loopback_http_url(
            ollama_url,
            allow_non_loopback=allow_non_loopback_ollama,
            label="ollama_url",
        )
        self.v2_embed_url = validate_loopback_http_url(
            v2_embed_url,
            allow_non_loopback=allow_non_loopback_ollama,
            label="v2_embed_url",
        )
        self.ollama_model = ollama_model
        self.v2_ollama_model = v2_ollama_model
        self.v2_embed_model = v2_embed_model
        self.v2_bank_path = v2_bank_path
        self.semantic_router = semantic_router if semantic_router is not None else JepaAlveoleIntegrationRouter()
        self.theorems: list[IndexedLean4Theorem] = (
            list(indexed_theorems)
            if indexed_theorems is not None
            else harvest_user_and_frontier_lean4_index()
        )
        use_cuda = bool(prefer_cuda and torch.cuda.is_available())
        self.device = torch.device("cuda:0" if use_cuda else "cpu")

        torch.manual_seed(20261129)
        self.model = ByteLevelLean4CausalLM(
            vocab_size=260,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank * 2),
            max_seq_len=512,
        ).to(self.device)
        self.model.reset_lora(20261129)
        self._mlp_fc1_w: torch.Tensor | None = None
        self._mlp_fc1_b: torch.Tensor | None = None
        self._mlp_fc2_w: torch.Tensor | None = None
        self._mlp_fc2_b: torch.Tensor | None = None
        self._mlp_scale: float = 0.0

        if checkpoint_path.is_file():
            try:
                ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if "lora_B" in ckpt and "lora_A_projected" in ckpt:
                    if ckpt["lora_B"].shape == self.model.lora_B.shape:
                        with torch.no_grad():
                            self.model.lora_B.copy_(ckpt["lora_B"].to(self.device, dtype=self.model.lora_B.dtype))
                            self.model.lora_A.copy_(
                                ckpt["lora_A_projected"].to(self.device, dtype=self.model.lora_A.dtype)
                            )
                if "mlp_fc1_weight" in ckpt and "mlp_fc2_weight" in ckpt:
                    if ckpt["mlp_fc1_weight"].shape[1] == self.model.d_model:
                        self._mlp_fc1_w = ckpt["mlp_fc1_weight"].to("cpu", dtype=torch.float64)
                        self._mlp_fc1_b = ckpt["mlp_fc1_bias"].to("cpu", dtype=torch.float64)
                        self._mlp_fc2_w = ckpt["mlp_fc2_weight"].to("cpu", dtype=torch.float64)
                        self._mlp_fc2_b = ckpt["mlp_fc2_bias"].to("cpu", dtype=torch.float64)
                        self._mlp_scale = float(ckpt.get("residual_scale", 0.25))
            except Exception:
                pass

        self._build_latent_index()
        self.v2_z_ctx_bank: torch.Tensor | None = None
        self.v2_z_tgt_bank: torch.Tensor | None = None
        self.v2_w_pred: torch.Tensor | None = None
        self.v2_b_pred: torch.Tensor | None = None
        self.v2_meta: dict[str, Any] = {}
        self._v2_id_to_row: dict[str, int] = {}
        self._load_v2_index_bank()

    def _load_v2_index_bank(self) -> None:
        """Load pre-computed Run 6F 1536-dim latent index bank from Disk 2 when available (0 MiB GPU VRAM)."""
        if self.v2_bank_path is None or not self.v2_bank_path.is_file():
            return
        try:
            data = torch.load(self.v2_bank_path, map_location="cpu", weights_only=False)
            z_ctx = data.get("z_ctx_bank")
            z_tgt = data.get("z_tgt_bank")
            w_pred = data.get("w_pred")
            b_pred = data.get("b_pred")
            item_ids = data.get("item_ids")
            if (
                isinstance(z_ctx, torch.Tensor)
                and isinstance(z_tgt, torch.Tensor)
                and isinstance(w_pred, torch.Tensor)
                and isinstance(b_pred, torch.Tensor)
                and isinstance(item_ids, list)
                and len(item_ids) == int(z_ctx.shape[0])
            ):
                id_map = {str(iid): i for i, iid in enumerate(item_ids)}
                # Require strong overlap with currently indexed theorems before enabling fast aligned bank
                matched = sum(1 for t in self.theorems if t.item_id in id_map)
                if matched > 0:
                    self.v2_z_ctx_bank = F.normalize(z_ctx.to("cpu", dtype=torch.float32), p=2.0, dim=-1)
                    self.v2_z_tgt_bank = F.normalize(z_tgt.to("cpu", dtype=torch.float32), p=2.0, dim=-1)
                    self.v2_w_pred = w_pred.to("cpu", dtype=torch.float32)
                    self.v2_b_pred = b_pred.to("cpu", dtype=torch.float32)
                    self.v2_meta = dict(data.get("meta") or {})
                    self._v2_id_to_row = id_map
        except Exception:
            self.v2_z_ctx_bank = None
            self.v2_z_tgt_bank = None
            self.v2_w_pred = None
            self.v2_b_pred = None
            self.v2_meta = {}
            self._v2_id_to_row = {}

    def v2_status(self) -> dict[str, Any]:
        """Return health & capability metadata for the JEPA-LeanLM v2 inference stack."""
        bank_loaded = self.v2_z_ctx_bank is not None and self.v2_w_pred is not None
        return {
            "version": "2.0.0",
            "schema": JEPA_LEANLM_V2_ENDPOINT_SCHEMA,
            "v2_bank_loaded": bank_loaded,
            "v2_ollama_model": self.v2_ollama_model,
            "v2_embed_url": self.v2_embed_url,
            "v2_embed_model": self.v2_embed_model,
            "v1_prover_model": self.ollama_model,
            "zenodo_monograph_v5_doi": ZENODO_MONOGRAPH_V5_DOI,
            "d_model": int(self.v2_z_ctx_bank.shape[1]) if self.v2_z_ctx_bank is not None else 0,
            "bank_theorems_aligned": sum(1 for t in self.theorems if t.item_id in self._v2_id_to_row),
            "trap_energy_threshold": float(self.v2_meta.get("trap_energy_threshold", 1.02641)),
            "bank_meta": self.v2_meta,
        }

    def _embed_v2_http(
        self,
        texts: Sequence[str],
        *,
        max_chars: int = 900,
        timeout_s: float = 30.0,
    ) -> torch.Tensor | None:
        """Compute L2-normalized 1536-dim mean-pooled embeddings via local loopback `/v1/embeddings` (0 MiB GPU VRAM)."""
        cleaned = [t[:max_chars] if t and t.strip() else "theorem empty : True" for t in texts]
        payload = json.dumps(
            {
                "model": self.v2_embed_model,
                "input": cleaned,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.v2_embed_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = data.get("data")
            if isinstance(rows, list) and len(rows) == len(cleaned):
                rows_sorted = sorted(rows, key=lambda r: int(r.get("index", 0)))
                embs = [r["embedding"] for r in rows_sorted]
                mat = torch.tensor(embs, dtype=torch.float32)
                return F.normalize(mat, p=2.0, dim=-1)
        except Exception:
            return None
        return None

    def _predict_target_latent(self, z_ctx_cpu: torch.Tensor) -> torch.Tensor:
        lin = z_ctx_cpu @ self.w_pred.T + self.b_pred.unsqueeze(0)
        if (
            self._mlp_fc1_w is not None
            and self._mlp_fc1_b is not None
            and self._mlp_fc2_w is not None
            and self._mlp_fc2_b is not None
            and self._mlp_scale > 0.0
        ):
            h = F.gelu(z_ctx_cpu @ self._mlp_fc1_w.T + self._mlp_fc1_b.unsqueeze(0))
            res = h @ self._mlp_fc2_w.T + self._mlp_fc2_b.unsqueeze(0)
            lin = lin + self._mlp_scale * res
        return F.normalize(lin, p=2.0, dim=-1)

    def _build_latent_index(self) -> None:
        if not self.theorems:
            self.z_ctx_bank = torch.zeros((1, self.model.d_model), dtype=torch.float64)
            self.z_tgt_bank = torch.zeros((1, self.model.d_model), dtype=torch.float64)
            self.w_pred = torch.eye(self.model.d_model, dtype=torch.float64)
            self.b_pred = torch.zeros((self.model.d_model,), dtype=torch.float64)
            return

        pairs = [(t.theorem_signature, t.proof_term) for t in self.theorems]
        ctx_chunks: list[torch.Tensor] = []
        tgt_chunks: list[torch.Tensor] = []
        chunk_size = 64
        with torch.no_grad():
            for start in range(0, len(pairs), chunk_size):
                sub = pairs[start : start + chunk_size]
                tensors = build_batch_tensors(sub, max_view_tokens=96, k_pred=1, device=self.device)
                h_a = self.model.forward_hidden(tensors["view_a_ids"])
                h_b = self.model.forward_hidden(tensors["view_b_ids"])
                ctx_chunks.append(_last_real_state(h_a, tensors["view_a_mask"]).detach().to("cpu", dtype=torch.float64))
                tgt_chunks.append(_last_real_state(h_b, tensors["view_b_mask"]).detach().to("cpu", dtype=torch.float64))

        self.z_ctx_bank = F.normalize(torch.cat(ctx_chunks, dim=0), p=2.0, dim=-1)
        self.z_tgt_bank = F.normalize(torch.cat(tgt_chunks, dim=0), p=2.0, dim=-1)
        pred_fit = fit_frozen_jepa_predictor_closed_form(
            self.z_ctx_bank,
            self.z_tgt_bank,
            mode="linear",
            ridge_lambda=1e-2,
            seed=20261129,
        )
        self.w_pred = pred_fit.w1
        self.b_pred = pred_fit.b1

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain_filter: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve Top-K verified Lean 4 `(theorem_signature, proof_term)` pairs via JEPA latent + lexical hybrid rank."""
        t0 = time.perf_counter()
        with torch.no_grad():
            tensors = build_batch_tensors([(query, ":= by trivial")], max_view_tokens=96, k_pred=1, device=self.device)
            h_q = self.model.forward_hidden(tensors["view_a_ids"])
            # For single-item batch, avoid zero-centering collapse by mean-pooling valid tokens
            mask_f = tensors["view_a_mask"].unsqueeze(-1).to(h_q.dtype)
            z_q = (h_q * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            z_q_cpu = F.normalize(z_q.detach().to("cpu", dtype=torch.float64), p=2.0, dim=-1)
            pred_tgt = self._predict_target_latent(z_q_cpu)

            cos_ctx = (z_q_cpu @ self.z_ctx_bank.T).squeeze(0)
            cos_tgt = (pred_tgt @ self.z_tgt_bank.T).squeeze(0)

        q_idents = _extract_identifiers(query)
        scored: list[tuple[float, float, float, IndexedLean4Theorem]] = []
        for idx, thm in enumerate(self.theorems):
            if domain_filter and domain_filter.lower() not in thm.source.lower() and domain_filter.lower() not in thm.file_path.lower():
                continue
            jepa_score = 0.55 * float(cos_ctx[idx].item()) + 0.45 * float(cos_tgt[idx].item())
            if q_idents:
                overlap = len(q_idents & thm.identifiers) / float(len(q_idents))
            else:
                overlap = 0.0
            hybrid_score = 0.35 * jepa_score + 0.65 * overlap
            scored.append((hybrid_score, jepa_score, overlap, thm))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [
            {
                "rank": rank_idx + 1,
                "item_id": thm.item_id,
                "source": thm.source,
                "file_path": thm.file_path,
                "hybrid_score": round(hyb, 4),
                "jepa_latent_cosine": round(j_sc, 4),
                "identifier_overlap": round(ov, 4),
                "theorem_signature": thm.theorem_signature,
                "proof_term": thm.proof_term,
            }
            for rank_idx, (hyb, j_sc, ov, thm) in enumerate(scored[: max(1, top_k)])
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "domain_filter": domain_filter,
            "elapsed_ms": round(elapsed_ms, 3),
            "total_indexed_theorems": len(self.theorems),
            "hits": hits,
        }

    def _call_local_ollama(self, prompt: str, *, timeout_s: float = 45.0) -> str | None:
        return self._call_local_ollama_model(
            prompt,
            model=self.ollama_model,
            num_ctx=2048,
            num_gpu=26,
            num_predict=96,
            timeout_s=timeout_s,
        )

    def _call_local_ollama_model(
        self,
        prompt: str,
        *,
        model: str,
        num_ctx: int = 4096,
        num_gpu: int = 28,
        num_predict: int = 160,
        raw: bool = True,
        timeout_s: float = 45.0,
    ) -> str | None:
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "raw": bool(raw),
                "stream": False,
                "keep_alive": "2m",
                "options": {
                    "temperature": 0.05,
                    "num_ctx": int(num_ctx),
                    "num_gpu": int(num_gpu),
                    "num_predict": int(num_predict),
                    "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"],
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip()
        except Exception:
            return None

    def _call_local_ollama_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str,
        num_ctx: int = 4096,
        num_predict: int = 512,
        temperature: float = 0.1,
        keep_alive: str | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[str | None, str]:
        """Dispatch multi-domain JEPA-X chat completion to local Ollama, falling back to v2_ollama_model."""
        ka = keep_alive if keep_alive is not None else os.environ.get("JEPA_X_OLLAMA_KEEP_ALIVE", "2m")
        candidates = [model] if model == self.v2_ollama_model else [model, self.v2_ollama_model]
        for cand_model in candidates:
            payload = json.dumps(
                {
                    "model": cand_model,
                    "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
                    "stream": False,
                    "keep_alive": ka,
                    "options": {
                        "temperature": float(temperature),
                        "num_ctx": int(num_ctx),
                        "num_predict": int(num_predict),
                    },
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    msg_obj = data.get("message") or {}
                    content = str(msg_obj.get("content") or data.get("response") or "").strip()
                    if content:
                        return content, cand_model
            except Exception:
                continue
        return None, model

    def retrieve_v2(
        self,
        query: str,
        *,
        top_k: int = 5,
        domain_filter: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve Top-K verified Lean 4 pairs via JEPA-LeanLM v2 (`Run6F` 1536-dim InfoNCE+P0 + lexical hybrid)."""
        t0 = time.perf_counter()
        if (
            self.v2_z_ctx_bank is not None
            and self.v2_z_tgt_bank is not None
            and self.v2_w_pred is not None
            and self.v2_b_pred is not None
        ):
            z_q = self._embed_v2_http([query])
            if z_q is not None and int(z_q.shape[1]) == int(self.v2_z_ctx_bank.shape[1]):
                with torch.no_grad():
                    pred_tgt = F.normalize(z_q @ self.v2_w_pred.T + self.v2_b_pred.unsqueeze(0), p=2.0, dim=-1)
                    cos_ctx = (z_q @ self.v2_z_ctx_bank.T).squeeze(0)
                    cos_tgt = (pred_tgt @ self.v2_z_tgt_bank.T).squeeze(0)
                q_idents = _extract_identifiers(query)
                scored: list[tuple[float, float, float, IndexedLean4Theorem]] = []
                for thm in self.theorems:
                    if (
                        domain_filter
                        and domain_filter.lower() not in thm.source.lower()
                        and domain_filter.lower() not in thm.file_path.lower()
                    ):
                        continue
                    row_idx = self._v2_id_to_row.get(thm.item_id)
                    if row_idx is not None:
                        jepa_score = 0.50 * float(cos_ctx[row_idx].item()) + 0.50 * float(cos_tgt[row_idx].item())
                    else:
                        jepa_score = 0.0
                    overlap = (len(q_idents & thm.identifiers) / float(len(q_idents))) if q_idents else 0.0
                    hybrid_score = 0.50 * jepa_score + 0.50 * overlap
                    scored.append((hybrid_score, jepa_score, overlap, thm))

                scored.sort(key=lambda x: x[0], reverse=True)
                hits = [
                    {
                        "rank": rank_idx + 1,
                        "item_id": thm.item_id,
                        "source": thm.source,
                        "file_path": thm.file_path,
                        "hybrid_score": round(hyb, 4),
                        "jepa_latent_cosine": round(j_sc, 4),
                        "identifier_overlap": round(ov, 4),
                        "theorem_signature": thm.theorem_signature,
                        "proof_term": thm.proof_term,
                    }
                    for rank_idx, (hyb, j_sc, ov, thm) in enumerate(scored[: max(1, top_k)])
                ]
                return {
                    "schema": JEPA_LEANLM_V2_ENDPOINT_SCHEMA,
                    "version": "v2",
                    "retrieval_backend": "jepa_leanlm_v2_run6f_1536d",
                    "embed_model": self.v2_embed_model,
                    "query": query,
                    "domain_filter": domain_filter,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "total_indexed_theorems": len(self.theorems),
                    "hits": hits,
                }

        fallback = self.retrieve(query, top_k=top_k, domain_filter=domain_filter)
        fallback["schema"] = JEPA_LEANLM_V2_ENDPOINT_SCHEMA
        fallback["version"] = "v2"
        fallback["retrieval_backend"] = "v1_fallback"
        return fallback

    def score_trap_v2(self, target_signature: str, candidate_proof: str) -> dict[str, Any]:
        """Score a candidate Lean 4 proof via deterministic Tri-Axial Epistemic Audit + Run 6F latent trap energy."""
        t0 = time.perf_counter()
        prf_body = candidate_proof.strip()
        if not prf_body.startswith(":="):
            prf_body = f":= {prf_body}"
        full_code = (
            candidate_proof
            if target_signature.strip() in candidate_proof
            else f"import Mathlib\n\n{target_signature.strip()} {prf_body}\n"
        )
        audit = audit_comparator_and_nanoda_safety(
            challenge_signature=target_signature,
            solution_code=full_code,
        )
        threshold = float(self.v2_meta.get("trap_energy_threshold", 1.02641))
        scoring_backend = "v1_fallback"
        latent_energy: float | None = None

        if self.v2_w_pred is not None and self.v2_b_pred is not None:
            embs = self._embed_v2_http([target_signature, prf_body])
            if embs is not None and int(embs.shape[0]) == 2 and int(embs.shape[1]) == int(self.v2_w_pred.shape[1]):
                with torch.no_grad():
                    z_a = embs[0:1]
                    z_b = embs[1:2]
                    pred_b = F.normalize(z_a @ self.v2_w_pred.T + self.v2_b_pred.unsqueeze(0), p=2.0, dim=-1)
                    latent_energy = float(((pred_b - z_b) ** 2).sum(dim=-1).item())
                    scoring_backend = "jepa_leanlm_v2_run6f_1536d"

        if latent_energy is None:
            latent_energy = self.score_proof_latent_surprise(target_signature, prf_body)

        latent_trap_flagged = bool(scoring_backend == "jepa_leanlm_v2_run6f_1536d" and latent_energy >= threshold)
        result: dict[str, Any] = {
            "schema": JEPA_LEANLM_V2_ENDPOINT_SCHEMA,
            "version": "v2",
            "scoring_backend": scoring_backend,
            "target_signature": target_signature,
            "latent_energy": round(latent_energy, 6),
            "calibrated_threshold": round(threshold, 5),
            "latent_trap_flagged": latent_trap_flagged,
            "triaxial_epistemic_audit": audit,
            "passed": bool(audit["passed"] and not latent_trap_flagged),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        result["receipt_sha256"] = compute_payload_sha256(result)
        return result

    def prove_and_verify_v2(
        self,
        theorem_or_prompt: str,
        *,
        domain_filter: str | None = None,
        top_k: int = 3,
        use_ollama: bool | None = True,
        prover_tier: str = "v2",
    ) -> dict[str, Any]:
        """Retrieve premises with Run 6F v2, synthesize via `jepa-leanlm:v2` (1.54B Wave12) or 7B prover, and audit."""
        t0 = time.perf_counter()
        ret = self.retrieve_v2(theorem_or_prompt, top_k=top_k, domain_filter=domain_filter)
        hits = ret["hits"]

        requested_sig = extract_requested_lean_signature(theorem_or_prompt)
        statement_substituted = False
        exact_bank_match = False
        if requested_sig is not None:
            target_signature = requested_sig
            if hits and " ".join(hits[0]["theorem_signature"].split()) == requested_sig:
                candidate_proof = hits[0]["proof_term"]
                exact_bank_match = True
            else:
                candidate_proof = ":= by sorry"
        elif hits:
            statement_substituted = True
            target_signature = hits[0]["theorem_signature"]
            candidate_proof = hits[0]["proof_term"]
        else:
            statement_substituted = True
            target_signature = "theorem jepa_synthesized_goal : True"
            candidate_proof = ":= by sorry"

        tier_norm = (prover_tier or "v2").strip().lower()
        if tier_norm in ("7b", "v1", "deepseek", "jepa-leanlm:latest"):
            chosen_model = self.ollama_model
            num_ctx, num_gpu, num_predict = 2048, 26, 96
        elif tier_norm in ("v2-infonce", "infonce", "run6f", "jepa-leanlm-v2-infonce:latest"):
            chosen_model = self.v2_embed_model
            num_ctx, num_gpu, num_predict = 4096, 28, 160
        else:
            chosen_model = self.v2_ollama_model
            num_ctx, num_gpu, num_predict = 4096, 28, 160

        ollama_used = False
        ollama_raw_response: str | None = None
        top_overlap = float(hits[0]["identifier_overlap"]) if hits else 0.0
        should_call_ollama = bool(use_ollama) if use_ollama is not None else (top_overlap < 0.85)
        if should_call_ollama:
            context_block = "\n\n".join(
                f"-- Verified Reference [{h['source']}] ({h['file_path']}):\n{h['theorem_signature']} := {h['proof_term']}"
                for h in hits[:2]
            )
            prompt = (
                "/- Lean 4 formal proof completion without sorry. -/\n"
                "import Mathlib\n\n"
                f"{context_block}\n\n"
                "```lean4\n"
                f"{target_signature} := by\n  "
            )
            llm_out = self._call_local_ollama_model(
                prompt,
                model=chosen_model,
                num_ctx=num_ctx,
                num_gpu=num_gpu,
                num_predict=num_predict,
                raw=True,
            )
            if llm_out:
                ollama_raw_response = llm_out
                cleaned_out = llm_out.strip()
                if "```" in cleaned_out:
                    cleaned_out = cleaned_out.split("```", 1)[0].strip()
                if cleaned_out and "sorry" not in cleaned_out and "admit" not in cleaned_out:
                    ollama_used = True
                    if cleaned_out.startswith(":="):
                        candidate_proof = cleaned_out
                    elif cleaned_out.startswith("by"):
                        candidate_proof = f":= {cleaned_out}"
                    else:
                        candidate_proof = f":= by\n  {cleaned_out}"

        prf_body = candidate_proof.strip()
        if not prf_body.startswith(":="):
            prf_body = f":= {prf_body}"
        full_code = f"import Mathlib\n\n{target_signature} {prf_body}\n"
        split_info = split_lean4_header_and_body(full_code)
        trap_report = self.score_trap_v2(target_signature, prf_body)
        audit_v2 = dict(trap_report["triaxial_epistemic_audit"])
        audit_v2["statement_substituted"] = statement_substituted
        audit_v2["lean_kernel_verified"] = bool(exact_bank_match)
        if statement_substituted:
            audit_v2["passed"] = False
            audit_v2["semantic_drift_flags"] = sorted(
                set(audit_v2.get("semantic_drift_flags", [])) | {"statement_substituted_no_explicit_goal"}
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result: dict[str, Any] = {
            "schema": JEPA_LEANLM_V2_ENDPOINT_SCHEMA,
            "version": "v2",
            "retrieval_backend": ret["retrieval_backend"],
            "query": theorem_or_prompt,
            "target_signature": target_signature,
            "statement_substituted": statement_substituted,
            "lean_kernel_verified": bool(exact_bank_match),
            "synthesized_proof_term": candidate_proof,
            "full_lean4_module": full_code,
            "ollama_used": ollama_used,
            "ollama_model": chosen_model,
            "prover_tier": tier_norm,
            "ollama_raw_response": ollama_raw_response,
            "retrieved_context": hits,
            "repl_header_env_sha256": split_info.header_env_sha256,
            "triaxial_epistemic_audit": audit_v2,
            "jepa_latent_surprise": trap_report["latent_energy"],
            "v2_trap_score": {
                "latent_energy": trap_report["latent_energy"],
                "calibrated_threshold": trap_report["calibrated_threshold"],
                "latent_trap_flagged": trap_report["latent_trap_flagged"],
                "scoring_backend": trap_report["scoring_backend"],
            },
            "zenodo_monograph_v5_doi": ZENODO_MONOGRAPH_V5_DOI,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        result["receipt_sha256"] = compute_payload_sha256(result)
        return result

    def prove_and_verify(
        self,
        theorem_or_prompt: str,
        *,
        domain_filter: str | None = None,
        top_k: int = 3,
        use_ollama: bool | None = False,
    ) -> dict[str, Any]:
        """Retrieve closest local theorems via JEPA-LeanMM, synthesize a zero-`sorry` proof, and run Tri-Axial Audit."""
        t0 = time.perf_counter()
        ret = self.retrieve(theorem_or_prompt, top_k=top_k, domain_filter=domain_filter)
        hits = ret["hits"]

        requested_sig = extract_requested_lean_signature(theorem_or_prompt)
        statement_substituted = False
        exact_bank_match = False
        if requested_sig is not None:
            target_signature = requested_sig
            if hits and " ".join(hits[0]["theorem_signature"].split()) == requested_sig:
                candidate_proof = hits[0]["proof_term"]
                exact_bank_match = True
            else:
                candidate_proof = ":= by sorry"
        elif hits:
            statement_substituted = True
            target_signature = hits[0]["theorem_signature"]
            candidate_proof = hits[0]["proof_term"]
        else:
            statement_substituted = True
            target_signature = "theorem jepa_synthesized_goal : True"
            candidate_proof = ":= by sorry"

        ollama_used = False
        ollama_raw_response: str | None = None
        top_overlap = float(hits[0]["identifier_overlap"]) if hits else 0.0
        should_call_ollama = bool(use_ollama) if use_ollama is not None else (top_overlap < 0.85)
        if should_call_ollama:
            context_block = "\n\n".join(
                f"-- Verified Reference [{h['source']}] ({h['file_path']}):\n{h['theorem_signature']} := {h['proof_term']}"
                for h in hits[:2]
            )
            prompt = (
                "/- Lean 4 formal proof completion without sorry. -/\n"
                "import Mathlib\n\n"
                f"{context_block}\n\n"
                "```lean4\n"
                f"{target_signature} := by\n  "
            )
            llm_out = self._call_local_ollama(prompt)
            if llm_out:
                ollama_raw_response = llm_out
                cleaned_out = llm_out.strip()
                if "```" in cleaned_out:
                    cleaned_out = cleaned_out.split("```", 1)[0].strip()
                if cleaned_out and "sorry" not in cleaned_out and "admit" not in cleaned_out:
                    ollama_used = True
                    if cleaned_out.startswith(":="):
                        candidate_proof = cleaned_out
                    elif cleaned_out.startswith("by"):
                        candidate_proof = f":= {cleaned_out}"
                    else:
                        candidate_proof = f":= by\n  {cleaned_out}"

        prf_body = candidate_proof.strip()
        if not prf_body.startswith(":="):
            prf_body = f":= {prf_body}"
        full_code = f"import Mathlib\n\n{target_signature} {prf_body}\n"
        split_info = split_lean4_header_and_body(full_code)
        audit = dict(
            audit_comparator_and_nanoda_safety(
                challenge_signature=target_signature,
                solution_code=full_code,
            )
        )
        audit["statement_substituted"] = statement_substituted
        audit["lean_kernel_verified"] = bool(exact_bank_match)
        if statement_substituted:
            audit["passed"] = False
            audit["semantic_drift_flags"] = sorted(
                set(audit.get("semantic_drift_flags", [])) | {"statement_substituted_no_explicit_goal"}
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        jepa_surprise = self.score_proof_latent_surprise(target_signature, prf_body)
        result: dict[str, Any] = {
            "schema": JEPA_LEANLM_ENDPOINT_SCHEMA,
            "query": theorem_or_prompt,
            "target_signature": target_signature,
            "statement_substituted": statement_substituted,
            "lean_kernel_verified": bool(exact_bank_match),
            "synthesized_proof_term": candidate_proof,
            "full_lean4_module": full_code,
            "ollama_used": ollama_used,
            "ollama_model": self.ollama_model,
            "ollama_raw_response": ollama_raw_response,
            "retrieved_context": hits,
            "repl_header_env_sha256": split_info.header_env_sha256,
            "triaxial_epistemic_audit": audit,
            "jepa_latent_surprise": round(jepa_surprise, 6),
            "elapsed_ms": round(elapsed_ms, 3),
        }
        result["receipt_sha256"] = compute_payload_sha256(result)
        return result

    def score_proof_latent_surprise(self, target_signature: str, proof_term: str) -> float:
        """Score latent JEPA surprise `||f_phi(z_ctx) - z_tgt||_2^2` via the frozen closed-form predictor."""
        with torch.no_grad():
            tensors = build_batch_tensors(
                [(target_signature, proof_term)],
                max_view_tokens=96,
                k_pred=1,
                device=self.device,
            )
            h_a = self.model.forward_hidden(tensors["view_a_ids"])
            h_b = self.model.forward_hidden(tensors["view_b_ids"])
            mask_a = tensors["view_a_mask"].unsqueeze(-1).to(h_a.dtype)
            mask_b = tensors["view_b_mask"].unsqueeze(-1).to(h_b.dtype)
            z_a = (h_a * mask_a).sum(dim=1) / mask_a.sum(dim=1).clamp(min=1.0)
            z_b = (h_b * mask_b).sum(dim=1) / mask_b.sum(dim=1).clamp(min=1.0)
            z_a_u = F.normalize(z_a.detach().to("cpu", dtype=torch.float64), p=2.0, dim=-1)
            z_b_u = F.normalize(z_b.detach().to("cpu", dtype=torch.float64), p=2.0, dim=-1)
            pred_b = self._predict_target_latent(z_a_u)
            return float(((pred_b - z_b_u) ** 2).sum(dim=-1).mean().item())

    def bank_isotropy_report(self) -> dict[str, Any]:
        """Compute J1 RankMe and cosine isotropy health over the indexed JEPA theorem bank."""
        if len(self.theorems) < 2:
            return {
                "rankme": 1.0,
                "normalized_rankme": 1.0,
                "mean_pairwise_cosine": 0.0,
                "one_minus_cosine": 1.0,
                "passed": True,
                "collapse_reasons": [],
            }
        sample = self.z_ctx_bank[: min(128, int(self.z_ctx_bank.shape[0]))]
        rep = measure_rankme_and_cosine_isotropy(
            sample,
            config=NullspaceJepaRescueConfig(min_normalized_rankme=0.05, min_one_minus_cos=0.05),
        )
        return {
            "rankme": round(rep.rankme, 4),
            "normalized_rankme": round(rep.normalized_rankme, 4),
            "mean_pairwise_cosine": round(rep.mean_pairwise_cosine, 4),
            "one_minus_cosine": round(rep.one_minus_cosine, 4),
            "passed": bool(rep.passed),
            "collapse_reasons": list(rep.collapse_reasons),
        }

    def route_semantic_prompt(self, prompt: str) -> dict[str, Any]:
        """Route a prompt via the integrated J4 `SemanticAlveoleRouter` without storing raw prompt text."""
        return self.semantic_router.route(prompt).to_dict()

    def release_ollama_vram(self, *, timeout_s: float = 10.0) -> bool:
        """Ask local loopback Ollama to evict `jepa-leanlm:latest` (`keep_alive: 0`)."""
        payload = json.dumps({"model": self.ollama_model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 300
        except Exception:
            return False

    def counts_by_source(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.theorems:
            counts[t.source] = counts.get(t.source, 0) + 1
        return dict(sorted(counts.items()))


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=25)
    domain_filter: str | None = None


class ProveRequest(BaseModel):
    prompt: str | None = None
    target_signature: str | None = None
    domain_filter: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    use_ollama: bool = False
    prover_tier: str = "v2"

    @model_validator(mode="after")
    def _ensure_prompt_or_target(self) -> "ProveRequest":
        effective = (self.prompt or self.target_signature or "").strip()
        if not effective:
            raise ValueError("Either 'prompt' or 'target_signature' must be a non-empty string")
        self.prompt = effective
        return self


class TrapScoreRequest(BaseModel):
    target_signature: str = Field(min_length=1, max_length=4096)
    candidate_proof: str = Field(min_length=1, max_length=8192)


class SemanticRouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)


class GwayaGateRequest(BaseModel):
    code: str = Field(max_length=65536)
    language: str = Field(min_length=1, max_length=32)
    expected_signature: str | None = Field(default=None, max_length=4096)
    oracle_passed: bool | None = None
    energy_score: float | None = None
    confidence: float | None = None


class GwayaPlanRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)
    vram_free_mib: int = Field(default=10_500, ge=0, le=1_048_576)
    prefer_edge_15b: bool = False
    allow_exploratory_qwen35: bool = False
    max_repair_rounds: int = Field(default=3, ge=1, le=5)


class GwayaMathPotGateRequest(BaseModel):
    response: str = Field(min_length=1, max_length=32768)
    pot_program: str | None = Field(default=None, max_length=32768)
    timeout_s: float = Field(default=5.0, ge=0.2, le=15.0)
    require_bwrap: bool = False


class GwayaTestDepthRequest(BaseModel):
    tests: list[str] = Field(default_factory=list, max_length=200)
    recommended_min_asserts: int = Field(default=4, ge=1, le=32)


class GwayaLean4GateRequest(BaseModel):
    code: str = Field(min_length=1, max_length=65536)
    formal_statement: str = Field(min_length=1, max_length=16384)
    header: str = Field(default="", max_length=16384)
    timeout_s: float = Field(default=30.0, ge=1.0, le=120.0)
    require_bwrap: bool = False


class GwayaDomainVerifyRequest(BaseModel):
    domain: str = Field(min_length=1, max_length=32)
    candidate: str = Field(min_length=1, max_length=65536)
    formal_statement: str = Field(default="", max_length=16384)
    header: str = Field(default="", max_length=16384)
    pot_program: str | None = Field(default=None, max_length=32768)
    visible_tests: list[str] | None = Field(default=None, max_length=200)
    recommended_min_asserts: int = Field(default=4, ge=1, le=32)
    expected_signature: str | None = Field(default=None, max_length=512)
    oracle_passed: bool | None = None
    timeout_s: float = Field(default=30.0, ge=0.2, le=120.0)
    require_bwrap: bool = False
    record_cascade: bool = False
    task_id: str | None = Field(default=None, max_length=256)
    turn: int = Field(default=1, ge=1, le=10)
    tier: str | None = Field(default=None, max_length=64)


class CascadeEventRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=256)
    domain: str = Field(default="general", min_length=1, max_length=64)
    resolved_by: str = Field(min_length=1, max_length=32)
    wave: int = Field(default=1, ge=1, le=100)
    oracle_verified: bool = False
    source: str | None = Field(default=None, max_length=64)
    tier: str | None = Field(default=None, max_length=64)
    turn1_failure_bucket: str | None = Field(default=None, max_length=64)
    turn2_failure_bucket: str | None = Field(default=None, max_length=64)
    prompt: str = Field(default="", max_length=16384)
    failed_code: str = Field(default="", max_length=65536)
    verified_code: str = Field(default="", max_length=65536)
    verifier_stderr: str = Field(default="", max_length=4096)
    include_trace: bool = False


class JepaXRepairPromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8192)
    turn1_candidate: str = Field(min_length=1, max_length=16384)
    verifier_diagnostic: str = Field(min_length=1, max_length=8192)
    model: str = Field(default="hivemind/jepa-x-swarm-v2", min_length=1, max_length=128)
    prefer_edge_15b: bool = False


class AuditRequest(BaseModel):
    challenge_signature: str
    solution_code: str


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = ""

    def text_content(self) -> str:
        if isinstance(self.content, str):
            return self.content
        if isinstance(self.content, list):
            parts: list[str] = []
            for item in self.content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(parts)
        return ""


class OpenAIChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "jepa-leanlm:latest"
    messages: list[ChatMessage]
    stream: bool = False
    domain_filter: str | None = None
    use_ollama: bool | None = None
    options: dict[str, Any] | None = None


class OllamaGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "jepa-leanlm:latest"
    prompt: str
    stream: bool = False
    use_ollama: bool = False


def create_jepa_leanlm_fastapi_app(
    engine: JepaLeanLMEngine | None = None,
    cascade_log_path: str | Path | None = None,
) -> FastAPI:
    """Create the OpenAI-, Ollama-, and JEPA-compatible FastAPI server for `JEPA-LeanLM`."""
    svc = engine if engine is not None else JepaLeanLMEngine()
    resolved_cascade_log = resolve_cascade_log_path(cascade_log_path)
    app = FastAPI(
        title="HiveMind JEPA-LeanLM Neuro-Symbolic Endpoint (v1 + v2)",
        version="3.5.6",
        description="Sub-millisecond Lean 4 JEPA v1 & v2 (Run 6E Wave 12 + Run 6F InfoNCE+P0 1.54B) retrieval, proof synthesis, J4 semantic routing, and Tri-Axial epistemic verification across HiveMindSpec, String Theory, K3 Dark Matter, Navier-Stokes, and Open Mathematical Frontier corpora.",
    )

    @app.get("/health")
    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "schema": JEPA_LEANLM_ENDPOINT_SCHEMA,
            "ollama_model": svc.ollama_model,
            "v2_ollama_model": svc.v2_ollama_model,
            "total_indexed_theorems": len(svc.theorems),
            "counts_by_source": svc.counts_by_source(),
            "device": {"estimated_model_vram_mib": 0},
            "bank_isotropy": svc.bank_isotropy_report(),
            "semantic_router": svc.semantic_router.health_summary(),
            "v2": svc.v2_status(),
        }

    @app.get("/v2/health")
    def health_v2() -> dict[str, Any]:
        return {
            "status": "ok",
            **svc.v2_status(),
            "total_indexed_theorems": len(svc.theorems),
            "counts_by_source": svc.counts_by_source(),
            "device": {"estimated_model_vram_mib": 0},
            "semantic_router": svc.semantic_router.health_summary(),
        }

    @app.get("/v1/models")
    def list_openai_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "hivemind-jepa-leanlm",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "jepa-leanlm:latest",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind/jepa-leanlm",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "jepa-leanlm:v2",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "jepa-leanlm-v2:latest",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "jepa-leanlm-v2-infonce:latest",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind-jepa-leanlm-v2",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind/jepa-leanlm-v2",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind-jepa-lean4-v3.5.5",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind-jepa-lean4-v3.5.4",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {
                    "id": "hivemind-jepa-lean4-v3.5.2",
                    "object": "model",
                    "owned_by": "hivemind-socrateai",
                },
                {"id": JEPA_X2_PUBLIC_MODEL_ID, "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-x-swarm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-physlm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-rustlm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-seclm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-biolm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-quantumlm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-controllm-v2", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-reachy-mini-v1", "object": "model", "owned_by": "hivemind-socrateai"},
                {"id": "hivemind/jepa-crashlm-v1", "object": "model", "owned_by": "hivemind-socrateai"},
            ],
        }

    @app.get("/api/tags")
    def list_ollama_tags() -> dict[str, Any]:
        return {
            "models": [
                {
                    "name": "jepa-leanlm:latest",
                    "model": "jepa-leanlm:latest",
                    "details": {
                        "family": "jepa-lean4-deepseek-prover",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {
                    "name": "hivemind-jepa-leanlm",
                    "model": "hivemind-jepa-leanlm",
                    "details": {
                        "family": "jepa-lean4-deepseek-prover",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {
                    "name": "jepa-leanlm:v2",
                    "model": "jepa-leanlm:v2",
                    "details": {
                        "family": "jepa-leanlm-v2-qwen25-1.5b-wave12",
                        "parameter_size": "1.54B",
                        "quantization_level": "Q8_0",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {
                    "name": "jepa-leanlm-v2:latest",
                    "model": "jepa-leanlm-v2:latest",
                    "details": {
                        "family": "jepa-leanlm-v2-qwen25-1.5b-wave12",
                        "parameter_size": "1.54B",
                        "quantization_level": "Q8_0",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {
                    "name": "jepa-leanlm-v2-infonce:latest",
                    "model": "jepa-leanlm-v2-infonce:latest",
                    "details": {
                        "family": "jepa-leanlm-v2-qwen25-1.5b-run6f-infonce-p0",
                        "parameter_size": "1.54B",
                        "quantization_level": "Q8_0",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {
                    "name": "hivemind-jepa-leanlm-v2",
                    "model": "hivemind-jepa-leanlm-v2",
                    "details": {
                        "family": "jepa-leanlm-v2-neuro-symbolic",
                        "indexed_theorems": len(svc.theorems),
                    },
                },
                {"name": JEPA_X2_OLLAMA_TAG, "model": JEPA_X2_OLLAMA_TAG, "details": {"family": "jepa-x2-e8-certified-tsvm-ker-v0", "parameter_size": "7.6B", "quantization_level": "E8-INT8+Q4_K_M"}},
                {"name": "hivemind-jepa-x-swarm:v2", "model": "hivemind-jepa-x-swarm:v2", "details": {"family": "jepa-x-ker-v0-q4km", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-physlm:v2", "model": "hivemind-jepa-physlm:v2", "details": {"family": "jepa-physlm-sundials-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-rustlm:v2", "model": "hivemind-jepa-rustlm:v2", "details": {"family": "jepa-rustlm-verus-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-seclm:v2", "model": "hivemind-jepa-seclm:v2", "details": {"family": "jepa-seclm-asan-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-biolm:v2", "model": "hivemind-jepa-biolm:v2", "details": {"family": "jepa-biolm-genomics-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-quantumlm:v2", "model": "hivemind-jepa-quantumlm:v2", "details": {"family": "jepa-quantumlm-qiskit-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-controllm:v2", "model": "hivemind-jepa-controllm:v2", "details": {"family": "jepa-controllm-cbf-v2", "parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
                {"name": "hivemind-jepa-reachy-mini:v1", "model": "hivemind-jepa-reachy-mini:v1", "details": {"family": "jepa-reachy-mini-stewart-sigreg-v1", "parameter_size": "1.5B", "quantization_level": "FP32-CPU"}},
                {"name": "hivemind-jepa-crashlm:v1", "model": "hivemind-jepa-crashlm:v1", "details": {"family": "jepa-crashlm-clausius-duhem-v1", "parameter_size": "1.5B", "quantization_level": "Q4_K_M"}},
            ]
        }

    @app.get("/v2/jepa-x/models")
    def list_jepa_x_v2_models() -> dict[str, Any]:
        scorecard = summarize_registry_scorecard()
        return {
            "schema": "hivemind.jepa_x.inference_models/2",
            "specialist_count": len(scorecard),
            "routing_strategy": "sparse_topk_tsvm_k2 (E_CPU_4 / Lean4 T27-T30)",
            "specialists": scorecard,
            "recommended_verifiers": RECOMMENDED_VERIFIER_BY_DOMAIN,
            "swarm_model": {
                "public_model_id": "hivemind/jepa-x-swarm-v2",
                "ollama_tag": "hivemind-jepa-x-swarm:v2",
                "fusion": "Theorem T23/T27-T30 ker(V_0) Sparse Top-2 + TSV-M orthogonal subspace routing",
            },
        }

    @app.post("/v2/jepa-x/route")
    def route_jepa_x_v2(req: SemanticRouteRequest) -> dict[str, Any]:
        return resolve_jepa_x_inference_route("hivemind/jepa-x-swarm-v2", req.prompt)

    @app.get("/v2/jepa-x2/models")
    def list_jepa_x2_models() -> dict[str, Any]:
        return summarize_jepa_x2_models()

    @app.post("/v2/jepa-x2/route")
    def route_jepa_x2(req: SemanticRouteRequest) -> dict[str, Any]:
        return route_jepa_x2_prompt(req.prompt)

    @app.get("/v2/jepa-x2/gwaya/models")
    def list_jepa_x2_gwaya_models() -> dict[str, Any]:
        return summarize_gwaya_jepa_x2_models()

    @app.post("/v2/jepa-x2/gwaya/gate")
    def gate_jepa_x2_gwaya(req: GwayaGateRequest) -> dict[str, Any]:
        return evaluate_gwaya_stage0_gate(
            req.code,
            req.language,
            expected_signature=req.expected_signature,
            oracle_passed=req.oracle_passed,
            energy_score=req.energy_score,
            confidence=req.confidence,
        ).to_dict()

    @app.post("/v2/jepa-x2/gwaya/plan")
    def plan_jepa_x2_gwaya(req: GwayaPlanRequest) -> dict[str, Any]:
        return select_gwaya_jepa_x2_plan(
            req.prompt,
            vram_free_mib=req.vram_free_mib,
            prefer_edge_15b=req.prefer_edge_15b,
            allow_exploratory_qwen35=req.allow_exploratory_qwen35,
            max_repair_rounds=req.max_repair_rounds,
        ).to_dict()

    @app.get("/v2/jepa-x2/gwaya/sandbox-status")
    def get_jepa_x2_gwaya_sandbox_status(run_probes: bool = False) -> dict[str, Any]:
        return get_gwaya_sandbox_status(run_probes=run_probes)

    @app.post("/v2/jepa-x2/gwaya/math-pot-gate")
    def gate_jepa_x2_gwaya_math_pot(req: GwayaMathPotGateRequest) -> dict[str, Any]:
        return evaluate_gwaya_math_pot_gate(
            req.response,
            req.pot_program,
            timeout_s=req.timeout_s,
            require_bwrap=req.require_bwrap,
        ).to_dict()

    @app.post("/v2/jepa-x2/gwaya/test-depth")
    def audit_jepa_x2_gwaya_test_depth(req: GwayaTestDepthRequest) -> dict[str, Any]:
        return audit_visible_test_depth(
            req.tests,
            recommended_min_asserts=req.recommended_min_asserts,
        ).to_dict()

    @app.post("/v2/jepa-x2/gwaya/lean4-gate")
    def gate_jepa_x2_gwaya_lean4(req: GwayaLean4GateRequest) -> dict[str, Any]:
        return evaluate_gwaya_lean4_hardened_gate(
            req.code,
            req.formal_statement,
            req.header,
            timeout_s=req.timeout_s,
            require_bwrap=req.require_bwrap,
        ).to_dict()

    @app.post("/v2/jepa-x2/gwaya/verify")
    def verify_jepa_x2_gwaya_domain(req: GwayaDomainVerifyRequest) -> dict[str, Any]:
        try:
            return evaluate_gwaya_domain_gate(
                req.domain,
                req.candidate,
                formal_statement=req.formal_statement,
                header=req.header,
                pot_program=req.pot_program,
                visible_tests=req.visible_tests,
                recommended_min_asserts=req.recommended_min_asserts,
                expected_signature=req.expected_signature,
                oracle_passed=req.oracle_passed,
                timeout_s=req.timeout_s,
                require_bwrap=req.require_bwrap,
                cascade_log_path=resolved_cascade_log if req.record_cascade else None,
                task_id=req.task_id,
                turn=req.turn,
                tier=req.tier,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v2/jepa-x2/cascade/summary")
    def get_jepa_x2_cascade_summary() -> dict[str, Any]:
        return read_cascade_summary(resolved_cascade_log)

    @app.post("/v2/jepa-x2/cascade/record")
    def record_jepa_x2_cascade_event(req: CascadeEventRequest) -> dict[str, Any]:
        try:
            return append_cascade_event(
                task_id=req.task_id,
                domain=req.domain,
                resolved_by=req.resolved_by,
                log_path=resolved_cascade_log,
                wave=req.wave,
                oracle_verified=req.oracle_verified,
                source=req.source,
                tier=req.tier,
                turn1_failure_bucket=req.turn1_failure_bucket,
                turn2_failure_bucket=req.turn2_failure_bucket,
                prompt=req.prompt,
                failed_code=req.failed_code,
                verified_code=req.verified_code,
                verifier_stderr=req.verifier_stderr,
                include_trace=req.include_trace,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v2/jepa-x/repair-prompt")
    def repair_prompt_jepa_x_v2(req: JepaXRepairPromptRequest) -> dict[str, Any]:
        return build_jepa_x_turn2_repair_messages(
            req.prompt,
            req.turn1_candidate,
            req.verifier_diagnostic,
            requested_model=req.model,
            prefer_edge_15b=req.prefer_edge_15b,
        )

    @app.post("/v1/jepa/retrieve")
    def jepa_retrieve(req: RetrieveRequest) -> dict[str, Any]:
        return svc.retrieve(req.query, top_k=req.top_k, domain_filter=req.domain_filter)

    @app.post("/v2/jepa/retrieve")
    def jepa_retrieve_v2(req: RetrieveRequest) -> dict[str, Any]:
        return svc.retrieve_v2(req.query, top_k=req.top_k, domain_filter=req.domain_filter)

    @app.post("/v1/jepa/prove")
    def jepa_prove(req: ProveRequest) -> dict[str, Any]:
        assert req.prompt is not None
        return svc.prove_and_verify(
            req.prompt,
            domain_filter=req.domain_filter,
            top_k=req.top_k,
            use_ollama=req.use_ollama,
        )

    @app.post("/v2/jepa/prove")
    def jepa_prove_v2(req: ProveRequest) -> dict[str, Any]:
        assert req.prompt is not None
        return svc.prove_and_verify_v2(
            req.prompt,
            domain_filter=req.domain_filter,
            top_k=req.top_k,
            use_ollama=req.use_ollama,
            prover_tier=req.prover_tier,
        )

    @app.post("/v2/jepa/score_trap")
    def jepa_score_trap_v2(req: TrapScoreRequest) -> dict[str, Any]:
        return svc.score_trap_v2(req.target_signature, req.candidate_proof)

    @app.post("/v2/jepa/audit")
    def jepa_audit_v2(req: AuditRequest) -> dict[str, Any]:
        return svc.score_trap_v2(req.challenge_signature, req.solution_code)

    @app.post("/v1/jepa/route")
    def jepa_route(req: SemanticRouteRequest) -> dict[str, Any]:
        return svc.route_semantic_prompt(req.prompt)

    @app.post("/v1/jepa/audit")
    def jepa_audit(req: AuditRequest) -> dict[str, Any]:
        return audit_comparator_and_nanoda_safety(
            challenge_signature=req.challenge_signature,
            solution_code=req.solution_code,
        )

    @app.post("/v1/chat/completions", response_model=None)
    def openai_chat_completions(req: OpenAIChatRequest) -> dict[str, Any] | StreamingResponse:
        user_msg = next((m.text_content() for m in reversed(req.messages) if m.role == "user"), "")
        opts = dict(req.options) if isinstance(req.options, dict) else {}
        jepa_mode = str(opts.get("jepa_mode") or "prove").strip().lower()
        domain_filter = req.domain_filter if req.domain_filter is not None else opts.get("domain_filter")
        top_k = int(opts.get("top_k", 3)) if isinstance(opts.get("top_k"), int) else 3
        is_v2_req = (
            "v2" in str(req.model or "").lower()
            or str(opts.get("version") or "").strip().lower() in ("2", "v2", "2.0")
        )
        prover_tier = str(opts.get("prover_tier") or ("v2-infonce" if "infonce" in str(req.model or "").lower() else "v2"))
        if user_msg.startswith("/retrieve "):
            jepa_mode = "retrieve"
            user_msg = user_msg[len("/retrieve ") :].strip()
        elif user_msg.startswith("/audit "):
            jepa_mode = "audit"
            user_msg = user_msg[len("/audit ") :].strip()
        elif user_msg.startswith("/score_trap "):
            jepa_mode = "score_trap"
            user_msg = user_msg[len("/score_trap ") :].strip()

        extra_fields: dict[str, Any] = {}
        norm_req_model = str(req.model or "").strip().lower()
        is_jepa_x_domain_model = any(
            tok in norm_req_model
            for tok in (
                "jepa-x-swarm",
                "jepa-physlm",
                "jepa-rustlm",
                "jepa-seclm",
                "jepa-biolm",
                "jepa-quantumlm",
                "jepa-controllm",
                "jepa-reachy-mini",
                "jepa-crashlm",
            )
        )
        if is_jepa_x_domain_model and jepa_mode == "prove":
            route = resolve_jepa_x_inference_route(req.model, user_msg)
            extra_fields["jepa_x_routing"] = route
            chat_msgs = [{"role": m.role, "content": m.text_content()} for m in req.messages]
            use_ol = bool(req.use_ollama) if req.use_ollama is not None else bool(opts.get("use_ollama", True))
            llm_reply: str | None = None
            served_tag = route["ollama_tag"]
            if use_ol:
                llm_reply, served_tag = svc._call_local_ollama_chat(
                    chat_msgs,
                    model=route["ollama_tag"],
                    num_predict=int(opts.get("max_tokens", 512)) if isinstance(opts.get("max_tokens"), int) else 512,
                    keep_alive=str(opts.get("keep_alive")) if opts.get("keep_alive") is not None else None,
                )
            route["served_ollama_tag"] = served_tag
            if llm_reply:
                formatted = llm_reply
            else:
                formatted = (
                    f"[JEPA-X Routing Ready -> {route['public_model_id']} / `{route['adapter_id']}`]\n"
                    f"{route['rationale']}"
                )
            cmpl_id = f"chatcmpl-jepax-{hashlib.sha256(user_msg.encode('utf-8')).hexdigest()[:12]}"
        elif jepa_mode == "retrieve":
            ret = (
                svc.retrieve_v2(user_msg, top_k=max(1, min(25, top_k)), domain_filter=domain_filter)
                if is_v2_req
                else svc.retrieve(user_msg, top_k=max(1, min(25, top_k)), domain_filter=domain_filter)
            )
            tag_lbl = "JEPA-LeanLM v2 (Run 6F 1536d)" if is_v2_req else "JEPA-LeanLM"
            lines = [f"### {tag_lbl} Premise Retrieval (`{len(ret['hits'])}` hits in `{ret['elapsed_ms']} ms`)\n"]
            for h in ret["hits"]:
                lines.append(
                    f"#### #{h['rank']} `{h['source']}` (`{h['file_path']}` — `hybrid={h['hybrid_score']}`)\n"
                    f"```lean\n{h['theorem_signature']} {h['proof_term']}\n```\n"
                )
            formatted = "\n".join(lines)
            cmpl_id = f"chatcmpl-jepa-ret-{int(time.time())}"
            extra_fields["jepa_retrieval"] = ret
        elif jepa_mode in ("audit", "score_trap"):
            chal_sig = str(opts.get("challenge_signature") or user_msg.splitlines()[0] if user_msg else "theorem audit_goal : True")
            aud = (
                svc.score_trap_v2(chal_sig, user_msg)
                if (is_v2_req or jepa_mode == "score_trap")
                else audit_comparator_and_nanoda_safety(
                    challenge_signature=chal_sig,
                    solution_code=user_msg,
                )
            )
            formatted = (
                f"### JEPA-LeanLM {'v2 Trap & ' if (is_v2_req or jepa_mode == 'score_trap') else ''}Tri-Axial Epistemic Audit (`passed = {aud['passed']}`)\n\n"
                f"```json\n{json.dumps(aud, indent=2, sort_keys=True)}\n```"
            )
            cmpl_id = f"chatcmpl-jepa-aud-{int(time.time())}"
            extra_fields["jepa_audit"] = aud
        else:
            if req.use_ollama is not None:
                use_ollama: bool | None = bool(req.use_ollama)
            elif "use_ollama" in opts:
                use_ollama = bool(opts["use_ollama"])
            elif "[option-b]" in user_msg.lower():
                use_ollama = True
                user_msg = re.sub(r"\[option-b\]", "", user_msg, flags=re.IGNORECASE).strip()
            else:
                use_ollama = None
            res = (
                svc.prove_and_verify_v2(
                    user_msg,
                    domain_filter=domain_filter,
                    top_k=max(1, min(10, top_k)),
                    use_ollama=use_ollama,
                    prover_tier=prover_tier,
                )
                if is_v2_req
                else svc.prove_and_verify(
                    user_msg,
                    domain_filter=domain_filter,
                    top_k=max(1, min(10, top_k)),
                    use_ollama=use_ollama,
                )
            )
            top_hit = res["retrieved_context"][0] if res["retrieved_context"] else {}
            hdr_ver = "JEPA-LeanLM v2" if is_v2_req else "JEPA-LeanLM"
            aud_ok = bool(res["triaxial_epistemic_audit"]["passed"])
            sub_flag = bool(res.get("statement_substituted", False))
            hdr_kind = (
                "Retrieved Reference (No explicit theorem in prompt — NOT a proof of caller goal)"
                if sub_flag
                else ("Verified Proof" if aud_ok else "Candidate Draft (Requires Local Lean Kernel Verification)")
            )
            formatted = (
                f"### {hdr_ver} {hdr_kind} (`{top_hit.get('source', 'HiveLean-2026')}` — `{top_hit.get('file_path', 'synthesized')}`)\n\n"
                f"```lean\n{res['full_lean4_module'].strip()}\n```\n\n"
                f"- **JEPA Hybrid Score**: `{top_hit.get('hybrid_score', 1.0)}` (`latent_cosine = {top_hit.get('jepa_latent_cosine', 1.0)}`)\n"
                f"- **Ollama Prover (`{res['ollama_model']}`)**: `used = {res['ollama_used']}`\n"
                f"- **Statement Substituted**: `{sub_flag}`\n"
                f"- **Local Lean Kernel Verified**: `{res.get('lean_kernel_verified', False)}`\n"
                f"- **Tri-Axial Static Audit**: `passed = {aud_ok}`\n"
                f"- **REPL Header Cache (`env: 0`)**: `{res['repl_header_env_sha256'][:16]}...`\n"
                f"- **Receipt SHA-256**: `{res['receipt_sha256']}`"
            )
            cmpl_id = f"chatcmpl-{res['receipt_sha256'][:16]}"
            extra_fields["jepa_receipt"] = res

        created_ts = int(time.time())
        prompt_toks = max(1, len(user_msg.encode("utf-8")) // 4)
        compl_toks = max(1, len(formatted.encode("utf-8")) // 4)

        if req.stream:
            def _sse_stream():
                chunk1 = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": formatted},
                            "finish_reason": None,
                        }
                    ],
                }
                chunk2 = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": compl_toks,
                        "total_tokens": prompt_toks + compl_toks,
                    },
                }
                yield f"data: {json.dumps(chunk1)}\n\n".encode("utf-8")
                yield f"data: {json.dumps(chunk2)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        return {
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": formatted},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": compl_toks,
                "total_tokens": prompt_toks + compl_toks,
            },
            **extra_fields,
        }

    @app.post("/api/generate")
    def ollama_generate(req: OllamaGenerateRequest) -> dict[str, Any]:
        is_v2_req = "v2" in str(req.model or "").lower()
        res = (
            svc.prove_and_verify_v2(
                req.prompt,
                top_k=3,
                use_ollama=req.use_ollama,
                prover_tier=("v2-infonce" if "infonce" in str(req.model or "").lower() else "v2"),
            )
            if is_v2_req
            else svc.prove_and_verify(req.prompt, top_k=3, use_ollama=req.use_ollama)
        )
        return {
            "model": req.model,
            "response": res["full_lean4_module"],
            "done": True,
            "jepa_receipt": res,
        }

    return app
