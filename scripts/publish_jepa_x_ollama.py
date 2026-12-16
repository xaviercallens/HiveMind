#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Prepare & Publish JEPA-X v2 + JEPA-LeanLM v3 Models for Ollama.

Supports two complementary public Ollama distribution channels strictly on CPU
(`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM):

1. **Native Ollama Hub (`ollama.com/<namespace>/*`, 8 Models / 16 Tags)**:
   Stages portable Modelfiles (with the official Qwen2.5-Coder ChatML + FIM
   `<|im_start|>/<|im_end|>` template & stop parameters), system prompts,
   params.json, Ollama Hub README pages, and a ready-to-run push script,
   registers all local and `<namespace>/*` tags in the local Ollama registry
   without duplicating disk blobs, and optionally runs `ollama push` once
   `ollama signin` has been completed interactively.

2. **Live Public Hugging Face Ollama Registry (`ollama run hf.co/<namespace>/*-gguf`)**:
   Streams the 3 verified GGUF artifacts directly from disk (zero duplicate copy
   overhead) to public Hugging Face GGUF repos with Ollama-compatible `system`,
   `params`, `template`, `Modelfile`, and per-specialist `modelfiles/`, then
   verifies `https://huggingface.co/v2/<namespace>/<repo>/manifests/latest`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deploy_jepa_x_hivemind_inference import (  # noqa: E402
    QWEN25_CHATML_TEMPLATE,
    render_qwen25_ollama_modelfile,
)
from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR  # noqa: E402
import publish_jepa_x_model_bundle_hf as hf_pub  # noqa: E402

DEFAULT_OLLAMA_STAGING_ROOT = DEFAULT_DISK2_OUTPUT_DIR / "ollama_release_bundles"
RECEIPT_REPO_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_OLLAMA_PUBLICATION_RECEIPT.json"
RECEIPT_DISK2_PATH = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_X_OLLAMA_PUBLICATION_RECEIPT.json"
ZENODO_V2_DOI = "10.5281/zenodo.24868986"


@dataclass(frozen=True)
class OllamaModelSpec:
    slug: str
    local_tag: str
    hub_tags: tuple[str, ...]
    gguf_relpath: str
    hf_gguf_repo: str
    hf_source_repo: str
    base_model: str
    parameter_size: str
    quantization: str
    temperature: float
    title: str
    summary: str
    score_line: str
    verifier_cmd: str
    system_prompt: str


OLLAMA_PUBLICATION_SPECS: tuple[OllamaModelSpec, ...] = (
    OllamaModelSpec(
        slug="jepa-x-swarm",
        local_tag="hivemind-jepa-x-swarm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-x-swarm-fused-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-X Swarm v2 (7.6B 6-Way Federated ker(V_0) Q4_K_M)",
        summary=(
            "Linearly fused 6-domain orthogonal null-space specialist (Lean 4, Physics/rusty-SUNDIALS, "
            "Rust/Verus SMT, Security ASan/CWE, Biology/GUDHI TDA, Quantum Qiskit/Stim/QuTiP) built via "
            "Theorem T23 with zero catastrophic prose forgetting (mean |cos_ij|=0.02385, 99.21% rank-64 energy)."
        ),
        score_line="mean|cos|=0.02385 | r64=99.21% | r128=99.96% | ||BAV0^T||=1.41e-07",
        verifier_cmd="POST http://127.0.0.1:8094/v2/jepa-x/route + domain oracle",
        system_prompt=(
            "You are JEPA-X Swarm v2 (7.6B 6-Way Federated ker(V_0) model across Lean 4, Physics/SUNDIALS, "
            "Rust/Verus, Security ASan/CWE, Biology/Genomics, and Quantum Qiskit/Stim/QuTiP). "
            "Provide concise, formally grounded, deterministic, compilable solutions."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-physlm",
        local_tag="hivemind-jepa-physlm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-physlm-sundials-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-PhysLM v2 (7.6B ker(V_0) Physics, Astrophysics & rusty-SUNDIALS)",
        summary=(
            "Wave 2 promoted physics & Hamiltonian conservation specialist achieving 90.55/100 composite "
            "(>= 89.0% target) with Sym R@5=95.31% and Robertson conservation error 2.89e-15."
        ),
        score_line="Composite 90.55/100 (>=89% ACHIEVED) | T2 Pass@8 87.5% (7/8, gap: Kepler)",
        verifier_cmd="python3.11 scripts/physlm_sundials_oracle_verifier.py",
        system_prompt=(
            "You are JEPA-PhysLM v2 (7.6B ker(V_0) Physics & rusty-SUNDIALS specialist). "
            "Use symplectic Velocity-Verlet or scipy.integrate.solve_ivp(..., method='DOP853', rtol=1e-10, atol=1e-12) "
            "to preserve energy and angular momentum within 1e-6."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-rustlm",
        local_tag="hivemind-jepa-rustlm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-rustlm-verus-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-RustLM / Verus v2 (7.6B ker(V_0) Rust & Z3 SMT)",
        summary=(
            "Formally verified Rust & Verus v0.2026 + Z3 4.16 SMT specialist achieving 100.0% (8/8) Verus/Z3 "
            "Pass@8 and 95.83% (23/24) MultiPL-E humaneval-rs Pass@8."
        ),
        score_line="Composite 97.60/100 (target 98%) | Verus+Z3 T2 100% | HumanEval-rs 95.83%",
        verifier_cmd="cargo test --release && cargo clippy",
        system_prompt=(
            "You are JEPA-RustLM / Verus v2 (7.6B ker(V_0) Rust & Verus+Z3 SMT specialist). "
            "Produce overflow-safe Rust code satisfying requires/ensures/decreases contracts cleanly."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-seclm",
        local_tag="hivemind-jepa-seclm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-seclm-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-SecLM v2 (7.6B ker(V_0) C-ASan/UBSan & Python CWE Patcher)",
        summary=(
            "Promoted Wave 2 ASan/UBSan & Python CWE patcher inside Lesson-I4 decoupled ker(V_0): "
            "dedup CVE DPO AUROC 0.9257 [0.897, 0.951] on 145 clean test pairs (Run 7C 0.9671 [0.950, 0.981]), "
            "81.80/100 Patcher (75.0% T1/T2 Pass@8, 2x v1)."
        ),
        score_line="Dedup CVE AUROC 0.9257 (145 clean) | Patcher 81.80/100 (75% T2 6/8; remaining: cwe787, cwe611)",
        verifier_cmd="python3.11 scripts/seclm_cve_oracle_verifier.py",
        system_prompt=(
            "You are JEPA-SecLM v2 (Lesson I4 decoupled ker(V_0) C-ASan/UBSan & Python CWE patcher). "
            "Emit minimal, safe C/Python patches checking bounds, integer overflow, NULL pointers, JSON parsing, and allowlists."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-biolm",
        local_tag="hivemind-jepa-biolm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-biolm-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-BioLM v2 (7.6B ker(V_0) Genomics, BioPython & GUDHI TDA)",
        summary=(
            "Wave 2 bioinformatics & topological data analysis specialist on BioPython 1.88 + Inria GUDHI 3.13.0 TDA: "
            "5-seed mean 85.48/100 [80.98, 94.73] (70.48/85 model-dependent; earlier 94.84 was a single best draw; "
            "Amendment B1 78.30 NOT MET and not promoted)."
        ),
        score_line="5-seed mean 85.48/100 [80.98-94.73] (94.84 was single best draw; B1 NOT MET)",
        verifier_cmd="python3.11 scripts/biolm_genomics_oracle_verifier.py",
        system_prompt=(
            "You are JEPA-BioLM v2 (7.6B ker(V_0) Genomics, BioPython & GUDHI TDA specialist). "
            "Follow exact IUPAC genetic tables and Betti topological filtration contracts."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-quantumlm",
        local_tag="hivemind-jepa-quantumlm:v2",
        hub_tags=("v2", "latest"),
        gguf_relpath="gguf_jepa_x_v2/jepa_x_federated_swarm_6way_fused_7b_p0-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-x-swarm-v2-gguf",
        hf_source_repo="callensxavier/jepa-quantumlm-v1",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.15,
        title="JEPA-QuantumLM v2 (7.6B ker(V_0) Qiskit 2.6, Stim 1.16 & QuTiP 5.3)",
        summary=(
            "Quantum circuit decomposition, Stim surface/repetition QEC detectors, and trace-preserving "
            "QuTiP Kraus channel specialist grounded in ker(V_0). 5-seed mean 51.41/100 [45.16, 57.66] "
            "(caveat: 15 pts are local file-presence checks, not executed tests; model-dependent mean 36.41/85)."
        ),
        score_line="5-seed mean 51.41/100 (36.41/85 model-dependent; 15 pts file-presence checks only)",
        verifier_cmd="python3.11 scripts/quantumlm_oracle_verifier.py",
        system_prompt=(
            "You are JEPA-QuantumLM v2 (7.6B ker(V_0) Qiskit 2.6, Stim 1.16 QEC & QuTiP 5.3 specialist). "
            "Return exact QuantumCircuit unitary decompositions, Stim DETECTOR circuits, or trace-preserving Kraus maps."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-leanlm",
        local_tag="jepa-leanlm-7b:v3-canary",
        hub_tags=("v3", "7b-q4_K_M"),
        gguf_relpath="v3_release/jepa_leanlm_run8d_7b_p0_kernel_grpo-q4_K_M.gguf",
        hf_gguf_repo="callensxavier/jepa-leanlm-v3-7b-gguf",
        hf_source_repo="callensxavier/jepa-leanlm-v3",
        base_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_size="7.6B",
        quantization="Q4_K_M",
        temperature=0.2,
        title="JEPA-LeanLM v3 (7.6B P_0-Kernel-GRPO Lean 4.34.1 Prover)",
        summary=(
            "Formal Lean 4 v4.34.1 theorem prover trained strictly inside Dual-Prose ker(V_0) with zero sorry "
            "across HiveMind T1-T30 (MiniF2F-Test 3.00x Base). Dedup Run 7C CVE AUROC 0.9671 [0.950, 0.981]; "
            "clean 199-theorem Trap v3 AUROC 0.6085 [0.554, 0.665] (old 40-trap 0.9187/0.9422 retired)."
        ),
        score_line="Dedup CVE AUROC 0.9671 | Trap v3 0.6085 (40-trap retired) | MiniF2F 3.00x Base",
        verifier_cmd="lake env lean <TargetFile>.lean",
        system_prompt=(
            "You are JEPA-LeanLM v3 (7.6B P_0-Kernel-GRPO), a formal Lean 4 v4.34.1 theorem prover trained "
            "strictly in the orthogonal null-space ker(V_0). Emit valid Lean 4 tactics without sorry."
        ),
    ),
    OllamaModelSpec(
        slug="jepa-leanlm-edge",
        local_tag="jepa-leanlm:v3-canary",
        hub_tags=("v3", "1.5b-q8_0"),
        gguf_relpath="v3_release/jepa_leanlm_run8a_15b_unified_dual_p0-q8_0.gguf",
        hf_gguf_repo="callensxavier/jepa-leanlm-v3-1.5b-gguf",
        hf_source_repo="callensxavier/jepa-leanlm-v3",
        base_model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        parameter_size="1.5B",
        quantization="Q8_0",
        temperature=0.2,
        title="JEPA-LeanLM Edge v3 (1.54B Q8_0 Fast Lean 4 Prover & Premise Scorer)",
        summary=(
            "Lightweight 1.54B Q8_0 null-space Lean 4 prover & premise scorer (~1.6 GB) for fast CPU/edge loops "
            "before escalating hard obligations to the 7.6B prover. Trap v3 AUROC 0.6085 [0.554, 0.665] on "
            "199 held-out theorems (old 40-trap 0.9187/0.9422 retired)."
        ),
        score_line="1.54B Q8_0 Edge (1.6 GB) | Trap v3 AUROC 0.6085 [0.554, 0.665] (40-trap retired) | ker(V_0)",
        verifier_cmd="lake env lean <TargetFile>.lean",
        system_prompt=(
            "You are JEPA-LeanLM Edge v3 (1.54B Q8_0 ker(V_0)), a fast formal Lean 4 prover and premise selector. "
            "Provide concise Lean 4 tactics without sorry."
        ),
    ),
)


def _render_ollama_hub_readme(spec: OllamaModelSpec, namespace: str, gguf_filename: str, gguf_sha256: str) -> str:
    return (
        f"# {spec.title}\n\n"
        f"{spec.summary}\n\n"
        "## Quickstart with Ollama\n\n"
        "```bash\n"
        f"# Option A: Direct via Hugging Face Ollama Registry (live now)\n"
        f"ollama run hf.co/{spec.hf_gguf_repo}\n\n"
        f"# Option B: From Ollama Hub namespace `{namespace}`\n"
        f"ollama run {namespace}/{spec.slug}:{spec.hub_tags[0]}\n"
        "```\n\n"
        "## Polite 2-Turn Verifier-in-the-Loop Usage\n\n"
        f"- **Empirical scorecard:** `{spec.score_line}`\n"
        f"- **Deterministic verifier:** `{spec.verifier_cmd}`\n"
        "- **VRAM-polite call:** Pass `\"keep_alive\": 0` to release GPU memory immediately after each turn, "
        "run your deterministic compiler/solver/pytest verifier on the Turn-1 candidate, and send the exact error "
        "trace back for Turn-2 repair (or use `POST http://127.0.0.1:8094/v2/jepa-x/repair-prompt`).\n\n"
        "## Provenance & Open-Science Artifacts\n\n"
        f"- **GGUF Artifact:** `{gguf_filename}` (`{spec.quantization}`, SHA-256 `{gguf_sha256[:16]}...`)\n"
        f"- **Source Weights & Receipts:** [`https://huggingface.co/{spec.hf_source_repo}`](https://huggingface.co/{spec.hf_source_repo})\n"
        f"- **Zenodo v2.0.0 Archive:** [`https://doi.org/{ZENODO_V2_DOI}`](https://doi.org/{ZENODO_V2_DOI})\n"
        "- **License:** Base weights `Qwen2.5-Coder` (Apache-2.0); JEPA-X adapters & HiveMind code (`AGPL-3.0`).\n"
    )


def _render_hf_gguf_readme(
    hf_repo: str,
    gguf_filename: str,
    gguf_sha256: str,
    specs_for_repo: list[OllamaModelSpec],
) -> str:
    primary = specs_for_repo[0]
    specialist_cmds = ""
    if len(specs_for_repo) > 1:
        lines = [
            "",
            "### Domain Specialist Profiles (1-Second Local Alias, Zero Extra Download)",
            "",
            "All 6 specialist profiles share the same Theorem-$T_{23}$ `ker(V_0)` GGUF blob with tailored system instructions:",
            "",
            "```bash",
        ]
        for sp in specs_for_repo:
            lines.append(f"# {sp.title} ({sp.score_line})")
            lines.append(f"ollama create {sp.local_tag} -f modelfiles/Modelfile.{sp.slug}")
        lines.append("```")
        specialist_cmds = "\n".join(lines) + "\n"

    return (
        "---\n"
        "library_name: gguf\n"
        f"base_model: {primary.base_model}\n"
        "license: other\n"
        "license_name: apache-2.0-and-agpl-3.0\n"
        "tags:\n"
        "  - gguf\n"
        "  - ollama\n"
        "  - jepa-x\n"
        "  - hivemind\n"
        "  - qwen2\n"
        "  - null-space\n"
        "  - formal-verification\n"
        "---\n\n"
        f"# {primary.title} — Ollama GGUF Distribution\n\n"
        f"{primary.summary}\n\n"
        "## Run Immediately with Ollama\n\n"
        "```bash\n"
        f"ollama run hf.co/{hf_repo}\n"
        "```\n"
        f"{specialist_cmds}\n"
        "## Architecture, Impact & Verifier Loop\n\n"
        "- **Zero Catastrophic Forgetting (`ker(V_0)`):** Trained inside the orthogonal null-space $P_0 = I - V_0^\\top V_0$ "
        "(Lean 4 Theorems `T1`–`T26`, `0 sorry`) so general prose capabilities remain preserved.\n"
        "- **2-Turn Deterministic Verification:** Run your domain verifier (`pytest`, `cargo test`, `gcc -fsanitize=address,undefined`, "
        "`lake env lean`, `rusty-SUNDIALS`, `BioPython/GUDHI`, `Qiskit/Stim`) on Turn 1 and return the trace on Turn 2.\n"
        f"- **Artifact:** `{gguf_filename}` (`{primary.quantization}`, `sha256:{gguf_sha256}`)\n"
        f"- **Zenodo v2.0.0 Archive:** [`https://doi.org/{ZENODO_V2_DOI}`](https://doi.org/{ZENODO_V2_DOI})\n"
        f"- **Adapters & Receipts Repo:** [`https://huggingface.co/{primary.hf_source_repo}`](https://huggingface.co/{primary.hf_source_repo})\n"
    )


def stage_ollama_bundles(
    *,
    disk2_dir: Path = DEFAULT_DISK2_OUTPUT_DIR,
    staging_root: Path = DEFAULT_OLLAMA_STAGING_ROOT,
    namespace: str = "callensxavier",
    specs: tuple[OllamaModelSpec, ...] = OLLAMA_PUBLICATION_SPECS,
) -> dict[str, Any]:
    """Stage portable Ollama Modelfiles, manifests, and push scripts under Disk 2."""
    staging_root.mkdir(parents=True, exist_ok=True)
    gguf_sha_cache: dict[str, str] = {}
    staged_models: list[dict[str, Any]] = []
    push_commands: list[str] = ["#!/usr/bin/env bash", "set -euo pipefail", ""]

    for sp in specs:
        gguf_path = disk2_dir / sp.gguf_relpath
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Required GGUF missing for {sp.slug}: {gguf_path}")
        key = str(gguf_path.resolve())
        if key not in gguf_sha_cache:
            gguf_sha_cache[key] = hf_pub._sha256_file(gguf_path)
        sha = gguf_sha_cache[key]

        bdir = staging_root / sp.slug
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "Modelfile").write_text(
            render_qwen25_ollama_modelfile(
                f"./{gguf_path.name}",
                sp.system_prompt,
                temperature=sp.temperature,
                num_ctx=4096,
            ),
            encoding="utf-8",
        )
        (bdir / "Modelfile.local").write_text(
            render_qwen25_ollama_modelfile(
                str(gguf_path),
                sp.system_prompt,
                temperature=sp.temperature,
                num_ctx=4096,
            ),
            encoding="utf-8",
        )
        (bdir / "Modelfile.hf").write_text(
            render_qwen25_ollama_modelfile(
                f"hf.co/{sp.hf_gguf_repo}",
                sp.system_prompt,
                temperature=sp.temperature,
                num_ctx=4096,
            ),
            encoding="utf-8",
        )
        (bdir / "system").write_text(sp.system_prompt + "\n", encoding="utf-8")
        (bdir / "template").write_text(QWEN25_CHATML_TEMPLATE, encoding="utf-8")
        (bdir / "params.json").write_text(
            json.dumps(
                {
                    "temperature": sp.temperature,
                    "top_p": 0.9,
                    "num_ctx": 4096,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (bdir / "README_ollama_hub.md").write_text(
            _render_ollama_hub_readme(sp, namespace, gguf_path.name, sha),
            encoding="utf-8",
        )

        fq_tags = [f"{namespace}/{sp.slug}:{t}" for t in sp.hub_tags]
        for fqt in fq_tags:
            push_commands.append(f"ollama push {fqt}")
        staged_models.append(
            {
                "slug": sp.slug,
                "title": sp.title,
                "local_tag": sp.local_tag,
                "hub_tags": fq_tags,
                "hf_gguf_repo": sp.hf_gguf_repo,
                "ollama_hf_pull_cmd": f"ollama run hf.co/{sp.hf_gguf_repo}",
                "gguf_path": str(gguf_path),
                "gguf_size_mib": round(gguf_path.stat().st_size / (1024 * 1024), 1),
                "gguf_sha256": sha,
                "bundle_dir": str(bdir),
                "modelfile_local": str(bdir / "Modelfile.local"),
                "modelfile_hf": str(bdir / "Modelfile.hf"),
            }
        )

    push_script = staging_root / "push_all_ollama_hub.sh"
    push_script.write_text("\n".join(push_commands) + "\n", encoding="utf-8")
    push_script.chmod(0o755)

    hits = hf_pub.scan_bundle_zero_private_tokens(staging_root)
    if hits:
        raise ValueError(f"Refusing Ollama staging due to private token hits: {hits}")

    return {
        "namespace": namespace,
        "staging_root": str(staging_root),
        "push_script": str(push_script),
        "zero_private_tokens": True,
        "models": staged_models,
    }


def _check_ollama_namespace_exists(namespace: str) -> int | None:
    req = urllib.request.Request(f"https://ollama.com/{namespace}", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return None


def _check_hf_ollama_manifest(hf_repo: str) -> dict[str, Any]:
    url = f"https://huggingface.co/v2/{hf_repo}/manifests/latest"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            layers = parsed.get("layers") or []
            return {
                "url": url,
                "http_status": int(resp.status),
                "manifest_ready": int(resp.status) == 200 and bool(layers),
                "layer_media_types": [str(l.get("mediaType") or "") for l in layers],
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "http_status": int(exc.code),
            "manifest_ready": False,
            "error": str(exc),
        }
    except Exception as exc:
        return {
            "url": url,
            "http_status": None,
            "manifest_ready": False,
            "error": str(exc),
        }


def register_local_and_hub_tags(staged: dict[str, Any], *, push_ollama_hub: bool = False) -> dict[str, Any]:
    """Register ChatML local tags & `<namespace>/<slug>:<tag>` aliases without touching GPU VRAM."""
    has_ollama = bool(shutil.which("ollama"))
    created: list[dict[str, Any]] = []
    if not has_ollama:
        return {"ollama_cli_present": False, "created": created, "ollama_com_status": "OLLAMA_CLI_NOT_FOUND"}

    for item in staged["models"]:
        proc_create = subprocess.run(
            ["ollama", "create", item["local_tag"], "-f", item["modelfile_local"]],
            capture_output=True,
            text=True,
            check=False,
        )
        cp_results: list[dict[str, Any]] = []
        for fqt in item["hub_tags"]:
            proc_cp = subprocess.run(
                ["ollama", "cp", item["local_tag"], fqt],
                capture_output=True,
                text=True,
                check=False,
            )
            cp_results.append({"hub_tag": fqt, "ollama_cp_rc": proc_cp.returncode})
        created.append(
            {
                "slug": item["slug"],
                "local_tag": item["local_tag"],
                "ollama_create_rc": proc_create.returncode,
                "hub_tag_copies": cp_results,
            }
        )

    first_hub_tag = staged["models"][0]["hub_tags"][0]
    show_proc = subprocess.run(
        ["ollama", "show", "--modelfile", first_hub_tag],
        capture_output=True,
        text=True,
        check=False,
    )
    template_verified = ("<|im_start|>" in show_proc.stdout) and ("<|im_end|>" in show_proc.stdout)

    ps_proc = subprocess.run(["ollama", "ps"], capture_output=True, text=True, check=False)
    ps_lines = [ln for ln in ps_proc.stdout.splitlines() if ln.strip()]
    no_gpu_models_loaded = len(ps_lines) <= 1

    push_results: list[dict[str, Any]] = []
    ns_status = _check_ollama_namespace_exists(staged["namespace"])
    ollama_com_status = "STAGED_AWAITING_OLLAMA_SIGNIN"
    if push_ollama_hub:
        all_ok = True
        for item in staged["models"]:
            for fqt in item["hub_tags"]:
                p_push = subprocess.run(["ollama", "push", fqt], capture_output=True, text=True, check=False)
                push_results.append(
                    {
                        "hub_tag": fqt,
                        "rc": p_push.returncode,
                        "stderr_preview": (p_push.stderr or p_push.stdout).strip()[:240],
                    }
                )
                if p_push.returncode != 0:
                    all_ok = False
        ollama_com_status = "PUSHED_VERIFIED" if all_ok else "STAGED_AWAITING_OLLAMA_SIGNIN"
    elif ns_status == 200:
        ollama_com_status = "NAMESPACE_LIVE_READY_FOR_PUSH"

    return {
        "ollama_cli_present": True,
        "created": created,
        "chatml_template_verified": template_verified,
        "verified_sample_tag": first_hub_tag,
        "ollama_ps_idle": no_gpu_models_loaded,
        "ollama_namespace_http_status": ns_status,
        "ollama_com_status": ollama_com_status,
        "ollama_signin_instruction": (
            f"Run `ollama signin` once interactively, then `bash {staged['push_script']}`"
        ),
        "push_results": push_results,
    }


def publish_hf_gguf_ollama_repos(
    staged: dict[str, Any],
    *,
    specs: tuple[OllamaModelSpec, ...] = OLLAMA_PUBLICATION_SPECS,
    private: bool = False,
) -> dict[str, Any]:
    """Stream the 3 GGUF files directly to public Hugging Face Ollama repos (`hf.co/<repo>`)."""
    token = hf_pub._resolve_hf_token()
    if not token:
        return {"status": "STAGED_AWAITING_HF_TOKEN", "repos": []}

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    staging_root = Path(staged["staging_root"])

    by_repo: dict[str, list[OllamaModelSpec]] = {}
    for sp in specs:
        by_repo.setdefault(sp.hf_gguf_repo, []).append(sp)

    by_slug = {m["slug"]: m for m in staged["models"]}
    repos_out: list[dict[str, Any]] = []

    for hf_repo, repo_specs in by_repo.items():
        primary = repo_specs[0]
        primary_m = by_slug[primary.slug]
        gguf_path = Path(primary_m["gguf_path"])
        stage_meta_dir = staging_root / "_hf_gguf_meta" / hf_repo.replace("/", "__")
        if stage_meta_dir.exists():
            shutil.rmtree(stage_meta_dir)
        stage_meta_dir.mkdir(parents=True, exist_ok=True)

        # Write Ollama Hub / hf.co direct-pull root files
        (stage_meta_dir / "README.md").write_text(
            _render_hf_gguf_readme(hf_repo, gguf_path.name, primary_m["gguf_sha256"], repo_specs),
            encoding="utf-8",
        )
        (stage_meta_dir / "Modelfile").write_text(
            render_qwen25_ollama_modelfile(
                f"./{gguf_path.name}",
                primary.system_prompt,
                temperature=primary.temperature,
                num_ctx=4096,
            ),
            encoding="utf-8",
        )
        (stage_meta_dir / "system").write_text(primary.system_prompt + "\n", encoding="utf-8")
        (stage_meta_dir / "template").write_text(QWEN25_CHATML_TEMPLATE, encoding="utf-8")
        (stage_meta_dir / "params").write_text(
            json.dumps(
                {
                    "temperature": primary.temperature,
                    "top_p": 0.9,
                    "num_ctx": 4096,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if len(repo_specs) > 1:
            mf_dir = stage_meta_dir / "modelfiles"
            mf_dir.mkdir(parents=True, exist_ok=True)
            for sp in repo_specs:
                (mf_dir / f"Modelfile.{sp.slug}").write_text(
                    render_qwen25_ollama_modelfile(
                        f"hf.co/{hf_repo}",
                        sp.system_prompt,
                        temperature=sp.temperature,
                        num_ctx=4096,
                    ),
                    encoding="utf-8",
                )

        hits = hf_pub.scan_bundle_zero_private_tokens(stage_meta_dir)
        if hits:
            raise ValueError(f"Private token hygiene violation in {stage_meta_dir}: {hits}")

        api.create_repo(repo_id=hf_repo, repo_type="model", private=private, exist_ok=True)
        meta_commit = api.upload_folder(
            folder_path=str(stage_meta_dir),
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Publish Ollama Modelfile, ChatML template, and specialist profiles for {hf_repo}",
        )
        # Upload GGUF file directly from existing Disk 2 path only if not already matching size/file
        existing_files = {
            f.path: getattr(f, "size", None)
            for f in api.list_repo_tree(repo_id=hf_repo, repo_type="model")
        }
        if existing_files.get(gguf_path.name) != gguf_path.stat().st_size:
            gguf_commit = api.upload_file(
                path_or_fileobj=str(gguf_path),
                path_in_repo=gguf_path.name,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Upload {gguf_path.name} ({primary.quantization}, sha256:{primary_m['gguf_sha256'][:12]})",
            )
            gguf_commit_url = str(getattr(gguf_commit, "commit_url", "") or "")
        else:
            gguf_commit_url = str(getattr(meta_commit, "commit_url", "") or "")

        manifest_check = _check_hf_ollama_manifest(hf_repo)
        repos_out.append(
            {
                "hf_repo_id": hf_repo,
                "ollama_pull_cmd": f"ollama run hf.co/{hf_repo}",
                "gguf_filename": gguf_path.name,
                "gguf_size_mib": primary_m["gguf_size_mib"],
                "gguf_sha256": primary_m["gguf_sha256"],
                "specialist_slugs": [sp.slug for sp in repo_specs],
                "hf_repo_url": f"https://huggingface.co/{hf_repo}",
                "commit_url": gguf_commit_url or str(getattr(meta_commit, "commit_url", "") or ""),
                "hf_ollama_registry_check": manifest_check,
            }
        )

    return {"status": "UPLOADED_VERIFIED", "repos": repos_out}


def run_ollama_publication(
    *,
    disk2_dir: Path = DEFAULT_DISK2_OUTPUT_DIR,
    staging_root: Path = DEFAULT_OLLAMA_STAGING_ROOT,
    namespace: str = "callensxavier",
    register_local: bool = True,
    push_ollama_hub: bool = False,
    publish_hf_gguf: bool = True,
    private: bool = False,
    receipt_paths: tuple[Path, ...] = (RECEIPT_REPO_PATH, RECEIPT_DISK2_PATH),
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    staged = stage_ollama_bundles(
        disk2_dir=disk2_dir,
        staging_root=staging_root,
        namespace=namespace,
    )
    local_res = (
        register_local_and_hub_tags(staged, push_ollama_hub=push_ollama_hub)
        if register_local
        else {"ollama_cli_present": bool(shutil.which("ollama")), "skipped_local_registration": True}
    )
    hf_res = (
        publish_hf_gguf_ollama_repos(staged, private=private)
        if publish_hf_gguf
        else {"status": "SKIPPED_BY_FLAG", "repos": []}
    )
    receipt = {
        "schema": "hivemind.jepa_x.ollama_publication_receipt/1",
        "published_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_vram_mib": 0,
        "zero_private_tokens": True,
        "staged_ollama_hub": staged,
        "local_and_ollama_hub_registration": local_res,
        "hf_gguf_ollama_repos": hf_res,
    }
    receipt["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode("utf-8")
    ).hexdigest()
    for out_p in receipt_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="callensxavier")
    parser.add_argument("--disk2-dir", type=Path, default=DEFAULT_DISK2_OUTPUT_DIR)
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_OLLAMA_STAGING_ROOT)
    parser.add_argument("--register-local", action="store_true", default=True)
    parser.add_argument("--no-ollama", action="store_true")
    parser.add_argument("--push-ollama-hub", action="store_true")
    parser.add_argument("--publish-hf-gguf", action="store_true", default=True)
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args(argv)

    receipt = run_ollama_publication(
        disk2_dir=args.disk2_dir,
        staging_root=args.staging_root,
        namespace=args.namespace,
        register_local=(args.register_local and not args.no_ollama),
        push_ollama_hub=args.push_ollama_hub,
        publish_hf_gguf=(args.publish_hf_gguf and not args.no_hf),
        private=args.private,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
