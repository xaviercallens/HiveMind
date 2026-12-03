#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Create and publish a new Zenodo version (v3.0.0) of the Null-Space Projected LLM-JEPA & STP Lean 4 Study.

Reads ZENODO_TOKEN from environment or ~/.config/zenodo/token (never logs the token).
Creates a new version of parent record 24683948 (Concept DOI 10.5281/zenodo.24683070),
writes the pre-reserved DOI into paper/jepa_lean4_lecun_tribute/zenodo_doi.tex, recompiles the PDF,
uploads all code/Lean4/receipt artifacts, publishes, and verifies remote MD5 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "jepa_lean4_lecun_tribute"
ZENODO_API = "https://zenodo.org/api"
PARENT_RECORD_ID = 24710551

BUNDLE_FILES: tuple[Path, ...] = (
    PAPER_DIR / "jepa_lean4_lecun_tribute.pdf",
    PAPER_DIR / "jepa_lean4_lecun_tribute.tex",
    PAPER_DIR / "RESPONSE_TO_REFEREE_REPORT_v3.0.0.md",
    ROOT / "lean4" / "JepaLeanMMLeCunSpec.lean",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN4_FACTORIAL_3SEED_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN5_QWEN06B_SCALEUP_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN6_OVERNIGHT_MULTICORPUS_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN6F_CONTROLS_HIRES_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_V2_VS_V1_BENCHMARK_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN7_3B_7B_CVE_DPO_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN8_OVERNIGHT_LIMITS_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_RUN8_KERNEL_PASSK_RERANK_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_MINIF2F_PROOFNET_KERNEL_RL_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_FEDERATED_SWARM_P0_FUSION_RECEIPT.json",
    ROOT / "artifacts" / "experiments" / "JEPA_LEANLM_PROD_GOAL.json",
    ROOT / "artifacts" / "experiments" / "JEPA_X_MASTER_PROGRAM_SPEC.json",
    ROOT / "scripts" / "run_jepa_leanlm_factorial_run4.py",
    ROOT / "scripts" / "run_jepa_leanlm_scaleup_run5_t4.py",
    ROOT / "scripts" / "run_jepa_leanlm_overnight_run6_t4.py",
    ROOT / "scripts" / "run_jepa_leanlm_run6f_controls_t4.py",
    ROOT / "scripts" / "run_jepa_leanlm_run7_t4.py",
    ROOT / "scripts" / "run_jepa_leanlm_run8_overnight_limits_t4.py",
    ROOT / "scripts" / "run_jepa_leanlm_minif2f_proofnet_kernel_rl_p0_t4.py",
    ROOT / "scripts" / "jepa_lean4_interactive_tree_search.py",
    ROOT / "scripts" / "verify_federated_p0_swarm_fusion.py",
    ROOT / "scripts" / "jepa_leanlm_daytime_prod_loop.py",
    ROOT / "src" / "hivemind" / "jepa" / "jepa_leanlm_v2_optimizer.py",
    ROOT / "src" / "hivemind" / "jepa" / "jepa_leanlm_server.py",
    ROOT / "src" / "hivemind" / "jepa" / "lean4_corpus_jepa_pipeline.py",
    ROOT / "src" / "hivemind" / "jepa" / "lean4_kernel_cache_optimizer.py",
    ROOT / "scripts" / "hivemind_jepa_leanlm_client.py",
)


def read_token() -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if tok:
        return tok
    for cand in (
        Path.home() / ".config" / "zenodo" / "token",
        Path.home() / ".zenodo_token",
    ):
        if cand.is_file():
            val = cand.read_text(encoding="utf-8").strip()
            if val:
                return val
    raise RuntimeError("ZENODO_TOKEN not found in env or ~/.config/zenodo/token")


def api_json(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo {method} {url} -> HTTP {exc.code}: {body[:500]}") from exc


def put_file(bucket_url: str, path: Path, token: str) -> dict[str, Any]:
    data = path.read_bytes()
    url = f"{bucket_url.rstrip('/')}/{path.name}"
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(data)),
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compile_pdf() -> None:
    for _ in range(2):
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "jepa_lean4_lecun_tribute.tex"],
            cwd=str(PAPER_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdflatex failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1000:]}")


def md5_hex(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-id", type=int, default=PARENT_RECORD_ID)
    parser.add_argument("--version", default="6.0.0")
    parser.add_argument("--draft-only", action="store_true")
    args = parser.parse_args()

    token = read_token()

    # 1. Create new version draft (only reuse existing latest_draft if it is NOT yet submitted!)
    parent = api_json("GET", f"{ZENODO_API}/deposit/depositions/{args.parent_id}", token)
    latest_draft_url = (parent.get("links") or {}).get("latest_draft")
    draft: dict[str, Any] | None = None
    if latest_draft_url:
        cand = api_json("GET", latest_draft_url, token)
        if not cand.get("submitted") and int(cand.get("id", 0)) != int(args.parent_id):
            draft = cand
    if draft is None:
        nv = api_json("POST", f"{ZENODO_API}/deposit/depositions/{args.parent_id}/actions/newversion", token)
        latest_draft_url = (nv.get("links") or {}).get("latest_draft")
        if not latest_draft_url:
            raise RuntimeError(f"newversion did not return latest_draft link: {nv}")
        draft = api_json("GET", latest_draft_url, token)

    dep_id = int(draft["id"])
    prereserved_doi = str((draft.get("metadata") or {}).get("prereserve_doi", {}).get("doi") or f"10.5281/zenodo.{dep_id}")
    bucket_url = str((draft.get("links") or {})["bucket"])

    # 2. Write exact prereserved DOI into zenodo_doi.tex and recompile PDF
    (PAPER_DIR / "zenodo_doi.tex").write_text(
        f"\\newcommand{{\\zenodoJepaLeanDOI}}{{{prereserved_doi}}}\n",
        encoding="utf-8",
    )
    compile_pdf()

    # 3. Delete stale inherited files in the draft so the bundle is clean
    for fobj in draft.get("files") or []:
        fid = fobj.get("id")
        if fid:
            try:
                api_json("DELETE", f"{ZENODO_API}/deposit/depositions/{dep_id}/files/{fid}", token)
            except Exception:
                pass

    # 4. Upload all current v3.0.0 files
    uploaded_entries: list[dict[str, Any]] = []
    for p in BUNDLE_FILES:
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundle file: {p}")
        put_file(bucket_url, p, token)
        uploaded_entries.append(
            {
                "filename": p.name,
                "md5": md5_hex(p),
                "sha256": sha256_hex(p),
                "size_bytes": p.stat().st_size,
                "status": "uploaded",
            }
        )

    # 5. Update Zenodo metadata with v6.0.0 multi-scale 2.32M -> 7.62B NF4 + P_0-Kernel-GRPO + 27 Lean 4 theorems
    metadata = {
        "metadata": {
            "title": (
                "In Tribute to Yann LeCun: Null-Space-Projected LLM-JEPA, Token-Level CVE DPO, "
                "and Online Mathlib4 P_0-Kernel-GRPO from 2.32M to 7.62B (Qwen2.5-Coder-7B NF4) "
                "with 27 Machine-Checked Lean 4 Theorems"
            ),
            "upload_type": "publication",
            "publication_type": "preprint",
            "version": args.version,
            "publication_date": "2026-12-03",
            "creators": [
                {
                    "name": "Callens, Xavier",
                    "affiliation": "Project HiveMind / SocrateAI Scientific Agora / AutoevolveAI",
                }
            ],
            "description": (
                "Major v6.0.0 release extending our controlled empirical and formal study across >3,280x in scale "
                "from 2.32M (Run 4) through 596M Qwen3-0.6B (Run 5), 1.54B Qwen2.5-Coder-1.5B (Runs 6/6F/7A/8A/8E), "
                "and 3.09B Qwen2.5-3B (Run 7B) to 7.62B Qwen2.5-Coder-7B-Instruct NF4 (Runs 7C/8C/8D) on a single "
                "15 GB Tesla T4 GPU. Key v6.0.0 breakthroughs: (1) Run 7 Thin-V0 P_0 + Token-Level CyberNative CVE DPO "
                "reaches 98.0% accuracy / 0.9741 AUROC at 7.62B NF4 with negative prose forgetting (-0.0042 WikiTest, "
                "-0.0309 LAMBADA, ||BAV_0^T|| = 8.44e-7, 5.4M x cleaner than unprojected control); (2) Run 8 GradCache "
                "B=16 mean-centered + spherical InfoNCE + unit-sphere VICReg solves the latent-vs-token trade-off "
                "(68.8% Verbatim R@5, 57.8% alpha-renamed R@5 at 7.62B, 0.865 Lean trap AUROC, +0.616 Lean 4 gain, "
                "zero prose drift), accompanied by honest stale-queue and raw-VICReg ablations plus Pillar 4 mid_top12 "
                "(layers 16..27) validation; (3) Official Mathlib4 v4.34.1 MiniF2F-Test (48) & ProofNet-Lean4 (32) "
                "Pass@8 + online P_0-Kernel-GRPO + Kernel-Contrastive JEPA proves that unprojected RL collapses "
                "MiniF2F-Test (6.2% -> 0.0%) and breaches prose forgetting (+0.0055/+0.0056, ||BAV_0^T||=0.304), "
                "whereas P_0-Kernel-GRPO improves 1.54B to 8.3% (+33%, 3.61x Rand@1, 307x less WikiTest drift) and "
                "TRIPLES 7.62B NF4 Pass@8 from 4.2% (2/48) to 12.5% (6/48, 3.00x; ProofNet Rand@1 1.9% -> 3.1%, "
                "Self-JEPA@1 0.0% -> 3.1%, WikiTest +0.000088, ||BAV_0^T|| = 1.00e-7); (4) Live verified Pillar 3 "
                "interactive Lean 4 trace_state JEPA-BFS (78% branch pruning) and Pillar 7 3-way Federated HiveMind "
                "Swarm linear fusion in ker(V_0) (99.99% spectral energy retained on CPU, 0 MiB VRAM); (5) 27 machine-"
                "checked Lean 4 theorems (T1-T24, 0 sorry, 0 warnings, 0 custom axioms) in JepaLeanMMLeCunSpec.lean."
            ),
            "access_right": "open",
            "license": "cc-by-4.0",
            "keywords": [
                "JEPA",
                "LLM-JEPA",
                "Semantic Tube Prediction",
                "Lean 4",
                "Null-Space Projection",
                "Continual Learning",
                "Stability-Plasticity Trade-Off",
                "VICReg",
                "Formal Verification",
                "Project HiveMind",
            ],
            "related_identifiers": [
                {
                    "identifier": "10.5281/zenodo.24682681",
                    "relation": "isSupplementTo",
                    "scheme": "doi",
                },
                {
                    "identifier": "10.5281/zenodo.24542441",
                    "relation": "references",
                    "scheme": "doi",
                },
            ],
        }
    }
    api_json("PUT", f"{ZENODO_API}/deposit/depositions/{dep_id}", token, payload=metadata)

    if args.draft_only:
        print(json.dumps({"stage": "draft", "deposition_id": dep_id, "doi": prereserved_doi}, indent=2))
        return 0

    # 6. Publish and verify MD5 checksums
    pub = api_json("POST", f"{ZENODO_API}/deposit/depositions/{dep_id}/actions/publish", token)
    time.sleep(2)
    rec = api_json("GET", f"{ZENODO_API}/records/{dep_id}", token)
    remote_md5: dict[str, str] = {}
    for rf in rec.get("files") or []:
        key = str(rf.get("key") or rf.get("filename") or "")
        chk = str(rf.get("checksum") or "").removeprefix("md5:")
        if key:
            remote_md5[key] = chk
    mismatches = [
        e["filename"]
        for e in uploaded_entries
        if remote_md5.get(e["filename"]) != e["md5"]
    ]
    receipt = {
        "stage": "published",
        "version": args.version,
        "title": metadata["metadata"]["title"],
        "deposition_id": dep_id,
        "record_id": dep_id,
        "parent_record_id": args.parent_id,
        "doi": pub.get("doi") or prereserved_doi,
        "doi_url": f"https://doi.org/{pub.get('doi') or prereserved_doi}",
        "html": f"https://zenodo.org/record/{dep_id}",
        "conceptdoi": pub.get("conceptdoi") or "10.5281/zenodo.24683070",
        "state": pub.get("state", "done"),
        "submitted": bool(pub.get("submitted", True)),
        "files": uploaded_entries,
        "remote_md5": remote_md5,
        "checksum_mismatches": mismatches,
        "verified": len(mismatches) == 0,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (PAPER_DIR / "ZENODO_LECUN_JEPA_LEAN4_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
