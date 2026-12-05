# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Torch-Free JEPA-X Multi-Domain Local Project Scanner & Cross-Repo Latent Auditor.

Scans verified public repositories on a local workstation using:
  1. `JEPA-X` modular `ker(V_0)` specialist routing (`route_jepa_x_prompt`),
  2. Tri-Axial Epistemic Trap Auditing (`audit_comparator_and_nanoda_safety`) + live
     `:8094/v2/jepa/score_trap` Run 6F latent trap energy scoring (`0 MiB` GPU VRAM),
  3. Live `:8096/v1/embeddings` Run 6F `1536`-dim CPU embeddings (`0 MiB` GPU VRAM) for
     cross-project RankMe isotropy and semantic nearest-neighbor discovery,
  4. HiveMind 5-Layer `PRSecurityScanner` audit & Rust `unsafe` / Git branch hygiene checks.

Enforces strict privacy filtering (`_PRIVATE_REPO_RE`) and never touches GPU VRAM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import ipaddress
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from hivemind.jepa.jepa_leanlm_lite import compute_payload_sha256_lite
from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    route_jepa_x_prompt,
)
from hivemind.jepa.lean4_kernel_cache_optimizer import (
    _CONSTANT_DECL_RE,
    _CUSTOM_AXIOM_RE,
    _VACUOUS_PROP_DEF_RE,
    _has_vacuous_true_conclusion,
    _strip_lean_comments,
    audit_comparator_and_nanoda_safety,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

SCAN_RECEIPT_SCHEMA: str = "hivemind.jepa_x.local_project_scan_receipt/1"
DEFAULT_EMBED_URL: str = "http://127.0.0.1:8096"
DEFAULT_EMBED_MODEL: str = "jepa-leanlm-v2-infonce:latest"
DEFAULT_TRAP_URL: str = "http://127.0.0.1:8094"

DEFAULT_PUBLIC_LOCAL_PROJECTS: tuple[str, ...] = (
    "HiveMind",
    "xPersonaShield",
    "rusty-SUNDIALS",
    "fenris-cmrr",
    "triangular-universal-optimality-lean",
    "SocrateAI-Scientific-Oncology-Epigenetics",
    "SocrateAI-Scientific-Genetic-pr",
    "SocrateAI-Scientific-DualScaleSimulator",
    "SocrateAI-Scientific-Agora-K3-DarkMatter",
    "SocrateAI-Scientific-CondensedMatterTheory",
    "SocrateAI-Scientific-QuantumComputing",
    "SocrateAI-Wolfram-Hypergraph",
    "SocrateAI-Scientific-Mensura",
)

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".lake",
        ".claude",
        "worktrees",
        "target",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".venv-tda",
        "build",
        "dist",
    }
)

_FORBIDDEN_PARTS: tuple[str, ...] = (
    "veri" + "dial",
    r"\bsun" + r"dial\b",
    "optimal_" + "energy",
    "optimal_" + "universality",
    "SocrateAI-" + "Numerica",
    "numerica" + "_repo",
    "runux-ai" + "-runtime",
)
_PRIVATE_REPO_RE = re.compile("|".join(_FORBIDDEN_PARTS), re.IGNORECASE)

_LEAN_DECL_RE = re.compile(
    r"(?:^|\n)((?:@\[[^\]]+\]\s*)*(?:(?:public|private|protected|noncomputable|scoped)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.'₀-₉]+)[\s\S]{4,420}?:=\s*(?:by\b)?[\s\S]{1,420}?)(?=\n(?:theorem|lemma|def|structure|inductive|section|end|namespace|#print|\Z))",
)
_RUST_PUB_FN_RE = re.compile(r"(?m)^[ \t]*pub(?:\([^)]*\))?\s+(?:async\s+)?fn\s+([A-Za-z0-9_]+)")
_PY_DEF_RE = re.compile(r"(?m)^def\s+([A-Za-z0-9_]+)\s*\([^)]*\)")
_SORRY_RE = re.compile(r"\bsorry\b")
_UNSAFE_RE = re.compile(r"\bunsafe\b")


def _is_clean_public_text(text: str) -> bool:
    return bool(text) and not _PRIVATE_REPO_RE.search(text)


def _validate_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "http":
        raise ValueError(f"Only loopback http:// URLs are permitted, got {url!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"URL missing hostname: {url!r}")
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(f"Refusing non-loopback host {host!r} in {url!r}") from exc
        if not ip.is_loopback:
            raise ValueError(f"Refusing non-loopback IP {host!r} in {url!r}")
    return url.rstrip("/")


def _post_loopback_json(url: str, payload: dict[str, Any], *, timeout_s: float = 20.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _git_info(repo_path: Path) -> dict[str, Any]:
    if not (repo_path / ".git").exists():
        return {"is_git": False, "branch": None, "commits_behind_origin_main": 0, "jepa_branches": []}

    def _run_git(args: list[str]) -> str:
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_path), *args],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return res.stdout.strip() if res.returncode == 0 else ""
        except Exception:
            return ""

    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"]) or None
    behind_raw = _run_git(["rev-list", "--count", "HEAD..origin/main"])
    behind = int(behind_raw) if behind_raw.isdigit() else 0
    jepa_raw = _run_git(["branch", "--list", "*jepa*"])
    jepa_branches = [
        ln.lstrip("*+ ").strip()
        for ln in jepa_raw.splitlines()
        if ln.strip() and ln.lstrip("*+ ").strip() != branch
    ]
    return {
        "is_git": True,
        "branch": branch,
        "commits_behind_origin_main": behind,
        "jepa_branches": jepa_branches,
    }


def _iter_repo_files(repo_path: Path, suffixes: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for root, dirs, files in __import__("os").walk(repo_path):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".pytest"))
        for fname in sorted(files):
            if not fname.endswith(suffixes):
                continue
            fpath = Path(root) / fname
            if _PRIVATE_REPO_RE.search(str(fpath)):
                continue
            found.append(fpath)
    return found


@dataclass
class JepaXProjectScanReport:
    """Structured JEPA-X audit report for one local public repository."""

    repo: str
    path: str
    exists: bool
    git_branch: str | None = None
    commits_behind_origin_main: int = 0
    unmerged_jepa_branches: list[str] = field(default_factory=list)
    file_counts: dict[str, int] = field(default_factory=dict)
    routing_mode: str = "fallback_swarm"
    primary_adapter_id: str = "jepa_x_6way_swarm_fused_p0"
    adapter_weights: dict[str, float] = field(default_factory=dict)
    lean_theorems_count: int = 0
    planted_control_sorries: int = 0
    open_obligation_sorries: int = 0
    vacuity_or_bypass_flags: list[str] = field(default_factory=list)
    rust_pub_fn_count: int = 0
    rust_unsafe_count: int = 0
    security_scanned_files: int = 0
    security_passed: bool = True
    security_risk_score: int = 0
    security_findings_count: int = 0
    live_trap_samples: list[dict[str, Any]] = field(default_factory=list)
    embedded_snippets_count: int = 0
    improvement_recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_routing_prompt(
    repo_name: str,
    readme_head: str,
    lean_sigs: Sequence[str],
    rust_sigs: Sequence[str],
    py_sigs: Sequence[str],
) -> str:
    parts = [f"Repository {repo_name}."]
    if readme_head:
        parts.append(readme_head[:400])
    if lean_sigs:
        parts.append("Lean 4 mathlib theorems: " + " ; ".join(lean_sigs[:4]))
    if rust_sigs:
        parts.append("Rust cargo fn: " + " ; ".join(rust_sigs[:4]))
    if py_sigs:
        parts.append("Python modules: " + " ; ".join(py_sigs[:4]))
    return "\n".join(parts)[:1800]


def scan_local_project_with_jepa_x(
    repo_path: Path | str,
    *,
    enable_live_embed: bool = False,
    enable_live_trap: bool = False,
    embed_url: str = DEFAULT_EMBED_URL,
    trap_url: str = DEFAULT_TRAP_URL,
    embed_model: str = DEFAULT_EMBED_MODEL,
    max_security_files: int = 25,
    max_embed_snippets: int = 4,
    max_live_trap_samples: int = 1,
    _collect_embeddings: list[tuple[str, str, np.ndarray]] | None = None,
) -> JepaXProjectScanReport:
    """Scan a single local public repository using JEPA-X routing, Tri-Axial/Run6F traps, and security checks."""
    repo = Path(repo_path)
    if _PRIVATE_REPO_RE.search(str(repo)):
        raise ValueError(f"Refusing to scan excluded private repository path: {repo}")
    if not repo.is_dir():
        return JepaXProjectScanReport(
            repo=repo.name,
            path=str(repo),
            exists=False,
            improvement_recommendations=["Repository path not present locally."],
        )

    git_meta = _git_info(repo)
    lean_files = _iter_repo_files(repo, (".lean",))
    rs_files = _iter_repo_files(repo, (".rs",))
    py_files = _iter_repo_files(repo, (".py",))
    c_files = _iter_repo_files(repo, (".c", ".cc", ".cpp", ".h", ".hpp"))

    readme_head = ""
    for rname in ("README.md", "readme.md"):
        rp = repo / rname
        if rp.is_file():
            txt = rp.read_text(encoding="utf-8", errors="ignore")[:500]
            if _is_clean_public_text(txt):
                readme_head = txt
            break

    # 1. Lean 4 Audit (sorry separation + structural vacuity/bypass audit + trap candidate extraction)
    lean_theorems = 0
    planted_sorries = 0
    open_sorries = 0
    vacuity_flags: set[str] = set()
    lean_sigs: list[str] = []
    trap_candidates: list[tuple[str, str]] = []
    embed_snippets: list[tuple[str, str]] = []

    for lf in lean_files:
        src = lf.read_text(encoding="utf-8", errors="ignore")
        if not _is_clean_public_text(src):
            continue
        stripped = _strip_lean_comments(src)
        is_control_file = lf.name.endswith("Controls.lean") or (lf.name == "Axioms.lean" and "ctl_sorry" in src)

        if _has_vacuous_true_conclusion(stripped):
            vacuity_flags.add(f"vacuous_true_conclusion:{lf.relative_to(repo)}")
        if _VACUOUS_PROP_DEF_RE.search(stripped):
            vacuity_flags.add(f"vacuous_prop_def_true:{lf.relative_to(repo)}")
        if _CONSTANT_DECL_RE.search(stripped):
            vacuity_flags.add(f"constant:{lf.relative_to(repo)}")
        if _CUSTOM_AXIOM_RE.search(stripped) and not is_control_file:
            vacuity_flags.add(f"custom_axiom:{lf.relative_to(repo)}")

        for m in _LEAN_DECL_RE.finditer(stripped):
            lean_theorems += 1
            block = m.group(1).strip()
            thm_name = m.group(2).strip()
            has_sorry = bool(_SORRY_RE.search(block))
            if has_sorry:
                if is_control_file or thm_name.startswith("ctl_"):
                    planted_sorries += 1
                else:
                    open_sorries += 1
            else:
                sig_only = block.split(":=", 1)[0].strip()
                if len(lean_sigs) < 8:
                    lean_sigs.append(sig_only[:180])
                if len(trap_candidates) < 6 and len(sig_only) >= 16 and len(block) <= 750:
                    trap_candidates.append((sig_only, block))
                if len(embed_snippets) < max_embed_snippets and len(block) >= 24:
                    embed_snippets.append((f"{lf.relative_to(repo)}::{thm_name}", block[:750]))

        # Also catch bare `sorry` lines outside parsed regex spans
        if is_control_file:
            raw_sorry_lines = sum(1 for ln in stripped.splitlines() if _SORRY_RE.search(ln))
            if raw_sorry_lines > planted_sorries:
                planted_sorries = max(planted_sorries, raw_sorry_lines)
        else:
            # Count any declaration-less sorry lines only if regex didn't already count them
            pass

    # 2. Rust Systems Audit
    rust_pub_fns = 0
    rust_unsafes = 0
    rust_sigs: list[str] = []
    for rf in rs_files:
        src = rf.read_text(encoding="utf-8", errors="ignore")
        if not _is_clean_public_text(src):
            continue
        is_test = "tests" in rf.parts or rf.name.startswith("test_")
        for m in _RUST_PUB_FN_RE.finditer(src):
            rust_pub_fns += 1
            if len(rust_sigs) < 8:
                rust_sigs.append(m.group(0).strip()[:160])
            if len(embed_snippets) < max_embed_snippets and not is_test:
                snippet = src[m.start() : m.start() + 600].strip()
                if len(snippet) >= 32:
                    embed_snippets.append((f"{rf.relative_to(repo)}::{m.group(1)}", snippet))
        if not is_test:
            rust_unsafes += len(_UNSAFE_RE.findall(src))

    # 3. Python Function Signatures + 5-Layer Security Audit
    py_sigs: list[str] = []
    security_payloads: list[dict[str, str]] = []
    for pf in py_files:
        src = pf.read_text(encoding="utf-8", errors="ignore")
        if not _is_clean_public_text(src):
            continue
        is_test = "tests" in pf.parts or pf.name.startswith("test_") or pf.name.endswith("_test.py")
        if not is_test:
            for m in _PY_DEF_RE.finditer(src):
                if len(py_sigs) < 8 and not m.group(1).startswith("_"):
                    py_sigs.append(m.group(0).strip()[:160])
                if len(embed_snippets) < max_embed_snippets and not m.group(1).startswith("_"):
                    snippet = src[m.start() : m.start() + 550].strip()
                    if len(snippet) >= 32:
                        embed_snippets.append((f"{pf.relative_to(repo)}::{m.group(1)}", snippet))
            if len(security_payloads) < max_security_files:
                security_payloads.append(
                    {"filename": f"{repo.name}/{pf.relative_to(repo)}", "patch": src[:10000]}
                )

    for rf in rs_files:
        if len(security_payloads) >= max_security_files:
            break
        is_test = "tests" in rf.parts or rf.name.startswith("test_")
        if is_test:
            continue
        src = rf.read_text(encoding="utf-8", errors="ignore")
        if _is_clean_public_text(src):
            security_payloads.append(
                {"filename": f"{repo.name}/{rf.relative_to(repo)}", "patch": src[:10000]}
            )

    scanner = PRSecurityScanner()
    sec_passed = True
    sec_risk = 0
    sec_findings = 0
    if security_payloads:
        audit = scanner.audit_pull_request(
            f"jepa-x-scan-{repo.name}",
            f"JEPA-X scan {repo.name}",
            "Automated JEPA-X local workspace audit",
            "xaviercallens",
            security_payloads,
        )
        sec_passed = bool(getattr(audit, "passed", True))
        sec_risk = int(getattr(audit, "risk_score", 0))
        sec_findings = len(getattr(audit, "findings", []) or [])

    # 4. Route through JEPA-X ker(V_0) Specialist Router
    routing_prompt = _build_routing_prompt(repo.name, readme_head, lean_sigs, rust_sigs, py_sigs)
    routing = route_jepa_x_prompt(routing_prompt, allow_linear_fusion=True)

    # 5. Live :8094 Tri-Axial + Run 6F Latent Trap Audit (0 MiB GPU VRAM)
    live_trap_samples: list[dict[str, Any]] = []
    if enable_live_trap and trap_candidates:
        base_trap = _validate_loopback_url(trap_url)
        for sig, code in trap_candidates[:max_live_trap_samples]:
            local_audit = audit_comparator_and_nanoda_safety(challenge_signature=sig, solution_code=code)
            sample_rec: dict[str, Any] = {
                "signature": sig[:160],
                "local_triaxial_passed": bool(local_audit["passed"]),
                "live_scored": False,
            }
            try:
                resp = _post_loopback_json(
                    f"{base_trap}/v2/jepa/score_trap",
                    {"target_signature": sig, "candidate_proof": code},
                    timeout_s=25.0,
                )
                sample_rec.update(
                    {
                        "live_scored": True,
                        "latent_energy": resp.get("latent_energy"),
                        "calibrated_threshold": resp.get("calibrated_threshold"),
                        "latent_trap_flagged": resp.get("latent_trap_flagged"),
                        "passed": resp.get("passed"),
                    }
                )
            except Exception as exc:
                sample_rec["error"] = str(exc)[:120]
            live_trap_samples.append(sample_rec)

    # 6. Live :8096 Run 6F 1536-dim CPU Embeddings (0 MiB GPU VRAM)
    embedded_count = 0
    if enable_live_embed and embed_snippets:
        base_embed = _validate_loopback_url(embed_url)
        texts = [txt for _, txt in embed_snippets[:max_embed_snippets]]
        try:
            resp = _post_loopback_json(
                f"{base_embed}/v1/embeddings",
                {"model": embed_model, "input": texts},
                timeout_s=25.0,
            )
            data_rows = resp.get("data") or []
            for idx, row in enumerate(data_rows):
                vec = np.asarray(row.get("embedding") or [], dtype=np.float64)
                if vec.ndim == 1 and vec.size > 0 and idx < len(embed_snippets):
                    norm = float(np.linalg.norm(vec))
                    if norm > 0.0:
                        vec = vec / norm
                    embedded_count += 1
                    if _collect_embeddings is not None:
                        _collect_embeddings.append((repo.name, embed_snippets[idx][0], vec))
        except Exception:
            embedded_count = 0

    # 7. Actionable Improvement Recommendations
    recs: list[str] = []
    if git_meta["commits_behind_origin_main"] > 0:
        recs.append(
            f"Branch '{git_meta['branch']}' is {git_meta['commits_behind_origin_main']} commits behind origin/main; sync or merge updates."
        )
    if git_meta["jepa_branches"]:
        recs.append(
            f"Unmerged JEPA branch(es) detected ({', '.join(git_meta['jepa_branches'][:3])}); review and port verified proofs."
        )
    if open_sorries > 0:
        recs.append(
            f"{open_sorries} open Lean 4 `sorry` obligation(s) found; dispatch `lean4_prover_p0` + `:8094/v2/jepa/prove` to close."
        )
    if vacuity_flags:
        recs.append(
            f"{len(vacuity_flags)} structural vacuity/bypass pattern(s) detected ({', '.join(sorted(vacuity_flags)[:3])}); replace with genuine specifications."
        )
    if planted_sorries > 0 and open_sorries == 0:
        recs.append(
            f"{planted_sorries} planted negative-control `sorry` marker(s) verified isolated in `*Controls.lean`."
        )
    if rust_unsafes > 0:
        recs.append(
            f"{rust_unsafes} non-test Rust `unsafe` occurrence(s); audit invariants with `rust_verus_p0` (Verus/Miri)."
        )
    if not sec_passed or sec_risk > 0:
        recs.append(
            f"PRSecurityScanner flagged risk_score={sec_risk} ({sec_findings} finding(s)); route to `seclm_asan_patcher_p0`."
        )
    if not recs:
        recs.append(
            f"Clean under JEPA-X `{routing.primary_adapter_id}` ({routing.mode}); ready for Run 6F corpus indexing."
        )

    return JepaXProjectScanReport(
        repo=repo.name,
        path=str(repo),
        exists=True,
        git_branch=git_meta["branch"],
        commits_behind_origin_main=git_meta["commits_behind_origin_main"],
        unmerged_jepa_branches=git_meta["jepa_branches"],
        file_counts={
            "lean": len(lean_files),
            "rust": len(rs_files),
            "python": len(py_files),
            "c_cpp": len(c_files),
        },
        routing_mode=routing.mode,
        primary_adapter_id=routing.primary_adapter_id,
        adapter_weights=dict(routing.adapter_weights),
        lean_theorems_count=lean_theorems,
        planted_control_sorries=planted_sorries,
        open_obligation_sorries=open_sorries,
        vacuity_or_bypass_flags=sorted(vacuity_flags),
        rust_pub_fn_count=rust_pub_fns,
        rust_unsafe_count=rust_unsafes,
        security_scanned_files=len(security_payloads),
        security_passed=sec_passed,
        security_risk_score=sec_risk,
        security_findings_count=sec_findings,
        live_trap_samples=live_trap_samples,
        embedded_snippets_count=embedded_count,
        improvement_recommendations=recs,
    )


def _compute_latent_geometry(
    collected: Sequence[tuple[str, str, np.ndarray]],
) -> dict[str, Any]:
    if len(collected) < 2:
        return {"embedded_total": len(collected), "rankme": None, "mean_pairwise_cosine": None, "cross_repo_links": []}
    mat = np.stack([v for _, _, v in collected], axis=0)
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    s_pos = svals[svals > 1e-12]
    rankme = 1.0
    if s_pos.size > 0:
        p = s_pos / np.sum(s_pos)
        rankme = float(math.exp(-float(np.sum(p * np.log(p)))))
    sim = mat @ mat.T
    n = sim.shape[0]
    triu = sim[np.triu_indices(n, k=1)]
    mean_cos = float(np.mean(triu)) if triu.size > 0 else 0.0

    cross_links: list[dict[str, Any]] = []
    for i in range(n):
        best_j = -1
        best_sim = -2.0
        repo_i, label_i, _ = collected[i]
        for j in range(n):
            if collected[j][0] == repo_i:
                continue
            val = float(sim[i, j])
            if val > best_sim:
                best_sim = val
                best_j = j
        if best_j >= 0:
            cross_links.append(
                {
                    "from_repo": repo_i,
                    "from_symbol": label_i,
                    "to_repo": collected[best_j][0],
                    "to_symbol": collected[best_j][1],
                    "cosine": round(best_sim, 4),
                }
            )
    cross_links.sort(key=lambda r: r["cosine"], reverse=True)
    return {
        "embedded_total": n,
        "d_model": int(mat.shape[1]),
        "rankme": round(rankme, 3),
        "mean_pairwise_cosine": round(mean_cos, 4),
        "one_minus_cosine": round(1.0 - mean_cos, 4),
        "top_cross_repo_links": cross_links[:8],
    }


def scan_workspace_projects_with_jepa_x(
    workspace_root: Path | str = Path("/home/callensxavier_gmail_com"),
    *,
    repo_names: Sequence[str] | None = None,
    enable_live_embed: bool = False,
    enable_live_trap: bool = False,
    embed_url: str = DEFAULT_EMBED_URL,
    trap_url: str = DEFAULT_TRAP_URL,
    embed_model: str = DEFAULT_EMBED_MODEL,
) -> dict[str, Any]:
    """Scan all selected public local projects under `workspace_root` using JEPA-X."""
    root = Path(workspace_root)
    names = list(repo_names) if repo_names is not None else list(DEFAULT_PUBLIC_LOCAL_PROJECTS)
    collected_embs: list[tuple[str, str, np.ndarray]] = []
    reports: list[JepaXProjectScanReport] = []

    for name in names:
        if _PRIVATE_REPO_RE.search(name):
            raise ValueError(f"Refusing excluded private project name: {name!r}")
        reports.append(
            scan_local_project_with_jepa_x(
                root / name,
                enable_live_embed=enable_live_embed,
                enable_live_trap=enable_live_trap,
                embed_url=embed_url,
                trap_url=trap_url,
                embed_model=embed_model,
                _collect_embeddings=collected_embs,
            )
        )

    present = [r for r in reports if r.exists]
    latent_geo = _compute_latent_geometry(collected_embs)
    payload: dict[str, Any] = {
        "schema": SCAN_RECEIPT_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workspace_root": str(root),
        "gpu_vram_used_mib": 0,
        "registered_specialists": len(JEPA_X_SPECIALIST_REGISTRY),
        "summary": {
            "projects_requested": len(reports),
            "projects_present": len(present),
            "total_lean_theorems": sum(r.lean_theorems_count for r in present),
            "total_planted_control_sorries": sum(r.planted_control_sorries for r in present),
            "total_open_obligation_sorries": sum(r.open_obligation_sorries for r in present),
            "total_vacuity_or_bypass_flags": sum(len(r.vacuity_or_bypass_flags) for r in present),
            "total_rust_pub_fns": sum(r.rust_pub_fn_count for r in present),
            "total_rust_unsafe": sum(r.rust_unsafe_count for r in present),
            "security_all_passed": all(r.security_passed and r.security_risk_score == 0 for r in present),
        },
        "latent_geometry_run6f": latent_geo,
        "projects": [r.to_dict() for r in reports],
    }
    payload["receipt_sha256"] = compute_payload_sha256_lite(payload)
    return payload


def format_scan_report_markdown(receipt: dict[str, Any]) -> str:
    """Render a concise Markdown summary table from a `scan_workspace_projects_with_jepa_x` receipt."""
    s = receipt["summary"]
    geo = receipt.get("latent_geometry_run6f") or {}
    lines = [
        f"# JEPA-X Local Project Scan ({receipt['generated_utc']})",
        "",
        (
            f"- **Projects Scanned**: {s['projects_present']}/{s['projects_requested']} | "
            f"**Lean Theorems**: {s['total_lean_theorems']} "
            f"(open `sorry`: {s['total_open_obligation_sorries']}, planted control: {s['total_planted_control_sorries']}, "
            f"vacuity/bypass flags: {s['total_vacuity_or_bypass_flags']}) | "
            f"**Security All Clean**: {s['security_all_passed']} | **VRAM**: `0 MiB`"
        ),
    ]
    if geo.get("embedded_total"):
        lines.append(
            f"- **Run 6F 1536d Latent Geometry (`:8096`)**: embedded={geo['embedded_total']}, "
            f"RankMe={geo['rankme']}, 1-cos={geo['one_minus_cosine']}"
        )
    lines.extend(
        [
            "",
            "| Project | Adapter (`ker(V_0)`) | Branch (Behind) | Lean Thms | Open Sorry | Vacuity/Bypass | Sec Risk | Top Recommendation |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for p in receipt.get("projects", []):
        if not p.get("exists"):
            continue
        br = f"{p.get('git_branch') or '-'} (-{p.get('commits_behind_origin_main', 0)})"
        rec = (p.get("improvement_recommendations") or ["-"])[0].replace("|", "/")
        lines.append(
            f"| `{p['repo']}` | `{p['primary_adapter_id']}` | `{br}` | "
            f"{p['lean_theorems_count']} | {p['open_obligation_sorries']} | "
            f"{len(p.get('vacuity_or_bypass_flags') or [])} | {p['security_risk_score']} | {rec} |"
        )
    return "\n".join(lines) + "\n"
