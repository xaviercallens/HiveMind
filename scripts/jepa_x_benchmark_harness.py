#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-Only JEPA-X Step-by-Step Benchmark Inventory & Oracle Readiness Harness.

Inventories local public SocrateAI / HiveMind scientific projects, Hugging Face
dataset bindings, and deterministic verification toolchains for all 6 phases of
the JEPA-X Master Expansion Program:
  Phase 0: JEPA-LeanLM v4 (Lean 4 v4.34.1 + Mathlib4 + MiniF2F/ProofNet + DualScale/K3)
  Phase 1: JEPA-SecLM (CyberNative CVE DPO 98% + Fuzzer/ASan/Semgrep + xPersonaShield)
  Phase 2: JEPA-RustLM / Verus (rustc/Verus/Z3/cargo + rusty-SUNDIALS + Fenris-CMRR)
  Phase 3: JEPA-BioLM (ProteinGym/ClinVar/Genomic_Benchmarks + ESMFold/GUDHI + SocrateAI-Scientific-Genetic)
  Phase 4: JEPA-PhysLM (rusty-SUNDIALS CVODE/IDA/ARKODE + SymPy Conservation + DualScale/K3/TheWell)
  Phase 5: JEPA-QuantumLM (Qiskit/PennyLane/Stim + Cohn-Kumar Triangular Optimality + Yukawa/GPE)

Runs strictly on CPU (0 MiB GPU VRAM), never modifies /opt/hivemind/t4/, and enforces
strict zero-private-token hygiene.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_MASTER_PROGRAM_SPEC.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_BENCHMARK_INVENTORY_RECEIPT.json"

# Public scientific extensions counted per local repository to measure benchmark corpus size
BENCHMARK_EXTENSIONS = {
    "lean": (".lean",),
    "rust": (".rs",),
    "python": (".py",),
    "c_cpp": (".c", ".cc", ".cpp", ".h", ".hpp"),
    "qasm": (".qasm",),
    "data_json": (".json", ".jsonl", ".csv", ".tsv"),
}

PYTHON_ORACLE_MODULES = (
    "datasets",
    "huggingface_hub",
    "torch",
    "transformers",
    "sympy",
    "scipy",
    "numpy",
    "gudhi",
    "Bio",
    "qiskit",
    "pennylane",
    "stim",
    "qutip",
    "semgrep",
)

CLI_TOOLCHAINS = (
    "lean",
    "lake",
    "rustc",
    "cargo",
    "verus",
    "kani",
    "gcc",
    "clang",
    "semgrep",
    "ollama",
    "pytest",
)


def _check_cli_toolchains() -> dict[str, str | None]:
    verus_bin = Path(
        os.environ.get(
            "VERUS_BIN",
            "/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/verus-x86-linux/verus",
        )
    )
    extra_paths = [
        str(Path.home() / ".elan" / "bin"),
        str(Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.34.1" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
        "/mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin",
        str(verus_bin.parent),
    ]
    search_path = os.pathsep.join(extra_paths + [os.environ.get("PATH", "")])
    found: dict[str, str | None] = {}
    for tool in CLI_TOOLCHAINS:
        found[tool] = shutil.which(tool, path=search_path)
    return found


def _check_python_modules() -> dict[str, bool]:
    mod_map = {mod: importlib.util.find_spec(mod) is not None for mod in PYTHON_ORACLE_MODULES}
    missing = [m for m, ok in mod_map.items() if not ok]
    sci_py = Path(
        os.environ.get(
            "JEPA_X_SCI_PYTHON",
            "/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/jepa_x_sci_venv/bin/python",
        )
    )
    if missing and sci_py.is_file():
        try:
            probe_code = (
                "import importlib.util, json, sys; "
                "mods = sys.argv[1:]; "
                "print(json.dumps({m: importlib.util.find_spec(m) is not None for m in mods}))"
            )
            raw = subprocess.check_output(
                [str(sci_py), "-I", "-c", probe_code, *missing],
                text=True,
                timeout=8,
            )
            sci_found = json.loads(raw)
            for m, ok in sci_found.items():
                if ok:
                    mod_map[m] = True
        except Exception:
            pass
    return mod_map


def _count_repo_assets(repo_path: Path) -> dict[str, Any]:
    if not repo_path.exists():
        return {"exists": False, "file_counts": {}, "total_benchmark_files": 0}
    counts = {k: 0 for k in BENCHMARK_EXTENSIONS}
    skip_dirs = {".git", "target", ".lake", "node_modules", "__pycache__", ".venv", ".venv-tda", "build"}
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".pytest")]
        for fname in files:
            low = fname.lower()
            for cat, exts in BENCHMARK_EXTENSIONS.items():
                if low.endswith(exts):
                    counts[cat] += 1
                    break
    return {
        "exists": True,
        "file_counts": counts,
        "total_benchmark_files": sum(counts.values()),
    }


def _check_vram_free_mib() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        return int(first)
    except Exception:
        return None


def _phase_readiness(
    phase: dict[str, Any],
    cli_map: dict[str, str | None],
    py_map: dict[str, bool],
) -> dict[str, Any]:
    local_audit = []
    present_count = 0
    total_files = 0
    for proj in phase["local_projects"]:
        p_path = Path(proj["path"])
        stats = _count_repo_assets(p_path)
        if stats["exists"]:
            present_count += 1
            total_files += stats["total_benchmark_files"]
        local_audit.append(
            {
                "repo": proj["repo"],
                "path": proj["path"],
                "exists": stats["exists"],
                "file_counts": stats["file_counts"],
                "total_benchmark_files": stats["total_benchmark_files"],
                "key_assets": proj["assets"],
            }
        )

    pid = phase["id"]
    if pid == "phase0_jepa_leanlm_v4":
        required_tools = ["lean", "lake", "pytest"]
        optional_py = ["datasets", "torch", "transformers"]
    elif pid == "phase1_jepa_seclm":
        required_tools = ["gcc", "pytest"]
        optional_py = ["datasets", "semgrep"]
    elif pid == "phase2_jepa_rustlm_verus":
        required_tools = ["rustc", "cargo"]
        optional_py = ["datasets"]
    elif pid == "phase3_jepa_biolm":
        required_tools = ["cargo", "lean"]
        optional_py = ["datasets", "numpy", "scipy", "gudhi", "Bio"]
    elif pid == "phase4_jepa_physlm_sundials":
        required_tools = ["cargo", "rustc"]
        optional_py = ["datasets", "sympy", "scipy", "numpy"]
    else:  # phase5_jepa_quantumlm
        required_tools = ["cargo", "lean"]
        optional_py = ["datasets", "numpy", "scipy", "qiskit", "pennylane", "stim", "qutip"]

    missing_cli = [t for t in required_tools if not cli_map.get(t)]
    installed_py = [m for m in optional_py if py_map.get(m)]
    missing_py = [m for m in optional_py if not py_map.get(m)]

    return {
        "phase_id": pid,
        "order": phase["order"],
        "name": phase["name"],
        "adapter_tag": phase["adapter_tag"],
        "local_projects_present": present_count,
        "local_projects_total": len(phase["local_projects"]),
        "local_benchmark_files_total": total_files,
        "local_projects": local_audit,
        "public_datasets_count": len(phase["public_datasets"]),
        "public_datasets": [d["id"] for d in phase["public_datasets"]],
        "missing_required_cli": missing_cli,
        "installed_oracle_python_modules": installed_py,
        "missing_optional_python_modules": missing_py,
        "oracle_toolchain_ready": len(missing_cli) == 0 and present_count > 0,
    }


def build_inventory(spec_path: Path = DEFAULT_SPEC_PATH) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cli_map = _check_cli_toolchains()
    py_map = _check_python_modules()
    free_vram = _check_vram_free_mib()
    min_floor = int(spec["architectural_invariants"]["hardware_and_cost_guards"]["min_free_vram_mib"])

    phase_reports = [_phase_readiness(p, cli_map, py_map) for p in spec["phases"]]
    payload: dict[str, Any] = {
        "schema": "hivemind.jepa_x.benchmark_inventory_receipt/1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "program_id": spec["program_id"],
        "spec_path": str(spec_path),
        "hardware_snapshot": {
            "free_vram_mib": free_vram,
            "min_free_vram_mib": min_floor,
            "vram_floor_ok": (free_vram is None) or (free_vram >= min_floor),
            "cpu_only_harness_vram_mib": 0,
        },
        "cli_toolchains": {k: (v is not None) for k, v in cli_map.items()},
        "python_oracle_modules": py_map,
        "phases": phase_reports,
        "summary": {
            "phases_total": len(phase_reports),
            "phases_toolchain_ready": sum(1 for r in phase_reports if r["oracle_toolchain_ready"]),
            "total_local_projects_present": sum(r["local_projects_present"] for r in phase_reports),
            "total_local_benchmark_files": sum(r["local_benchmark_files_total"] for r in phase_reports),
            "total_public_datasets": sum(r["public_datasets_count"] for r in phase_reports),
        },
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JEPA-X Step-by-Step Benchmark & Oracle Readiness Harness")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    receipt = build_inventory(args.spec)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    s = receipt["summary"]
    print(
        f"JEPA-X Inventory: {s['phases_toolchain_ready']}/{s['phases_total']} phases toolchain-ready | "
        f"{s['total_local_projects_present']} local project bindings | "
        f"{s['total_local_benchmark_files']} benchmark files | "
        f"{s['total_public_datasets']} HF/public datasets | sha256={receipt['receipt_sha256'][:16]}"
    )
    for r in receipt["phases"]:
        print(
            f"  [Phase {r['order']}] {r['phase_id']:28s} | local={r['local_projects_present']}/{r['local_projects_total']} "
            f"({r['local_benchmark_files_total']:5d} files) | HF/pub={r['public_datasets_count']} | "
            f"ready={r['oracle_toolchain_ready']} | missing_cli={r['missing_required_cli']} | "
            f"missing_opt_py={r['missing_optional_python_modules']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
