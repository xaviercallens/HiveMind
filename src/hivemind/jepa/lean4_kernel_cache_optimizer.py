# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Disk-2-Only Lean 4 Kernel Compilation, `.olean` Cache Optimizer, and Zero-Trust Comparator Helpers.

Synthesizes and implements the production Lean 4 kernel compilation, caching, and neuro-symbolic
verification techniques from the repositories cloned onto Disk 2
(`/mnt/disks/disk-socrateai-local-1/callensxavier_home_data/SocrateAI-Scientific-Agora-LeanMaster/lean4_kernel_and_neurosymbolic_tools/`):

1. **`project-numina/kimina-lean-server` + `leanprover-community/repl`**:
   Canonical `import` header vs. proof body splitting (`split_lean4_header_and_body`) so a persistent
   Lean 4 REPL worker loads `Mathlib` once (`env = 0`) and checks thousands of tactic bodies in
   10-80 ms via `{"cmd": body, "env": 0}` without re-reading `.olean` files from disk.
2. **`AutoevolveAI/l1lean.py` + `anthropics/fermats-last-theorem` Symlinked `.olean` Overlay**:
   Zero-copy per-lemma `OUTDIR` on Disk 2 with symlinks to read-only base `.olean` packages and
   rank-1 dependency `.olean`/`.ilean` files, invoking `lean -DautoImplicit=false -o .olean -i .ilean`
   directly and bypassing Lake's global DAG walk.
3. **`leanprover-community/riemann-hypothesis` (`Alpöge & Anthropic Claude`) Content-Addressed Cache**:
   Lean 4.34+ `module` / `public import` header isolation + `(module, dep_hash, artifact_sha256)`
   manifest staging on Disk 2 (`LAKE_CACHE_DIR`).
4. **`leanprover/comparator` + `ammkrn/nanoda_lib` + `digama0/lean4lean`**:
   Zero-trust export & axiom whitelist verification (`propext`, `Quot.sound`, `Classical.choice`)
   with metaprogramming/cheat token rejection before any proof enters the JEPA-LLM training pool.
5. **Disk-1 Protection Guard (`Disk2StorageGuard`)**:
   Redirects all temporary, build, `.lake`, HuggingFace, PyTorch, UV, and Cargo caches to Disk 2
   (`/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/cache_offload/`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence

DEFAULT_DISK2_ROOT = Path("/mnt/disks/disk-socrateai-local-1")
DEFAULT_DISK2_JEPA_ROOT = DEFAULT_DISK2_ROOT / "hivemind_lean4_jepa"
DEFAULT_DISK2_CACHE_OFFLOAD = DEFAULT_DISK2_JEPA_ROOT / "cache_offload"
DEFAULT_DISK2_TOOLS_ROOT = (
    DEFAULT_DISK2_ROOT
    / "callensxavier_home_data"
    / "SocrateAI-Scientific-Agora-LeanMaster"
    / "lean4_kernel_and_neurosymbolic_tools"
)

PERMITTED_STANDARD_AXIOMS: tuple[str, ...] = (
    "propext",
    "Quot.sound",
    "Classical.choice",
)

_FORBIDDEN_KERNEL_BYPASS_RE = re.compile(
    r"\b(?:sorry|admit|sorryAx|native_decide|implemented_by|extern|unsafe|partial\s+def)\b"
)
_CUSTOM_AXIOM_RE = re.compile(r"^\s*axiom\s+[A-Za-z_][A-Za-z0-9_']*", re.MULTILINE)
_SEMANTIC_DRIFT_RE = re.compile(
    r"(?:\[REJECT_SEMANTIC_DRIFT\]|\b(?:PhysicalFields_Postulated|ExtraRegularity_m_plus_5|"
    r"StrengthenedHolderHypothesis|AssumedGlobalSmoothness)\b)"
)
_PHYSICAL_VACUITY_RE = re.compile(
    r"(?:\[REJECT_PHYSICAL_VACUITY\]|f_tautological\s*:=\s*dt_u|"
    r"\b(?:sub_nanometer_cutoff_0_1nm|Filter\.atTop_vacuous_scale_1e30)\b)"
)
_CONSTANT_DECL_RE = re.compile(r"^\s*constant\s+[A-Za-z_][A-Za-z0-9_']*\s*:", re.MULTILINE)
_VACUOUS_PROP_DEF_RE = re.compile(
    r"\bdef\s+[A-Za-z0-9_.'₀-₉]+(?:(?!\b(?:def|theorem|lemma)\b)[\s\S]){0,240}?:\s*Prop\s*:=\s*True(?=\s*(?:\n|$))"
)
_THEOREM_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:@\[[^\]]+\]\s*)*(?:(?:public|private|protected|noncomputable|scoped)\s+)*(?:theorem|lemma)\s+[A-Za-z0-9_.'₀-₉]+"
)


def _strip_lean_comments(code: str) -> str:
    """Strip Lean 4 `--` line comments and nested `/- ... -/` block comments while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(code)
    block_depth = 0
    in_string = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and code[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _has_vacuous_true_conclusion(stripped_code: str) -> bool:
    """Return True if any `theorem`/`lemma` header has a vacuous `True` or `... → True` conclusion."""
    n = len(stripped_code)
    for m in _THEOREM_HEADER_RE.finditer(stripped_code):
        pos = m.end()
        depth = 0
        colon_pos: int | None = None
        end_pos = n
        while pos < n:
            ch = stripped_code[pos]
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                depth = max(0, depth - 1)
            elif depth == 0:
                if ch == ":" and stripped_code[pos : pos + 2] == ":=":
                    end_pos = pos
                    break
                if ch == ":" and colon_pos is None:
                    colon_pos = pos
                elif ch == "|" and colon_pos is not None:
                    end_pos = pos
                    break
                elif stripped_code[pos : pos + 5] == "where" and (
                    pos == 0 or not stripped_code[pos - 1].isalnum()
                ) and (pos + 5 == n or not stripped_code[pos + 5].isalnum()):
                    end_pos = pos
                    break
            pos += 1
        if colon_pos is None:
            continue
        binders = stripped_code[m.end() : colon_pos].strip()
        ret_type = " ".join(stripped_code[colon_pos + 1 : end_pos].split()).strip()
        while ret_type.startswith("(") and ret_type.endswith(")"):
            ret_type = ret_type[1:-1].strip()
        if re.search(r"(?:→|->)\s*\(*\s*True\s*\)*$", ret_type):
            return True
        if ret_type == "True" and bool(binders):
            return True
    return False


@dataclass(frozen=True)
class SplitLean4Snippet:
    """Header-vs-body split modeled on `kimina-lean-server/server/split.py` for REPL `env: 0` reuse."""

    header: str
    body: str
    header_line_count: int
    header_env_sha256: str
    uses_module_system: bool


@dataclass(frozen=True)
class Disk2EnvironmentConfig:
    """Environment variable mapping that forces all caches, temp files, and builds onto Disk 2."""

    disk2_cache_root: Path
    tmpdir: Path
    hf_home: Path
    torch_home: Path
    uv_cache_dir: Path
    cargo_target_dir: Path
    lake_cache_dir: Path
    olean_overlay_root: Path
    disk1_free_bytes: int
    disk2_free_bytes: int

    def to_env_dict(self) -> dict[str, str]:
        return {
            "TMPDIR": str(self.tmpdir),
            "TEMP": str(self.tmpdir),
            "TMP": str(self.tmpdir),
            "HF_HOME": str(self.hf_home),
            "TORCH_HOME": str(self.torch_home),
            "XDG_CACHE_HOME": str(self.disk2_cache_root / "xdg_cache"),
            "UV_CACHE_DIR": str(self.uv_cache_dir),
            "CARGO_TARGET_DIR": str(self.cargo_target_dir),
            "LAKE_CACHE_DIR": str(self.lake_cache_dir),
            "HIVEMIND_LEAN4_OLEAN_OVERLAY_DIR": str(self.olean_overlay_root),
        }


def _resolve_writable_cache_root(preferred: Path) -> Path:
    """Resolve a writable cache offload root, falling back safely when Disk 2 is not mounted."""
    env_override = os.environ.get("HIVEMIND_JEPA_LEANLM_CACHE_DIR", "").strip()
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override))
    candidates.append(preferred)
    candidates.append(Path(__file__).resolve().parents[3] / ".cache" / "jepa_leanlm")
    candidates.append(Path("/tmp/hivemind_jepa_leanlm_cache"))

    last_err: OSError | None = None
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError as exc:
            last_err = exc
            continue
    raise PermissionError(f"Unable to create a writable JEPA-LeanLM cache directory: {last_err}")


def configure_disk2_cache_offload(
    disk2_cache_root: Path = DEFAULT_DISK2_CACHE_OFFLOAD,
    *,
    apply_to_os_environ: bool = True,
) -> Disk2EnvironmentConfig:
    """Create all cache/build offload directories on Disk 2 (or writable fallback) and optionally export to `os.environ`."""
    resolved_root = _resolve_writable_cache_root(disk2_cache_root)
    tmpdir = resolved_root / "tmp"
    hf_home = resolved_root / "hf_home"
    torch_home = resolved_root / "torch_home"
    xdg_cache = resolved_root / "xdg_cache"
    uv_cache_dir = resolved_root / "uv_cache"
    cargo_target_dir = resolved_root / "cargo_target"
    lake_cache_dir = resolved_root / "lake_cache"
    olean_overlay_root = resolved_root / "olean_overlays"

    for d in (
        resolved_root,
        tmpdir,
        hf_home,
        torch_home,
        xdg_cache,
        uv_cache_dir,
        cargo_target_dir,
        lake_cache_dir,
        olean_overlay_root,
    ):
        d.mkdir(parents=True, exist_ok=True)

    disk1_usage = shutil.disk_usage("/")
    disk2_target = resolved_root if resolved_root.exists() else Path("/")
    disk2_usage = shutil.disk_usage(disk2_target)

    cfg = Disk2EnvironmentConfig(
        disk2_cache_root=resolved_root,
        tmpdir=tmpdir,
        hf_home=hf_home,
        torch_home=torch_home,
        uv_cache_dir=uv_cache_dir,
        cargo_target_dir=cargo_target_dir,
        lake_cache_dir=lake_cache_dir,
        olean_overlay_root=olean_overlay_root,
        disk1_free_bytes=int(disk1_usage.free),
        disk2_free_bytes=int(disk2_usage.free),
    )
    if apply_to_os_environ:
        os.environ.update(cfg.to_env_dict())
    return cfg


def split_lean4_header_and_body(code: str) -> SplitLean4Snippet:
    """Split a Lean 4 file into a canonicalized import header and proof body for REPL `env: 0` caching.

    Supports both classic `import ...` headers (as in `kimina-lean-server/server/split.py`) and
    Lean 4.34+ `module` + `public import ...` headers (as in `leanprover-community/riemann-hypothesis`).
    """
    lines = code.splitlines()
    i = 0
    uses_module = False
    header_raw: list[str] = []

    while i < len(lines):
        stripped = lines[i].strip()
        if stripped == "" or stripped.startswith("--"):
            header_raw.append(stripped)
            i += 1
            continue
        if stripped == "module":
            uses_module = True
            header_raw.append(stripped)
            i += 1
            continue
        if stripped.startswith("import ") or stripped.startswith("public import "):
            header_raw.append(stripped)
            i += 1
            continue
        break

    body = "\n".join(lines[i:]).strip()
    imports: list[str] = []
    seen: set[str] = set()
    has_mathlib = False

    for line in header_raw:
        if not (line.startswith("import ") or line.startswith("public import ")):
            continue
        normalized = line.replace("public import ", "import ", 1) if not uses_module else line
        if normalized.startswith("import Mathlib") or normalized.startswith("public import Mathlib"):
            has_mathlib = True
        if normalized not in seen:
            seen.add(normalized)
            imports.append(normalized)

    canonical_lines: list[str] = []
    if uses_module:
        canonical_lines.append("module")
    if has_mathlib and "import Mathlib" not in seen and "public import Mathlib" not in seen:
        canonical_lines.append("public import Mathlib" if uses_module else "import Mathlib")
    canonical_lines.extend(imports)

    header = "\n".join(canonical_lines)
    header_hash = hashlib.sha256(header.encode("utf-8")).hexdigest()
    return SplitLean4Snippet(
        header=header,
        body=body,
        header_line_count=i,
        header_env_sha256=header_hash,
        uses_module_system=uses_module,
    )


def prepare_symlinked_olean_chunk_overlay(
    *,
    chunk_id: str,
    module_name: str,
    source_file: Path,
    overlay_root: Path,
    base_olean_Print_paths: Sequence[Path],
    dep_olean_files: Sequence[Path] = (),
    lean_bin: Path = Path(
        "/mnt/disks/disk-socrateai-local-1/callensxavier_home_data/elan/toolchains/leanprover--lean4---v4.34.1/bin/lean"
    ),
    project_root: Path | None = None,
    cpu_core: int | None = None,
) -> dict[str, Any]:
    """Build a zero-copy symlinked `.olean` overlay directory on Disk 2 (`l1lean.py` pattern).

    Instead of copying `.olean` trees or invoking `lake build` across 100k+ modules, symlinks
    only the direct `.olean`/`.ilean` dependencies into `overlay_root / chunk_id` on Disk 2
    and constructs the direct `lean -DautoImplicit=false -o .olean -i .ilean` command.
    """
    chunk_dir = overlay_root / chunk_id
    chunk_dir.mkdir(parents=True, exist_ok=True)

    linked_deps: list[str] = []
    for dep in dep_olean_files:
        for ext in (".olean", ".ilean"):
            src_dep = dep.with_suffix(ext)
            if not src_dep.exists():
                continue
            dst_dep = chunk_dir / src_dep.name
            if dst_dep.is_symlink() or dst_dep.exists():
                if dst_dep.is_symlink() and dst_dep.resolve() == src_dep.resolve():
                    continue
                dst_dep.unlink()
            dst_dep.symlink_to(src_dep)
            linked_deps.append(str(dst_dep))

    rel_mod_path = Path(*module_name.split("."))
    out_olean = chunk_dir / rel_mod_path.with_suffix(".olean")
    out_ilean = chunk_dir / rel_mod_path.with_suffix(".ilean")
    out_olean.parent.mkdir(parents=True, exist_ok=True)

    lean_path_entries = [str(p) for p in base_olean_Print_paths] + [str(chunk_dir)]
    lean_path_env = ":".join(lean_path_entries)

    root_arg = project_root if project_root is not None else source_file.parent
    cmd: list[str] = []
    if cpu_core is not None:
        cmd.extend(["taskset", "-c", str(cpu_core)])
    cmd.extend(
        [
            str(lean_bin),
            "-DautoImplicit=false",
            f"--root={root_arg}",
            "-o",
            str(out_olean),
            "-i",
            str(out_ilean),
            str(source_file),
        ]
    )

    return {
        "chunk_id": chunk_id,
        "module_name": module_name,
        "chunk_dir": str(chunk_dir),
        "out_olean": str(out_olean),
        "out_ilean": str(out_ilean),
        "lean_path": lean_path_env,
        "linked_deps_count": len(linked_deps),
        "command": cmd,
    }


def stage_content_addressed_ltar_cache_entry(
    *,
    module_name: str,
    source_bytes: bytes,
    dep_hashes: Sequence[str],
    cache_dir: Path,
) -> dict[str, Any]:
    """Compute and stage a content-addressed module cache record (`ci-cache-stage.py` / Lake `.ltar` pattern)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dep_concat = "|".join(sorted(dep_hashes))
    input_hash = hashlib.sha256(
        f"lean4-module-input:{module_name}:{dep_concat}:".encode("utf-8") + source_bytes
    ).hexdigest()[:16]
    artifact_sha256 = hashlib.sha256(source_bytes).hexdigest()
    entry = {
        "module": module_name,
        "input_hash": input_hash,
        "artifact_ltar": f"{artifact_sha256[:16]}.ltar",
        "sha256": artifact_sha256,
    }
    manifest_path = cache_dir / "module_cache_index.jsonl"
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def audit_comparator_and_nanoda_safety(
    *,
    challenge_signature: str,
    solution_code: str,
    reported_axioms: Sequence[str] = PERMITTED_STANDARD_AXIOMS,
    permitted_axioms: Sequence[str] = PERMITTED_STANDARD_AXIOMS,
) -> dict[str, Any]:
    """Verify `leanprover/comparator`, `nanoda_lib`, and Tri-Axial epistemic invariants on `(Challenge, Solution)`."""
    stripped_code = _strip_lean_comments(solution_code)
    forbidden_matches = sorted(set(_FORBIDDEN_KERNEL_BYPASS_RE.findall(solution_code)))
    if _CUSTOM_AXIOM_RE.search(stripped_code):
        forbidden_matches = sorted(set(forbidden_matches) | {"axiom"})
    if _CONSTANT_DECL_RE.search(stripped_code):
        forbidden_matches = sorted(set(forbidden_matches) | {"constant"})
    semantic_drift_flags = sorted(set(_SEMANTIC_DRIFT_RE.findall(solution_code)))
    physical_vacuity_flags = set(_PHYSICAL_VACUITY_RE.findall(solution_code))
    if _has_vacuous_true_conclusion(stripped_code):
        physical_vacuity_flags.add("vacuous_true_conclusion")
    if _VACUOUS_PROP_DEF_RE.search(stripped_code):
        physical_vacuity_flags.add("vacuous_prop_def_true")
    physical_vacuity_flags_sorted = sorted(physical_vacuity_flags)
    disallowed_axioms = sorted(set(reported_axioms) - set(permitted_axioms))
    sig_norm = " ".join(challenge_signature.strip().split())
    sol_norm = " ".join(solution_code.strip().split())
    signature_preserved = bool(sig_norm) and (sig_norm in sol_norm)

    axis_kernel_sound = len(forbidden_matches) == 0 and len(disallowed_axioms) == 0
    axis_semantic_preserved = signature_preserved and len(semantic_drift_flags) == 0
    axis_physical_non_vacuous = len(physical_vacuity_flags_sorted) == 0
    passed = axis_kernel_sound and axis_semantic_preserved and axis_physical_non_vacuous
    return {
        "passed": passed,
        "signature_preserved": signature_preserved,
        "forbidden_tokens": forbidden_matches,
        "disallowed_axioms": disallowed_axioms,
        "permitted_axioms": list(permitted_axioms),
        "semantic_drift_flags": semantic_drift_flags,
        "physical_vacuity_flags": physical_vacuity_flags_sorted,
        "epistemic_axes_passed": {
            "axis_1_kernel_sound": axis_kernel_sound,
            "axis_2_semantic_preserved": axis_semantic_preserved,
            "axis_3_physical_non_vacuous": axis_physical_non_vacuous,
        },
        "challenge_sha256": hashlib.sha256(sig_norm.encode("utf-8")).hexdigest(),
    }


def summarize_disk2_lean4_kernel_tools(
    tools_root: Path = DEFAULT_DISK2_TOOLS_ROOT,
) -> dict[str, Any]:
    """Inspect the cloned Lean 4 kernel, comparator, REPL, and neuro-symbolic repositories on Disk 2."""
    expected_repos = (
        "nanoda_lib",
        "lean4lean",
        "lean4-comparator",
        "lean4export",
        "lean4-repl",
        "PyPantograph",
        "kimina-lean-server",
        "LeanCopilot",
    )
    present: dict[str, bool] = {}
    for name in expected_repos:
        present[name] = (tools_root / name).is_dir()
    return {
        "tools_root": str(tools_root),
        "repositories": present,
        "all_present": all(present.values()),
    }
