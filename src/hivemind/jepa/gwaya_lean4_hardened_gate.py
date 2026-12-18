# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Portions adapted from GWAYA-GwenLayaOpenModel `gwaya/lean_gate.py` (v3.9-v3.10, MIT License,
# Copyright (c) 2026 Xavier Callens), extended for Lean 4.33+ Kernel.Environment replay & axiom audit.
"""Hardened GWAYA v3.9/v3.10 Lean 4 verification gate for HiveMind & JEPA-X^2.

Eliminates false-positive Lean 4 proof acceptances via a 4-stage fail-closed pipeline:
1. Comment/string-aware lexical pre-filter rejecting `sorry`, `admit`, `native_decide`,
   custom `axiom`/`opaque`/`unsafe`, metaprogramming escapes (`macro`/`elab`/`syntax`/`run_cmd`),
   `IO.*`, and checking-weakening `set_option` directives.
2. Whitespace-insensitive target theorem preservation check on comment/string-stripped source.
3. Isolated `.olean` elaboration of both the reference formal statement (`Ref.olean`) and the
   candidate proof (`Cand.olean`) with per-process CPU/memory caps.
4. Separate trusted Lean 4 checker process (`Lean.Replay` + kernel-level transitive axiom walk
   on `Kernel.Environment`) authenticated with a cryptographic per-run nonce that verifies:
   - target is a `.thmInfo` (theorem), not a definition/axiom/opaque;
   - universe level parameters match;
   - theorem type matches the reference statement (`exact` or kernel `isDefEq`);
   - transitive axioms are a subset of `{propext, Classical.choice, Quot.sound}`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
import re
import resource
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Sequence

GWAYA_LEAN4_GATE_SCHEMA: str = "hivemind.jepa.gwaya_lean4_hardened_gate/1"
STANDARD_LEAN4_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})

_MAX_OLEAN_BYTES: int = 256 * 1024 * 1024
_REF_OLEAN_CACHE: dict[str, bytes] = {}
_REF_OLEAN_LOCK = threading.Lock()

_CHAR_LIT_RE = re.compile(r"'(?:\\(?:[nrt'\"\\]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})|[^'\\\n])'")
_RAW_STR_RE = re.compile(r'r(#*)"')

_LEFT_BOUNDARY = r"(?<![\w.'!?])"
_RIGHT_BOUNDARY = r"(?![\w'!?])"

_BANNED_WORDS: tuple[str, ...] = (
    "sorry", "admit", "native_decide", "axiom", "opaque", "unsafe", "implemented_by", "extern",
    "prelude", "variable", "variables", "universe", "notation", "notation3", "binder_predicate",
    "infix", "infixl", "infixr", "prefix", "postfix", "macro", "macro_rules", "syntax", "elab",
    "elab_rules", "declare_syntax_cat", "run_cmd", "run_elab", "run_meta", "run_tac", "by_elab",
    "initialize", "builtin_initialize", "namespace", "section", "export", "local", "scoped",
    "attribute", "instance", "deriving", "simproc", "dsimproc", "renaming", "hiding",
)
_BANNED_WORDS_RE = re.compile(
    _LEFT_BOUNDARY + r"(" + "|".join(sorted(_BANNED_WORDS, key=len, reverse=True)) + r")" + _RIGHT_BOUNDARY
)
_QUALIFIED_BANNED_RE = re.compile(
    r"(?<![\w'!?])(?:[\w']+\.)*(ofReduceBool|ofReduceNat|reduceBool|reduceNat|sorryAx|native_decide|implemented_by)"
    + _RIGHT_BOUNDARY
)
_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hash_command", re.compile(r"(?<![\w.])#(?!check\b|print\b|synth\b)[A-Za-z_]\w*")),
    ("unsafe_ident", re.compile(_LEFT_BOUNDARY + r"(?:[\w.]*\.)?unsafe\w+")),
    ("register_command", re.compile(_LEFT_BOUNDARY + r"register_\w+")),
    ("lean_meta", re.compile(_LEFT_BOUNDARY + r"(?:open\s+Lean\b|Lean\.(?:Elab|Meta|Parser|Environment|Kernel|Compiler|IR|Core)\b)")),
    ("io", re.compile(_LEFT_BOUNDARY + r"(?:IO|EIO|BaseIO)\.")),
    ("open_in", re.compile(_LEFT_BOUNDARY + r"open[ \t]+(?:[^\s]+[ \t]+)+in" + _RIGHT_BOUNDARY)),
    ("syntax_quotation", re.compile(r"`\(")),
)
_SET_OPTION_RE = re.compile(_LEFT_BOUNDARY + r"set_option\s+([\w.]+)")
_SAFE_OPTIONS_RE = re.compile(
    r"^(?:maxHeartbeats|maxRecDepth|synthInstance\.maxHeartbeats|synthInstance\.maxSize|"
    r"linter\.[\w.]+|pp\.[\w.]+|trace\.[\w.]+)$"
)
_TARGET_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:protected|noncomputable|nonrec)\s+)*(?:theorem|lemma)\s+"
    r"([^\s(:{\[«]+)(?=[\s(:{\[])"
)
_IMPORT_RE = re.compile(r"(?<![\w.])import\s+([^\s]+)")

_TRUSTED_KEYS: frozenset[str] = frozenset({"error", "kind", "levels", "match", "axioms", "done"})
_CANDIDATE_ERRORS: dict[str, str] = {
    "target_missing": "target_theorem_missing",
    "replay": "kernel_replay_failed",
    "target_not_replayed": "kernel_replay_failed",
}
_ENV_ERROR_MARKERS: tuple[str, ...] = (
    "unknown package",
    "unknown module prefix",
    "object file",
    "no such file or directory",
)

# Fixed trusted Lean 4.33+ checker script; receives untrusted artifacts strictly as CLI arguments.
TRUSTED_LEAN4_CHECKER_SRC: str = r"""import Lean
import Lean.Replay
open Lean

partial def collectKernelAxioms (kenv : Kernel.Environment) (root : Name) : Array Name :=
  let rec go (todo : List Name) (visited : NameSet) (acc : Array Name) : Array Name :=
    match todo with
    | [] => acc
    | n :: rest =>
      if visited.contains n then go rest visited acc
      else
        let visited := visited.insert n
        match kenv.find? n with
        | none => go rest visited acc
        | some (.axiomInfo info) =>
          go (info.type.getUsedConstants.toList ++ rest) visited (acc.push n)
        | some ci =>
          let deps := ci.getUsedConstantsAsSet.toList
          go (deps ++ rest) visited acc
  go [root] {} #[]

def main (args : List String) : IO UInt32 := do
  let [nonce, target, candPath, refPath] := args | return 2
  let out (k v : String) : IO Unit := IO.println s!"GWAYA-{nonce} {k} {v}"
  let tgt := target.toName
  let some bin := (← IO.appPath).parent | out "error" "no_sysroot"; return 1
  initSearchPath (bin.parent.getD bin)
  let (refMod, _) ← readModuleData refPath
  let (candMod, _) ← readModuleData candPath
  let some refCi := refMod.constants.find? (·.name == tgt) | out "error" "ref_missing"; return 1
  unless candMod.constNames.contains tgt do
    out "error" "target_missing"; return 1
  let env ← try importModules candMod.imports {} 0
    catch e => do out "error" "import"; IO.eprintln s!"{e}"; return (1 : UInt32)
  let mut m : Std.HashMap Name ConstantInfo := {}
  for c in candMod.constants do m := m.insert c.name c
  let env ← try env.replay m
    catch e => do out "error" "replay"; IO.eprintln s!"{e}"; return (1 : UInt32)
  let kenv := env.toKernelEnv
  let some ci := kenv.find? tgt | out "error" "target_not_replayed"; return 1
  out "kind" (if ci matches .thmInfo _ then "theorem" else "other")
  out "levels" (toString (ci.levelParams == refCi.levelParams))
  let mtch := if ci.type == refCi.type then "exact" else
    match Kernel.isDefEq env {} refCi.type ci.type with
    | .ok true => "defeq"
    | _ => "none"
  out "match" mtch
  let axs := collectKernelAxioms kenv tgt
  out "axioms" (",".intercalate (axs.toList.map toString))
  out "done" "1"
  return 0
"""


@dataclass(frozen=True)
class Lean4GateVerdict:
    """Structured fail-closed verdict emitted by the hardened Lean 4 gate."""

    status: str  # "VERIFIED" | "FAILED" | "UNVERIFIED"
    reason: str
    target: str | None = None
    type_match: str | None = None
    axioms: tuple[str, ...] = ()
    disallowed_axioms: tuple[str, ...] = ()
    forbidden_constructs: tuple[str, ...] = ()
    missing_imports: tuple[str, ...] = ()
    latency_ms: float = 0.0
    log: str = ""
    schema: str = field(default=GWAYA_LEAN4_GATE_SCHEMA)

    @property
    def passed(self) -> bool:
        return self.status == "VERIFIED"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = self.passed
        d["axioms"] = list(self.axioms)
        d["disallowed_axioms"] = list(self.disallowed_axioms)
        d["forbidden_constructs"] = list(self.forbidden_constructs)
        d["missing_imports"] = list(self.missing_imports)
        return d


def _is_ident_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch in "_'!?")


def strip_lean_comments_and_strings(src: str) -> tuple[str, list[str]]:
    """Blank out Lean comments and literal contents while preserving newlines and delimiters."""
    out: list[str] = []
    flaws: set[str] = set()
    i, n = 0, len(src)

    def _blank(seg: str) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in seg)

    while i < n:
        ch = src[i]
        prev = src[i - 1] if i else ""
        if src.startswith("/-", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/-", j):
                    depth += 1
                    j += 2
                elif src.startswith("-/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth:
                flaws.add("unterminated_comment")
            out.append(_blank(src[i:j]))
            i = j
        elif src.startswith("--", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(_blank(src[i:j]))
            i = j
        elif ch == "r" and not _is_ident_char(prev) and _RAW_STR_RE.match(src, i):
            m_raw = _RAW_STR_RE.match(src, i)
            assert m_raw is not None
            hashes = m_raw.group(1)
            start = m_raw.end()
            j = src.find('"' + hashes, start)
            if j < 0:
                flaws.add("unterminated_string")
                j = n
            out.append('""' + _blank(src[start:j]))
            i = min(n, j + 1 + len(hashes))
        elif ch == '"':
            if prev == "!":
                flaws.add("interpolated_string")
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            if j >= n:
                flaws.add("unterminated_string")
            out.append('"' + _blank(src[i + 1 : min(j, n)]) + '"')
            i = j + 1
        elif ch == "'" and not _is_ident_char(prev) and _CHAR_LIT_RE.match(src, i):
            m_chr = _CHAR_LIT_RE.match(src, i)
            assert m_chr is not None
            out.append("'" + _blank(m_chr.group(0)[1:-1]) + "'")
            i = m_chr.end()
        elif ch == "«":
            j = src.find("»", i)
            j = n - 1 if j < 0 else j
            out.append(src[i : j + 1])
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out), sorted(flaws)


def find_lean_lexical_flaws(code: str) -> list[str]:
    """Return sorted forbidden lexical constructs found on comment/string-stripped Lean code."""
    stripped, flaws = strip_lean_comments_and_strings(code)
    found = set(flaws) | set(_BANNED_WORDS_RE.findall(stripped)) | set(_QUALIFIED_BANNED_RE.findall(stripped))
    for label, rx in _BANNED_PATTERNS:
        if rx.search(stripped):
            found.add(label)
    for opt in _SET_OPTION_RE.findall(stripped):
        if not _SAFE_OPTIONS_RE.match(opt):
            found.add(f"set_option {opt}")
    return sorted(found)


def _squash_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def extract_lean_target_name(formal_statement: str) -> str | None:
    """Extract the declared theorem/lemma name from a Lean 4 formal statement."""
    stripped, _ = strip_lean_comments_and_strings(formal_statement or "")
    m = _TARGET_DECL_RE.match(stripped)
    return m.group(1) if m else None


def normalize_lean_statement(formal_statement: str) -> str:
    """Normalize a formal statement up to `:=`, stripping any trailing `by sorry` placeholder."""
    s = re.sub(r":=\s*(?:by\s+)?sorry\s*$", ":=", (formal_statement or "").rstrip())
    return s if s.endswith(":=") else s + " :="


def is_lean_statement_preserved(formal_statement: str, code: str) -> bool:
    """Whitespace-insensitive containment of normalized statement on stripped candidate source."""
    ref_stripped, _ = strip_lean_comments_and_strings(normalize_lean_statement(formal_statement))
    cand_stripped, _ = strip_lean_comments_and_strings(code)
    return _squash_ws(ref_stripped) in _squash_ws(cand_stripped)


def extract_lean_imports(code: str) -> list[str]:
    """Extract module names imported by comment/string-stripped Lean code."""
    stripped, _ = strip_lean_comments_and_strings(code)
    return [m.replace("«", "").replace("»", "") for m in _IMPORT_RE.findall(stripped)]


def build_reference_lean_source(header: str, formal_statement: str) -> str:
    norm = normalize_lean_statement(formal_statement)
    hdr = (header or "").strip()
    return f"{hdr}\n\n{norm} by sorry\n" if hdr else f"{norm} by sorry\n"


def _resolve_import(module: str, search_dirs: Sequence[Path]) -> bool:
    rel = Path(*module.split(".")).with_suffix(".olean")
    return any((d / rel).is_file() for d in search_dirs)


def find_lean4_binary(preferred: str | Path | None = None) -> Path | None:
    """Locate a concrete runnable Lean 4 binary (preferring explicit path, pinned v4.33, then elan/PATH)."""
    candidates: list[Path] = []
    if preferred:
        candidates.append(Path(preferred))
    env_bin = os.environ.get("LEAN4_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    toolchains_dir = Path.home() / ".elan" / "toolchains"
    pinned = toolchains_dir / "leanprover--lean4---v4.33.0-rc2" / "bin" / "lean"
    candidates.append(pinned)
    if toolchains_dir.is_dir():
        for tc in sorted(toolchains_dir.iterdir(), reverse=True):
            candidates.append(tc / "bin" / "lean")
    which_lean = shutil.which("lean")
    if which_lean:
        candidates.append(Path(which_lean))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    return None


def parse_trusted_checker_output(stdout: str, nonce: str) -> dict[str, str] | None:
    """Parse nonce-authenticated key/value lines from the trusted Lean 4 checker process."""
    tag = f"GWAYA-{nonce} "
    fields: dict[str, str] = {}
    for line in stdout.splitlines():
        if not line.startswith(tag):
            continue
        key, _, val = line[len(tag) :].partition(" ")
        if key not in _TRUSTED_KEYS or key in fields:
            return None
        fields[key] = val.strip()
    return fields


def interpret_trusted_checker_fields(fields: dict[str, str] | None) -> tuple[str, str, dict[str, Any]]:
    """Map trusted-checker fields to `(status, reason, evidence)`. VERIFIED requires full consistency."""
    if fields is None:
        return "UNVERIFIED", "trusted_check_malformed", {}
    if "error" in fields:
        err = fields["error"]
        cand_reason = _CANDIDATE_ERRORS.get(err)
        if cand_reason is not None:
            return "FAILED", cand_reason, {"trusted_error": err}
        return "UNVERIFIED", "trusted_check_error", {"trusted_error": err}
    if fields.get("done") != "1" or not {"kind", "levels", "match", "axioms"} <= fields.keys():
        return "UNVERIFIED", "trusted_check_incomplete", {}
    axioms = sorted(a for a in fields["axioms"].split(",") if a)
    ev: dict[str, Any] = {"match": fields["match"], "axioms": axioms}
    if fields["kind"] != "theorem":
        return "FAILED", "target_not_theorem", ev
    if fields["levels"] != "true" or fields["match"] not in ("exact", "defeq"):
        return "FAILED", "statement_mismatch", ev
    disallowed = sorted(set(axioms) - STANDARD_LEAN4_AXIOMS)
    if disallowed:
        return "FAILED", "nonstandard_axioms", {**ev, "disallowed_axioms": disallowed}
    return "VERIFIED", "verified", ev


def _run_lean_subprocess_once(
    cmd: list[str],
    work_dir: Path,
    timeout_s: float,
    lean_path_env: str,
    *,
    ro_binds: Sequence[Path] = (),
    require_bwrap: bool = False,
) -> tuple[bool, str, str, bool]:
    cpu_limit = max(5, int(2 * timeout_s) + 10)
    fsize_limit = _MAX_OLEAN_BYTES

    from hivemind.jepa.gwaya_sandbox import is_bwrap_available, run_in_gwaya_sandbox

    if require_bwrap or is_bwrap_available():
        sbx = run_in_gwaya_sandbox(
            cmd,
            work_dir=work_dir,
            timeout_s=float(timeout_s),
            cpu_s=cpu_limit,
            fsize_mb=256,
            ro_binds=ro_binds,
            env={"LEAN_PATH": lean_path_env} if lean_path_env else None,
            mount_proc=True,
            allow_rlimit_fallback=not require_bwrap,
        )
        return sbx.success, sbx.stdout, sbx.stderr, sbx.timed_out

    def _apply_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_limit, fsize_limit))

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(work_dir)}
    if lean_path_env:
        env["LEAN_PATH"] = lean_path_env
    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            preexec_fn=_apply_limits,
        )
        return proc.returncode == 0, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return False, "", f"timeout after {timeout_s:.1f}s\n{err}".strip(), True


_COLD_START_ATTEMPTS = 2  # see _run_lean_subprocess


def _run_lean_subprocess(
    cmd: list[str],
    work_dir: Path,
    timeout_s: float,
    lean_path_env: str,
    *,
    ro_binds: Sequence[Path] = (),
    require_bwrap: bool = False,
) -> tuple[bool, str, str, bool]:
    """Run Lean once, and once more if (and only if) it timed out.

    On a loaded host the first Lean start can spend its whole budget reading cold oleans from disk (measured: 72 s and
    46 s for the first two calls, 3 s afterwards). The retry runs the same check with a warm cache, through the same
    (sandboxed or fallback) path. A second timeout is reported as a timeout and the gate fails closed (UNVERIFIED), so no
    verification is weakened.
    """
    result = (False, "", "", True)
    for _attempt in range(_COLD_START_ATTEMPTS):
        result = _run_lean_subprocess_once(cmd, work_dir, timeout_s, lean_path_env, ro_binds=ro_binds, require_bwrap=require_bwrap)
        if not result[3]:
            return result
    ok, out, err, timed_out = result
    return ok, out, f"{err}\n(timed out on {_COLD_START_ATTEMPTS} attempts)".strip(), timed_out


def _compile_lean_olean(
    lean_bin: Path,
    module_name: str,
    source: str,
    timeout_s: float,
    mem_mb: int,
    lean_path_env: str,
    *,
    ro_binds: Sequence[Path] = (),
    require_bwrap: bool = False,
) -> tuple[str, bytes | None, str]:
    work = Path(tempfile.mkdtemp(prefix="hivemind_gwaya_lean_"))
    try:
        lean_file = work / f"{module_name}.lean"
        olean_file = work / f"{module_name}.olean"
        lean_file.write_text(source, encoding="utf-8")
        cmd = [
            str(lean_bin),
            "--root",
            ".",
            "-M",
            str(int(mem_mb)),
            "-o",
            f"{module_name}.olean",
            f"{module_name}.lean",
        ]
        ok, out, err, timed_out = _run_lean_subprocess(
            cmd, work, timeout_s, lean_path_env, ro_binds=ro_binds, require_bwrap=require_bwrap
        )
        log = "\n".join(s for s in (out.strip(), err.strip()) if s)
        if timed_out:
            return "timeout", None, log
        if (err or "").startswith("UNVERIFIED: bwrap"):
            return "sandbox_unavailable", None, log
        if not ok or olean_file.is_symlink() or not olean_file.is_file() or olean_file.stat().st_size > _MAX_OLEAN_BYTES:
            return "error", None, log
        return "ok", olean_file.read_bytes(), log
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _compile_reference_cached(
    lean_bin: Path,
    header: str,
    formal_statement: str,
    timeout_s: float,
    mem_mb: int,
    lean_path_env: str,
    *,
    ro_binds: Sequence[Path] = (),
    require_bwrap: bool = False,
) -> tuple[str, bytes | None, str]:
    src = build_reference_lean_source(header, formal_statement)
    cache_key = hashlib.sha256("\0".join((str(lean_bin), lean_path_env, src)).encode("utf-8")).hexdigest()
    with _REF_OLEAN_LOCK:
        cached = _REF_OLEAN_CACHE.get(cache_key)
    if cached is not None and not require_bwrap:
        return "ok", cached, ""
    state, blob, log = _compile_lean_olean(
        lean_bin, "Ref", src, timeout_s, mem_mb, lean_path_env, ro_binds=ro_binds, require_bwrap=require_bwrap
    )
    if state == "ok" and blob is not None:
        with _REF_OLEAN_LOCK:
            _REF_OLEAN_CACHE[cache_key] = blob
    return state, blob, log


def evaluate_gwaya_lean4_hardened_gate(
    code: str,
    formal_statement: str,
    header: str = "",
    *,
    lean_bin: str | Path | None = None,
    lean_path_dirs: Sequence[str | Path] = (),
    timeout_s: float = 45.0,
    mem_mb: int = 2048,
    run_lexical_prefilter: bool = True,
    require_bwrap: bool = False,
) -> Lean4GateVerdict:
    """Verify a candidate Lean 4 proof against `formal_statement` using the hardened 4-stage gate."""
    t0 = time.perf_counter()

    def _finish(
        status: str,
        reason: str,
        *,
        target: str | None = None,
        type_match: str | None = None,
        axioms: Sequence[str] = (),
        disallowed_axioms: Sequence[str] = (),
        forbidden_constructs: Sequence[str] = (),
        missing_imports: Sequence[str] = (),
        log: str = "",
    ) -> Lean4GateVerdict:
        return Lean4GateVerdict(
            status=status,
            reason=reason,
            target=target,
            type_match=type_match,
            axioms=tuple(axioms),
            disallowed_axioms=tuple(disallowed_axioms),
            forbidden_constructs=tuple(forbidden_constructs),
            missing_imports=tuple(missing_imports),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            log=log[-2000:],
        )

    if not (formal_statement or "").strip():
        return _finish("UNVERIFIED", "no_formal_statement")
    target = extract_lean_target_name(formal_statement)
    if target is None:
        return _finish("UNVERIFIED", "bad_formal_statement")
    if not (code or "").strip():
        return _finish("FAILED", "empty_response", target=target)

    if run_lexical_prefilter:
        flaws = find_lean_lexical_flaws(code)
        if flaws:
            return _finish("FAILED", "forbidden_construct", target=target, forbidden_constructs=flaws)
        if not is_lean_statement_preserved(formal_statement, code):
            return _finish("FAILED", "statement_not_preserved", target=target)

    resolved_bin = find_lean4_binary(lean_bin)
    if resolved_bin is None:
        return _finish("UNVERIFIED", "lean_binary_missing", target=target)

    toolchain_root = resolved_bin.parent.parent
    stdlib_dir = toolchain_root / "lib" / "lean"
    search_dirs = [Path(p) for p in lean_path_dirs] + [stdlib_dir]
    ro_binds = [toolchain_root, *(Path(p) for p in lean_path_dirs)]
    lean_path_env = os.pathsep.join(str(Path(p)) for p in lean_path_dirs)

    header_mods = set(extract_lean_imports(header))
    missing_header = [m for m in header_mods if not _resolve_import(m, search_dirs)]
    cand_missing = [m for m in extract_lean_imports(code) if not _resolve_import(m, search_dirs)]
    if missing_header or any(m in header_mods for m in cand_missing):
        return _finish(
            "UNVERIFIED",
            "lean_environment_missing_dependency",
            target=target,
            missing_imports=sorted(set(missing_header) | set(cand_missing)),
        )
    if cand_missing:
        return _finish("FAILED", "unknown_import", target=target, missing_imports=sorted(set(cand_missing)))

    # Prepend header automatically if candidate omitted imports while header provides them.
    cand_source = code
    if header.strip() and not extract_lean_imports(code):
        cand_source = f"{header.strip()}\n\n{code}"

    ref_state, ref_blob, ref_log = _compile_reference_cached(
        resolved_bin,
        header,
        formal_statement,
        timeout_s,
        mem_mb,
        lean_path_env,
        ro_binds=ro_binds,
        require_bwrap=require_bwrap,
    )
    if ref_state == "sandbox_unavailable":
        return _finish("UNVERIFIED", "sandbox_unavailable", target=target, log=ref_log)
    if ref_state == "timeout":
        return _finish("UNVERIFIED", "timeout_reference", target=target, log=ref_log)
    if ref_blob is None:
        return _finish("UNVERIFIED", "reference_not_elaborated", target=target, log=ref_log)

    cand_state, cand_blob, cand_log = _compile_lean_olean(
        resolved_bin,
        "Cand",
        cand_source,
        timeout_s,
        mem_mb,
        lean_path_env,
        ro_binds=ro_binds,
        require_bwrap=require_bwrap,
    )
    if cand_state == "sandbox_unavailable":
        return _finish("UNVERIFIED", "sandbox_unavailable", target=target, log=cand_log)
    if cand_state == "timeout":
        return _finish("UNVERIFIED", "timeout_candidate", target=target, log=cand_log)
    if cand_blob is None:
        if any(marker in cand_log.lower() for marker in _ENV_ERROR_MARKERS):
            return _finish("UNVERIFIED", "lean_environment_missing_dependency", target=target, log=cand_log)
        return _finish("FAILED", "lean_error", target=target, log=cand_log)

    nonce = secrets.token_hex(16)
    work = Path(tempfile.mkdtemp(prefix="hivemind_gwaya_lean_trusted_"))
    try:
        check_lean = work / "Check.lean"
        cand_olean = work / "Cand.olean"
        ref_olean = work / "Ref.olean"
        check_lean.write_text(TRUSTED_LEAN4_CHECKER_SRC, encoding="utf-8")
        cand_olean.write_bytes(cand_blob)
        ref_olean.write_bytes(ref_blob)
        _, out, err, timed_out = _run_lean_subprocess(
            [str(resolved_bin), "--run", "Check.lean", nonce, target, "Cand.olean", "Ref.olean"],
            work,
            timeout_s,
            lean_path_env,
            ro_binds=ro_binds,
            require_bwrap=require_bwrap,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if timed_out:
        return _finish("UNVERIFIED", "timeout_trusted_check", target=target, log=err)
    if (err or "").startswith("UNVERIFIED: bwrap"):
        return _finish("UNVERIFIED", "sandbox_unavailable", target=target, log=err)

    status, reason, ev = interpret_trusted_checker_fields(parse_trusted_checker_output(out, nonce))
    sanitized_log = "\n".join(line for line in (out + "\n" + err).splitlines() if nonce not in line)
    return _finish(
        status,
        reason,
        target=target,
        type_match=ev.get("match"),
        axioms=ev.get("axioms", ()),
        disallowed_axioms=ev.get("disallowed_axioms", ()),
        log=sanitized_log,
    )
