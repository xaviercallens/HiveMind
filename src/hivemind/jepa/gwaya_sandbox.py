# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Portions adapted from GWAYA-GwenLayaOpenModel `gwaya/sandbox.py` (v3.10-v3.13, MIT License,
# Copyright (c) 2026 Xavier Callens), extended with HiveMind /opt/hivemind/t4/ path guards,
# secret-prefix redaction, and structured SandboxRunResult telemetry.
"""Fail-closed Bubblewrap (`bwrap`) & RLIMIT sandbox runner for GWAYA / JEPA-X^2 verifiers.

Provides isolated execution of untrusted candidate verification commands (Python PoT, Lean 4,
Rust/Verus, C++, Go) with:
- Full namespace isolation via `bwrap` (`--unshare-all`, `--die-with-parent`, `--new-session`,
  `--clearenv`) when `bwrap` is installed.
- Read-only system/toolchain binds (`/usr`, `/lib*`, `/etc/alternatives`, interpreter roots +
  uv-managed symlink reconstruction via `interpreter_symlink_args`) and a single writable `/work`.
- Hard refusal of any `work_dir` or `ro_binds` touching protected `/opt/hivemind/t4/`.
- POSIX `RLIMIT_CPU` and `RLIMIT_FSIZE` caps, wall-clock timeout with safe child process-group
  termination, and stderr scrubbing of host paths and secret prefixes.
- Fail-closed behavior when `bwrap` is unavailable unless `allow_rlimit_fallback=True` or
  `GWAYA_ALLOW_UNISOLATED=1` is explicitly opted in.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

GWAYA_SANDBOX_SCHEMA: str = "hivemind.jepa.gwaya_sandbox/1"
ALLOW_UNISOLATED_ENV: str = "GWAYA_ALLOW_UNISOLATED"
SANDBOX_WORKDIR: str = "/work"
PROTECTED_T4_PREFIX: str = "/opt/hivemind/t4"
MAX_CAPTURE_BYTES: int = 256 * 1024
MAX_SCRUBBED_STDERR_CHARS: int = 2000

_SECRET_PREFIX_RE = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bAIza[0-9A-Za-z\-_]{20,}\b|\bsk-[A-Za-z0-9]{20,}\b)"
)


@dataclass(frozen=True)
class SandboxRunResult:
    """Structured outcome from executing a command inside the GWAYA sandbox."""

    success: bool
    stdout: str
    stderr: str
    timed_out: bool
    isolation_mode: str  # "bwrap" | "rlimit_subprocess" | "refused_no_bwrap" | "error"
    returncode: int | None
    latency_ms: float
    schema: str = GWAYA_SANDBOX_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def guard_sandbox_path(path: str | Path) -> Path:
    """Resolve `path` and fail closed if it touches protected `/opt/hivemind/t4/`."""
    resolved = Path(path).expanduser().resolve()
    resolved_str = str(resolved)
    if resolved_str == PROTECTED_T4_PREFIX or resolved_str.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"REFUSED: sandbox path '{resolved_str}' touches protected {PROTECTED_T4_PREFIX}/.")
    return resolved


def find_bwrap_binary(preferred: str | Path | None = None) -> str | None:
    """Return path to an executable `bwrap` binary if installed, else None."""
    if preferred:
        p = Path(preferred)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
        return None
    return shutil.which("bwrap")


def interpreter_symlink_args(bound_roots: Sequence[Path], executable: str | None = None) -> list[str]:
    """Build `--symlink` args recreating symlinks along the Python executable outside `bound_roots`.

    Needed for uv-managed virtualenvs whose `bin/python` traverses symlinks outside `sys.prefix`.
    """
    roots = [Path(r).resolve() for r in bound_roots]

    def _under_bound(p: Path) -> bool:
        return any(p == r or r in p.parents for r in roots)

    args: list[str] = []
    seen: set[str] = set()
    path = Path(os.path.abspath(executable or sys.executable))
    for _ in range(40):
        cur = Path(path.anchor)
        nxt: Path | None = None
        parts = path.parts[1:]
        for i, part in enumerate(parts):
            cand = cur / part
            if cand.is_symlink():
                target = os.readlink(cand)
                if not _under_bound(cand) and str(cand) not in seen:
                    seen.add(str(cand))
                    args.extend(["--symlink", target, str(cand)])
                tpath = Path(target) if os.path.isabs(target) else cand.parent / target
                nxt = tpath.joinpath(*parts[i + 1 :])
                break
            cur = cand
        if nxt is None:
            break
        path = Path(os.path.normpath(nxt))
    return args


def find_toolchain_root(tool_name: str) -> Path | None:
    """Locate the read-only host root directory for a supported compiler toolchain."""
    name = (tool_name or "").strip().lower()
    if name == "lean":
        elan_home = Path.home() / ".elan"
        return elan_home if elan_home.exists() else None
    if name in {"rustc", "cargo"}:
        for rel in (".cargo", ".rustup"):
            cand = Path.home() / rel
            if cand.exists():
                return cand
        return None
    if name in {"g++", "clang++", "gcc", "clang"}:
        return Path("/usr")
    if name == "go":
        go_root = Path("/usr/local/go")
        return go_root if go_root.exists() else Path("/usr")
    return None


def build_bwrap_argv(
    bwrap_bin: str,
    work_dir: Path,
    *,
    for_python: bool = True,
    ro_binds: Sequence[str | Path] = (),
    env: Mapping[str, str] | None = None,
    mount_proc: bool = True,
    executable: str | None = None,
) -> list[str]:
    """Assemble a hardened `bwrap` command line with namespace, filesystem, and env isolation."""
    safe_work = guard_sandbox_path(work_dir)
    argv: list[str] = [bwrap_bin, "--ro-bind", "/usr", "/usr"]

    for top in ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"):
        if os.path.islink(top):
            argv.extend(["--symlink", os.readlink(top), top])
        elif os.path.isdir(top):
            argv.extend(["--ro-bind", top, top])

    for etc_path in ("/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime", "/etc/alternatives"):
        argv.extend(["--ro-bind-try", etc_path, etc_path])

    if mount_proc:
        argv.extend(["--proc", "/proc"])
    argv.extend(["--dev", "/dev"])

    bound_roots: list[Path] = [Path("/usr").resolve()]
    prefix_root = Path(sys.prefix).resolve()
    base_root = Path(sys.base_prefix).resolve()
    candidate_roots: list[Path] = [prefix_root, base_root]
    if for_python:
        exe_root = Path(os.path.abspath(executable or sys.executable)).resolve().parent.parent
        if exe_root != Path("/"):
            candidate_roots.append(exe_root)
    for root in candidate_roots:
        if root.exists() and root not in bound_roots:
            argv.extend(["--ro-bind", str(root), str(root)])
            bound_roots.append(root)

    if for_python:
        argv.extend(interpreter_symlink_args(bound_roots, executable=executable))

    for bind in ro_binds:
        safe_bind = guard_sandbox_path(bind)
        if safe_bind.exists():
            argv.extend(["--ro-bind", str(safe_bind), str(safe_bind)])

    argv.extend(
        [
            "--bind",
            str(safe_work),
            SANDBOX_WORKDIR,
            "--chdir",
            SANDBOX_WORKDIR,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "TMPDIR",
            SANDBOX_WORKDIR,
        ]
    )

    for key, value in sorted((env or {}).items()):
        argv.extend(["--setenv", str(key), str(value)])

    if for_python:
        argv.extend(
            [
                "--setenv",
                "HOME",
                SANDBOX_WORKDIR,
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                str(executable or sys.executable),
                "-I",
            ]
        )
    else:
        argv.extend(
            [
                "--setenv",
                "HOME",
                SANDBOX_WORKDIR,
                "--setenv",
                "USER",
                "sandbox",
                "/bin/bash",
            ]
        )
    return argv


def scrub_sandbox_stderr(text: str, work_dir: str | Path) -> str:
    """Remove host paths and secret prefixes from sandbox stderr and cap length."""
    if not text:
        return ""
    scrubbed = text
    home = str(Path.home())
    scrubbed = re.sub(re.escape(home), "/home/user", scrubbed)
    scrubbed = re.sub(re.escape(str(work_dir)), "/tmp/work", scrubbed)
    scrubbed = re.sub(r"/tmp[^\s\"']+", "/tmp/...", scrubbed)
    scrubbed = re.sub(r"/var[^\s\"']+", "/var/...", scrubbed)
    scrubbed = re.sub(r"/mnt[^\s\"']+", "/mnt/...", scrubbed)
    scrubbed = _SECRET_PREFIX_RE.sub("[REDACTED_SECRET]", scrubbed)
    if len(scrubbed) > MAX_SCRUBBED_STDERR_CHARS:
        scrubbed = scrubbed[:MAX_SCRUBBED_STDERR_CHARS] + "...(truncated)"
    return scrubbed.strip()


def _make_rlimits_preexec(cpu_s: int, fsize_mb: int) -> Any:
    cpu_cap = max(2, int(cpu_s))
    fsize_bytes = max(1, int(fsize_mb)) * 1024 * 1024

    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_cap, cpu_cap + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))

    return _apply


def run_in_gwaya_sandbox(
    cmd: Sequence[str],
    *,
    stdin_data: str = "",
    timeout_s: float = 10.0,
    cpu_s: int = 15,
    fsize_mb: int = 256,
    work_dir: Path | None = None,
    files: Mapping[str, str] | None = None,
    ro_binds: Sequence[str | Path] = (),
    env: Mapping[str, str] | None = None,
    mount_proc: bool = True,
    for_python: bool = False,
    bwrap_bin: str | Path | None = None,
    allow_rlimit_fallback: bool = False,
) -> SandboxRunResult:
    """Execute `cmd` in a `bwrap` sandbox (or fail closed unless fallback is opted in)."""
    t0 = time.perf_counter()

    def _ms() -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    if not cmd:
        raise ValueError("cmd must be a non-empty argument list")

    # Validate protected paths upfront regardless of isolation mode
    for bind in ro_binds:
        guard_sandbox_path(bind)
    if work_dir is not None:
        guard_sandbox_path(work_dir)

    resolved_bwrap = find_bwrap_binary(bwrap_bin)
    if resolved_bwrap is not None and bwrap_bin is None and not is_bwrap_available(resolved_bwrap):
        resolved_bwrap = None
    fallback_allowed = bool(allow_rlimit_fallback or os.environ.get(ALLOW_UNISOLATED_ENV) == "1")
    if resolved_bwrap is None and not fallback_allowed:
        return SandboxRunResult(
            success=False,
            stdout="",
            stderr="UNVERIFIED: bwrap isolation unavailable; refusing to execute untrusted code",
            timed_out=False,
            isolation_mode="refused_no_bwrap",
            returncode=None,
            latency_ms=_ms(),
        )

    cleanup_work = work_dir is None
    active_work = Path(tempfile.mkdtemp(prefix="hivemind_gwaya_sbx_")) if work_dir is None else guard_sandbox_path(work_dir)
    active_work.mkdir(parents=True, exist_ok=True)
    try:
        for rel_path, content in (files or {}).items():
            dest = (active_work / rel_path).resolve()
            if active_work.resolve() not in dest.parents and dest != active_work.resolve():
                raise ValueError(f"REFUSED: relative file path '{rel_path}' escapes sandbox work_dir.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        if resolved_bwrap is not None:
            if for_python:
                py_exe = str(cmd[0])
                py_args = [str(a) for a in cmd[1:]]
                if py_args and py_args[0] == "-I":
                    py_args = py_args[1:]
                argv = (
                    build_bwrap_argv(
                        resolved_bwrap,
                        active_work,
                        for_python=True,
                        ro_binds=ro_binds,
                        env=env,
                        mount_proc=mount_proc,
                        executable=py_exe,
                    )
                    + py_args
                )
            else:
                cmd_str = " ".join(shlex.quote(str(arg)) for arg in cmd)
                argv = build_bwrap_argv(
                    resolved_bwrap,
                    active_work,
                    for_python=False,
                    ro_binds=ro_binds,
                    env=env,
                    mount_proc=mount_proc,
                ) + ["-c", cmd_str]
            proc_env: dict[str, str] | None = None
            mode = "bwrap"
        else:
            argv = [str(arg) for arg in cmd]
            proc_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(active_work),
                "TMPDIR": str(active_work),
                "PYTHONDONTWRITEBYTECODE": "1",
                **{str(k): str(v) for k, v in (env or {}).items()},
            }
            mode = "rlimit_subprocess"

        try:
            proc = subprocess.run(
                argv,
                input=stdin_data if stdin_data else None,
                cwd=str(active_work),
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=float(timeout_s),
                check=False,
                start_new_session=True,
                preexec_fn=_make_rlimits_preexec(cpu_s, fsize_mb),
            )
            return SandboxRunResult(
                success=proc.returncode == 0,
                stdout=(proc.stdout or "")[:MAX_CAPTURE_BYTES],
                stderr=scrub_sandbox_stderr((proc.stderr or "")[:MAX_CAPTURE_BYTES], active_work),
                timed_out=False,
                isolation_mode=mode,
                returncode=proc.returncode,
                latency_ms=_ms(),
            )
        except subprocess.TimeoutExpired:
            return SandboxRunResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {float(timeout_s):.1f}s",
                timed_out=True,
                isolation_mode=mode,
                returncode=None,
                latency_ms=_ms(),
            )
        except OSError as exc:
            return SandboxRunResult(
                success=False,
                stdout="",
                stderr=scrub_sandbox_stderr(f"Sandbox error: {exc}", active_work),
                timed_out=False,
                isolation_mode="error",
                returncode=None,
                latency_ms=_ms(),
            )
    finally:
        if cleanup_work and active_work.exists():
            shutil.rmtree(active_work, ignore_errors=True)


_BWRAP_PROBE_CACHE: dict[tuple[str, int], bool] = {}


def is_bwrap_available(bwrap_bin: str | Path | None = None, *, use_cache: bool = True) -> bool:
    """Probe whether `bwrap` is installed and permitted to create user namespaces on this host."""
    resolved = find_bwrap_binary(bwrap_bin)
    if not resolved:
        return False
    try:
        cache_key = (resolved, os.stat(resolved).st_mtime_ns)
    except OSError:
        return False
    if use_cache and cache_key in _BWRAP_PROBE_CACHE:
        return _BWRAP_PROBE_CACHE[cache_key]
    with tempfile.TemporaryDirectory(prefix="hivemind_bwrap_probe_") as td:
        argv = build_bwrap_argv(resolved, Path(td), for_python=True) + ["-c", "print('ok')"]
        try:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=8.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            ok = False
        else:
            ok = res.returncode == 0 and res.stdout.strip() == "ok"
    if use_cache:
        _BWRAP_PROBE_CACHE[cache_key] = ok
    return ok


def run_sandbox_containment_probes(*, allow_rlimit_fallback: bool = True) -> dict[str, Any]:
    """Run deterministic containment probes (benign pass, timeout kill, protected-dir refusal, stderr scrub)."""
    benign = run_in_gwaya_sandbox(
        [sys.executable, "-I", "-c", "print(21 * 2)"],
        timeout_s=5.0,
        allow_rlimit_fallback=allow_rlimit_fallback,
    )
    timeout_probe = run_in_gwaya_sandbox(
        [sys.executable, "-I", "-c", "import time; time.sleep(5)"],
        timeout_s=0.4,
        cpu_s=3,
        allow_rlimit_fallback=allow_rlimit_fallback,
    )
    protected_refused = False
    try:
        run_in_gwaya_sandbox([sys.executable, "-c", "print(1)"], ro_binds=[PROTECTED_T4_PREFIX])
    except ValueError:
        protected_refused = True

    scrub_sample = scrub_sandbox_stderr(f"err at {Path.home()}/secret.txt tok=hf_" + "A" * 24, "/tmp/demo_work")
    scrub_clean = str(Path.home()) not in scrub_sample and "hf_" not in scrub_sample

    all_passed = bool(
        benign.success
        and benign.stdout.strip() == "42"
        and timeout_probe.timed_out
        and not timeout_probe.success
        and protected_refused
        and scrub_clean
    )
    return {
        "schema": GWAYA_SANDBOX_SCHEMA,
        "bwrap_available": is_bwrap_available(),
        "isolation_mode_used": benign.isolation_mode,
        "benign_passed": benign.success and benign.stdout.strip() == "42",
        "timeout_contained": timeout_probe.timed_out and not timeout_probe.success,
        "protected_t4_refused": protected_refused,
        "stderr_scrubbed": scrub_clean,
        "all_passed": all_passed,
    }
