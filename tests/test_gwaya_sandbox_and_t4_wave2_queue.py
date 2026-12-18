# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for the GWAYA bwrap/RLIMIT sandbox runner and T4 Spot Wave-2 campaign queue."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hivemind.jepa.gwaya_sandbox import (
    ALLOW_UNISOLATED_ENV,
    GWAYA_SANDBOX_SCHEMA,
    PROTECTED_T4_PREFIX,
    build_bwrap_argv,
    find_bwrap_binary,
    find_toolchain_root,
    guard_sandbox_path,
    interpreter_symlink_args,
    is_bwrap_available,
    run_in_gwaya_sandbox,
    run_sandbox_containment_probes,
    scrub_sandbox_stderr,
)
from hivemind.security.pr_security_scanner import PRSecurityScanner

REPO_ROOT = Path(__file__).resolve().parents[1]
SANDBOX_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "gwaya_sandbox.py"
QUEUE_PATH = REPO_ROOT / "artifacts" / "experiments" / "T4_jepa_x2_wave2_run4_b2_dpo_queue.json"


def test_guard_sandbox_path_refuses_protected_t4_prefix() -> None:
    with pytest.raises(ValueError, match="protected"):
        guard_sandbox_path(PROTECTED_T4_PREFIX)
    with pytest.raises(ValueError, match="protected"):
        guard_sandbox_path("/opt/hivemind/t4/models/checkpoint.pt")
    assert guard_sandbox_path("/tmp/safe_dir").name == "safe_dir"


def test_build_bwrap_argv_and_symlink_and_toolchain_helpers(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    ro_extra = tmp_path / "ro_dep"
    ro_extra.mkdir()

    py_argv = build_bwrap_argv(
        "/usr/bin/bwrap",
        work,
        for_python=True,
        ro_binds=[ro_extra],
        env={"CUSTOM_VAR": "1"},
        mount_proc=False,
    )
    assert "--unshare-all" in py_argv
    assert "--die-with-parent" in py_argv
    assert "--new-session" in py_argv
    assert "--clearenv" in py_argv
    assert "--proc" not in py_argv
    assert str(ro_extra.resolve()) in py_argv
    assert "-I" == py_argv[-1]

    sh_argv = build_bwrap_argv("/usr/bin/bwrap", work, for_python=False, mount_proc=True)
    assert "--proc" in sh_argv
    assert sh_argv[-1] == "/bin/bash"

    # Symlink walk handles a real synthetic symlink outside bound roots
    real_target = tmp_path / "real_py"
    real_target.write_text("#!/bin/sh\n", encoding="utf-8")
    link_py = tmp_path / "link_py"
    link_py.symlink_to(real_target)
    sym_args = interpreter_symlink_args([Path("/usr")], executable=str(link_py))
    assert "--symlink" in sym_args and str(link_py) in sym_args

    assert find_toolchain_root("g++") == Path("/usr")
    assert find_toolchain_root("go") in (Path("/usr/local/go"), Path("/usr"))
    assert find_toolchain_root("unknown_compiler") is None
    _ = find_toolchain_root("lean")
    _ = find_toolchain_root("rustc")


def test_scrub_sandbox_stderr_redacts_paths_and_secrets() -> None:
    fake_tok = "hf_" + "X" * 24
    raw = f"Error in {Path.home()}/private/a.py and /tmp/abc/x.py /var/log/z /mnt/disks/d1 tok={fake_tok} " + ("z" * 2500)
    scrubbed = scrub_sandbox_stderr(raw, "/tmp/work_xyz")
    assert str(Path.home()) not in scrubbed
    assert "hf_" not in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed
    assert scrubbed.endswith("...(truncated)")
    assert scrub_sandbox_stderr("", "/tmp/w") == ""


def test_run_in_sandbox_fail_closed_fallback_files_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Empty cmd fails closed
    with pytest.raises(ValueError, match="non-empty"):
        run_in_gwaya_sandbox([])

    # 2. Missing bwrap + no fallback fails closed with refused_no_bwrap
    monkeypatch.delenv(ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.find_bwrap_binary", lambda _p=None: None)
    assert find_bwrap_binary(tmp_path / "nonexistent") is None
    assert is_bwrap_available(tmp_path / "nonexistent") is False

    refused = run_in_gwaya_sandbox([sys.executable, "-c", "print(1)"], allow_rlimit_fallback=False)
    assert refused.success is False
    assert refused.isolation_mode == "refused_no_bwrap"
    assert refused.to_dict()["schema"] == GWAYA_SANDBOX_SCHEMA

    # 3. Path traversal in `files` fails closed
    with pytest.raises(ValueError, match="escapes"):
        run_in_gwaya_sandbox(
            [sys.executable, "-c", "print(1)"],
            files={"../escape.txt": "nope"},
            allow_rlimit_fallback=True,
        )

    # 4. Explicit rlimit fallback runs isolated script with staged file & stdin
    ok = run_in_gwaya_sandbox(
        [sys.executable, "-I", "prog.py"],
        files={"prog.py": "import sys; print(int(sys.stdin.read().strip()) * 2)\n"},
        stdin_data="21\n",
        env={"DEMO_KEY": "ok"},
        allow_rlimit_fallback=True,
    )
    assert ok.success is True
    assert ok.stdout.strip() == "42"
    assert ok.isolation_mode == "rlimit_subprocess"

    # 5. Missing binary raises OSError -> handled cleanly as isolation_mode="error"
    err = run_in_gwaya_sandbox(["/nonexistent_binary_xyz_123"], allow_rlimit_fallback=True)
    assert err.success is False and err.isolation_mode == "error"

    # 6. Containment probes pass end-to-end
    probes = run_sandbox_containment_probes(allow_rlimit_fallback=True)
    assert probes["all_passed"] is True
    assert probes["benign_passed"] is True
    assert probes["timeout_contained"] is True
    assert probes["protected_t4_refused"] is True
    assert probes["stderr_scrubbed"] is True


def test_bwrap_exec_branch_via_shell_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify the bwrap branch builds argv and executes cleanly with a tiny POSIX sh wrapper in tmp_path
    wrapper = tmp_path / "bwrap_wrapper_cli"
    wrapper.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    wrapper.chmod(0o755)
    assert find_bwrap_binary(wrapper) == str(wrapper.resolve())
    assert is_bwrap_available(wrapper) is True
    # Cached second call hits _BWRAP_PROBE_CACHE cleanly
    assert is_bwrap_available(wrapper) is True

    res = run_in_gwaya_sandbox(
        ["echo", "hi"],
        bwrap_bin=wrapper,
        allow_rlimit_fallback=False,
    )
    assert res.success is True and res.isolation_mode == "bwrap" and res.stdout.strip() == "ok"

    # Verify for_python=True invokes build_bwrap_argv(for_python=True) without /bin/bash -c or duplicate -I
    argv_dump = tmp_path / "bwrap_argv_dump"
    argv_dump.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    argv_dump.chmod(0o755)
    py_res = run_in_gwaya_sandbox(
        [sys.executable, "-I", "pot.py"],
        files={"pot.py": "print(42)\n"},
        for_python=True,
        mount_proc=True,
        bwrap_bin=argv_dump,
        allow_rlimit_fallback=False,
    )
    assert py_res.success is True and py_res.isolation_mode == "bwrap"
    dumped_lines = py_res.stdout.splitlines()
    assert "--proc" in dumped_lines
    assert "/bin/bash" not in dumped_lines
    assert dumped_lines[-2:] == ["-I", "pot.py"]

    # Simulate Ubuntu AppArmor blocking bwrap namespaces (binary present, probe returns non-zero)
    blocked_bwrap = tmp_path / "bwrap_blocked"
    blocked_bwrap.write_text("#!/bin/sh\necho 'bwrap: Permission denied' >&2\nexit 1\n", encoding="utf-8")
    blocked_bwrap.chmod(0o755)
    monkeypatch.delenv(ALLOW_UNISOLATED_ENV, raising=False)
    monkeypatch.setattr("hivemind.jepa.gwaya_sandbox.find_bwrap_binary", lambda p=None: str(blocked_bwrap.resolve()))
    assert is_bwrap_available() is False
    refused = run_in_gwaya_sandbox([sys.executable, "-I", "-c", "print(1)"], allow_rlimit_fallback=False)
    assert refused.success is False and refused.isolation_mode == "refused_no_bwrap"
    fallback = run_in_gwaya_sandbox([sys.executable, "-I", "-c", "print(42)"], allow_rlimit_fallback=True)
    assert fallback.success is True and fallback.isolation_mode == "rlimit_subprocess" and fallback.stdout.strip() == "42"


def test_t4_wave2_queue_json_integrity_and_dry_run_preflight() -> None:
    doc = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    assert doc["schema"] == "hivemind.t4_benchmark_queue.v1"
    guard = doc["hardware_guardrails"]
    assert int(guard["min_free_headroom_mib"]) >= 4300
    assert guard["protected_prefix"] == "/opt/hivemind/t4/"

    jobs = doc["jobs"]
    assert len(jobs) >= 7
    names = [j["name"] for j in jobs]
    assert len(names) == len(set(names))

    for job in jobs:
        argv = job["argv"]
        assert argv and (REPO_ROOT / argv[0]).is_file(), f"Missing script in queue job {job['name']}: {argv[0]}"
        for arg in argv:
            assert "/opt/hivemind/t4" not in str(arg), f"Protected path leaked in {job['name']}"
        if job.get("output"):
            assert "/opt/hivemind/t4" not in str(job["output"])
        # Verify candidate files referenced in the repo exist
        if "--candidates" in argv:
            cand_rel = argv[argv.index("--candidates") + 1]
            assert (REPO_ROOT / cand_rel).is_file(), f"Missing candidates file: {cand_rel}"

    # Run the first preflight job (--dry-run) directly to prove CLI compatibility
    preflight_argv = jobs[0]["argv"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(
        [sys.executable, *preflight_argv],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_gwaya_sandbox_security_and_zero_stub_hygiene() -> None:
    sys.path.insert(0, str(REPO_ROOT / "third_party" / "gwaya"))
    from ast_audit import ZeroStubAudit  # type: ignore[import-not-found]

    src = SANDBOX_PATH.read_text(encoding="utf-8")
    assert ZeroStubAudit.audit_python_code(src).is_clean is True
    scanner = PRSecurityScanner()
    assert scanner.scan_python_ast_security(str(SANDBOX_PATH.relative_to(REPO_ROOT)), src) == []
