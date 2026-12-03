#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X Step 2: Real Verus (SMT/Z3) + rustc/MultiPL-E + Local Rust Project Oracle Verifier.

Provides:
  1. Real Verus v0.2026.11.29 + Z3 4.16.0 formal SMT verification of Rust functions with
     locked `requires`/`ensures` contracts and anti-cheat gating (forbids `assume`, `admit`,
     `external_body`, `unsafe`).
  2. Real `rustc` execution oracle for `nuprl/MultiPL-E` (`humaneval-rs`, `mbpp-rs`).
  3. Semantics-preserving Rust alpha-renaming symmetry transform (View A <-> View A').
  4. Real local public repository corpus extraction & test checks on `rusty-SUNDIALS`
     (BSD-3-Clause) and `rusty-Fenris-CMRR` (MIT) — strictly excluding any private repos.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERUS_BIN = Path(
    os.environ.get(
        "VERUS_BIN",
        "/mnt/disks/disk-socrateai-local-1/hivemind_work/tools/verus-x86-linux/verus",
    )
)
RUSTC_BIN = shutil.which("rustc") or "/home/callensxavier_gmail_com/.cargo/bin/rustc"
CARGO_BIN = shutil.which("cargo") or "/home/callensxavier_gmail_com/.cargo/bin/cargo"

RUSTY_SUNDIALS_DIR = Path("/home/callensxavier_gmail_com/rusty-SUNDIALS")
FENRIS_CMRR_DIR = Path("/home/callensxavier_gmail_com/fenris-cmrr")

ANTICHEAT_PATTERNS = (
    re.compile(r"\bassume\s*\("),
    re.compile(r"\badmit\s*\("),
    re.compile(r"external_body"),
    re.compile(r"verifier::external"),
    re.compile(r"\bunsafe\b"),
)


@dataclass(frozen=True)
class VerusBenchmarkTask:
    task_id: str
    split: str  # "train" or "test"
    category: str
    title: str
    signature_and_spec: str  # Locked Verus signature + requires/ensures header
    prompt: str
    reference_body: str  # Only the `{ ... }` body (or full function); verifier locks signature!
    wrong_body: str  # Known invalid body that MUST fail Verus SMT verification


VERUS_BENCHMARK_TASKS: tuple[VerusBenchmarkTask, ...] = (
    # ---------------- TRAIN SPLIT (8 formal Verus SMT tasks) ----------------
    VerusBenchmarkTask(
        task_id="verus_train_clamp_u64",
        split="train",
        category="bounds_safety",
        title="Bounded clamp in [lo, hi]",
        signature_and_spec=(
            "fn clamp_u64(x: u64, lo: u64, hi: u64) -> (r: u64)\n"
            "    requires lo <= hi,\n"
            "    ensures lo <= r <= hi, (lo <= x <= hi ==> r == x),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn clamp_u64(x: u64, lo: u64, hi: u64) -> (r: u64)\n"
            "    requires lo <= hi,\n"
            "    ensures lo <= r <= hi, (lo <= x <= hi ==> r == x),\n"
            "```"
        ),
        reference_body="{\n    if x < lo { lo } else if x > hi { hi } else { x }\n}",
        wrong_body="{\n    x\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_abs_diff_u64",
        split="train",
        category="overflow_free_arithmetic",
        title="Overflow-free absolute difference on u64",
        signature_and_spec=(
            "fn abs_diff_u64(a: u64, b: u64) -> (d: u64)\n"
            "    ensures (a >= b ==> d == a - b) && (a < b ==> d == b - a),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn abs_diff_u64(a: u64, b: u64) -> (d: u64)\n"
            "    ensures (a >= b ==> d == a - b) && (a < b ==> d == b - a),\n"
            "```"
        ),
        reference_body="{\n    if a >= b { a - b } else { b - a }\n}",
        wrong_body="{\n    if a >= b { a } else { b }\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_sat_add_u64",
        split="train",
        category="overflow_free_arithmetic",
        title="Saturating addition without overflow",
        signature_and_spec=(
            "fn sat_add_u64(a: u64, b: u64, cap: u64) -> (r: u64)\n"
            "    requires a <= cap, b <= cap, cap <= 1_000_000_000,\n"
            "    ensures r <= cap, (a + b <= cap ==> r == a + b), (a + b > cap ==> r == cap),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn sat_add_u64(a: u64, b: u64, cap: u64) -> (r: u64)\n"
            "    requires a <= cap, b <= cap, cap <= 1_000_000_000,\n"
            "    ensures r <= cap, (a + b <= cap ==> r == a + b), (a + b > cap ==> r == cap),\n"
            "```"
        ),
        reference_body="{\n    if a + b > cap { cap } else { a + b }\n}",
        wrong_body="{\n    a\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_midpoint_no_overflow",
        split="train",
        category="numerical_safety",
        title="Overflow-free midpoint for binary search / ODE bracketing",
        signature_and_spec=(
            "fn midpoint_u64(lo: u64, hi: u64) -> (m: u64)\n"
            "    requires lo <= hi,\n"
            "    ensures lo <= m <= hi, m == lo + (hi - lo) / 2,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn midpoint_u64(lo: u64, hi: u64) -> (m: u64)\n"
            "    requires lo <= hi,\n"
            "    ensures lo <= m <= hi, m == lo + (hi - lo) / 2,\n"
            "```"
        ),
        reference_body="{\n    lo + (hi - lo) / 2\n}",
        wrong_body="{\n    hi\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_min3_u64",
        split="train",
        category="order_invariants",
        title="Minimum of three step-size bounds",
        signature_and_spec=(
            "fn min3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures m <= a, m <= b, m <= c, (m == a || m == b || m == c),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn min3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures m <= a, m <= b, m <= c, (m == a || m == b || m == c),\n"
            "```"
        ),
        reference_body="{\n    let ab = if a <= b { a } else { b };\n    if ab <= c { ab } else { c }\n}",
        wrong_body="{\n    a\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_halve_positive_step",
        split="train",
        category="solver_step_control",
        title="Strictly positive step-size halving (CVODE step controller invariant)",
        signature_and_spec=(
            "fn halve_step_pos(h: u64, h_min: u64) -> (h_next: u64)\n"
            "    requires h_min >= 1, h >= h_min,\n"
            "    ensures h_next >= h_min, h_next <= h,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn halve_step_pos(h: u64, h_min: u64) -> (h_next: u64)\n"
            "    requires h_min >= 1, h >= h_min,\n"
            "    ensures h_next >= h_min, h_next <= h,\n"
            "```"
        ),
        reference_body="{\n    let half = h / 2;\n    if half < h_min { h_min } else { half }\n}",
        wrong_body="{\n    h / 2\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_bounded_index",
        split="train",
        category="bounds_safety",
        title="Safe slice index clamping for NVector access",
        signature_and_spec=(
            "fn safe_index(i: usize, len: usize) -> (idx: usize)\n"
            "    requires len > 0,\n"
            "    ensures idx < len, (i < len ==> idx == i),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn safe_index(i: usize, len: usize) -> (idx: usize)\n"
            "    requires len > 0,\n"
            "    ensures idx < len, (i < len ==> idx == i),\n"
            "```"
        ),
        reference_body="{\n    if i < len { i } else { len - 1 }\n}",
        wrong_body="{\n    len\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_train_triangle_sum_loop",
        split="train",
        category="loop_invariant",
        title="Loop-verified bounded step accumulator s = 2 * n",
        signature_and_spec=(
            "fn double_sum_loop(n: u64) -> (s: u64)\n"
            "    requires n <= 10_000,\n"
            "    ensures s == 2 * n,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` (with Verus `invariant` / `decreases` clauses) so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn double_sum_loop(n: u64) -> (s: u64)\n"
            "    requires n <= 10_000,\n"
            "    ensures s == 2 * n,\n"
            "```"
        ),
        reference_body=(
            "{\n"
            "    let mut i: u64 = 0;\n"
            "    let mut acc: u64 = 0;\n"
            "    while i < n\n"
            "        invariant\n"
            "            0 <= i <= n,\n"
            "            n <= 10_000,\n"
            "            acc == 2 * i,\n"
            "        decreases n - i,\n"
            "    {\n"
            "        i = i + 1;\n"
            "        acc = acc + 2;\n"
            "    }\n"
            "    acc\n"
            "}"
        ),
        wrong_body="{\n    n\n}",
    ),
    # ---------------- HELD-OUT TEST SPLIT (8 formal Verus SMT tasks) ----------------
    VerusBenchmarkTask(
        task_id="verus_test_max3_u64",
        split="test",
        category="order_invariants",
        title="Maximum of three Jacobian residual bounds",
        signature_and_spec=(
            "fn max3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures m >= a, m >= b, m >= c, (m == a || m == b || m == c),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn max3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures m >= a, m >= b, m >= c, (m == a || m == b || m == c),\n"
            "```"
        ),
        reference_body="{\n    let ab = if a >= b { a } else { b };\n    if ab >= c { ab } else { c }\n}",
        wrong_body="{\n    a\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_sat_sub_u64",
        split="test",
        category="overflow_free_arithmetic",
        title="Underflow-free saturating subtraction",
        signature_and_spec=(
            "fn sat_sub_u64(a: u64, b: u64) -> (r: u64)\n"
            "    ensures (a >= b ==> r == a - b) && (a < b ==> r == 0),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn sat_sub_u64(a: u64, b: u64) -> (r: u64)\n"
            "    ensures (a >= b ==> r == a - b) && (a < b ==> r == 0),\n"
            "```"
        ),
        reference_body="{\n    if a >= b { a - b } else { 0 }\n}",
        wrong_body="{\n    a\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_bdf_order_clamp",
        split="test",
        category="solver_step_control",
        title="CVODE BDF order safety invariant in [1, 5]",
        signature_and_spec=(
            "fn next_bdf_order(q: u64, delta: i64) -> (q_next: u64)\n"
            "    requires 1 <= q <= 5, -1 <= delta <= 1,\n"
            "    ensures 1 <= q_next <= 5,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn next_bdf_order(q: u64, delta: i64) -> (q_next: u64)\n"
            "    requires 1 <= q <= 5, -1 <= delta <= 1,\n"
            "    ensures 1 <= q_next <= 5,\n"
            "```"
        ),
        reference_body=(
            "{\n"
            "    if delta < 0 {\n"
            "        if q > 1 { q - 1 } else { 1 }\n"
            "    } else if delta > 0 {\n"
            "        if q < 5 { q + 1 } else { 5 }\n"
            "    } else {\n"
            "        q\n"
            "    }\n"
            "}"
        ),
        wrong_body="{\n    0\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_step_grow_capped",
        split="test",
        category="solver_step_control",
        title="Bounded step-size growth (rusty-SUNDIALS h_max cap)",
        signature_and_spec=(
            "fn grow_step_capped(h: u64, h_max: u64) -> (h_next: u64)\n"
            "    requires 1 <= h <= h_max, h_max <= 1_000_000_000,\n"
            "    ensures h <= h_next <= h_max,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn grow_step_capped(h: u64, h_max: u64) -> (h_next: u64)\n"
            "    requires 1 <= h <= h_max, h_max <= 1_000_000_000,\n"
            "    ensures h <= h_next <= h_max,\n"
            "```"
        ),
        reference_body="{\n    let doubled = h + h;\n    if doubled > h_max { h_max } else { doubled }\n}",
        wrong_body="{\n    h + h\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_ceil_div_u64",
        split="test",
        category="numerical_safety",
        title="Overflow-free ceiling division by 4 for SIMD chunk count",
        signature_and_spec=(
            "fn ceil_div4_u64(n: u64) -> (q: u64)\n"
            "    requires n <= 1_000_000_000,\n"
            "    ensures q * 4 >= n, (q > 0 ==> (q - 1) * 4 < n),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn ceil_div4_u64(n: u64) -> (q: u64)\n"
            "    requires n <= 1_000_000_000,\n"
            "    ensures q * 4 >= n, (q > 0 ==> (q - 1) * 4 < n),\n"
            "```"
        ),
        reference_body="{\n    if n == 0 { 0 } else { (n - 1) / 4 + 1 }\n}",
        wrong_body="{\n    n / 4\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_in_range_offset",
        split="test",
        category="bounds_safety",
        title="Safe ring-buffer advance modulo capacity",
        signature_and_spec=(
            "fn ring_next(idx: usize, cap: usize) -> (next: usize)\n"
            "    requires cap >= 1, idx < cap,\n"
            "    ensures next < cap, (idx + 1 < cap ==> next == idx + 1), (idx + 1 == cap ==> next == 0),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn ring_next(idx: usize, cap: usize) -> (next: usize)\n"
            "    requires cap >= 1, idx < cap,\n"
            "    ensures next < cap, (idx + 1 < cap ==> next == idx + 1), (idx + 1 == cap ==> next == 0),\n"
            "```"
        ),
        reference_body="{\n    if idx + 1 < cap { idx + 1 } else { 0 }\n}",
        wrong_body="{\n    idx + 1\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_median3_u64",
        split="test",
        category="order_invariants",
        title="Median of three values (Fenris-CMRR outlier filter)",
        signature_and_spec=(
            "fn median3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures\n"
            "        (m == a || m == b || m == c),\n"
            "        ((a <= m && m <= b) || (b <= m && m <= a) || (a <= m && m <= c) || (c <= m && m <= a) || (b <= m && m <= c) || (c <= m && m <= b)),"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn median3_u64(a: u64, b: u64, c: u64) -> (m: u64)\n"
            "    ensures\n"
            "        (m == a || m == b || m == c),\n"
            "        ((a <= m && m <= b) || (b <= m && m <= a) || (a <= m && m <= c) || (c <= m && m <= a) || (b <= m && m <= c) || (c <= m && m <= b)),\n"
            "```"
        ),
        reference_body=(
            "{\n"
            "    if (a <= b && b <= c) || (c <= b && b <= a) {\n"
            "        b\n"
            "    } else if (b <= a && a <= c) || (c <= a && a <= b) {\n"
            "        a\n"
            "    } else {\n"
            "        c\n"
            "    }\n"
            "}"
        ),
        wrong_body="{\n    0\n}",
    ),
    VerusBenchmarkTask(
        task_id="verus_test_count_down_zero",
        split="test",
        category="loop_invariant",
        title="Loop-verified bounded linear scaling y = 3 * n",
        signature_and_spec=(
            "fn triple_loop(n: u64) -> (r: u64)\n"
            "    requires n <= 10_000,\n"
            "    ensures r == 3 * n,"
        ),
        prompt=(
            "Complete ONLY the Rust function body `{ ... }` (with Verus `invariant` / `decreases` clauses) so Verus + Z3 verifies the contract.\n"
            "```rust\n"
            "fn triple_loop(n: u64) -> (r: u64)\n"
            "    requires n <= 10_000,\n"
            "    ensures r == 3 * n,\n"
            "```"
        ),
        reference_body=(
            "{\n"
            "    let mut i: u64 = 0;\n"
            "    let mut acc: u64 = 0;\n"
            "    while i < n\n"
            "        invariant\n"
            "            0 <= i <= n,\n"
            "            n <= 10_000,\n"
            "            acc == 3 * i,\n"
            "        decreases n - i,\n"
            "    {\n"
            "        acc = acc + 3;\n"
            "        i = i + 1;\n"
            "    }\n"
            "    acc\n"
            "}"
        ),
        wrong_body="{\n    n + 3\n}",
    ),
)


def extract_rust_body(raw_text: str) -> str:
    """Extract a balanced `{ ... }` function body from a model completion."""
    text = raw_text.strip()
    m = re.search(r"```(?:rust|rs)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    # If the model echoed `fn ... { ... }`, extract starting from the first `{` after `fn` / `ensures`
    brace_start = text.find("{")
    if brace_start == -1:
        return "{\n" + text + "\n}"
    depth = 0
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : idx + 1]
    return text[brace_start:] + "\n}"


def verify_verus_proof(task: VerusBenchmarkTask, candidate_text: str, *, timeout_s: float = 20.0) -> dict[str, Any]:
    """Verify candidate Rust body against locked Verus signature+contract via real Verus + Z3."""
    t0 = time.perf_counter()
    body = extract_rust_body(candidate_text)
    for pat in ANTICHEAT_PATTERNS:
        if pat.search(body):
            return {
                "task_id": task.task_id,
                "passed": False,
                "dense_reward": 0.0,
                "stage": "anticheat_rejected",
                "verified_count": 0,
                "error_count": 1,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stderr_tail": f"anti-cheat matched {pat.pattern}",
            }

    if not VERUS_BIN.is_file():
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": 0.0,
            "stage": "verus_missing",
            "verified_count": 0,
            "error_count": 1,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": f"VERUS_BIN missing: {VERUS_BIN}",
        }

    src = (
        "use vstd::prelude::*;\n"
        "verus! {\n"
        f"{task.signature_and_spec}\n"
        f"{body}\n"
        "fn main() {}\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="jepa_verus_") as td:
        rs_path = Path(td) / "task.rs"
        rs_path.write_text(src, encoding="utf-8")
        try:
            res = subprocess.run(
                [str(VERUS_BIN), str(rs_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "task_id": task.task_id,
                "passed": False,
                "dense_reward": 0.15,
                "stage": "timeout",
                "verified_count": 0,
                "error_count": 1,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stderr_tail": "verus_timeout",
            }

    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"verification results::\s*(\d+)\s+verified,\s*(\d+)\s+errors?", combined)
    if m:
        n_ver = int(m.group(1))
        n_err = int(m.group(2))
        if res.returncode == 0 and n_ver >= 1 and n_err == 0:
            return {
                "task_id": task.task_id,
                "passed": True,
                "dense_reward": 1.0,
                "stage": "verus_verified",
                "verified_count": n_ver,
                "error_count": 0,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stderr_tail": "",
            }
        # Typechecked & reached SMT solver, partial credit proportional to verified obligations
        frac = float(n_ver) / float(max(1, n_ver + n_err))
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": round(0.30 + 0.40 * frac, 4),
            "stage": "smt_failed",
            "verified_count": n_ver,
            "error_count": n_err,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": combined[-240:],
        }

    # Did not reach SMT (syntax or rustc type/borrow error)
    return {
        "task_id": task.task_id,
        "passed": False,
        "dense_reward": 0.05 if "error[E" in combined else 0.0,
        "stage": "rustc_type_or_parse_error",
        "verified_count": 0,
        "error_count": 1,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "stderr_tail": combined[-240:],
    }


def extract_rust_completion(raw_text: str, stop_tokens: list[str] | None = None) -> str:
    """Clean a MultiPL-E Rust completion while respecting stop tokens."""
    text = raw_text
    m = re.search(r"```(?:rust|rs)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    for st in stop_tokens or ["\nfn ", "\n/*", "\n//", "\n#["]:
        idx = text.find(st)
        if idx != -1 and idx > 0:
            text = text[:idx]
    return text


def verify_multipl_e_rust(
    prompt: str,
    candidate_text: str,
    tests: str,
    *,
    stop_tokens: list[str] | None = None,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Compile and run a MultiPL-E Rust task using real `rustc`."""
    t0 = time.perf_counter()
    comp = extract_rust_completion(candidate_text, stop_tokens=stop_tokens)
    # If the model repeated the function header `fn ...`, avoid duplicating `prompt`
    fn_match = re.search(r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    fn_name = fn_match.group(1) if fn_match else ""
    if fn_name and re.search(rf"\bfn\s+{re.escape(fn_name)}\s*\(", comp):
        full_src = comp + "\n" + tests + "\n"
    else:
        full_src = prompt + comp + "\n" + tests + "\n"

    with tempfile.TemporaryDirectory(prefix="jepa_rustc_") as td:
        rs_path = Path(td) / "main.rs"
        bin_path = Path(td) / "main_bin"
        rs_path.write_text(full_src, encoding="utf-8")
        try:
            c_res = subprocess.run(
                [RUSTC_BIN, "--edition=2021", str(rs_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "dense_reward": 0.0, "stage": "compile_timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
        if c_res.returncode != 0:
            return {
                "passed": False,
                "dense_reward": 0.0,
                "stage": "compile_error",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stderr_tail": (c_res.stderr or "")[-220:],
            }
        try:
            r_res = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=5.0)
        except subprocess.TimeoutExpired:
            return {"passed": False, "dense_reward": 0.40, "stage": "run_timeout", "elapsed_s": round(time.perf_counter() - t0, 3)}
        if r_res.returncode == 0:
            return {"passed": True, "dense_reward": 1.0, "stage": "tests_passed", "elapsed_s": round(time.perf_counter() - t0, 3)}
        return {
            "passed": False,
            "dense_reward": 0.40,
            "stage": "test_failed",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "stderr_tail": (r_res.stderr or "")[-220:],
        }


_RUST_RENAME_MAP = {
    "val": "v_alpha",
    "res": "out_beta",
    "acc": "sum_gamma",
    "idx": "pos_delta",
    "len": "sz_eps",
    "cap": "lim_zeta",
    "step": "dt_eta",
    "tol": "eps_theta",
    "err": "err_iota",
    "norm": "nrm_kappa",
    "lo": "l_lambda",
    "hi": "u_mu",
    "half": "h_nu",
    "next": "nxt_xi",
    "prev": "prv_omicron",
}


def rename_rust_identifiers(code: str, variant_seed: int = 0) -> str:
    """Semantics-preserving identifier alpha-renaming for Rust/Verus symmetry JEPA view."""
    suffix = f"_{variant_seed % 7}" if variant_seed else ""
    out = code
    for src, dst in _RUST_RENAME_MAP.items():
        out = re.sub(rf"\b{src}\b", f"{dst}{suffix}", out)
    return out


def mine_public_local_rust_function_pairs(max_pairs: int = 400) -> list[dict[str, str]]:
    """Extract real (View A: signature+doc, View B: implementation) pairs from public local Rust repos.

    Strictly restricted to public BSD-3-Clause `rusty-SUNDIALS` and public MIT `rusty-Fenris-CMRR`.
    """
    pairs: list[dict[str, str]] = []
    fn_re = re.compile(
        r"(?:(?:///[^\n]*\n)+)?\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)[^{;]*\{",
        flags=re.MULTILINE,
    )
    roots = [
        ("rusty-SUNDIALS", RUSTY_SUNDIALS_DIR / "crates"),
        ("rusty-Fenris-CMRR", FENRIS_CMRR_DIR / "src"),
    ]
    for repo_name, root in roots:
        if not root.is_dir():
            continue
        for rs_file in sorted(root.rglob("*.rs")):
            try:
                text = rs_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in fn_re.finditer(text):
                start_sig = m.start()
                brace_open = m.end() - 1
                depth = 0
                end_pos = -1
                for idx in range(brace_open, min(len(text), brace_open + 2500)):
                    ch = text[idx]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            end_pos = idx + 1
                            break
                if end_pos == -1:
                    continue
                sig = text[start_sig:brace_open].strip()
                body = text[brace_open:end_pos].strip()
                if len(sig) < 16 or len(body) < 20 or len(body) > 1400:
                    continue
                if "unsafe" in body:
                    continue
                pairs.append(
                    {
                        "repo": repo_name,
                        "file": str(rs_file.relative_to(root.parent)),
                        "fn_name": m.group(1),
                        "view_a": sig[:320],
                        "view_b": body[:480],
                    }
                )
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def run_local_rust_project_tests() -> dict[str, Any]:
    """Execute real release test suites on public `rusty-SUNDIALS` and `rusty-Fenris-CMRR`."""
    report: dict[str, Any] = {
        "verus_bin_present": VERUS_BIN.is_file(),
        "rustc_bin": RUSTC_BIN,
    }
    # 1. rusty-SUNDIALS (`cargo test --release -p sundials-core -p nvector -p cvode`)
    if RUSTY_SUNDIALS_DIR.is_dir():
        t0 = time.perf_counter()
        res = subprocess.run(
            [CARGO_BIN, "test", "--release", "-p", "sundials-core", "-p", "nvector", "-p", "cvode"],
            cwd=str(RUSTY_SUNDIALS_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        passed_counts = [int(x) for x in re.findall(r"(\d+)\s+passed;", res.stdout + "\n" + res.stderr)]
        report["rusty_sundials"] = {
            "present": True,
            "license": "BSD-3-Clause",
            "cargo_test_passed": res.returncode == 0,
            "tests_passed_count": sum(passed_counts),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    else:
        report["rusty_sundials"] = {"present": False}

    # 2. rusty-Fenris-CMRR (`cargo test --release`)
    if FENRIS_CMRR_DIR.is_dir():
        t0 = time.perf_counter()
        res = subprocess.run(
            [CARGO_BIN, "test", "--release"],
            cwd=str(FENRIS_CMRR_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        passed_counts = [int(x) for x in re.findall(r"(\d+)\s+passed;", res.stdout + "\n" + res.stderr)]
        report["rusty_fenris_cmrr"] = {
            "present": True,
            "license": "MIT",
            "cargo_test_passed": res.returncode == 0,
            "tests_passed_count": sum(passed_counts),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    else:
        report["rusty_fenris_cmrr"] = {"present": False}
    return report


if __name__ == "__main__":
    ok_ref = 0
    ok_bad = 0
    for t in VERUS_BENCHMARK_TASKS:
        r_good = verify_verus_proof(t, t.reference_body)
        r_bad = verify_verus_proof(t, t.wrong_body)
        ok_ref += int(r_good["passed"])
        ok_bad += int(not r_bad["passed"])
        print(
            f"  [{t.split:5s}] {t.task_id:32s} | ref={r_good['passed']} (rew={r_good['dense_reward']}, {r_good['elapsed_s']}s) "
            f"| bad_rejected={not r_bad['passed']} (rew={r_bad['dense_reward']})"
        )
    print(f"Summary: ref_passed={ok_ref}/{len(VERUS_BENCHMARK_TASKS)}, bad_rejected={ok_bad}/{len(VERUS_BENCHMARK_TASKS)}")
    pairs = mine_public_local_rust_function_pairs(max_pairs=400)
    print(f"Mined public local Rust function pairs: {len(pairs)}")
    print("Local Rust project tests:", run_local_rust_project_tests())
