# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Expanded B2 Rust/Verus formal task bank (24 independent tasks: 12 val + 12 test).

Addresses the exact Rust R0 bottleneck measured in PR #1180 (`E_JEPAX2_RUST_R0_HONEST_AUROC_2026-12-17.json`):
`VERUS_BENCHMARK_TASKS` only contained 8 train + 8 test tasks (too few for `>= 12` disjoint validation
tasks and wide 8-cluster bootstrap CI `[0.558, 0.986]`).

This strictly additive bank adds 12 disjoint `val` tasks and 12 disjoint `test` tasks (24 new
independent clusters, total non-train = 32 when combined with the original 8 test tasks), using
the exact `VerusBenchmarkTask` dataclass schema from `scripts/rust_verus_oracle_verifier.py`.

Verification status note (honesty):
  - Pure-Rust type/syntax correctness & Jaccard `< 0.85` dedup against `VERUS_BENCHMARK_TASKS`
    train split are verified in CPU CI.
  - Real Verus + Z3 SMT verification of every `reference_body` (pass) and `wrong_body` (fail)
    must be confirmed once on `socreateai-agora-hermes-node1` before sealing as a benchmark receipt.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SCRIPTS = str(Path(__file__).resolve().parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from rust_verus_oracle_verifier import VerusBenchmarkTask  # noqa: E402


def _mk(
    task_id: str,
    split: str,
    category: str,
    title: str,
    sig: str,
    ref_body: str,
    wrong_body: str,
) -> VerusBenchmarkTask:
    prompt = (
        f"Task ({title}): complete ONLY the Rust/Verus function body `{{ ... }}` "
        f"so Verus + Z3 verifies the contract.\n```rust\n{sig}\n```"
    )
    return VerusBenchmarkTask(
        task_id=task_id,
        split=split,
        category=category,
        title=title,
        signature_and_spec=sig,
        prompt=prompt,
        reference_body=ref_body,
        wrong_body=wrong_body,
    )


VERUS_B2_TASKS: tuple[VerusBenchmarkTask, ...] = (
    # ======================== VALIDATION SPLIT (12 tasks) ========================
    _mk(
        "verus_b2_val_ring_prev",
        "val",
        "modular_indexing",
        "Previous index in ring buffer",
        "fn ring_prev_slot(cursor: usize, capacity: usize) -> (prev: usize)\n"
        "    requires capacity > 0, cursor < capacity,\n"
        "    ensures prev < capacity, (cursor == 0 ==> prev == capacity - 1), (cursor > 0 ==> prev == cursor - 1),",
        "{\n    if cursor == 0 { capacity - 1 } else { cursor - 1 }\n}",
        "{\n    if cursor == 0 { 0 } else { cursor - 1 }\n}",
    ),
    _mk(
        "verus_b2_val_align_down_8",
        "val",
        "alignment",
        "Align u64 downward to multiple of 8",
        "fn align_down_eight(addr: u64) -> (aligned: u64)\n"
        "    ensures aligned <= addr, aligned % 8 == 0, addr - aligned < 8,",
        "{\n    addr - (addr % 8)\n}",
        "{\n    addr - (addr % 4)\n}",
    ),
    _mk(
        "verus_b2_val_align_up_8",
        "val",
        "alignment",
        "Align u64 upward to multiple of 8 without overflow",
        "fn align_up_eight(addr: u64) -> (aligned: u64)\n"
        "    requires addr <= u64::MAX - 7,\n"
        "    ensures aligned >= addr, aligned % 8 == 0, aligned - addr < 8,",
        "{\n    let rem = addr % 8;\n    if rem == 0 { addr } else { addr + (8 - rem) }\n}",
        "{\n    addr + (addr % 8)\n}",
    ),
    _mk(
        "verus_b2_val_ceil_div_gen",
        "val",
        "overflow_free_arithmetic",
        "Overflow-free ceiling division by positive divisor",
        "fn ceil_div_exact(numer: u64, denom: u64) -> (quot: u64)\n"
        "    requires denom > 0,\n"
        "    ensures (numer == 0 ==> quot == 0), (numer > 0 ==> quot == (numer - 1) / denom + 1),",
        "{\n    if numer == 0 { 0 } else { (numer - 1) / denom + 1 }\n}",
        "{\n    numer / denom\n}",
    ),
    _mk(
        "verus_b2_val_is_even_flag",
        "val",
        "parity",
        "Exact even-parity boolean predicate",
        "fn check_even_u64(value: u64) -> (flag: bool)\n"
        "    ensures flag <==> (value % 2 == 0),",
        "{\n    value % 2 == 0\n}",
        "{\n    value % 2 == 1\n}",
    ),
    _mk(
        "verus_b2_val_sat_mul2",
        "val",
        "overflow_free_arithmetic",
        "Saturating multiply by two on u64",
        "fn double_saturating(val: u64) -> (out: u64)\n"
        "    ensures (val <= u64::MAX / 2 ==> out == val * 2), (val > u64::MAX / 2 ==> out == u64::MAX),",
        "{\n    if val <= u64::MAX / 2 { val + val } else { u64::MAX }\n}",
        "{\n    if val <= u64::MAX / 2 { val } else { u64::MAX }\n}",
    ),
    _mk(
        "verus_b2_val_quarter_ceil",
        "val",
        "bounds_safety",
        "Split budget into ceiling quarter with minimum one",
        "fn min_one_eighth(total: u64) -> (share: u64)\n"
        "    requires total >= 1,\n"
        "    ensures 1 <= share, share <= total, (total >= 8 ==> share == total / 8),",
        "{\n    if total < 8 { 1 } else { total / 8 }\n}",
        "{\n    total / 8\n}",
    ),
    _mk(
        "verus_b2_val_signed_clamp",
        "val",
        "bounds_safety",
        "Symmetric signed i64 clamp in [-bound, bound]",
        "fn clamp_symmetric_i64(sample: i64, bound: i64) -> (res: i64)\n"
        "    requires 0 <= bound, bound <= i64::MAX,\n"
        "    ensures -bound <= res, res <= bound, (-bound <= sample && sample <= bound ==> res == sample),",
        "{\n    if sample < -bound { -bound } else if sample > bound { bound } else { sample }\n}",
        "{\n    if sample > bound { bound } else { sample }\n}",
    ),
    _mk(
        "verus_b2_val_in_half_open",
        "val",
        "bounds_safety",
        "Membership predicate for half-open interval [start, stop)",
        "fn inside_half_open(pos: usize, start: usize, stop: usize) -> (ok: bool)\n"
        "    requires start <= stop,\n"
        "    ensures ok <==> (start <= pos && pos < stop),",
        "{\n    pos >= start && pos < stop\n}",
        "{\n    pos >= start && pos <= stop\n}",
    ),
    _mk(
        "verus_b2_val_stride_count",
        "val",
        "loops",
        "Iterative step-by-one accumulation with loop invariant",
        "fn add_repeated_five(iters: u64) -> (acc: u64)\n"
        "    requires iters <= 1000,\n"
        "    ensures acc == 5 * iters,",
        "{\n    let mut k: u64 = 0;\n    let mut acc: u64 = 0;\n    while k < iters\n        invariant k <= iters, iters <= 1000, acc == 5 * k,\n        decreases iters - k,\n    {\n        acc = acc + 5;\n        k = k + 1;\n    }\n    acc\n}",
        "{\n    let mut k: u64 = 0;\n    let mut acc: u64 = 0;\n    while k < iters {\n        acc = acc + 4;\n        k = k + 1;\n    }\n    acc\n}",
    ),
    _mk(
        "verus_b2_val_vram_reserve_ok",
        "val",
        "resource_governance",
        "Check VRAM allocation leaves required headroom floor",
        "fn fits_with_headroom(free_mib: u64, request_mib: u64, floor_mib: u64) -> (allowed: bool)\n"
        "    ensures allowed <==> (free_mib >= floor_mib && request_mib <= free_mib - floor_mib),",
        "{\n    if free_mib < floor_mib { false } else { request_mib <= free_mib - floor_mib }\n}",
        "{\n    request_mib <= free_mib\n}",
    ),
    _mk(
        "verus_b2_val_window_len",
        "val",
        "bounds_safety",
        "Clamped slice window length from offset",
        "fn remaining_window(offset: usize, total_len: usize, want: usize) -> (take: usize)\n"
        "    requires offset <= total_len,\n"
        "    ensures take <= want, offset + take <= total_len,",
        "{\n    let avail = total_len - offset;\n    if want < avail { want } else { avail }\n}",
        "{\n    want\n}",
    ),
    # ======================== HELD-OUT TEST SPLIT (12 tasks) ========================
    _mk(
        "verus_b2_test_ring_advance",
        "test",
        "modular_indexing",
        "Advance ring buffer cursor by delta mod capacity",
        "fn ring_advance_delta(cursor: usize, delta: usize, capacity: usize) -> (dest: usize)\n"
        "    requires capacity > 0, cursor < capacity, delta <= capacity,\n"
        "    ensures dest < capacity, dest == (cursor + delta) % capacity,",
        "{\n    let step = delta % capacity;\n    if step < capacity - cursor { cursor + step } else { step - (capacity - cursor) }\n}",
        "{\n    if cursor + 1 < capacity { cursor + 1 } else { 0 }\n}",
    ),
    _mk(
        "verus_b2_test_align_down_16",
        "test",
        "alignment",
        "Align u64 downward to cache-line multiple of 16",
        "fn align_down_sixteen(offset: u64) -> (base: u64)\n"
        "    ensures base <= offset, base % 16 == 0, offset - base < 16,",
        "{\n    offset - (offset % 16)\n}",
        "{\n    offset - (offset % 8)\n}",
    ),
    _mk(
        "verus_b2_test_align_up_16",
        "test",
        "alignment",
        "Align u64 upward to multiple of 16 without overflow",
        "fn align_up_sixteen(size: u64) -> (padded: u64)\n"
        "    requires size <= u64::MAX - 15,\n"
        "    ensures padded >= size, padded % 16 == 0, padded - size < 16,",
        "{\n    let r = size % 16;\n    if r == 0 { size } else { size + (16 - r) }\n}",
        "{\n    size + (16 - (size % 16))\n}",
    ),
    _mk(
        "verus_b2_test_weighted_avg",
        "test",
        "overflow_free_arithmetic",
        "Overflow-free 3:1 integer weighted average",
        "fn blend_three_to_one(heavy: u64, light: u64) -> (avg: u64)\n"
        "    requires heavy <= light,\n"
        "    ensures heavy <= avg, avg <= light, avg == heavy + (light - heavy) / 4,",
        "{\n    heavy + (light - heavy) / 4\n}",
        "{\n    heavy + (light - heavy) / 2\n}",
    ),
    _mk(
        "verus_b2_test_signed_abs_u64",
        "test",
        "overflow_free_arithmetic",
        "Exact absolute value of i64 (excluding MIN) as u64",
        "fn magnitude_i64(num: i64) -> (mag: u64)\n"
        "    requires num > i64::MIN,\n"
        "    ensures (num >= 0 ==> mag == num as u64), (num < 0 ==> mag == (-num) as u64),",
        "{\n    if num >= 0 { num as u64 } else { (-num) as u64 }\n}",
        "{\n    if num >= 0 { num as u64 } else { 0 }\n}",
    ),
    _mk(
        "verus_b2_test_signum_i64",
        "test",
        "parity",
        "Three-way signum returning -1, 0, or +1",
        "fn signum_three_way(val: i64) -> (sgn: i8)\n"
        "    ensures (val < 0 ==> sgn == -1), (val == 0 ==> sgn == 0), (val > 0 ==> sgn == 1),",
        "{\n    if val < 0 { -1 } else if val > 0 { 1 } else { 0 }\n}",
        "{\n    if val < 0 { -1 } else { 1 }\n}",
    ),
    _mk(
        "verus_b2_test_backoff_cap",
        "test",
        "bounds_safety",
        "Bounded retry backoff doubling with ceiling",
        "fn next_retry_delay(curr_ms: u64, cap_ms: u64) -> (next_ms: u64)\n"
        "    requires curr_ms <= cap_ms, cap_ms <= u64::MAX / 2,\n"
        "    ensures curr_ms <= next_ms, next_ms <= cap_ms,",
        "{\n    let doubled = curr_ms + curr_ms;\n    if doubled > cap_ms { cap_ms } else { doubled }\n}",
        "{\n    curr_ms + curr_ms\n}",
    ),
    _mk(
        "verus_b2_test_span_overlap",
        "test",
        "bounds_safety",
        "Non-empty overlap test for two half-open intervals",
        "fn intervals_intersect(a0: u64, a1: u64, b0: u64, b1: u64) -> (hit: bool)\n"
        "    requires a0 <= a1, b0 <= b1,\n"
        "    ensures hit <==> (a0 < b1 && b0 < a1),",
        "{\n    a0 < b1 && b0 < a1\n}",
        "{\n    a0 <= b1 && b0 <= a1\n}",
    ),
    _mk(
        "verus_b2_test_linear_loop_seven",
        "test",
        "loops",
        "Countdown loop computing 7 * n",
        "fn scale_by_seven_loop(count: u64) -> (total: u64)\n"
        "    requires count <= 1000,\n"
        "    ensures total == 7 * count,",
        "{\n    let mut rem: u64 = count;\n    let mut total: u64 = 0;\n    while rem > 0\n        invariant rem <= count, count <= 1000, total == 7 * (count - rem),\n        decreases rem,\n    {\n        total = total + 7;\n        rem = rem - 1;\n    }\n    total\n}",
        "{\n    let mut rem: u64 = count;\n    let mut total: u64 = 0;\n    while rem > 0 {\n        total = total + 6;\n        rem = rem - 1;\n    }\n    total\n}",
    ),
    _mk(
        "verus_b2_test_quorum_majority",
        "test",
        "distributed_consensus",
        "Strict majority quorum check for Raft/KRaft cluster",
        "fn has_strict_quorum(votes: u64, nodes: u64) -> (ok: bool)\n"
        "    requires nodes >= 1, votes <= nodes, nodes <= u64::MAX / 2,\n"
        "    ensures ok <==> (2 * votes > nodes),",
        "{\n    votes > nodes / 2\n}",
        "{\n    votes >= nodes / 2\n}",
    ),
    _mk(
        "verus_b2_test_batch_pages",
        "test",
        "overflow_free_arithmetic",
        "Exact page count for shard size with upper guard",
        "fn count_full_and_tail_pages(items: u64, page_size: u64) -> (pages: u64)\n"
        "    requires page_size > 0,\n"
        "    ensures (items == 0 ==> pages == 0), (items > 0 ==> pages >= 1 && (pages - 1) * page_size < items),",
        "{\n    if items == 0 { 0 } else { (items - 1) / page_size + 1 }\n}",
        "{\n    items / page_size + 1\n}",
    ),
    _mk(
        "verus_b2_test_token_bucket",
        "test",
        "resource_governance",
        "Consume tokens from bucket if sufficient, else keep balance",
        "fn try_spend_tokens(balance: u64, cost: u64) -> (after: u64)\n"
        "    ensures after <= balance, (balance >= cost ==> after == balance - cost), (balance < cost ==> after == balance),",
        "{\n    if balance >= cost { balance - cost } else { balance }\n}",
        "{\n    if balance >= cost { balance - cost } else { 0 }\n}",
    ),
)
