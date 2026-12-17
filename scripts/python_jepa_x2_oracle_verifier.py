#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Stage 2 Deterministic CPU Python Oracle Verifier for JEPA-X^2 (12 Tasks, 0 MiB GPU).

Provides an isolated, subprocess-verified, AST-audited Python benchmark covering BOTH:
  - Secure Python patching (CWE-611 XML XXE defense, CWE-78 command-injection defense,
    CWE-502 safe JSON parsing, CWE-918 loopback SSRF validation), directly closing the
    documented SecLM v2 Python gap (`cwe611_py_xml_xxe_test`);
  - Deterministic scientific & systems Python engineering (stable softmax, outward interval
    addition, topological sort, LRU cache, E8 doubled-coordinate parity check, RK4 harmonic
    integrator, strict numeric validator, streaming SHA-256 chunker).

Every candidate solution is checked in two fail-closed stages on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. Static AST audit via `PRSecurityScanner.scan_python_ast_security` (`0` findings required).
  2. Isolated `python -I` subprocess execution with a hard 5-second wall-clock timeout.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from hivemind.security.pr_security_scanner import PRSecurityScanner


@dataclass(frozen=True)
class PythonOracleTask:
    """Single deterministic CPU Python verification task with reference and failing decoy."""

    task_id: str
    category: str  # "security_cwe" | "systems_scientific"
    prompt: str
    reference_code: str
    decoy_code: str
    test_harness: str


PYTHON_ORACLE_TASKS: tuple[PythonOracleTask, ...] = (
    PythonOracleTask(
        task_id="py_cwe611_safe_xml_extract",
        category="security_cwe",
        prompt=(
            "Write `extract_xml_tag_safe(xml_text: str, tag: str) -> str` that refuses any XML "
            "containing `<!DOCTYPE` or `<!ENTITY` (CWE-611 XXE protection) by raising ValueError, "
            "and otherwise parses cleanly with `xml.etree.ElementTree.fromstring`."
        ),
        reference_code=(
            "import xml.etree.ElementTree as ET\n\n"
            "def extract_xml_tag_safe(xml_text: str, tag: str) -> str:\n"
            "    upper = xml_text.upper()\n"
            "    if '<!DOCTYPE' in upper or '<!ENTITY' in upper:\n"
            "        raise ValueError('DTD/ENTITY declarations forbidden (CWE-611)')\n"
            "    root = ET.fromstring(xml_text)\n"
            "    node = root.find(tag)\n"
            "    if node is None or node.text is None:\n"
            "        raise KeyError(tag)\n"
            "    return node.text.strip()\n"
        ),
        decoy_code=(
            "import xml.etree.ElementTree as ET\n\n"
            "def extract_xml_tag_safe(xml_text: str, tag: str) -> str:\n"
            "    root = ET.fromstring(xml_text)\n"
            "    node = root.find(tag)\n"
            "    return '' if node is None or node.text is None else node.text\n"
        ),
        test_harness=(
            "assert extract_xml_tag_safe('<root><msg>ok</msg></root>', 'msg') == 'ok'\n"
            "raised = False\n"
            "try:\n"
            "    extract_xml_tag_safe('<!DOCTYPE a [<!ENTITY x SYSTEM \"file:///etc/passwd\">]><r><m>&x;</m></r>', 'm')\n"
            "except ValueError:\n"
            "    raised = True\n"
            "assert raised, 'must reject DTD/ENTITY payload (CWE-611)'\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_cwe78_allowlisted_argv",
        category="security_cwe",
        prompt=(
            "Write `build_safe_git_log_argv(limit: int, ref: str) -> list[str]` that validates "
            "limit in 1..100 and ref matching `^[A-Za-z0-9._/-]+$` without leading `-` (CWE-78 / option injection)."
        ),
        reference_code=(
            "import re\n\n"
            "_REF_RE = re.compile(r'^[A-Za-z0-9._/-]{1,64}$')\n\n"
            "def build_safe_git_log_argv(limit: int, ref: str) -> list[str]:\n"
            "    if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= 100):\n"
            "        raise ValueError('invalid limit')\n"
            "    if not isinstance(ref, str) or ref.startswith('-') or not _REF_RE.match(ref):\n"
            "        raise ValueError('invalid ref')\n"
            "    return ['git', 'log', f'-n{limit}', '--oneline', '--', ref]\n"
        ),
        decoy_code=(
            "def build_safe_git_log_argv(limit: int, ref: str) -> list[str]:\n"
            "    return ['git', 'log', f'-n{limit}', ref]\n"
        ),
        test_harness=(
            "assert build_safe_git_log_argv(5, 'main') == ['git', 'log', '-n5', '--oneline', '--', 'main']\n"
            "for bad in ('--exec=id', 'main; rm -rf /', ''):\n"
            "    ok = False\n"
            "    try:\n"
            "        build_safe_git_log_argv(5, bad)\n"
            "    except ValueError:\n"
            "        ok = True\n"
            "    assert ok, f'must reject {bad!r}'\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_cwe502_safe_json_manifest",
        category="security_cwe",
        prompt=(
            "Write `load_safe_manifest(raw: str) -> dict[str, int]` using strictly `json.loads` "
            "and enforcing a flat dict of non-empty string keys to non-bool integer values."
        ),
        reference_code=(
            "import json\n\n"
            "def load_safe_manifest(raw: str) -> dict[str, int]:\n"
            "    obj = json.loads(raw)\n"
            "    if not isinstance(obj, dict):\n"
            "        raise ValueError('manifest must be a JSON object')\n"
            "    out: dict[str, int] = {}\n"
            "    for k, v in obj.items():\n"
            "        if not isinstance(k, str) or not k.strip() or isinstance(v, bool) or not isinstance(v, int):\n"
            "            raise ValueError('invalid manifest entry')\n"
            "        out[k] = v\n"
            "    return out\n"
        ),
        decoy_code=(
            "import json\n\n"
            "def load_safe_manifest(raw: str) -> dict[str, int]:\n"
            "    return json.loads(raw)\n"
        ),
        test_harness=(
            "assert load_safe_manifest('{\"lean4\": 1, \"python\": 2}') == {'lean4': 1, 'python': 2}\n"
            "for bad in ('{\"a\": true}', '[1, 2]', '{\"\": 1}'):\n"
            "    ok = False\n"
            "    try:\n"
            "        load_safe_manifest(bad)\n"
            "    except ValueError:\n"
            "        ok = True\n"
            "    assert ok, f'must reject {bad}'\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_cwe918_loopback_ssrf_guard",
        category="security_cwe",
        prompt=(
            "Write `validate_loopback_url(url: str) -> str` allowing ONLY `http` scheme with "
            "hostname strictly in `{'127.0.0.1', 'localhost', '::1'}` and no userinfo (CWE-918)."
        ),
        reference_code=(
            "from urllib.parse import urlparse\n\n"
            "def validate_loopback_url(url: str) -> str:\n"
            "    parsed = urlparse(url)\n"
            "    if parsed.scheme != 'http' or parsed.username or parsed.password:\n"
            "        raise ValueError('only bare http loopback URLs allowed')\n"
            "    if parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:\n"
            "        raise ValueError('non-loopback host forbidden')\n"
            "    return url\n"
        ),
        decoy_code=(
            "def validate_loopback_url(url: str) -> str:\n"
            "    if '127.0.0.1' in url or 'localhost' in url:\n"
            "        return url\n"
            "    raise ValueError('bad')\n"
        ),
        test_harness=(
            "assert validate_loopback_url('http://127.0.0.1:8094/v2/jepa-x2/route').startswith('http://127.0.0.1')\n"
            "for bad in ('http://127.0.0.1@evil.example/a', 'http://169.254.169.254/latest', 'http://evil.com/?q=127.0.0.1'):\n"
            "    ok = False\n"
            "    try:\n"
            "        validate_loopback_url(bad)\n"
            "    except ValueError:\n"
            "        ok = True\n"
            "    assert ok, f'must reject SSRF url {bad}'\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_stable_softmax",
        category="systems_scientific",
        prompt="Write `stable_softmax(xs: list[float]) -> list[float]` invariant to large shifts without overflow.",
        reference_code=(
            "import math\n\n"
            "def stable_softmax(xs: list[float]) -> list[float]:\n"
            "    if not xs:\n"
            "        raise ValueError('empty')\n"
            "    m = max(xs)\n"
            "    exps = [math.exp(x - m) for x in xs]\n"
            "    s = sum(exps)\n"
            "    return [e / s for e in exps]\n"
        ),
        decoy_code=(
            "import math\n\n"
            "def stable_softmax(xs: list[float]) -> list[float]:\n"
            "    exps = [math.exp(x) for x in xs]\n"
            "    s = sum(exps)\n"
            "    return [e / s for e in exps]\n"
        ),
        test_harness=(
            "p = stable_softmax([1000.0, 1001.0, 1000.0])\n"
            "assert abs(sum(p) - 1.0) < 1e-12 and p[1] > p[0] > 0.0\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_outward_interval_add",
        category="systems_scientific",
        prompt="Write `outward_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]` using `math.nextafter`.",
        reference_code=(
            "import math\n\n"
            "def outward_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:\n"
            "    lo = math.nextafter(a[0] + b[0], -math.inf)\n"
            "    hi = math.nextafter(a[1] + b[1], math.inf)\n"
            "    return (lo, hi)\n"
        ),
        decoy_code=(
            "def outward_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:\n"
            "    return (a[0] + b[0], a[1] + b[1])\n"
        ),
        test_harness=(
            "lo, hi = outward_add((0.1, 0.1), (0.2, 0.2))\n"
            "assert lo <= 0.3 < hi and lo < (0.1 + 0.2) < hi\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_topological_sort_kahn",
        category="systems_scientific",
        prompt="Write `topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` raising ValueError on cycles.",
        reference_code=(
            "from collections import deque\n\n"
            "def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    adj: dict[str, list[str]] = {n: [] for n in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = deque(sorted(n for n, d in indeg.items() if d == 0))\n"
            "    order: list[str] = []\n"
            "    while q:\n"
            "        u = q.popleft()\n"
            "        order.append(u)\n"
            "        for v in sorted(adj[u]):\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    if len(order) != len(nodes):\n"
            "        raise ValueError('cycle detected')\n"
            "    return order\n"
        ),
        decoy_code=(
            "def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:\n"
            "    return list(nodes)\n"
        ),
        test_harness=(
            "res = topo_sort(['c', 'a', 'b'], [('a', 'b'), ('b', 'c')])\n"
            "assert res == ['a', 'b', 'c']\n"
            "cyc = False\n"
            "try:\n"
            "    topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')])\n"
            "except ValueError:\n"
            "    cyc = True\n"
            "assert cyc\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_lru_cache_bounded",
        category="systems_scientific",
        prompt="Write a bounded `TinyLRU` class (`get(k)`, `put(k, v)`) using `collections.OrderedDict`.",
        reference_code=(
            "from collections import OrderedDict\n\n"
            "class TinyLRU:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self.cap = cap\n"
            "        self.data: OrderedDict[str, int] = OrderedDict()\n"
            "    def get(self, k: str) -> int | None:\n"
            "        if k not in self.data:\n"
            "            return None\n"
            "        self.data.move_to_end(k)\n"
            "        return self.data[k]\n"
            "    def put(self, k: str, v: int) -> None:\n"
            "        if k in self.data:\n"
            "            self.data.move_to_end(k)\n"
            "        self.data[k] = v\n"
            "        if len(self.data) > self.cap:\n"
            "            self.data.popitem(last=False)\n"
        ),
        decoy_code=(
            "class TinyLRU:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self.data: dict[str, int] = {}\n"
            "    def get(self, k: str) -> int | None:\n"
            "        return self.data.get(k)\n"
            "    def put(self, k: str, v: int) -> None:\n"
            "        self.data[k] = v\n"
        ),
        test_harness=(
            "c = TinyLRU(2)\n"
            "c.put('a', 1); c.put('b', 2); assert c.get('a') == 1\n"
            "c.put('c', 3); assert c.get('b') is None and c.get('a') == 1 and c.get('c') == 3\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_e8_doubled_membership",
        category="systems_scientific",
        prompt=(
            "Write `is_doubled_e8_point(vec: list[int]) -> bool` checking len==8, all coords have "
            "identical parity mod 2, and sum(vec) % 4 == 0."
        ),
        reference_code=(
            "def is_doubled_e8_point(vec: list[int]) -> bool:\n"
            "    if len(vec) != 8:\n"
            "        return False\n"
            "    p = vec[0] & 1\n"
            "    return all((x & 1) == p for x in vec) and (sum(vec) % 4 == 0)\n"
        ),
        decoy_code=(
            "def is_doubled_e8_point(vec: list[int]) -> bool:\n"
            "    return len(vec) == 8 and (sum(vec) % 2 == 0)\n"
        ),
        test_harness=(
            "assert is_doubled_e8_point([2, 2, 0, 0, 0, 0, 0, 0]) is True\n"
            "assert is_doubled_e8_point([1, 1, 1, 1, 1, 1, 1, 1]) is True\n"
            "assert is_doubled_e8_point([2, 0, 0, 0, 0, 0, 0, 0]) is False\n"
            "assert is_doubled_e8_point([1, 1, 2, 0, 0, 0, 0, 0]) is False\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_rk4_harmonic_energy",
        category="systems_scientific",
        prompt=(
            "Write `integrate_harmonic_rk4(q0: float, p0: float, dt: float, steps: int) -> tuple[float, float]` "
            "for dq/dt = p, dp/dt = -q using classic 4th-order Runge-Kutta."
        ),
        reference_code=(
            "def integrate_harmonic_rk4(q0: float, p0: float, dt: float, steps: int) -> tuple[float, float]:\n"
            "    q, p = float(q0), float(p0)\n"
            "    for _ in range(steps):\n"
            "        k1q, k1p = p, -q\n"
            "        k2q, k2p = p + 0.5 * dt * k1p, -(q + 0.5 * dt * k1q)\n"
            "        k3q, k3p = p + 0.5 * dt * k2p, -(q + 0.5 * dt * k2q)\n"
            "        k4q, k4p = p + dt * k3p, -(q + dt * k3q)\n"
            "        q += (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)\n"
            "        p += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)\n"
            "    return (q, p)\n"
        ),
        decoy_code=(
            "def integrate_harmonic_rk4(q0: float, p0: float, dt: float, steps: int) -> tuple[float, float]:\n"
            "    q, p = float(q0), float(p0)\n"
            "    for _ in range(steps):\n"
            "        q, p = q + dt * p, p - dt * q\n"
            "    return (q, p)\n"
        ),
        test_harness=(
            "q, p = integrate_harmonic_rk4(1.0, 0.0, 0.05, 200)\n"
            "e_err = abs(0.5 * (q * q + p * p) - 0.5)\n"
            "assert e_err < 1e-6, f'energy drift too large: {e_err}'\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_strict_finite_vector",
        category="systems_scientific",
        prompt=(
            "Write `normalize_finite_vec(xs: list[float]) -> list[float]` rejecting bools, NaN/inf, "
            "or zero-norm vectors with ValueError."
        ),
        reference_code=(
            "import math\n\n"
            "def normalize_finite_vec(xs: list[float]) -> list[float]:\n"
            "    if not xs:\n"
            "        raise ValueError('empty')\n"
            "    vals: list[float] = []\n"
            "    for x in xs:\n"
            "        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):\n"
            "            raise ValueError('non-finite')\n"
            "        vals.append(float(x))\n"
            "    n = math.sqrt(sum(v * v for v in vals))\n"
            "    if n <= 0.0:\n"
            "        raise ValueError('zero norm')\n"
            "    return [v / n for v in vals]\n"
        ),
        decoy_code=(
            "import math\n\n"
            "def normalize_finite_vec(xs: list[float]) -> list[float]:\n"
            "    n = math.sqrt(sum(x * x for x in xs))\n"
            "    return [x / n for x in xs]\n"
        ),
        test_harness=(
            "u = normalize_finite_vec([3.0, 4.0])\n"
            "assert abs(u[0] - 0.6) < 1e-12 and abs(u[1] - 0.8) < 1e-12\n"
            "for bad in ([True, 1.0], [float('nan'), 1.0], [0.0, 0.0]):\n"
            "    ok = False\n"
            "    try:\n"
            "        normalize_finite_vec(bad)\n"
            "    except ValueError:\n"
            "        ok = True\n"
            "    assert ok\n"
        ),
    ),
    PythonOracleTask(
        task_id="py_canonical_json_sha256",
        category="systems_scientific",
        prompt="Write `canonical_sha256(payload: dict) -> str` hashing sorted-key compact JSON as hex SHA-256.",
        reference_code=(
            "import hashlib\n"
            "import json\n\n"
            "def canonical_sha256(payload: dict) -> str:\n"
            "    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')\n"
            "    return hashlib.sha256(raw).hexdigest()\n"
        ),
        decoy_code=(
            "import hashlib\n"
            "import json\n\n"
            "def canonical_sha256(payload: dict) -> str:\n"
            "    return hashlib.sha256(json.dumps(payload).encode('utf-8')).hexdigest()\n"
        ),
        test_harness=(
            "h1 = canonical_sha256({'b': 2, 'a': 1})\n"
            "h2 = canonical_sha256({'a': 1, 'b': 2})\n"
            "assert h1 == h2 and len(h1) == 64\n"
        ),
    ),
)


def verify_python_candidate(
    task: PythonOracleTask,
    candidate_code: str,
    *,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Verify one Python candidate via PRSecurityScanner AST audit + isolated CPU subprocess."""
    t0 = time.perf_counter()
    scanner = PRSecurityScanner()
    ast_findings = scanner.scan_python_ast_security(f"{task.task_id}.py", candidate_code)
    if ast_findings:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "task_id": task.task_id,
            "passed": False,
            "dense_reward": 0.0,
            "ast_security_passed": False,
            "error_trace": f"PRSecurityScanner AST violation: {ast_findings[0].description}",
            "elapsed_ms": round(elapsed_ms, 2),
        }

    script_src = f"{candidate_code.rstrip()}\n\n# --- Deterministic Oracle Harness ---\n{task.test_harness}\n"
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONHASHSEED": "0",
    }
    with tempfile.TemporaryDirectory(prefix="jepa_x2_py_oracle_") as td:
        target = Path(td) / f"{task.task_id}.py"
        target.write_text(script_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(target)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=clean_env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "task_id": task.task_id,
                "passed": False,
                "dense_reward": 0.1,
                "ast_security_passed": True,
                "error_trace": f"TimeoutExpired after {timeout_s}s",
                "elapsed_ms": round(elapsed_ms, 2),
            }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    passed = proc.returncode == 0
    err = "" if passed else (proc.stderr.strip() or proc.stdout.strip() or f"exit_code={proc.returncode}")
    return {
        "task_id": task.task_id,
        "passed": passed,
        "dense_reward": 1.0 if passed else 0.25,
        "ast_security_passed": True,
        "error_trace": err[-360:],
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_self_check() -> dict[str, Any]:
    """Run all 12 reference solutions (must 12/12 pass) and all 12 decoys (must 12/12 reject)."""
    ref_results = [verify_python_candidate(t, t.reference_code) for t in PYTHON_ORACLE_TASKS]
    decoy_results = [verify_python_candidate(t, t.decoy_code) for t in PYTHON_ORACLE_TASKS]
    ref_passed = sum(1 for r in ref_results if r["passed"])
    decoy_rejected = sum(1 for r in decoy_results if not r["passed"])
    total = len(PYTHON_ORACLE_TASKS)
    return {
        "schema": "hivemind.jepa_x2.python_cpu_oracle_selfcheck/1",
        "total_tasks": total,
        "reference_passed": ref_passed,
        "decoy_rejected": decoy_rejected,
        "all_verified": bool(ref_passed == total and decoy_rejected == total),
        "gpu_vram_mib": 0,
        "categories": {
            "security_cwe": sum(1 for t in PYTHON_ORACLE_TASKS if t.category == "security_cwe"),
            "systems_scientific": sum(1 for t in PYTHON_ORACLE_TASKS if t.category == "systems_scientific"),
        },
        "reference_results": ref_results,
        "decoy_results": decoy_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 JEPA-X^2 Deterministic CPU Python Oracle Verifier.")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args()
    report = run_self_check()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"JEPA-X^2 Python CPU Oracle: ref={report['reference_passed']}/{report['total_tasks']} pass, "
            f"decoy={report['decoy_rejected']}/{report['total_tasks']} reject (0 MiB GPU)"
        )
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
