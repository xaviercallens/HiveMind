# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# Incorporates fail-closed math normalization and Program-of-Thought gate design from
# GWAYA-GwenLayaOpenModel (MIT License, Copyright (c) 2026 Xavier Callens, v3.5.0-v3.13.1).
"""GWAYA v3.5/v3.9 Fail-Closed Math Program-of-Thought (PoT) Gate & Visible Test-Depth Auditor.

Ports the two highest-ROI deterministic post-processing levers identified in our audited
`GWAYA-GwenLayaOpenModel` v3.5–v3.13.1 review (`GWAYA_VERSION_AUDIT_AND_LEVER_ANALYSIS_2026_12_17.md`):
  1. **Math Program-of-Thought Gate (`v3.5.0` / `v3.9.0` D24 + D62):**
     Dropped confident-wrong math error rates from `38.8% -> 2.6%` (`94%` precision at `45%`
     coverage on 4B; `0.4%` vs `7.8%` by log-prob on 9B in `v3.10.0`).
     - Lazy PoT discipline: refuses immediately (`UNVERIFIED`, `reason="no_boxed_answer"`) if the
       candidate response has no balanced `\\boxed{...}` final answer.
     - Whitelisted D62 physical-unit normalization: never silently strips unknown tokens,
       single-letter variables, or multiplier words (`thousand`, `million`, `dozen`).
     - Zero-stub & static-import safety gate before running the PoT script inside an isolated
       `python3 -I` subprocess with CPU/memory rlimits and empty network/secret env.
  2. **Visible Test-Depth Auditor (`v3.9.0` A17):**
     Increasing visible test depth (`1 -> 8` asserts) lowered Python confident-wrong rates from
     `13.9% -> 3.6%` (4B) and `14.7% -> 4.6%` (9B). Audits a list of Python `assert` statements,
     rejects trivial tautologies (`assert True`, `assert 1 == 1`), counts distinct behavioral
     probes, and classifies depth (`NONE`, `WEAK_1_TEST`, `MODERATE_2_3_TESTS`, `STRONG_4PLUS_TESTS`).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence

from hivemind.jepa.gwaya_jepa_x2_bridge import run_gwaya_ast_audit

GWAYA_MATH_POT_SCHEMA: str = "hivemind.jepa_x2.gwaya_math_pot_gate/1"
GWAYA_TEST_DEPTH_SCHEMA: str = "hivemind.jepa_x2.gwaya_test_depth/1"
MAX_OUTPUT_CHARS: int = 2000

_BOXED_INSTRUCTION_RE = re.compile(r"\s*Put the final answer in \\boxed\{\}\.?\s*$")
_FENCED_PY_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_PLAIN_INT_RE = re.compile(r"^[+-]?\d+$")
_PLAIN_DEC_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)$")
_PLAIN_FRAC_RE = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_MIXED_FRAC_RE = re.compile(r"^([+-]?\d+)\s+(\d+)\s*/\s*(\d+)$")
_TEX_FRAC_RE = re.compile(r"\\(?:d|t|c)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_UNIT_TAIL_RE = re.compile(r"^(.*\S)\s*\\(?:mbox|text|textnormal|mathrm)\{([^{}]*)\}\s*(\^\s*\{?\s*([23])\s*\}?)?$")
_DEGREE_TAIL_RE = re.compile(r"^(.*\S)\s*\^\s*(?:\\circ|\{\s*\\circ\s*\})$")
_DOLLAR_HEAD_RE = re.compile(r"^([+-]?)\s*\\?\$\s*(?=\S)")
_PERCENT_TAIL_RE = re.compile(r"^(.*[^\s\\])\s*\\?%$")
_SPACING_RE = re.compile(r"\\\\|\\(?:left|right|!|,|;|:| )")

# Strict D62 physical-unit whitelist (never strips single letters, constants, or multipliers).
_UNIT_ALIASES: dict[str, str] = {
    "millimeter": "mm millimeter millimeters millimetre millimetres",
    "centimeter": "cm cms centimeter centimeters centimetre centimetres",
    "meter": "meter meters metre metres",
    "kilometer": "km kms kilometer kilometers kilometre kilometres",
    "inch": "in inch inches",
    "foot": "ft foot feet",
    "yard": "yd yds yard yards",
    "mile": "mi mile miles",
    "unit": "unit units",
    "second": "sec secs second seconds",
    "minute": "min mins minute minutes",
    "hour": "hr hrs hour hours",
    "day": "day days",
    "week": "week weeks",
    "month": "month months",
    "year": "yr yrs year years",
    "cent": "cent cents",
    "dollar": "dollar dollars",
    "degree": "deg degree degrees",
    "radian": "rad rads radian radians",
    "pound": "lb lbs pound pounds",
    "ounce": "oz ounce ounces",
    "gram": "gram grams",
    "kilogram": "kg kgs kilogram kilograms",
    "liter": "liter liters litre litres",
    "milliliter": "ml milliliter milliliters millilitre millilitres",
    "gallon": "gal gallon gallons",
    "mph": "mph",
}
_UNIT_MAP: dict[str, str] = {alias: canon for canon, aliases in _UNIT_ALIASES.items() for alias in aliases.split()}
_POWER_UNITS: frozenset[str] = frozenset(
    {"millimeter", "centimeter", "meter", "kilometer", "inch", "foot", "yard", "mile", "unit"}
)

# Strict pure-math import allowlist for PoT subprocess execution (fail-closed against OS/net/IO).
ALLOWED_POT_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "fractions",
        "decimal",
        "itertools",
        "functools",
        "collections",
        "statistics",
        "cmath",
        "bisect",
        "heapq",
        "operator",
        "numbers",
        "sympy",
        "numpy",
    }
)
FORBIDDEN_POT_CALLS: frozenset[str] = frozenset(
    {"open", "__import__", "compile", "breakpoint", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
)

_REG_REL: float = 1e-6
_REG_FLOOR: float = 1e-9
_ABS_CAP: float = 1e-6
_REL_TOL: float = 1e-9
_ABS_FLOOR: float = 1e-12


@dataclass(frozen=True)
class GwayaMathPotVerdict:
    """Fail-closed verdict for a math response verified by an executable Program-of-Thought."""

    schema: str
    verdict: str  # "VERIFIED" | "REJECTED_MISMATCH" | "REJECTED_PLACEHOLDER" | "REJECTED_UNSAFE_POT" | "UNVERIFIED"
    accepted: bool
    reason: str
    extracted_answer: str | None
    program_output: str | None
    equivalence_method: str | None
    violations: tuple[str, ...]
    receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["violations"] = list(self.violations)
        return payload


@dataclass(frozen=True)
class VisibleTestDepthReport:
    """Audit of visible Python `assert` depth (GWAYA v3.9 A17 lesson)."""

    schema: str
    total_asserts: int
    nontrivial_asserts: int
    trivial_tautology_count: int
    distinct_calls_probed: int
    depth_tier: str  # "NONE" | "WEAK_1_TEST" | "MODERATE_2_3_TESTS" | "STRONG_4PLUS_TESTS"
    recommended_min_asserts: int
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["findings"] = list(self.findings)
        return payload


def strip_boxed_instruction(problem: str) -> str:
    """Remove trailing boxed-answer instruction so a PoT prompt asks for a script that prints its answer."""
    return _BOXED_INSTRUCTION_RE.sub("", problem or "").strip()


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced `\\boxed{...}` or `\\fbox{...}` expression."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                inner = text[start + 1 : i].strip()
                return inner if inner else None
    return None


def extract_final_answer(text: str, *, boxed_only: bool = True) -> tuple[str, str] | None:
    """Return `(answer, method)` using last `\\boxed{}`, then optional `####` / last-number fallback."""
    if not text or not text.strip():
        return None
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed, "boxed"
    if boxed_only:
        return None
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip().splitlines()
        if tail and tail[0].strip():
            return tail[0].strip(), "hashes"
    nums = _NUM_RE.findall(text)
    if nums:
        return nums[-1], "last_number"
    return None


def extract_python_program(pot_text: str) -> str:
    """Extract the last fenced Python block, or return trimmed raw text if already raw Python."""
    raw = (pot_text or "").strip()
    if not raw:
        return ""
    blocks = _FENCED_PY_RE.findall(raw)
    if blocks:
        return blocks[-1].strip()
    return raw


def _canonical_unit(text: str, outer_power: str | None) -> str | None:
    t = re.sub(r"\\\s|~", " ", text).strip().lower().rstrip(".").strip()
    power = outer_power
    m = re.fullmatch(r"(.*?)\s*\^\s*\{?\s*([23])\s*\}?", t)
    if m:
        if power:
            return None
        t, power = m.group(1), m.group(2)
    words = t.replace(".", " ").split()
    if len(words) >= 2 and words[0] in ("square", "sq", "cubic", "cu"):
        if power:
            return None
        power, words = ("2" if words[0] in ("square", "sq") else "3"), words[1:]
    if len(words) == 2 and words[1] in ("squared", "cubed"):
        if power:
            return None
        power, words = ("2" if words[1] == "squared" else "3"), words[:1]
    if words == ["miles", "per", "hour"]:
        words = ["mph"]
    if len(words) != 1 or len(words[0]) < 2 or words[0] not in _UNIT_MAP:
        return None
    canon = _UNIT_MAP[words[0]]
    if power and canon not in _POWER_UNITS:
        return None
    return canon + (f"^{power}" if power else "")


def _braceless_tex(s: str) -> str:
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*(\d)", r"\\frac\1{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", s)
    return re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)


def _normalize_math_parts(raw: str) -> tuple[str, str | None]:
    """Normalize a single answer into `(clean_value, canonical_unit_or_none)` without dropping unknown words."""
    s = (raw or "").strip().strip("$").strip()
    s = _SPACING_RE.sub(" ", s).strip()
    s = _braceless_tex(s)
    unit: str | None = None

    m_deg = _DEGREE_TAIL_RE.match(s)
    if m_deg:
        s, unit = m_deg.group(1).strip(), "degree"
    else:
        m_unit = _UNIT_TAIL_RE.match(s)
        if m_unit:
            cand_unit = _canonical_unit(m_unit.group(2), m_unit.group(4))
            if cand_unit is not None:
                s, unit = m_unit.group(1).strip(), cand_unit

    m_dol = _DOLLAR_HEAD_RE.match(s)
    if m_dol and unit is None:
        s = (m_dol.group(1) + s[m_dol.end() :]).strip()
        unit = "dollar"

    m_pct = _PERCENT_TAIL_RE.match(s)
    if m_pct and unit is None:
        s = m_pct.group(1).strip()
        unit = "percent"

    # Strip grouping commas inside digits only (e.g. 1,234 -> 1234)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Mixed number `2 \frac{1}{2}` -> `2 1/2`
    s = re.sub(r"(?<=\d)\s+\\(?:d|t|c)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r" \1/\2", s)
    # Simple TeX fraction `\frac{a}{b}` -> `a/b`
    s = _TEX_FRAC_RE.sub(lambda m: f"{m.group(1).strip()}/{m.group(2).strip()}", s)
    return s.strip(), unit


def _parse_numeric(s: str) -> tuple[Fraction, str] | None:
    if not s:
        return None
    if _PLAIN_INT_RE.fullmatch(s):
        return Fraction(int(s), 1), "exact"
    if _PLAIN_DEC_RE.fullmatch(s):
        return Fraction(s), "decimal"
    m_frac = _PLAIN_FRAC_RE.fullmatch(s)
    if m_frac:
        den = int(m_frac.group(2))
        if den == 0:
            return None
        return Fraction(int(m_frac.group(1)), den), "exact"
    m_mix = _MIXED_FRAC_RE.fullmatch(s)
    if m_mix:
        whole = int(m_mix.group(1))
        num = int(m_mix.group(2))
        den = int(m_mix.group(3))
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        return Fraction(whole, 1) + sign * Fraction(num, den), "exact"
    return None


def _decimal_vs_exact_ok(diff: float, gold: float) -> bool:
    tol = max(_REG_FLOOR, _REG_REL * abs(gold))
    if gold != 0.0:
        tol = min(tol, _ABS_CAP)
    return abs(diff) <= tol


def answers_equivalent(candidate: str, reference: str) -> tuple[bool | None, str]:
    """Fail-closed math equivalence `(True | False | None, method)`. `None` = undecidable (never accepted)."""
    nc, uc = _normalize_math_parts(candidate)
    ng, ug = _normalize_math_parts(reference)
    if not nc or not ng:
        return None, "empty"
    if uc is not None and ug is not None and uc != ug:
        return None, "unit_mismatch"
    if (uc == "percent") != (ug == "percent"):
        return None, "percent_mismatch"

    pc, pg = _parse_numeric(nc), _parse_numeric(ng)
    if pc is None or pg is None:
        return (True, "string_exact") if nc == ng else (None, "unparseable")
    (vc, kc), (vg, kg) = pc, pg
    if kc == "exact" and kg == "exact":
        return vc == vg, "fraction_exact"
    if kc == "decimal" and kg == "decimal":
        tol = max(Fraction(_ABS_FLOOR), Fraction(_REL_TOL) * abs(vg))
        return abs(vc - vg) <= tol, "decimal_tolerance"
    return _decimal_vs_exact_ok(float(vc - vg), float(vg)), "decimal_vs_exact"


def audit_pot_program_safety(code: str) -> tuple[bool, list[str]]:
    """Fail-closed AST safety audit for PoT math scripts: pure math imports only, zero stubs, zero OS/IO."""
    is_clean, ast_violations = run_gwaya_ast_audit(code, "python")
    if not is_clean:
        return False, ast_violations
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError in PoT program: {exc}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_POT_IMPORTS:
                    violations.append(f"Disallowed PoT import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if node.level > 0 or root_pkg not in ALLOWED_POT_IMPORTS:
                violations.append(f"Disallowed PoT from-import: '{node.module}'")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in FORBIDDEN_POT_CALLS or name in ("eval", "exec"):
                violations.append(f"Disallowed PoT call: '{name}()'")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            violations.append(f"Disallowed dunder attribute access: '{node.attr}'")
    return len(violations) == 0, violations


def run_pot_in_isolated_subprocess(
    code: str,
    *,
    timeout_s: float = 5.0,
    mem_mb: int = 512,
    require_bwrap: bool = False,
) -> tuple[bool, str, str, bool]:
    """Execute a pre-audited pure-math Python script in bwrap (when available/required) or `python3 -I` with rlimits."""
    if not (0.2 <= float(timeout_s) <= 30.0):
        raise ValueError("timeout_s must be in [0.2, 30.0]")
    cpu_limit = max(1, int(timeout_s) + 1)

    from hivemind.jepa.gwaya_sandbox import is_bwrap_available, run_in_gwaya_sandbox

    if require_bwrap or is_bwrap_available():
        sbx = run_in_gwaya_sandbox(
            [sys.executable, "-I", "pot.py"],
            files={"pot.py": code},
            timeout_s=float(timeout_s),
            cpu_s=cpu_limit,
            fsize_mb=1,
            mount_proc=True,
            for_python=True,
            allow_rlimit_fallback=not require_bwrap,
        )
        return sbx.success, sbx.stdout, sbx.stderr, sbx.timed_out

    mem_bytes = max(64, int(mem_mb)) * 1024 * 1024

    def _apply_rlimits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

    with tempfile.TemporaryDirectory(prefix="hivemind_pot_") as td:
        script_path = Path(td) / "pot.py"
        script_path.write_text(code, encoding="utf-8")
        clean_env = {"PATH": "/usr/bin:/bin", "TMPDIR": td, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=td,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                preexec_fn=_apply_rlimits,
                check=False,
            )
            return proc.returncode == 0, proc.stdout, proc.stderr, False
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return False, out_s, err_s, True


def _make_verdict(
    *,
    verdict: str,
    accepted: bool,
    reason: str,
    extracted_answer: str | None,
    program_output: str | None,
    equivalence_method: str | None,
    violations: Sequence[str] = (),
) -> GwayaMathPotVerdict:
    core = {
        "schema": GWAYA_MATH_POT_SCHEMA,
        "verdict": verdict,
        "accepted": accepted,
        "reason": reason,
        "extracted_answer": extracted_answer,
        "program_output": program_output,
        "equivalence_method": equivalence_method,
        "violations": list(violations),
    }
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return GwayaMathPotVerdict(
        schema=GWAYA_MATH_POT_SCHEMA,
        verdict=verdict,
        accepted=accepted,
        reason=reason,
        extracted_answer=extracted_answer,
        program_output=program_output,
        equivalence_method=equivalence_method,
        violations=tuple(violations),
        receipt_sha256=digest,
    )


def evaluate_gwaya_math_pot_gate(
    response: str,
    pot_text: str | None,
    *,
    timeout_s: float = 5.0,
    mem_mb: int = 512,
    require_bwrap: bool = False,
    runner: Callable[[str, float, int], tuple[bool, str, str, bool]] | None = None,
) -> GwayaMathPotVerdict:
    """Gate a math `response` (requiring `\\boxed{...}`) against an executable Python PoT script."""
    ext = extract_final_answer(response, boxed_only=True)
    if ext is None:
        return _make_verdict(
            verdict="UNVERIFIED",
            accepted=False,
            reason="no_boxed_answer",
            extracted_answer=None,
            program_output=None,
            equivalence_method=None,
        )
    answer = ext[0]
    program = extract_python_program(pot_text or "")
    if not program:
        return _make_verdict(
            verdict="UNVERIFIED",
            accepted=False,
            reason="no_program",
            extracted_answer=answer,
            program_output=None,
            equivalence_method=None,
        )

    safe_ok, violations = audit_pot_program_safety(program)
    if not safe_ok:
        is_stub = any("placeholder" in v.lower() or "stub" in v.lower() or "pass" in v.lower() for v in violations)
        return _make_verdict(
            verdict="REJECTED_PLACEHOLDER" if is_stub else "REJECTED_UNSAFE_POT",
            accepted=False,
            reason="pot_audit_failed",
            extracted_answer=answer,
            program_output=None,
            equivalence_method=None,
            violations=violations,
        )

    exec_fn = runner or (
        lambda src, t, m: run_pot_in_isolated_subprocess(src, timeout_s=t, mem_mb=m, require_bwrap=require_bwrap)
    )
    ok, stdout, stderr, timed_out = exec_fn(program, float(timeout_s), int(mem_mb))
    if timed_out:
        return _make_verdict(
            verdict="UNVERIFIED",
            accepted=False,
            reason="program_timeout",
            extracted_answer=answer,
            program_output=None,
            equivalence_method=None,
        )
    if not ok:
        if (stderr or "").startswith("UNVERIFIED: bwrap"):
            return _make_verdict(
                verdict="UNVERIFIED",
                accepted=False,
                reason="sandbox_unavailable",
                extracted_answer=answer,
                program_output=None,
                equivalence_method=None,
                violations=((stderr or "")[-200:],),
            )
        return _make_verdict(
            verdict="UNVERIFIED",
            accepted=False,
            reason="program_error",
            extracted_answer=answer,
            program_output=None,
            equivalence_method=None,
            violations=((stderr or "non-zero exit")[-200:],),
        )

    lines = [ln.strip() for ln in (stdout or "").strip().splitlines() if ln.strip()]
    if not lines:
        return _make_verdict(
            verdict="UNVERIFIED",
            accepted=False,
            reason="no_program_output",
            extracted_answer=answer,
            program_output=None,
            equivalence_method=None,
        )
    prog_out = lines[-1][:MAX_OUTPUT_CHARS]
    same, method = answers_equivalent(prog_out, answer)
    if same is True:
        return _make_verdict(
            verdict="VERIFIED",
            accepted=True,
            reason="pot_agrees_with_boxed",
            extracted_answer=answer,
            program_output=prog_out,
            equivalence_method=method,
        )
    if same is False:
        return _make_verdict(
            verdict="REJECTED_MISMATCH",
            accepted=False,
            reason="mismatch",
            extracted_answer=answer,
            program_output=prog_out,
            equivalence_method=method,
        )
    return _make_verdict(
        verdict="UNVERIFIED",
        accepted=False,
        reason="unparseable_output",
        extracted_answer=answer,
        program_output=prog_out,
        equivalence_method=method,
    )


def _is_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_constant_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_constant_expr(node.left) and _is_constant_expr(node.right)
    if isinstance(node, ast.Compare):
        return _is_constant_expr(node.left) and all(_is_constant_expr(c) for c in node.comparators)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_constant_expr(elt) for elt in node.elts)
    return False


def audit_visible_test_depth(tests: Sequence[str], *, recommended_min_asserts: int = 4) -> VisibleTestDepthReport:
    """Audit Python `assert` depth to guard against weak 1-test gates (GWAYA v3.9 A17)."""
    total = 0
    nontrivial = 0
    trivial = 0
    distinct_calls: set[str] = set()
    findings: list[str] = []

    for raw in tests:
        line = (raw or "").strip()
        if not line or line.startswith("#"):
            continue
        try:
            mod = ast.parse(line)
        except SyntaxError:
            findings.append(f"Unparseable test line: {line[:80]!r}")
            continue
        for stmt in mod.body:
            if not isinstance(stmt, ast.Assert):
                findings.append(f"Non-assert statement ignored by depth audit: {line[:80]!r}")
                continue
            total += 1
            if _is_constant_expr(stmt.test):
                trivial += 1
                findings.append(f"Trivial constant tautology assert rejected: {line[:80]!r}")
                continue
            nontrivial += 1
            for sub in ast.walk(stmt.test):
                if isinstance(sub, ast.Call):
                    distinct_calls.add(ast.dump(sub))

    if nontrivial == 0:
        tier = "NONE"
    elif nontrivial == 1:
        tier = "WEAK_1_TEST"
        findings.append("Single visible test leaves 13.9%-14.7% confident-wrong risk (GWAYA A17); add >= 3 more edge cases.")
    elif nontrivial <= 3:
        tier = "MODERATE_2_3_TESTS"
    else:
        tier = "STRONG_4PLUS_TESTS"

    return VisibleTestDepthReport(
        schema=GWAYA_TEST_DEPTH_SCHEMA,
        total_asserts=total,
        nontrivial_asserts=nontrivial,
        trivial_tautology_count=trivial,
        distinct_calls_probed=len(distinct_calls),
        depth_tier=tier,
        recommended_min_asserts=int(recommended_min_asserts),
        findings=tuple(findings),
    )
