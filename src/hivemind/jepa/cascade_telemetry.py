# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Thread-safe append-only Open-Weight vs Frontier cascade telemetry helpers.

Persists real task outcomes from `gwaya_lite.py`, the JEPA-X^2 FastAPI server, and batch
evaluators into `artifacts/telemetry/openweight_cascade_events.jsonl` (gitignored by default)
so `OpenWeightSplitTracker`, `generate_4h_jepa_x2_progress_report.py`, and the two-phase
nocturnal Dream pilot consume audited production counts without inventing metrics.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping

from hivemind.jepa.openweight_cascade_monitor import (
    FAILURE_BUCKETS,
    VALID_RESOLVERS,
    OpenWeightSplitTracker,
)

CASCADE_TELEMETRY_SCHEMA: str = "hivemind.jepa_x2.cascade_telemetry/1"
CASCADE_EVENT_SCHEMA: str = "hivemind.jepa_x2.cascade_event/1"
CASCADE_LOG_ENV_VAR: str = "HIVEMIND_CASCADE_LOG"
DEFAULT_CASCADE_LOG_REL: Path = Path("artifacts/telemetry/openweight_cascade_events.jsonl")
PROTECTED_T4_PREFIX: str = "/opt/hivemind/t4"
VALID_TRACE_SOURCES: frozenset[str] = frozenset(
    {
        "local_student_verified",
        "local_student",
        "frontier_escalation",
        "teacher_verified",
    }
)

_WRITE_LOCK = threading.Lock()


def default_repo_cascade_log_path() -> Path:
    """Return the default gitignored JSONL path inside the repository root."""
    return Path(__file__).resolve().parents[3] / DEFAULT_CASCADE_LOG_REL


def resolve_cascade_log_path(path: str | Path | None = None) -> Path:
    """Resolve and validate the cascade log path, refusing protected `/opt/hivemind/t4/`."""
    if path is not None and str(path).strip():
        candidate = Path(path).expanduser()
    else:
        env_val = os.environ.get(CASCADE_LOG_ENV_VAR, "").strip()
        candidate = Path(env_val).expanduser() if env_val else default_repo_cascade_log_path()
    resolved = candidate.resolve()
    resolved_str = str(resolved)
    if resolved_str == PROTECTED_T4_PREFIX or resolved_str.startswith(PROTECTED_T4_PREFIX + "/"):
        raise ValueError(f"Refused cascade log path inside protected {PROTECTED_T4_PREFIX}/: {resolved_str}")
    return resolved


def classify_failure_bucket(diagnostic: str | None) -> str:
    """Map a deterministic compiler, gate, or test error string to one canonical `FAILURE_BUCKETS` entry."""
    text = (diagnostic or "").strip().lower()
    if not text:
        return "math_or_assertion_fail"
    if any(tok in text for tok in ("timeout", "timed out", "time limit", "truncated", "max_tokens")):
        return "timeout_or_truncation"
    if any(tok in text for tok in ("im_end", "im_start", "<|", "chatml", "degenerat")):
        return "chatml_degeneration"
    if any(tok in text for tok in ("placeholder", "sorry", "todo", "notimplemented", "pass_only", "zero-stub", "ellipsis", "unimplemented!")):
        return "stub_or_sorry_violation"
    if any(tok in text for tok in ("syntaxerror", "indentationerror", "parse error", "expected `;`", "unexpected token", "unterminated")):
        return "syntax_or_parse_error"
    if any(tok in text for tok in ("importerror", "modulenotfounderror", "attributeerror", "no attribute", "cannot find", "unresolved import")):
        return "import_or_api_hallucination"
    if any(tok in text for tok in ("borrow", "lifetime", "trait bound", "cannot move", "verus", "e0382", "e0502", "e0277")):
        return "rust_borrow_or_trait_fail"
    if any(tok in text for tok in ("tactic", "unsolved goals", "type mismatch", "unknown identifier", "lean")):
        return "lean_tactic_or_type_fail"
    return "math_or_assertion_fail"


def append_cascade_event(
    *,
    task_id: str,
    domain: str,
    resolved_by: str,
    log_path: str | Path | None = None,
    wave: int = 1,
    oracle_verified: bool = False,
    source: str | None = None,
    tier: str | None = None,
    turn1_failure_bucket: str | None = None,
    turn2_failure_bucket: str | None = None,
    prompt: str = "",
    failed_code: str = "",
    verified_code: str = "",
    verifier_stderr: str = "",
    include_trace: bool = False,
) -> dict[str, Any]:
    """Validate and atomically append one cascade resolution event to the JSONL log."""
    clean_task_id = str(task_id or "").strip()
    if not clean_task_id:
        raise ValueError("task_id must be non-empty")
    clean_domain = str(domain or "general").strip() or "general"
    if resolved_by not in VALID_RESOLVERS:
        raise ValueError(f"resolved_by must be one of {sorted(VALID_RESOLVERS)}, got {resolved_by!r}")
    for bkt in (turn1_failure_bucket, turn2_failure_bucket):
        if bkt is not None and bkt not in FAILURE_BUCKETS:
            raise ValueError(f"Unknown failure bucket {bkt!r}; allowed: {FAILURE_BUCKETS}")
    if int(wave) < 1:
        raise ValueError("wave must be >= 1")

    if source is None:
        if resolved_by == "frontier":
            resolved_source = "frontier_escalation"
        elif oracle_verified:
            resolved_source = "local_student_verified"
        else:
            resolved_source = "local_student"
    else:
        if source not in VALID_TRACE_SOURCES:
            raise ValueError(f"source must be one of {sorted(VALID_TRACE_SOURCES)}, got {source!r}")
        resolved_source = source

    event: dict[str, Any] = {
        "schema": CASCADE_EVENT_SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "task_id": clean_task_id,
        "domain": clean_domain,
        "resolved_by": resolved_by,
        "wave": int(wave),
        "oracle_verified": bool(oracle_verified),
        "source": resolved_source,
        "turn1_failure_bucket": turn1_failure_bucket,
        "turn2_failure_bucket": turn2_failure_bucket,
    }
    if tier:
        event["tier"] = str(tier).strip()

    if include_trace and prompt.strip() and failed_code.strip() and verified_code.strip() and failed_code.strip() != verified_code.strip():
        event.update(
            {
                "prompt": prompt,
                "failed_code": failed_code,
                "verified_code": verified_code,
                "failure_bucket": turn1_failure_bucket or turn2_failure_bucket or classify_failure_bucket(verifier_stderr),
                "verifier_stderr": verifier_stderr,
            }
        )

    target = resolve_cascade_log_path(log_path)
    line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
    with _WRITE_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return event


def read_cascade_summary(log_path: str | Path | None = None) -> dict[str, Any]:
    """Read a cascade JSONL log and return `OpenWeightSplitTracker.summary()` + Dream sampling weights."""
    target = resolve_cascade_log_path(log_path)
    tracker = OpenWeightSplitTracker()
    oracle_verified_count = 0
    trace_pair_count = 0
    if target.is_file():
        for raw in target.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            row: Mapping[str, Any] = json.loads(s)
            tracker.record(
                task_id=str(row.get("task_id") or "unknown"),
                domain=str(row.get("domain") or "general"),
                resolved_by=str(row["resolved_by"]),
                wave=int(row.get("wave") or 1),
                turn1_failure_bucket=row.get("turn1_failure_bucket"),
                turn2_failure_bucket=row.get("turn2_failure_bucket"),
            )
            if bool(row.get("oracle_verified")):
                oracle_verified_count += 1
            if row.get("prompt") and row.get("failed_code") and row.get("verified_code"):
                trace_pair_count += 1
    summary = tracker.summary()
    summary["schema"] = CASCADE_TELEMETRY_SCHEMA
    summary["log_path"] = str(target)
    summary["instrumented_live"] = summary["total"] > 0
    summary["oracle_verified_count"] = oracle_verified_count
    summary["trace_pair_count"] = trace_pair_count
    summary["retraining_sampling_weights"] = tracker.retraining_sampling_weights()
    return summary
