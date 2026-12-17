# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Sparse Top-k TSV-M Whitening Fusion & Open-Weight vs Frontier Escalation Telemetry.

Addresses the `E_CPU_4` scaling finding (uniform linear averaging dilutes past `N = 6` specialists
while Sparse Top-k + TSV-M whitening preserves specialist alignment at `N = 24`) and provides
structured telemetry for monitoring the open-weight vs frontier split, granular failure taxonomy,
and SHA-256-deduplicated nocturnal Dream SFT/DPO/GRPO dataset export.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - pure-Python fallback exercised explicitly in tests
    _np = None

VALID_RESOLVERS: frozenset[str] = frozenset({"open_weight_t1", "open_weight_t2", "frontier"})

FAILURE_BUCKETS: tuple[str, ...] = (
    "syntax_or_parse_error",
    "import_or_api_hallucination",
    "lean_tactic_or_type_fail",
    "rust_borrow_or_trait_fail",
    "math_or_assertion_fail",
    "stub_or_sorry_violation",
    "chatml_degeneration",
    "timeout_or_truncation",
)


def _flatten_nested(vec: Any) -> tuple[list[float], tuple[int, ...]]:
    """Flatten nested numeric lists or NumPy arrays to `(flat_list, shape)`."""
    if _np is not None and isinstance(vec, _np.ndarray):
        arr = _np.asarray(vec, dtype=float)
        return arr.reshape(-1).tolist(), tuple(int(d) for d in arr.shape)
    if isinstance(vec, (list, tuple)):
        if not vec:
            raise ValueError("Task vector must be non-empty")
        if isinstance(vec[0], (list, tuple)):
            rows = len(vec)
            cols = len(vec[0])
            flat: list[float] = []
            for row in vec:
                if len(row) != cols:
                    raise ValueError("Ragged 2D task vector is not supported")
                flat.extend(float(x) for x in row)
            return flat, (rows, cols)
        return [float(x) for x in vec], (len(vec),)
    raise TypeError(f"Unsupported task vector type: {type(vec)!r}")


def _reshape_list(flat: list[float], shape: tuple[int, ...]) -> Any:
    if len(shape) == 1:
        return list(flat)
    rows, cols = shape
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _gram_schmidt_whiten_pure_python(columns: list[list[float]], eps: float) -> list[list[float]]:
    """Pure-Python modified Gram-Schmidt orthogonalization fallback when NumPy is absent."""
    dim = len(columns[0])
    out: list[list[float]] = []
    for col in columns:
        v = list(col)
        for prev in out:
            dot = sum(v[i] * prev[i] for i in range(dim))
            for i in range(dim):
                v[i] -= dot * prev[i]
        norm = math.sqrt(sum(x * x for x in v) + eps)
        out.append([x / norm for x in v])
    return out


def tsv_m_sparse_fuse(
    deltas: Mapping[str, Any],
    scores: Mapping[str, float],
    *,
    top_k: int = 2,
    eps: float = 1e-6,
    use_pure_python: bool = False,
) -> Any:
    """Sparse Top-k specialist selection + TSV-M singular-value whitening fusion (`E_CPU_4`).

    Selects the `top_k` specialists with highest positive routing scores, whitens their task
    vectors via reduced SVD `U diag(S / sqrt(S^2 + eps)) V^T` (or modified Gram-Schmidt in pure
    Python fallback) to suppress cross-specialist interference, and combines them with normalized
    positive score weights.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and > 0")

    ranked = sorted(
        ((name, float(scores[name])) for name in deltas if name in scores and float(scores[name]) > 0.0),
        key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
        raise ValueError("No specialist with strictly positive routing score found in deltas")
    selected = ranked[: min(top_k, len(ranked))]
    weight_sum = sum(sc for _, sc in selected)
    weights = [sc / weight_sum for _, sc in selected]

    flat_cols: list[list[float]] = []
    ref_shape: tuple[int, ...] | None = None
    want_numpy = _np is not None and not use_pure_python and any(isinstance(deltas[n], _np.ndarray) for n, _ in selected)
    for name, _ in selected:
        fl, sh = _flatten_nested(deltas[name])
        if ref_shape is None:
            ref_shape = sh
        elif sh != ref_shape:
            raise ValueError(f"Shape mismatch for specialist {name!r}: {sh} vs {ref_shape}")
        flat_cols.append(fl)

    assert ref_shape is not None
    if _np is not None and not use_pure_python:
        mat = _np.column_stack([_np.asarray(c, dtype=float) for c in flat_cols])  # (D, k)
        u_mat, s_vals, vt_mat = _np.linalg.svd(mat, full_matrices=False)
        s_white = s_vals / _np.sqrt((s_vals * s_vals) + eps)
        mat_white = (u_mat * s_white) @ vt_mat
        w_vec = _np.asarray(weights, dtype=float)
        fused = (mat_white @ w_vec).reshape(ref_shape)
        return fused if want_numpy else fused.tolist()

    ortho_cols = _gram_schmidt_whiten_pure_python(flat_cols, eps)
    dim = len(ortho_cols[0])
    fused_flat = [
        sum(weights[j] * ortho_cols[j][i] for j in range(len(ortho_cols)))
        for i in range(dim)
    ]
    return _reshape_list(fused_flat, ref_shape)


def cosine_similarity_flat(a: Any, b: Any) -> float:
    """Exact cosine similarity between two equal-shape task vectors."""
    fa, sa = _flatten_nested(a)
    fb, sb = _flatten_nested(b)
    if sa != sb:
        raise ValueError(f"Shape mismatch: {sa} vs {sb}")
    dot = sum(x * y for x, y in zip(fa, fb))
    na = math.sqrt(sum(x * x for x in fa))
    nb = math.sqrt(sum(y * y for y in fb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class CascadeRecord:
    task_id: str
    domain: str
    wave: int
    resolved_by: str
    turn1_failure_bucket: str | None = None
    turn2_failure_bucket: str | None = None


@dataclass
class OpenWeightSplitTracker:
    """Tracks step-by-step Open-Weight vs Frontier escalation split and failure taxonomy."""

    records: list[CascadeRecord] = field(default_factory=list)

    def record(
        self,
        task_id: str,
        domain: str,
        resolved_by: str,
        *,
        wave: int = 1,
        turn1_failure_bucket: str | None = None,
        turn2_failure_bucket: str | None = None,
    ) -> None:
        if resolved_by not in VALID_RESOLVERS:
            raise ValueError(f"resolved_by must be one of {sorted(VALID_RESOLVERS)}, got {resolved_by!r}")
        for bkt in (turn1_failure_bucket, turn2_failure_bucket):
            if bkt is not None and bkt not in FAILURE_BUCKETS:
                raise ValueError(f"Unknown failure bucket {bkt!r}; allowed: {FAILURE_BUCKETS}")
        self.records.append(
            CascadeRecord(
                task_id=task_id,
                domain=domain,
                wave=int(wave),
                resolved_by=resolved_by,
                turn1_failure_bucket=turn1_failure_bucket,
                turn2_failure_bucket=turn2_failure_bucket,
            )
        )

    def summary(self) -> dict[str, Any]:
        total = len(self.records)
        t1 = sum(1 for r in self.records if r.resolved_by == "open_weight_t1")
        t2 = sum(1 for r in self.records if r.resolved_by == "open_weight_t2")
        ow = t1 + t2
        fr = total - ow
        hist: Counter[str] = Counter()
        by_domain: dict[str, dict[str, int]] = {}
        by_wave: dict[int, dict[str, int]] = {}
        for r in self.records:
            if r.turn1_failure_bucket:
                hist[r.turn1_failure_bucket] += 1
            if r.turn2_failure_bucket:
                hist[r.turn2_failure_bucket] += 1
            dom_s = by_domain.setdefault(r.domain, {"total": 0, "open_weight": 0, "frontier": 0})
            dom_s["total"] += 1
            dom_s["open_weight" if r.resolved_by != "frontier" else "frontier"] += 1
            wav_s = by_wave.setdefault(r.wave, {"total": 0, "open_weight": 0, "frontier": 0})
            wav_s["total"] += 1
            wav_s["open_weight" if r.resolved_by != "frontier" else "frontier"] += 1

        denom = float(total) if total > 0 else 1.0
        return {
            "total": total,
            "open_weight_count": ow,
            "frontier_count": fr,
            "open_weight_ratio": round(ow / denom, 4) if total else 0.0,
            "turn1_ratio": round(t1 / denom, 4) if total else 0.0,
            "turn2_repair_ratio": round(t2 / denom, 4) if total else 0.0,
            "frontier_ratio": round(fr / denom, 4) if total else 0.0,
            "failure_histogram": dict(hist.most_common()),
            "by_domain": by_domain,
            "by_wave": by_wave,
        }

    def retraining_sampling_weights(self) -> dict[str, float]:
        """Compute normalized Dream retraining sampling weights proportional to observed failure frequency."""
        hist = self.summary()["failure_histogram"]
        total_fails = sum(hist.values())
        if total_fails == 0:
            return {}
        return {bkt: round(cnt / float(total_fails), 4) for bkt, cnt in hist.items()}


def export_cascade_to_dream_jsonl(
    traces: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> dict[str, int]:
    """Export verified cascade failure/repair trajectories into deduplicated Dream SFT/DPO/GRPO JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    sft_rows: list[str] = []
    dpo_rows: list[str] = []
    grpo_rows: list[str] = []
    skipped = 0

    for tr in traces:
        prompt = str(tr.get("prompt") or "").strip()
        failed = str(tr.get("failed_code") or "").strip()
        verified = str(tr.get("verified_code") or "").strip()
        domain = str(tr.get("domain") or "general").strip()
        bucket = str(tr.get("failure_bucket") or "math_or_assertion_fail").strip()
        critique = str(tr.get("verifier_stderr") or "deterministic verifier failed").strip()

        if not prompt or not verified or not failed or failed == verified:
            skipped += 1
            continue
        fp = hashlib.sha256(f"{prompt}\x00{verified}".encode("utf-8")).hexdigest()
        if fp in seen:
            skipped += 1
            continue
        seen.add(fp)

        sft_rows.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": verified},
                    ],
                    "domain": domain,
                    "source_bucket": bucket,
                },
                ensure_ascii=False,
            )
        )
        dpo_rows.append(
            json.dumps(
                {
                    "prompt": prompt,
                    "chosen": verified,
                    "rejected": failed,
                    "domain": domain,
                    "failure_bucket": bucket,
                    "verifier_critique": critique,
                },
                ensure_ascii=False,
            )
        )
        grpo_rows.append(
            json.dumps(
                {
                    "prompt": prompt,
                    "domain": domain,
                    "rollouts": [
                        {"completion": verified, "reward": 1.0, "advantage": 1.0},
                        {"completion": failed, "reward": -1.0, "advantage": -1.0},
                    ],
                },
                ensure_ascii=False,
            )
        )

    (out_dir / "sft.jsonl").write_text("\n".join(sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    (out_dir / "dpo.jsonl").write_text("\n".join(dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")
    (out_dir / "grpo.jsonl").write_text("\n".join(grpo_rows) + ("\n" if grpo_rows else ""), encoding="utf-8")
    return {
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "grpo_count": len(grpo_rows),
        "skipped_count": skipped,
    }
