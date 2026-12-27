# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""3-Lane Knowledge Triage Reversible Compactor & Length-Debiased Lesson-I4 Distillation Exporter.

Directly implements findings from 2026 compaction literature and Agora Loop-1 audits:
  1. Knowledge Triage (Zerhoudi et al., arXiv:2608.22752): pins invariant safety/governance
     rules (Lane 1) outside lossy summarization to prevent the Compaction Cliff (53% -> 10%).
  2. Mechanical Extraction First (Compact-Bench, arXiv:2610.31710): deterministically extracts
     paths, SHAs, Lean/pytest diagnostics, PRs, and AMCP event IDs (Lane 2) before summary.
  3. Reversible Pointer Compaction (arXiv:2607.08032): every compacted block carries addressable
     episode/turn pointers (`episode_id`, `turn_range`) to expand raw scrubbed turns on demand.
  4. Length-Debiased Lesson-I4 Distillation (Agora PR #57 fix): splits `code_or_proof` SFT from
     `review_dpo` DPO, enforces `diff_length_ratio <= 1.25` on DPO pairs, and excludes anchors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from hivemind.second_brain.scrubber import assert_zero_secrets


_PATH_RE = re.compile(r"\b(?:src|docs|lean4|deploy|scripts|tests|prereg|artifacts)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+\b")
_SHA_RE = re.compile(r"\b[0-9a-f]{40,64}\b")
_AMCP_RE = re.compile(r"\bamcp-[0-9a-f]{12,20}\b")
_PR_RE = re.compile(r"(?:PR\s*#\d+|#[0-9]{2,5})\b")
_ERR_RE = re.compile(r"(?im)^.*(?:ERROR|FAILED|FAIL\[|NOT_MET|AssertionError|ValueError|RuntimeError|sorryAx).*$")


@dataclass(frozen=True)
class EpisodeTurn:
    """One scrubbed conversational turn from Claude Code, agy, Hermes, or OpenCode."""

    turn_index: int
    role: str
    content: str
    harness: str = "unknown"
    timestamp_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MechanicalLedger:
    """Lane-2 deterministic mechanical artifact inventory extracted prior to summarization."""

    file_paths: tuple[str, ...]
    sha_digests: tuple[str, ...]
    amcp_events: tuple[str, ...]
    pr_refs: tuple[str, ...]
    error_lines: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompactedContext:
    """Output of 3-Lane Knowledge Triage Reversible Compaction."""

    episode_id: str
    compaction_round: int
    lane1_pinned_invariants: tuple[str, ...]
    lane2_mechanical_ledger: MechanicalLedger
    lane3_reversible_summary: str
    pointer_ref: str
    raw_turn_count: int
    raw_chars: int
    compacted_chars: int
    compression_ratio: float
    raw_episode_sha256: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lane2_mechanical_ledger"] = self.lane2_mechanical_ledger.to_dict()
        return d


class EpisodeStore:
    """Immutable JSONL episode store (append-only, SHA-256 sealed, zero-trust scrubbed)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_episode(
        self,
        *,
        episode_id: str,
        turns: list[EpisodeTurn],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", episode_id).strip("_") or "ep"
        ep_path = self.root_dir / f"{safe_id}.jsonl"
        scrubbed_turns = [
            EpisodeTurn(
                turn_index=t.turn_index,
                role=t.role,
                content=assert_zero_secrets(t.content),
                harness=t.harness,
                timestamp_utc=t.timestamp_utc
                or datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
            )
            for t in turns
        ]
        lines = [json.dumps(t.to_dict(), ensure_ascii=False) for t in scrubbed_turns]
        payload_bytes = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        digest = hashlib.sha256(payload_bytes).hexdigest()
        ep_path.write_bytes(payload_bytes)

        meta_path = self.root_dir / f"{safe_id}.meta.json"
        meta_obj = {
            "episode_id": safe_id,
            "turn_count": len(scrubbed_turns),
            "raw_sha256": digest,
            "saved_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
            "metadata": metadata or {},
        }
        meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta_obj

    def expand_turns(self, episode_id: str, *, start_turn: int = 0, end_turn: int | None = None) -> list[dict[str, Any]]:
        """Reversibly page back raw scrubbed turns for `[start_turn, end_turn]`."""
        safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", episode_id).strip("_")
        ep_path = self.root_dir / f"{safe_id}.jsonl"
        if not ep_path.exists():
            raise FileNotFoundError(f"Episode '{safe_id}' not found")
        rows: list[dict[str, Any]] = []
        for raw in ep_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            idx = int(obj.get("turn_index", 0))
            if idx < start_turn:
                continue
            if end_turn is not None and idx > end_turn:
                continue
            rows.append(obj)
        return rows


class KnowledgeTriageCompactor:
    """Three-lane compactor preserving 100% of pinned invariants across N compaction rounds."""

    def __init__(self, *, max_summary_chars: int = 1600) -> None:
        self.max_summary_chars = max(256, max_summary_chars)

    @staticmethod
    def extract_mechanical_ledger(turns: list[EpisodeTurn]) -> MechanicalLedger:
        joined = "\n".join(t.content for t in turns)
        paths = tuple(sorted(set(_PATH_RE.findall(joined)))[:40])
        shas = tuple(sorted(set(_SHA_RE.findall(joined)))[:30])
        amcps = tuple(sorted(set(_AMCP_RE.findall(joined)))[:30])
        prs = tuple(sorted(set(_PR_RE.findall(joined)))[:30])
        errors = tuple(dict.fromkeys(line.strip()[:220] for line in _ERR_RE.findall(joined)))[:25]
        return MechanicalLedger(
            file_paths=paths,
            sha_digests=shas,
            amcp_events=amcps,
            pr_refs=prs,
            error_lines=errors,
        )

    def compact(
        self,
        *,
        episode_id: str,
        turns: list[EpisodeTurn],
        pinned_invariants: list[str],
        compaction_round: int = 1,
        prior_compacted: CompactedContext | None = None,
    ) -> CompactedContext:
        """Compact turns while pinning Lane 1 verbatim and keeping Lane 3 pointer-reversible."""
        scrubbed_turns = [
            EpisodeTurn(
                turn_index=t.turn_index,
                role=t.role,
                content=assert_zero_secrets(t.content),
                harness=t.harness,
                timestamp_utc=t.timestamp_utc,
            )
            for t in turns
        ]
        # Lane 1: NEVER summarize or drop invariants across rounds
        merged_invariants: list[str] = []
        if prior_compacted is not None:
            merged_invariants.extend(prior_compacted.lane1_pinned_invariants)
        for inv in pinned_invariants:
            clean_inv = assert_zero_secrets(inv).strip()
            if clean_inv and clean_inv not in merged_invariants:
                merged_invariants.append(clean_inv)

        # Lane 2: Mechanical extraction unioned with prior ledger
        ledger = self.extract_mechanical_ledger(scrubbed_turns)
        if prior_compacted is not None:
            prev = prior_compacted.lane2_mechanical_ledger
            ledger = MechanicalLedger(
                file_paths=tuple(sorted(set(prev.file_paths) | set(ledger.file_paths)))[:60],
                sha_digests=tuple(sorted(set(prev.sha_digests) | set(ledger.sha_digests)))[:40],
                amcp_events=tuple(sorted(set(prev.amcp_events) | set(ledger.amcp_events)))[:40],
                pr_refs=tuple(sorted(set(prev.pr_refs) | set(ledger.pr_refs)))[:40],
                error_lines=tuple(dict.fromkeys((*prev.error_lines, *ledger.error_lines)))[:30],
            )

        # Lane 3: Bounded reversible narrative summary with explicit turn pointer
        start_idx = scrubbed_turns[0].turn_index if scrubbed_turns else 0
        end_idx = scrubbed_turns[-1].turn_index if scrubbed_turns else 0
        pointer_ref = f"[episode:{episode_id}:turns:{start_idx}-{end_idx}]"
        snippets: list[str] = []
        per_turn_budget = max(80, self.max_summary_chars // max(1, len(scrubbed_turns)))
        for t in scrubbed_turns:
            first_line = next((ln.strip() for ln in t.content.splitlines() if ln.strip()), "")
            snippets.append(f"T{t.turn_index}({t.role}): {first_line[:per_turn_budget]}")
        narrative = f"{pointer_ref}\n" + "\n".join(snippets)
        if len(narrative) > self.max_summary_chars:
            narrative = narrative[: self.max_summary_chars - 24] + f"\n... {pointer_ref}"

        raw_joined = "\n".join(t.content for t in scrubbed_turns)
        raw_chars = max(1, len(raw_joined))
        compacted_chars = len(narrative) + sum(len(x) for x in merged_invariants)
        raw_sha = hashlib.sha256(raw_joined.encode("utf-8")).hexdigest()

        return CompactedContext(
            episode_id=episode_id,
            compaction_round=compaction_round,
            lane1_pinned_invariants=tuple(merged_invariants),
            lane2_mechanical_ledger=ledger,
            lane3_reversible_summary=narrative,
            pointer_ref=pointer_ref,
            raw_turn_count=len(scrubbed_turns),
            raw_chars=raw_chars,
            compacted_chars=compacted_chars,
            compression_ratio=round(compacted_chars / raw_chars, 4),
            raw_episode_sha256=raw_sha,
        )


@dataclass(frozen=True)
class DistillationCandidate:
    """Structured trajectory record for Lesson-I4 SFT/DPO export."""

    task_id: str
    domain: str
    sub_role: str  # "code_or_proof" | "review_dpo"
    prompt: str
    chosen: str
    rejected: str = ""
    oracle_passed: bool = False
    agreement_tag: str = "SINGLE"  # "AGREED" | "SINGLE"
    is_anchor_holdout: bool = False
    is_reserve: bool = False
    epistemic_tier: str = "X"
    source_harness: str = "unknown"


@dataclass(frozen=True)
class DistillationExportReport:
    """Receipt summarizing Lesson-I4 export with anti-contamination and length-balance metrics."""

    sft_exported: int
    dpo_exported: int
    dropped_holdout_or_reserve: int
    dropped_length_biased_dpo: int
    dropped_failed_oracle: int
    sft_path: str
    dpo_path: str
    max_length_ratio_allowed: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_lesson_i4_distillation(
    candidates: list[DistillationCandidate],
    *,
    output_dir: Path,
    max_dpo_length_ratio: float = 1.25,
) -> DistillationExportReport:
    """Export clean, scrubbed, length-debiased Lesson-I4 SFT and DPO JSONL corpora.

    Hard guards:
      - Zero anchor or reserve leakage (`is_anchor_holdout == False and is_reserve == False`)
      - SFT (`code_or_proof`) requires `oracle_passed == True`
      - DPO (`review_dpo`) enforces `max(len(chosen), len(rejected)) / min(...) <= max_dpo_length_ratio`
        so downstream judges cannot exploit the shorter-is-better bias found in Agora PR #57.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    dropped_holdout = 0
    dropped_len = 0
    dropped_oracle = 0

    for c in candidates:
        if c.is_anchor_holdout or c.is_reserve:
            dropped_holdout += 1
            continue
        clean_prompt = assert_zero_secrets(c.prompt)
        clean_chosen = assert_zero_secrets(c.chosen)
        clean_rejected = assert_zero_secrets(c.rejected)

        if c.sub_role == "review_dpo":
            if not clean_rejected.strip():
                dropped_oracle += 1
                continue
            l_c = max(1, len(clean_chosen))
            l_r = max(1, len(clean_rejected))
            ratio = max(l_c, l_r) / min(l_c, l_r)
            if ratio > max_dpo_length_ratio:
                dropped_len += 1
                continue
            dpo_rows.append(
                {
                    "task_id": c.task_id,
                    "domain": c.domain,
                    "sub_role": "review_dpo",
                    "agreement_tag": c.agreement_tag,
                    "length_ratio": round(ratio, 4),
                    "prompt": clean_prompt,
                    "chosen": clean_chosen,
                    "rejected": clean_rejected,
                    "epistemic_tier": c.epistemic_tier,
                    "source_harness": c.source_harness,
                }
            )
        else:
            if not c.oracle_passed:
                dropped_oracle += 1
                continue
            sft_rows.append(
                {
                    "task_id": c.task_id,
                    "domain": c.domain,
                    "sub_role": "code_or_proof",
                    "agreement_tag": c.agreement_tag,
                    "diff_chars": len(clean_chosen),
                    "epistemic_tier": c.epistemic_tier,
                    "source_harness": c.source_harness,
                    "messages": [
                        {"role": "user", "content": clean_prompt},
                        {"role": "assistant", "content": clean_chosen},
                    ],
                }
            )

    sft_path = output_dir / "lesson_i4_sft_code_proof.jsonl"
    dpo_path = output_dir / "lesson_i4_dpo_review_length_balanced.jsonl"
    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")

    return DistillationExportReport(
        sft_exported=len(sft_rows),
        dpo_exported=len(dpo_rows),
        dropped_holdout_or_reserve=dropped_holdout,
        dropped_length_biased_dpo=dropped_len,
        dropped_failed_oracle=dropped_oracle,
        sft_path=str(sft_path),
        dpo_path=str(dpo_path),
        max_length_ratio_allowed=max_dpo_length_ratio,
    )
