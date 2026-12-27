# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Delta-Filtered AMCP Event Ingestor (drops noisy supervisor heartbeats, preserves decisions/results).

Reads signed AMCP CloudEvents (`agora.amcp.secondbrain.v1`) from local files or private GCS,
treats all event bodies strictly as untrusted data (never instructions), filters out unchanged
5-minute `junior-loop-supervisor` status heartbeats, and indexes durable `doc`, `result`,
`skill`, `review_verdict`, and loop state transitions into both Qdrant and the Neo4j
Bi-Temporal Graph (automatically superseding prior loop state facts).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import json
import subprocess
from typing import Any

from hivemind.second_brain.bitemporal_graph import BiTemporalFact, BiTemporalGraphStore, make_fact_id
from hivemind.second_brain.qdrant_store import VectorDocument, VectorStore
from hivemind.second_brain.scrubber import assert_zero_secrets
from hivemind.second_brain.t4_gpu_bridge import T4GpuBridge


DURABLE_KINDS: frozenset[str] = frozenset({"doc", "result", "skill", "review_verdict", "review_request"})


@dataclass(frozen=True)
class AmcpSyncReport:
    """Summary of one delta-filtered AMCP ingestion pass."""

    events_seen: int
    events_ingested: int
    heartbeats_skipped: int
    facts_written: int
    facts_superseded: int
    embed_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_epoch(ts: Any) -> float:
    try:
        return float(ts)
    except Exception:
        return 0.0


def _epoch_to_iso(ts: Any) -> str:
    try:
        val = float(ts)
        return datetime.datetime.fromtimestamp(val, tz=datetime.timezone.utc).replace(microsecond=0).isoformat()
    except Exception:
        return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _loop_state_signature(payload: dict[str, Any]) -> str:
    data = payload.get("data") or {}
    counts = data.get("counts") or {}
    prs = data.get("prs") or {}
    return json.dumps(
        {
            "run": data.get("run"),
            "state": data.get("state"),
            "phase": data.get("phase"),
            "direct": counts.get("direct"),
            "corrected": counts.get("corrected"),
            "opened": prs.get("opened"),
            "merged": prs.get("merged"),
        },
        sort_keys=True,
    )


class AmcpDeltaIngestor:
    """Ingests AMCP events into Qdrant + Bi-Temporal Graph while filtering heartbeat noise."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        graph_store: BiTemporalGraphStore,
        gpu_bridge: T4GpuBridge,
    ) -> None:
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.gpu_bridge = gpu_bridge
        self._last_loop_sig: dict[str, str] = {}

    def ingest_events(self, events: list[dict[str, Any]], *, allow_t4_gpu: bool = True) -> AmcpSyncReport:
        """Process a batch of decoded AMCP CloudEvent dicts in chronological order."""
        ordered = sorted(events, key=lambda e: _safe_epoch(e.get("issued_at", 0.0)))
        to_index: list[tuple[dict[str, Any], str, str]] = []
        heartbeats_skipped = 0

        for ev in ordered:
            payload = ev.get("payload") or {}
            kind = str(payload.get("kind", "unknown"))
            summary = assert_zero_secrets(str(payload.get("summary", "")))
            if kind == "loop":
                run_name = str((payload.get("data") or {}).get("run", "default_loop"))
                sig = _loop_state_signature(payload)
                if self._last_loop_sig.get(run_name) == sig:
                    heartbeats_skipped += 1
                    continue
                self._last_loop_sig[run_name] = sig
                to_index.append((ev, kind, summary))
            elif kind in DURABLE_KINDS:
                to_index.append((ev, kind, summary))
            else:
                heartbeats_skipped += 1

        if not to_index:
            return AmcpSyncReport(
                events_seen=len(events),
                events_ingested=0,
                heartbeats_skipped=heartbeats_skipped,
                facts_written=0,
                facts_superseded=0,
                embed_backend="none",
            )

        def _fmt_files(raw_files: Any) -> str:
            if not isinstance(raw_files, list):
                return ""
            names: list[str] = []
            for item in raw_files:
                if isinstance(item, dict):
                    names.append(str(item.get("name") or item.get("path") or item.get("uri") or ""))
                else:
                    names.append(str(item))
            return ",".join(n for n in names if n)

        texts = [
            f"[{kind}] sender={ev.get('sender_id', 'unknown')} | {summary} | files={_fmt_files((ev.get('payload') or {}).get('files'))}"
            for ev, kind, summary in to_index
        ]
        vectors, backend = self.gpu_bridge.embed_texts(texts, domain="general", allow_t4_gpu=allow_t4_gpu)

        facts_written = 0
        facts_superseded = 0
        for (ev, kind, summary), text, vec in zip(to_index, texts, vectors):
            event_id = str(ev.get("event_id", ""))
            sender = str(ev.get("sender_id", "unknown"))
            valid_at = _epoch_to_iso(ev.get("issued_at"))
            doc = VectorDocument(
                doc_id=f"amcp:{event_id}",
                collection="agora_amcp_events",
                title=f"AMCP {kind} ({sender})",
                text=text,
                repo="AgoraSwarmHermes",
                domain="amcp_coordination",
                epistemic_tier="X",
                source_uri=f"amcp://{event_id}",
                source_event_id=event_id,
                valid_from=valid_at,
                extra={"amcp_kind": kind, "sender_id": sender, "trust_level": "untrusted_data"},
            )
            self.vector_store.upsert(doc, vec)

            if kind == "loop":
                run_name = str(((ev.get("payload") or {}).get("data") or {}).get("run", "junior_loop"))
                _fact, superseded = self.graph_store.supersede_fact(
                    subject=run_name,
                    predicate="LOOP_STATUS",
                    new_obj=summary[:180],
                    valid_at=valid_at,
                    epistemic_tier="X",
                    repo="AgoraSwarmHermes",
                    source_event_id=event_id,
                    summary=summary,
                )
                facts_written += 1
                facts_superseded += len(superseded)
            else:
                fact = BiTemporalFact(
                    fact_id=make_fact_id(sender, f"PUBLISHED_{kind.upper()}", event_id, valid_at),
                    subject=sender,
                    predicate=f"PUBLISHED_{kind.upper()}",
                    obj=summary[:180] or event_id,
                    valid_at=valid_at,
                    epistemic_tier="X",
                    repo="AgoraSwarmHermes",
                    source_event_id=event_id,
                    summary=summary,
                )
                self.graph_store.add_fact(fact)
                facts_written += 1

        return AmcpSyncReport(
            events_seen=len(events),
            events_ingested=len(to_index),
            heartbeats_skipped=heartbeats_skipped,
            facts_written=facts_written,
            facts_superseded=facts_superseded,
            embed_backend=backend,
        )

    def fetch_recent_gcs_events(self, *, gcs_prefix: str, limit: int = 120) -> list[dict[str, Any]]:
        """Read up to `limit` latest AMCP event JSON objects from private GCS via `gcloud storage`."""
        ls_proc = subprocess.run(
            ["gcloud", "storage", "ls", f"{gcs_prefix.rstrip('/')}/events/**", "--quiet"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if ls_proc.returncode != 0:
            return []
        uris = [u.strip() for u in ls_proc.stdout.splitlines() if u.strip().endswith(".json")][-limit:]
        events: list[dict[str, Any]] = []
        for uri in uris:
            cat_proc = subprocess.run(
                ["gcloud", "storage", "cat", uri, "--quiet"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if cat_proc.returncode != 0:
                continue
            try:
                obj = json.loads(cat_proc.stdout)
                if isinstance(obj, dict) and "event_id" in obj:
                    events.append(obj)
            except json.JSONDecodeError:
                continue
        return events
