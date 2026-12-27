"""Bi-Temporal Dual-Graph Store (Neo4j 5.26 + Graphiti-compatible 4-timestamp model).

Implements strict bi-temporal validity (Rasmussen et al., arXiv:2501.13956):
  - valid_at / invalid_at     : when the fact was true in the engineering/math world
  - created_at / expired_at   : when the Second Brain recorded or superseded it

Superseding a fact NEVER deletes audit history: it sets `invalid_at` on the prior active
edge and links `(:FactNew)-[:SUPERSEDES]->(:FactOld)` with provenance (`receipt_sha256`,
`source_event_id`, `epistemic_tier`).
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import datetime
import hashlib
from typing import Any, Protocol

import httpx

from hivemind.second_brain.scrubber import assert_zero_secrets


def utc_now_iso() -> str:
    """Return canonical UTC ISO-8601 timestamp ending with +00:00."""
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _parse_ts(ts: str | None) -> datetime.datetime | None:
    if not ts:
        return None
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


@dataclass(frozen=True)
class BiTemporalFact:
    """A single bi-temporal knowledge graph edge/fact with Elenchus epistemic provenance."""

    fact_id: str
    subject: str
    predicate: str
    obj: str
    valid_at: str
    invalid_at: str | None = None
    created_at: str = ""
    expired_at: str | None = None
    epistemic_tier: str = "X"
    repo: str = ""
    receipt_sha256: str = ""
    source_event_id: str = ""
    supersedes_fact_id: str | None = None
    summary: str = ""

    def is_valid_as_of(self, as_of_utc: str) -> bool:
        """Return True iff `valid_at <= as_of_utc < invalid_at` (or invalid_at is None)."""
        target = _parse_ts(as_of_utc)
        start = _parse_ts(self.valid_at)
        end = _parse_ts(self.invalid_at)
        if target is None or start is None:
            return False
        if target < start:
            return False
        if end is not None and target >= end:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_fact_id(subject: str, predicate: str, obj: str, valid_at: str) -> str:
    raw = f"{subject}|{predicate}|{obj}|{valid_at}".encode("utf-8")
    return "fact-" + hashlib.sha256(raw).hexdigest()[:16]


def _enforce_tier_receipt(epistemic_tier: str, receipt_sha256: str) -> None:
    """Mirror AgoraSpec.SecondBrainWiki Theorem 3.3: Tier A/B facts require a receipt digest."""
    if epistemic_tier.upper() in ("A", "B") and not receipt_sha256.strip():
        raise ValueError(
            f"Elenchus Theorem 3.3 violation: Tier {epistemic_tier} fact requires non-empty receipt_sha256"
        )


class BiTemporalGraphStore(Protocol):
    """Protocol implemented by both InMemoryBiTemporalGraph and Neo4jBiTemporalGraph."""

    def add_fact(self, fact: BiTemporalFact) -> BiTemporalFact: ...

    def supersede_fact(
        self,
        *,
        subject: str,
        predicate: str,
        new_obj: str,
        valid_at: str,
        epistemic_tier: str = "X",
        repo: str = "",
        receipt_sha256: str = "",
        source_event_id: str = "",
        summary: str = "",
    ) -> tuple[BiTemporalFact, list[str]]: ...

    def query_as_of(
        self,
        *,
        entity: str | None = None,
        predicate: str | None = None,
        as_of_utc: str | None = None,
        include_superseded: bool = False,
        limit: int = 50,
    ) -> list[BiTemporalFact]: ...

    def get_neighborhood(
        self,
        seed_entities: list[str],
        *,
        as_of_utc: str | None = None,
        max_hops: int = 2,
        limit: int = 100,
    ) -> list[BiTemporalFact]: ...

    def health(self) -> dict[str, Any]: ...


class InMemoryBiTemporalGraph:
    """Deterministic in-memory bi-temporal graph for unit tests and offline dry-runs."""

    def __init__(self) -> None:
        self._facts: dict[str, BiTemporalFact] = {}

    def add_fact(self, fact: BiTemporalFact) -> BiTemporalFact:
        _enforce_tier_receipt(fact.epistemic_tier, fact.receipt_sha256)
        clean = BiTemporalFact(
            fact_id=fact.fact_id or make_fact_id(fact.subject, fact.predicate, fact.obj, fact.valid_at),
            subject=assert_zero_secrets(fact.subject),
            predicate=assert_zero_secrets(fact.predicate),
            obj=assert_zero_secrets(fact.obj),
            valid_at=fact.valid_at or utc_now_iso(),
            invalid_at=fact.invalid_at,
            created_at=fact.created_at or utc_now_iso(),
            expired_at=fact.expired_at,
            epistemic_tier=fact.epistemic_tier.upper(),
            repo=assert_zero_secrets(fact.repo),
            receipt_sha256=fact.receipt_sha256.strip(),
            source_event_id=fact.source_event_id.strip(),
            supersedes_fact_id=fact.supersedes_fact_id,
            summary=assert_zero_secrets(fact.summary),
        )
        self._facts[clean.fact_id] = clean
        return clean

    def supersede_fact(
        self,
        *,
        subject: str,
        predicate: str,
        new_obj: str,
        valid_at: str,
        epistemic_tier: str = "X",
        repo: str = "",
        receipt_sha256: str = "",
        source_event_id: str = "",
        summary: str = "",
    ) -> tuple[BiTemporalFact, list[str]]:
        _enforce_tier_receipt(epistemic_tier, receipt_sha256)
        now = utc_now_iso()
        superseded_ids: list[str] = []
        for fid, existing in list(self._facts.items()):
            if existing.subject == subject and existing.predicate == predicate and existing.invalid_at is None:
                superseded_ids.append(fid)
                self._facts[fid] = BiTemporalFact(
                    **{
                        **existing.to_dict(),
                        "invalid_at": valid_at,
                        "expired_at": now,
                    }
                )
        new_fact = BiTemporalFact(
            fact_id=make_fact_id(subject, predicate, new_obj, valid_at),
            subject=subject,
            predicate=predicate,
            obj=new_obj,
            valid_at=valid_at,
            invalid_at=None,
            created_at=now,
            expired_at=None,
            epistemic_tier=epistemic_tier,
            repo=repo,
            receipt_sha256=receipt_sha256,
            source_event_id=source_event_id,
            supersedes_fact_id=superseded_ids[-1] if superseded_ids else None,
            summary=summary,
        )
        stored = self.add_fact(new_fact)
        return stored, superseded_ids

    def query_as_of(
        self,
        *,
        entity: str | None = None,
        predicate: str | None = None,
        as_of_utc: str | None = None,
        include_superseded: bool = False,
        limit: int = 50,
    ) -> list[BiTemporalFact]:
        out: list[BiTemporalFact] = []
        needle = entity.lower() if entity else None
        for fact in self._facts.values():
            if needle and needle not in fact.subject.lower() and needle not in fact.obj.lower():
                continue
            if predicate and fact.predicate != predicate:
                continue
            if not include_superseded:
                if as_of_utc:
                    if not fact.is_valid_as_of(as_of_utc):
                        continue
                elif fact.invalid_at is not None:
                    continue
            out.append(fact)
        out.sort(key=lambda f: (f.valid_at, f.fact_id), reverse=True)
        return out[:limit]

    def get_neighborhood(
        self,
        seed_entities: list[str],
        *,
        as_of_utc: str | None = None,
        max_hops: int = 2,
        limit: int = 100,
    ) -> list[BiTemporalFact]:
        frontier = {e.lower() for e in seed_entities if e.strip()}
        visited_ids: set[str] = set()
        collected: list[BiTemporalFact] = []
        active = self.query_as_of(as_of_utc=as_of_utc, include_superseded=False, limit=10000)

        for _ in range(max(1, max_hops)):
            next_frontier: set[str] = set()
            for fact in active:
                if fact.fact_id in visited_ids:
                    continue
                s_low, o_low = fact.subject.lower(), fact.obj.lower()
                if any(f in s_low or f in o_low for f in frontier):
                    visited_ids.add(fact.fact_id)
                    collected.append(fact)
                    next_frontier.add(s_low)
                    next_frontier.add(o_low)
                    if len(collected) >= limit:
                        return collected
            if not next_frontier:
                break
            frontier = next_frontier
        return collected

    def health(self) -> dict[str, Any]:
        active = sum(1 for f in self._facts.values() if f.invalid_at is None)
        return {
            "backend": "in_memory",
            "ok": True,
            "total_facts": len(self._facts),
            "active_facts": active,
            "superseded_facts": len(self._facts) - active,
        }


class Neo4jBiTemporalGraph:
    """Production Neo4j 5.26 Community bi-temporal graph using the HTTP Transactional Cypher API."""

    def __init__(
        self,
        *,
        http_url: str,
        user: str = "neo4j",
        password: str = "",
        database: str = "neo4j",
        timeout_s: float = 10.0,
    ) -> None:
        self.http_url = http_url.rstrip("/")
        self.database = database
        self.timeout_s = timeout_s
        token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        self._headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _cypher(self, statement: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        url = f"{self.http_url}/db/{self.database}/tx/commit"
        payload = {"statements": [{"statement": statement, "parameters": parameters or {}}]}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=self._headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        errors = data.get("errors") or []
        if errors:
            raise RuntimeError(f"Neo4j Cypher error: {errors[0].get('message', errors)}")
        results = data.get("results") or []
        if not results:
            return []
        cols = results[0].get("columns", [])
        rows = []
        for entry in results[0].get("data", []):
            vals = entry.get("row", [])
            rows.append(dict(zip(cols, vals)))
        return rows

    def ensure_schema(self) -> None:
        """Create idempotent Neo4j 5.26 uniqueness and range indexes for bi-temporal lookups."""
        stmts = [
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "CREATE CONSTRAINT fact_id_unique IF NOT EXISTS FOR (f:BiTemporalFact) REQUIRE f.fact_id IS UNIQUE",
            "CREATE INDEX fact_valid_idx IF NOT EXISTS FOR (f:BiTemporalFact) ON (f.valid_at, f.invalid_at)",
            "CREATE INDEX fact_pred_idx IF NOT EXISTS FOR (f:BiTemporalFact) ON (f.predicate)",
        ]
        for stmt in stmts:
            self._cypher(stmt)

    def add_fact(self, fact: BiTemporalFact) -> BiTemporalFact:
        _enforce_tier_receipt(fact.epistemic_tier, fact.receipt_sha256)
        fid = fact.fact_id or make_fact_id(fact.subject, fact.predicate, fact.obj, fact.valid_at)
        now = fact.created_at or utc_now_iso()
        clean = BiTemporalFact(
            fact_id=fid,
            subject=assert_zero_secrets(fact.subject),
            predicate=assert_zero_secrets(fact.predicate),
            obj=assert_zero_secrets(fact.obj),
            valid_at=fact.valid_at or now,
            invalid_at=fact.invalid_at,
            created_at=now,
            expired_at=fact.expired_at,
            epistemic_tier=fact.epistemic_tier.upper(),
            repo=assert_zero_secrets(fact.repo),
            receipt_sha256=fact.receipt_sha256.strip(),
            source_event_id=fact.source_event_id.strip(),
            supersedes_fact_id=fact.supersedes_fact_id,
            summary=assert_zero_secrets(fact.summary),
        )
        cypher = """
        MERGE (s:Entity {name: $subject})
        MERGE (o:Entity {name: $obj})
        MERGE (f:BiTemporalFact {fact_id: $fact_id})
        SET f.subject = $subject,
            f.predicate = $predicate,
            f.obj = $obj,
            f.valid_at = $valid_at,
            f.invalid_at = $invalid_at,
            f.created_at = $created_at,
            f.expired_at = $expired_at,
            f.epistemic_tier = $epistemic_tier,
            f.repo = $repo,
            f.receipt_sha256 = $receipt_sha256,
            f.source_event_id = $source_event_id,
            f.supersedes_fact_id = $supersedes_fact_id,
            f.summary = $summary
        MERGE (s)-[:SUBJECT_OF]->(f)
        MERGE (f)-[:OBJECT_IS]->(o)
        WITH f
        OPTIONAL MATCH (old:BiTemporalFact {fact_id: $supersedes_fact_id})
        FOREACH (_ IN CASE WHEN old IS NOT NULL THEN [1] ELSE [] END |
            MERGE (f)-[:SUPERSEDES]->(old)
        )
        RETURN f.fact_id AS fact_id
        """
        self._cypher(cypher, clean.to_dict())
        return clean

    def supersede_fact(
        self,
        *,
        subject: str,
        predicate: str,
        new_obj: str,
        valid_at: str,
        epistemic_tier: str = "X",
        repo: str = "",
        receipt_sha256: str = "",
        source_event_id: str = "",
        summary: str = "",
    ) -> tuple[BiTemporalFact, list[str]]:
        _enforce_tier_receipt(epistemic_tier, receipt_sha256)
        now = utc_now_iso()
        clean_sub = assert_zero_secrets(subject)
        clean_pred = assert_zero_secrets(predicate)
        rows = self._cypher(
            """
            MATCH (old:BiTemporalFact {subject: $subject, predicate: $predicate})
            WHERE old.invalid_at IS NULL
            SET old.invalid_at = $valid_at, old.expired_at = $now
            RETURN old.fact_id AS fact_id
            """,
            {"subject": clean_sub, "predicate": clean_pred, "valid_at": valid_at, "now": now},
        )
        superseded_ids = [str(r["fact_id"]) for r in rows if r.get("fact_id")]
        new_fact = BiTemporalFact(
            fact_id=make_fact_id(clean_sub, clean_pred, new_obj, valid_at),
            subject=clean_sub,
            predicate=clean_pred,
            obj=new_obj,
            valid_at=valid_at,
            invalid_at=None,
            created_at=now,
            expired_at=None,
            epistemic_tier=epistemic_tier,
            repo=repo,
            receipt_sha256=receipt_sha256,
            source_event_id=source_event_id,
            supersedes_fact_id=superseded_ids[-1] if superseded_ids else None,
            summary=summary,
        )
        stored = self.add_fact(new_fact)
        return stored, superseded_ids

    @staticmethod
    def _row_to_fact(node: dict[str, Any]) -> BiTemporalFact:
        return BiTemporalFact(
            fact_id=str(node.get("fact_id", "")),
            subject=str(node.get("subject", "")),
            predicate=str(node.get("predicate", "")),
            obj=str(node.get("obj", "")),
            valid_at=str(node.get("valid_at", "")),
            invalid_at=node.get("invalid_at"),
            created_at=str(node.get("created_at", "")),
            expired_at=node.get("expired_at"),
            epistemic_tier=str(node.get("epistemic_tier", "X")),
            repo=str(node.get("repo", "")),
            receipt_sha256=str(node.get("receipt_sha256", "")),
            source_event_id=str(node.get("source_event_id", "")),
            supersedes_fact_id=node.get("supersedes_fact_id"),
            summary=str(node.get("summary", "")),
        )

    def query_as_of(
        self,
        *,
        entity: str | None = None,
        predicate: str | None = None,
        as_of_utc: str | None = None,
        include_superseded: bool = False,
        limit: int = 50,
    ) -> list[BiTemporalFact]:
        where_clauses: list[str] = []
        params: dict[str, Any] = {"limit": int(limit)}
        if entity:
            where_clauses.append("(toLower(f.subject) CONTAINS toLower($entity) OR toLower(f.obj) CONTAINS toLower($entity))")
            params["entity"] = entity
        if predicate:
            where_clauses.append("f.predicate = $predicate")
            params["predicate"] = predicate
        if not include_superseded and not as_of_utc:
            where_clauses.append("f.invalid_at IS NULL")
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        rows = self._cypher(
            f"MATCH (f:BiTemporalFact) {where_sql} RETURN properties(f) AS f ORDER BY f.valid_at DESC LIMIT $limit",
            params,
        )
        facts = [self._row_to_fact(r["f"]) for r in rows if isinstance(r.get("f"), dict)]
        if as_of_utc and not include_superseded:
            facts = [f for f in facts if f.is_valid_as_of(as_of_utc)]
        return facts[:limit]

    def get_neighborhood(
        self,
        seed_entities: list[str],
        *,
        as_of_utc: str | None = None,
        max_hops: int = 2,
        limit: int = 100,
    ) -> list[BiTemporalFact]:
        clean_seeds = [s.strip().lower() for s in seed_entities if s.strip()]
        if not clean_seeds:
            return []
        rows = self._cypher(
            """
            MATCH (f:BiTemporalFact)
            WHERE any(seed IN $seeds WHERE toLower(f.subject) CONTAINS seed OR toLower(f.obj) CONTAINS seed)
            RETURN properties(f) AS f
            ORDER BY f.valid_at DESC
            LIMIT $limit
            """,
            {"seeds": clean_seeds, "limit": int(limit)},
        )
        first_hop = [self._row_to_fact(r["f"]) for r in rows if isinstance(r.get("f"), dict)]
        if as_of_utc:
            first_hop = [f for f in first_hop if f.is_valid_as_of(as_of_utc)]
        else:
            first_hop = [f for f in first_hop if f.invalid_at is None]

        if max_hops <= 1 or not first_hop:
            return first_hop[:limit]

        hop2_seeds = list({f.subject.lower() for f in first_hop} | {f.obj.lower() for f in first_hop})[:30]
        rows2 = self._cypher(
            """
            MATCH (f:BiTemporalFact)
            WHERE toLower(f.subject) IN $seeds OR toLower(f.obj) IN $seeds
            RETURN properties(f) AS f
            ORDER BY f.valid_at DESC
            LIMIT $limit
            """,
            {"seeds": hop2_seeds, "limit": int(limit)},
        )
        seen = {f.fact_id: f for f in first_hop}
        for r in rows2:
            if not isinstance(r.get("f"), dict):
                continue
            fact = self._row_to_fact(r["f"])
            if as_of_utc and not fact.is_valid_as_of(as_of_utc):
                continue
            if not as_of_utc and fact.invalid_at is not None:
                continue
            seen[fact.fact_id] = fact
        return list(seen.values())[:limit]

    def health(self) -> dict[str, Any]:
        try:
            rows = self._cypher(
                """
                OPTIONAL MATCH (f:BiTemporalFact)
                RETURN count(f) AS total,
                       sum(CASE WHEN f.invalid_at IS NULL THEN 1 ELSE 0 END) AS active
                """
            )
            total = int(rows[0].get("total", 0)) if rows else 0
            active = int(rows[0].get("active", 0)) if rows else 0
            return {
                "backend": "neo4j_5_26",
                "ok": True,
                "total_facts": total,
                "active_facts": active,
                "superseded_facts": total - active,
            }
        except Exception as exc:
            return {"backend": "neo4j_5_26", "ok": False, "error": str(exc)}
