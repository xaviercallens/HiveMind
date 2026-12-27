"""Qdrant 1.x Hybrid Vector + Full-Text BM25 Store with Anti-Contamination Filters.

Manages the 5 typed Second Brain collections:
  - agora_docs_papers
  - agora_wiki_compiled
  - agora_amcp_events
  - agora_lean_premises
  - agora_episodes_compact

Enforces zero-trust secret scrubbing (Theorem 3.5), scalar INT8 quantization,
dense + lexical Reciprocal Rank Fusion (RRF), and mandatory holdout isolation
(`is_anchor_holdout == false AND is_reserve == false`) for junior-loop queries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import re
from typing import Any, Protocol
import uuid

import httpx

from hivemind.second_brain.scrubber import assert_zero_secrets


COLLECTIONS: tuple[str, ...] = (
    "agora_docs_papers",
    "agora_wiki_compiled",
    "agora_amcp_events",
    "agora_lean_premises",
    "agora_episodes_compact",
)

_WORD_RE = re.compile(r"[a-z0-9_./:-]{2,}")


@dataclass(frozen=True)
class VectorDocument:
    """A scrubbed, provenance-linked chunk stored in Qdrant."""

    doc_id: str
    collection: str
    title: str
    text: str
    repo: str = ""
    domain: str = "general"
    epistemic_tier: str = "X"
    receipt_sha256: str = ""
    source_uri: str = ""
    source_event_id: str = ""
    valid_from: str = ""
    valid_until: str | None = None
    is_anchor_holdout: bool = False
    is_reserve: bool = False
    extra: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        base = asdict(self)
        extra = base.pop("extra") or {}
        base["title"] = assert_zero_secrets(self.title)
        base["text"] = assert_zero_secrets(self.text)
        base["repo"] = assert_zero_secrets(self.repo)
        base["source_uri"] = assert_zero_secrets(self.source_uri)
        base["epistemic_tier"] = self.epistemic_tier.upper()
        for k, v in extra.items():
            base[k] = assert_zero_secrets(str(v)) if isinstance(v, str) else v
        return base


def stable_point_uuid(doc_id: str) -> str:
    """Deterministically map any string ID into a Qdrant-valid UUIDv5."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"agora-second-brain:{doc_id}"))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def _bm25_lexical_score(query: str, text: str) -> float:
    q_toks = _WORD_RE.findall(query.lower())
    if not q_toks:
        return 0.0
    d_toks = _WORD_RE.findall(text.lower())
    if not d_toks:
        return 0.0
    freq: dict[str, int] = {}
    for t in d_toks:
        freq[t] = freq.get(t, 0) + 1
    dl = len(d_toks)
    avgdl = 120.0
    k1, b = 1.5, 0.75
    score = 0.0
    for qt in set(q_toks):
        tf = freq.get(qt, 0)
        if tf > 0:
            score += (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)))
    return score


def rrf_fuse(dense_ranked: list[dict[str, Any]], lexical_ranked: list[dict[str, Any]], *, k: int = 60, top_k: int = 8) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion (RRF) combining dense vector and BM25 lexical rankings."""
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(dense_ranked, start=1):
        pid = str(item["id"])
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
        payloads[pid] = dict(item)
    for rank, item in enumerate(lexical_ranked, start=1):
        pid = str(item["id"])
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
        if pid not in payloads:
            payloads[pid] = dict(item)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    out: list[dict[str, Any]] = []
    for pid, rrf_score in ordered:
        row = dict(payloads[pid])
        row["score"] = round(rrf_score, 6)
        out.append(row)
    return out


class VectorStore(Protocol):
    """Protocol implemented by both InMemoryQdrantStore and QdrantRestStore."""

    def ensure_collections(self) -> list[str]: ...

    def upsert(self, doc: VectorDocument, vector: list[float]) -> str: ...

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        collections: list[str] | None = None,
        repo: str | None = None,
        domain: str | None = None,
        exclude_holdouts: bool = True,
        top_k: int = 8,
    ) -> list[dict[str, Any]]: ...

    def health(self) -> dict[str, Any]: ...


class InMemoryQdrantStore:
    """In-memory hybrid vector + BM25 RRF store for tests and offline validation."""

    def __init__(self, *, vector_dim: int = 384) -> None:
        self.vector_dim = vector_dim
        self._store: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {c: {} for c in COLLECTIONS}

    def ensure_collections(self) -> list[str]:
        for c in COLLECTIONS:
            self._store.setdefault(c, {})
        return list(COLLECTIONS)

    def upsert(self, doc: VectorDocument, vector: list[float]) -> str:
        if doc.collection not in self._store:
            raise ValueError(f"Unknown collection '{doc.collection}'; expected one of {COLLECTIONS}")
        if doc.epistemic_tier.upper() in ("A", "B") and not doc.receipt_sha256.strip():
            raise ValueError(f"Elenchus Theorem 3.3 violation: Tier {doc.epistemic_tier} doc requires receipt_sha256")
        pid = stable_point_uuid(doc.doc_id)
        self._store[doc.collection][pid] = (list(vector), doc.to_payload())
        return pid

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        collections: list[str] | None = None,
        repo: str | None = None,
        domain: str | None = None,
        exclude_holdouts: bool = True,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        target_cols = collections or list(COLLECTIONS)
        dense_hits: list[dict[str, Any]] = []
        lex_hits: list[dict[str, Any]] = []

        for col in target_cols:
            for pid, (vec, payload) in self._store.get(col, {}).items():
                if exclude_holdouts and (payload.get("is_anchor_holdout") or payload.get("is_reserve")):
                    continue
                if repo and payload.get("repo") != repo:
                    continue
                if domain and payload.get("domain") != domain:
                    continue
                row = {"id": payload.get("doc_id", pid), "point_uuid": pid, "collection": col, **payload}
                d_score = _cosine(query_vector, vec)
                l_score = _bm25_lexical_score(query_text, f"{payload.get('title', '')} {payload.get('text', '')}")
                dense_hits.append({**row, "dense_score": round(d_score, 6)})
                if l_score > 0.0:
                    lex_hits.append({**row, "bm25_score": round(l_score, 6)})

        dense_hits.sort(key=lambda r: (-r["dense_score"], r["id"]))
        lex_hits.sort(key=lambda r: (-r["bm25_score"], r["id"]))
        return rrf_fuse(dense_hits[: top_k * 3], lex_hits[: top_k * 3], top_k=top_k)

    def health(self) -> dict[str, Any]:
        counts = {c: len(items) for c, items in self._store.items()}
        return {"backend": "in_memory_qdrant", "ok": True, "collections": counts, "total_points": sum(counts.values())}


class QdrantRestStore:
    """Production Qdrant 1.x REST client with INT8 quantization, payload indexes, and hybrid RRF."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str = "",
        vector_dim: int = 384,
        timeout_s: float = 10.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.vector_dim = vector_dim
        self.timeout_s = timeout_s
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["api-key"] = api_key

    def ensure_collections(self) -> list[str]:
        created: list[str] = []
        with httpx.Client(timeout=self.timeout_s) as client:
            for col in COLLECTIONS:
                r = client.get(f"{self.url}/collections/{col}", headers=self._headers)
                if r.status_code == 404:
                    body = {
                        "vectors": {"size": self.vector_dim, "distance": "Cosine"},
                        "quantization_config": {
                            "scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}
                        },
                    }
                    cr = client.put(f"{self.url}/collections/{col}", headers=self._headers, json=body)
                    cr.raise_for_status()
                    created.append(col)
                # Ensure payload indexes for fast filterable HNSW + full-text BM25
                for field_name, schema in (
                    ("repo", "keyword"),
                    ("domain", "keyword"),
                    ("epistemic_tier", "keyword"),
                    ("is_anchor_holdout", "bool"),
                    ("is_reserve", "bool"),
                    ("text", {"type": "text", "tokenizer": "word", "min_token_len": 2, "lowercase": True}),
                ):
                    client.put(
                        f"{self.url}/collections/{col}/index",
                        headers=self._headers,
                        json={"field_name": field_name, "field_schema": schema},
                    )
        return created

    def upsert(self, doc: VectorDocument, vector: list[float]) -> str:
        if doc.collection not in COLLECTIONS:
            raise ValueError(f"Unknown collection '{doc.collection}'; expected one of {COLLECTIONS}")
        if doc.epistemic_tier.upper() in ("A", "B") and not doc.receipt_sha256.strip():
            raise ValueError(f"Elenchus Theorem 3.3 violation: Tier {doc.epistemic_tier} doc requires receipt_sha256")
        pid = stable_point_uuid(doc.doc_id)
        payload = doc.to_payload()
        payload["content_sha256"] = hashlib.sha256(payload["text"].encode("utf-8")).hexdigest()
        with httpx.Client(timeout=self.timeout_s) as client:
            r = client.put(
                f"{self.url}/collections/{doc.collection}/points?wait=true",
                headers=self._headers,
                json={"points": [{"id": pid, "vector": vector, "payload": payload}]},
            )
            r.raise_for_status()
        return pid

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        collections: list[str] | None = None,
        repo: str | None = None,
        domain: str | None = None,
        exclude_holdouts: bool = True,
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        target_cols = [c for c in (collections or list(COLLECTIONS)) if c in COLLECTIONS]
        must: list[dict[str, Any]] = []
        if exclude_holdouts:
            must.append({"key": "is_anchor_holdout", "match": {"value": False}})
            must.append({"key": "is_reserve", "match": {"value": False}})
        if repo:
            must.append({"key": "repo", "match": {"value": repo}})
        if domain:
            must.append({"key": "domain", "match": {"value": domain}})

        q_filter = {"must": must} if must else None
        dense_hits: list[dict[str, Any]] = []
        lex_hits: list[dict[str, Any]] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            for col in target_cols:
                # Dense vector search via Qdrant Query API
                body: dict[str, Any] = {
                    "query": query_vector,
                    "limit": top_k * 2,
                    "with_payload": True,
                }
                if q_filter:
                    body["filter"] = q_filter
                r = client.post(f"{self.url}/collections/{col}/points/query", headers=self._headers, json=body)
                if r.status_code != 200:
                    continue
                pts = r.json().get("result", {}).get("points", [])
                for pt in pts:
                    pl = pt.get("payload") or {}
                    row = {
                        "id": pl.get("doc_id", str(pt.get("id"))),
                        "point_uuid": str(pt.get("id")),
                        "collection": col,
                        "dense_score": round(float(pt.get("score", 0.0)), 6),
                        **pl,
                    }
                    dense_hits.append(row)
                    bm25 = _bm25_lexical_score(query_text, f"{pl.get('title', '')} {pl.get('text', '')}")
                    if bm25 > 0.0:
                        lex_hits.append({**row, "bm25_score": round(bm25, 6)})

                # Full-text match scroll for exact lexical recall (Lean identifiers, SHA-256, PR numbers)
                lex_must = list(must) + [{"key": "text", "match": {"text": query_text[:120]}}]
                sr = client.post(
                    f"{self.url}/collections/{col}/points/scroll",
                    headers=self._headers,
                    json={"filter": {"must": lex_must}, "limit": top_k * 2, "with_payload": True, "with_vector": False},
                )
                if sr.status_code == 200:
                    for pt in sr.json().get("result", {}).get("points", []):
                        pl = pt.get("payload") or {}
                        bm25 = _bm25_lexical_score(query_text, f"{pl.get('title', '')} {pl.get('text', '')}")
                        lex_hits.append(
                            {
                                "id": pl.get("doc_id", str(pt.get("id"))),
                                "point_uuid": str(pt.get("id")),
                                "collection": col,
                                "bm25_score": round(max(bm25, 0.1), 6),
                                **pl,
                            }
                        )

        dense_hits.sort(key=lambda x: (-x["dense_score"], x["id"]))
        lex_hits.sort(key=lambda x: (-x["bm25_score"], x["id"]))
        return rrf_fuse(dense_hits, lex_hits, top_k=top_k)

    def health(self) -> dict[str, Any]:
        try:
            counts: dict[str, int] = {}
            with httpx.Client(timeout=self.timeout_s) as client:
                r = client.get(f"{self.url}/collections", headers=self._headers)
                r.raise_for_status()
                for col in COLLECTIONS:
                    cr = client.get(f"{self.url}/collections/{col}", headers=self._headers)
                    if cr.status_code == 200:
                        counts[col] = int(cr.json().get("result", {}).get("points_count", 0))
            return {
                "backend": "qdrant_rest",
                "ok": True,
                "collections": counts,
                "total_points": sum(counts.values()),
            }
        except Exception as exc:
            return {"backend": "qdrant_rest", "ok": False, "error": str(exc)}
