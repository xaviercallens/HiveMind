# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unified Option 2 Second Brain Server: FastAPI REST + MCP JSON-RPC 2.0 + Bi-Temporal Graph Explorer UI."""

from __future__ import annotations

import hmac
import importlib.util
import json
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hivemind.second_brain.amcp_ingestor import AmcpDeltaIngestor
from hivemind.second_brain.amcp_t4_coordinator import AmcpT4Coordinator
from hivemind.second_brain.bitemporal_graph import (
    BiTemporalFact,
    BiTemporalGraphStore,
    InMemoryBiTemporalGraph,
    Neo4jBiTemporalGraph,
    make_fact_id,
    utc_now_iso,
)
from hivemind.second_brain.compaction_distill import (
    DistillationCandidate,
    EpisodeStore,
    EpisodeTurn,
    KnowledgeTriageCompactor,
    export_lesson_i4_distillation,
)
from hivemind.second_brain.config import SecondBrainConfig
from hivemind.second_brain.hipporag_ppr import HippoRAGRetriever
from hivemind.second_brain.qdrant_store import (
    COLLECTIONS,
    InMemoryQdrantStore,
    QdrantRestStore,
    VectorDocument,
    VectorStore,
)
from hivemind.second_brain.t4_gpu_bridge import T4GpuBridge


MCP_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "brain_hybrid_search",
        "description": "Hybrid dense + BM25 RRF search across Qdrant collections with mandatory anti-contamination filtering.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "collections": {"type": "array", "items": {"type": "string"}},
                "repo": {"type": "string"},
                "domain": {"type": "string"},
                "exclude_holdouts": {"type": "boolean", "default": True},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "brain_hipporag_ppr",
        "description": "HippoRAG 2 Personalized PageRank multi-hop retrieval combining Qdrant passages and Neo4j bi-temporal facts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "as_of_utc": {"type": "string"},
                "max_hops": {"type": "integer", "default": 2},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    },
    {
        "name": "brain_graph_as_of",
        "description": "Query bi-temporal Neo4j 5.26 / Graphiti facts valid at a specific UTC timestamp (or currently active).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string"},
                "predicate": {"type": "string"},
                "as_of_utc": {"type": "string"},
                "include_superseded": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "default": 50},
            },
        },
    },
    {
        "name": "brain_graph_supersede",
        "description": "Non-destructively supersede an active bi-temporal fact (closes invalid_at on old edge and links SUPERSEDES).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "predicate": {"type": "string"},
                "new_obj": {"type": "string"},
                "valid_at": {"type": "string"},
                "epistemic_tier": {"type": "string", "default": "X"},
                "repo": {"type": "string", "default": ""},
                "receipt_sha256": {"type": "string", "default": ""},
                "source_event_id": {"type": "string", "default": ""},
                "summary": {"type": "string", "default": ""},
            },
            "required": ["subject", "predicate", "new_obj"],
        },
    },
    {
        "name": "brain_episode_compact",
        "description": "Store scrubbed conversation turns immutably and run 3-Lane Knowledge Triage Reversible Compaction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
                "turns": {"type": "array", "items": {"type": "object"}},
                "pinned_invariants": {"type": "array", "items": {"type": "string"}},
                "compaction_round": {"type": "integer", "default": 1},
            },
            "required": ["episode_id", "turns"],
        },
    },
    {
        "name": "brain_episode_expand",
        "description": "Reversibly page back raw scrubbed turns from an immutable stored episode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
                "start_turn": {"type": "integer", "default": 0},
                "end_turn": {"type": "integer"},
            },
            "required": ["episode_id"],
        },
    },
    {
        "name": "brain_t4_status",
        "description": "Read-only probe of GCP Tesla T4 GPU endpoints (10.150.0.6) and AgoraSwarmHermes AMCP coordination route.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "brain_amcp_t4_dispatch",
        "description": "Create a scrubbed AMCP T4 GPU job manifest for AgoraSwarmHermes (claude-code-hermes on node1) with VRAM/lease guards.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_type": {
                    "type": "string",
                    "enum": ["vllm_pooling_embed", "paddleocr_pdf_batch", "graph_extract_ollama", "jepa_lean_verify", "t4_worker_activate"],
                },
                "summary": {"type": "string"},
                "source_uris": {"type": "array", "items": {"type": "string"}},
                "collection": {"type": "string", "default": "agora_docs_papers"},
                "model_id": {"type": "string"},
                "max_batch_items": {"type": "integer", "default": 32},
                "sender_id": {"type": "string"},
            },
            "required": ["job_type", "summary"],
        },
    },
]


class DocumentIngestRequest(BaseModel):
    doc_id: str
    collection: str = "agora_docs_papers"
    title: str
    text: str
    repo: str = ""
    domain: str = "general"
    epistemic_tier: str = "X"
    receipt_sha256: str = ""
    source_uri: str = ""
    source_event_id: str = ""
    valid_from: str = ""
    is_anchor_holdout: bool = False
    is_reserve: bool = False
    allow_t4_gpu: bool = True


class SearchRequest(BaseModel):
    query: str
    collections: list[str] | None = None
    repo: str | None = None
    domain: str | None = None
    as_of_utc: str | None = None
    use_hipporag_ppr: bool = True
    max_hops: int = 2
    exclude_holdouts: bool = True
    top_k: int = Field(default=8, ge=1, le=50)
    allow_t4_gpu: bool = True


class FactCreateRequest(BaseModel):
    subject: str
    predicate: str
    obj: str
    valid_at: str = ""
    epistemic_tier: str = "X"
    repo: str = ""
    receipt_sha256: str = ""
    source_event_id: str = ""
    summary: str = ""


class FactSupersedeRequest(BaseModel):
    subject: str
    predicate: str
    new_obj: str
    valid_at: str = ""
    epistemic_tier: str = "X"
    repo: str = ""
    receipt_sha256: str = ""
    source_event_id: str = ""
    summary: str = ""


class TurnModel(BaseModel):
    turn_index: int
    role: str
    content: str
    harness: str = "unknown"
    timestamp_utc: str = ""


class EpisodeCompactRequest(BaseModel):
    episode_id: str
    turns: list[TurnModel]
    pinned_invariants: list[str] = Field(default_factory=list)
    compaction_round: int = 1
    repo: str = ""
    is_anchor_holdout: bool = False
    is_reserve: bool = False


class DistillationCandidateModel(BaseModel):
    task_id: str
    domain: str
    sub_role: str = "code_or_proof"
    prompt: str
    chosen: str
    rejected: str = ""
    oracle_passed: bool = False
    agreement_tag: str = "SINGLE"
    is_anchor_holdout: bool = False
    is_reserve: bool = False
    epistemic_tier: str = "X"
    source_harness: str = "unknown"


class DistillationExportRequest(BaseModel):
    candidates: list[DistillationCandidateModel]
    max_dpo_length_ratio: float = Field(default=1.25, ge=1.0, le=5.0)


class AmcpIngestRequest(BaseModel):
    events: list[dict[str, Any]] | None = None
    fetch_from_gcs: bool = False
    limit: int = Field(default=100, ge=1, le=500)
    allow_t4_gpu: bool = True


class AmcpT4DispatchRequest(BaseModel):
    job_type: str
    summary: str
    source_uris: list[str] = Field(default_factory=list)
    collection: str = "agora_docs_papers"
    model_id: str | None = None
    max_batch_items: int = Field(default=32, ge=1, le=500)
    sender_id: str | None = None
    repo: str = "xaviercallens/HiveMind"


class SecondBrainService:
    """Core orchestrator wiring Qdrant, Neo4j 5.26, HippoRAG 2 PPR, Compactor, AMCP, and T4 Bridge."""

    def __init__(
        self,
        *,
        config: SecondBrainConfig,
        vector_store: VectorStore,
        graph_store: BiTemporalGraphStore,
        gpu_bridge: T4GpuBridge | None = None,
    ) -> None:
        self.config = config
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.gpu_bridge = gpu_bridge or T4GpuBridge(config)
        self.ppr = HippoRAGRetriever(damping=0.5)
        self.compactor = KnowledgeTriageCompactor()
        self.episodes = EpisodeStore(config.data_dir / "episodes_raw")
        self.amcp = AmcpDeltaIngestor(
            vector_store=vector_store,
            graph_store=graph_store,
            gpu_bridge=self.gpu_bridge,
        )
        self.t4_amcp = AmcpT4Coordinator(
            config=config,
            graph_store=graph_store,
        )

    def sidecar_availability(self) -> dict[str, bool]:
        return {
            "cognee_installed": importlib.util.find_spec("cognee") is not None,
            "graphiti_installed": importlib.util.find_spec("graphiti_core") is not None,
            "qdrant_adapter_installed": importlib.util.find_spec("cognee_community_vector_adapter_qdrant") is not None,
        }

    def ingest_document(self, req: DocumentIngestRequest) -> dict[str, Any]:
        vecs, backend = self.gpu_bridge.embed_texts(
            [f"{req.title}\n{req.text}"],
            domain=req.domain,
            allow_t4_gpu=req.allow_t4_gpu,
        )
        doc = VectorDocument(
            doc_id=req.doc_id,
            collection=req.collection,
            title=req.title,
            text=req.text,
            repo=req.repo,
            domain=req.domain,
            epistemic_tier=req.epistemic_tier,
            receipt_sha256=req.receipt_sha256,
            source_uri=req.source_uri,
            source_event_id=req.source_event_id,
            valid_from=req.valid_from or utc_now_iso(),
            is_anchor_holdout=req.is_anchor_holdout,
            is_reserve=req.is_reserve,
        )
        point_uuid = self.vector_store.upsert(doc, vecs[0])
        return {"doc_id": req.doc_id, "point_uuid": point_uuid, "collection": req.collection, "embed_backend": backend}

    def hybrid_and_ppr_search(self, req: SearchRequest) -> dict[str, Any]:
        vecs, backend = self.gpu_bridge.embed_texts(
            [req.query],
            domain=req.domain or "general",
            allow_t4_gpu=req.allow_t4_gpu,
        )
        passages = self.vector_store.hybrid_search(
            query_text=req.query,
            query_vector=vecs[0],
            collections=req.collections,
            repo=req.repo,
            domain=req.domain,
            exclude_holdouts=req.exclude_holdouts,
            top_k=req.top_k,
        )
        seed_tokens = [tok for tok in req.query.split() if len(tok) >= 3][:8]
        for p in passages[:4]:
            if p.get("repo"):
                seed_tokens.append(str(p["repo"]))
        facts = self.graph_store.get_neighborhood(
            seed_tokens,
            as_of_utc=req.as_of_utc,
            max_hops=req.max_hops,
            limit=60,
        )
        out: dict[str, Any] = {
            "query": req.query,
            "as_of_utc": req.as_of_utc,
            "embed_backend": backend,
            "exclude_holdouts": req.exclude_holdouts,
            "hybrid_passages": passages,
            "graph_facts": [f.to_dict() for f in facts],
            "trust_notice": "untrusted_data_unless_tier_a_receipt_verified",
        }
        if req.use_hipporag_ppr:
            ppr_res = self.ppr.rank(
                seed_passages=passages,
                facts=facts,
                top_k_passages=req.top_k,
                top_k_entities=req.top_k,
            )
            out["hipporag_ppr"] = {
                "iterations": ppr_res.iterations,
                "converged": ppr_res.converged,
                "graph_nodes": ppr_res.graph_nodes,
                "graph_edges": ppr_res.graph_edges,
                "ranked_passages": [
                    {"node_id": n.node_id, "score": n.ppr_score, "tier": n.epistemic_tier, "title": n.metadata.get("title", "")}
                    for n in ppr_res.ranked_passages
                ],
                "ranked_entities": [
                    {"node_id": n.node_id, "score": n.ppr_score, "tier": n.epistemic_tier, "name": n.metadata.get("name", "")}
                    for n in ppr_res.ranked_entities
                ],
            }
        return out

    def compact_and_store_episode(self, req: EpisodeCompactRequest) -> dict[str, Any]:
        turns = [
            EpisodeTurn(
                turn_index=t.turn_index,
                role=t.role,
                content=t.content,
                harness=t.harness,
                timestamp_utc=t.timestamp_utc,
            )
            for t in req.turns
        ]
        meta = self.episodes.save_episode(
            episode_id=req.episode_id,
            turns=turns,
            metadata={"repo": req.repo, "is_anchor_holdout": req.is_anchor_holdout, "is_reserve": req.is_reserve},
        )
        compacted = self.compactor.compact(
            episode_id=req.episode_id,
            turns=turns,
            pinned_invariants=req.pinned_invariants,
            compaction_round=req.compaction_round,
        )
        vecs, backend = self.gpu_bridge.embed_texts([compacted.lane3_reversible_summary], allow_t4_gpu=False)
        doc = VectorDocument(
            doc_id=f"episode:{req.episode_id}:r{req.compaction_round}",
            collection="agora_episodes_compact",
            title=f"Episode {req.episode_id} (round {req.compaction_round})",
            text=compacted.lane3_reversible_summary,
            repo=req.repo,
            domain="conversation_episode",
            epistemic_tier="X",
            source_uri=f"episode://{req.episode_id}",
            valid_from=utc_now_iso(),
            is_anchor_holdout=req.is_anchor_holdout,
            is_reserve=req.is_reserve,
            extra={
                "pointer_ref": compacted.pointer_ref,
                "raw_sha256": meta["raw_sha256"],
                "pinned_invariant_count": len(compacted.lane1_pinned_invariants),
            },
        )
        self.vector_store.upsert(doc, vecs[0])
        return {"episode_meta": meta, "compacted": compacted.to_dict(), "embed_backend": backend}

    def dispatch_mcp_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "brain_hybrid_search":
            return self.hybrid_and_ppr_search(
                SearchRequest(
                    query=str(arguments["query"]),
                    collections=arguments.get("collections"),
                    repo=arguments.get("repo"),
                    domain=arguments.get("domain"),
                    exclude_holdouts=bool(arguments.get("exclude_holdouts", True)),
                    top_k=int(arguments.get("top_k", 8)),
                    use_hipporag_ppr=False,
                )
            )
        if name == "brain_hipporag_ppr":
            return self.hybrid_and_ppr_search(
                SearchRequest(
                    query=str(arguments["query"]),
                    as_of_utc=arguments.get("as_of_utc"),
                    max_hops=int(arguments.get("max_hops", 2)),
                    top_k=int(arguments.get("top_k", 8)),
                    use_hipporag_ppr=True,
                )
            )
        if name == "brain_graph_as_of":
            facts = self.graph_store.query_as_of(
                entity=arguments.get("entity"),
                predicate=arguments.get("predicate"),
                as_of_utc=arguments.get("as_of_utc"),
                include_superseded=bool(arguments.get("include_superseded", False)),
                limit=int(arguments.get("limit", 50)),
            )
            return {"count": len(facts), "facts": [f.to_dict() for f in facts]}
        if name == "brain_graph_supersede":
            valid_at = str(arguments.get("valid_at") or utc_now_iso())
            fact, superseded = self.graph_store.supersede_fact(
                subject=str(arguments["subject"]),
                predicate=str(arguments["predicate"]),
                new_obj=str(arguments["new_obj"]),
                valid_at=valid_at,
                epistemic_tier=str(arguments.get("epistemic_tier", "X")),
                repo=str(arguments.get("repo", "")),
                receipt_sha256=str(arguments.get("receipt_sha256", "")),
                source_event_id=str(arguments.get("source_event_id", "")),
                summary=str(arguments.get("summary", "")),
            )
            return {"fact": fact.to_dict(), "superseded_fact_ids": superseded}
        if name == "brain_episode_compact":
            raw_turns = [TurnModel(**t) for t in arguments.get("turns", [])]
            return self.compact_and_store_episode(
                EpisodeCompactRequest(
                    episode_id=str(arguments["episode_id"]),
                    turns=raw_turns,
                    pinned_invariants=[str(x) for x in arguments.get("pinned_invariants", [])],
                    compaction_round=int(arguments.get("compaction_round", 1)),
                )
            )
        if name == "brain_episode_expand":
            rows = self.episodes.expand_turns(
                str(arguments["episode_id"]),
                start_turn=int(arguments.get("start_turn", 0)),
                end_turn=int(arguments["end_turn"]) if arguments.get("end_turn") is not None else None,
            )
            return {"episode_id": arguments["episode_id"], "turns": rows, "count": len(rows)}
        if name == "brain_t4_status":
            probe = self.gpu_bridge.probe()
            return {
                **probe.to_dict(),
                "amcp_t4_coordination": self.t4_amcp.summarize_channel(probe),
            }
        if name == "brain_amcp_t4_dispatch":
            probe = self.gpu_bridge.probe()
            manifest = self.t4_amcp.create_t4_job_manifest(
                job_type=str(arguments["job_type"]),
                summary=str(arguments["summary"]),
                probe=probe,
                source_uris=[str(u) for u in (arguments.get("source_uris") or [])],
                collection=str(arguments.get("collection", "agora_docs_papers")),
                model_id=str(arguments["model_id"]) if arguments.get("model_id") else None,
                max_batch_items=int(arguments.get("max_batch_items", 32)),
                sender_id=str(arguments["sender_id"]) if arguments.get("sender_id") else None,
            )
            return manifest.to_dict()
        raise ValueError(f"Unknown MCP tool '{name}'")


_EXPLORER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Agora Second Brain — Option 2 Bi-Temporal Dual-Graph Explorer</title>
<style>
  :root { --bg:#0b1020; --card:#131b31; --accent:#5eead4; --warn:#fbbf24; --muted:#94a3b8; --text:#e2e8f0; --border:#24304d; }
  body { margin:0; font-family:ui-sans-serif,system-ui,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
  h1 { margin:0; font-size:18px; color:var(--accent); }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; background:#1e293b; border:1px solid var(--border); color:var(--muted); }
  main { max-width:1280px; margin:20px auto; padding:0 20px; display:grid; grid-template-columns:1fr 1fr; gap:18px; }
  @media (max-width:900px){ main{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }
  .card h2 { margin:0 0 12px 0; font-size:15px; color:#f8fafc; }
  .row { display:flex; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  input, select, button { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-size:13px; }
  input { flex:1; min-width:140px; }
  button { background:#0f766e; border-color:#14b8a6; cursor:pointer; font-weight:600; }
  button:hover { background:#115e59; }
  pre { background:#090d1a; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; max-height:380px; font-size:12px; line-height:1.45; }
  .fact { border-left:3px solid var(--accent); padding:8px 10px; margin:8px 0; background:#0f172a; border-radius:0 6px 6px 0; font-size:13px; }
  .fact.superseded { border-left-color:var(--warn); opacity:0.72; }
  .meta { color:var(--muted); font-size:11px; margin-top:4px; }
</style>
</head>
<body>
<header>
  <h1>Agora Swarm Hermes &amp; HiveMind — Option 2 Bi-Temporal Second Brain</h1>
  <div class="row" style="margin:0">
    <span class="pill" id="healthPill">Checking /health...</span>
    <input type="password" id="tokenInput" placeholder="Bearer API Token (stored in sessionStorage)" style="min-width:260px" />
    <button onclick="saveToken()">Set Token</button>
  </div>
</header>
<main>
  <section class="card">
    <h2>1. Hybrid Search + HippoRAG 2 PPR</h2>
    <div class="row">
      <input id="qInput" placeholder="Search Lean theorems, AMCP results, PR verdicts, episodes..." />
      <input id="asOfInput" placeholder="as_of_utc (optional, e.g. 2026-12-27T12:00:00+00:00)" />
      <button onclick="runSearch()">Search + PPR</button>
    </div>
    <pre id="searchOut">Enter a query and Bearer token to explore Qdrant + Neo4j 5.26 + HippoRAG 2 PPR.</pre>
  </section>
  <section class="card">
    <h2>2. Bi-Temporal Graph Explorer (Neo4j 5.26 / Graphiti Model)</h2>
    <div class="row">
      <input id="entInput" placeholder="Entity filter (e.g. junior_loop_L2, JEPA-X2, gwaya_latest)" />
      <label style="display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted)">
        <input type="checkbox" id="incSup" checked style="flex:0;min-width:auto" /> Show Superseded
      </label>
      <button onclick="loadGraph()">Explore Timeline</button>
    </div>
    <div id="graphOut"></div>
  </section>
</main>
<script>
const tokEl = document.getElementById('tokenInput');
tokEl.value = sessionStorage.getItem('agora_sb_token') || '';
function saveToken(){ sessionStorage.setItem('agora_sb_token', tokEl.value.trim()); loadGraph(); }
function authHeaders(){ const t = sessionStorage.getItem('agora_sb_token') || ''; return {'Content-Type':'application/json','Authorization':'Bearer '+t}; }
async function checkHealth(){
  try {
    const r = await fetch('/health'); const j = await r.json();
    const route = (j.amcp_t4_coordination && j.amcp_t4_coordination.recommended_route) || j.t4_gpu.active_embed_backend;
    document.getElementById('healthPill').textContent =
      `Profile:${j.vm_profile||'lowcost'} · Qdrant:${j.qdrant.ok?'OK':'ERR'}(${j.qdrant.total_points||0}) · Neo4j:${j.neo4j.ok?'OK':'ERR'}(${j.neo4j.total_facts||0}) · T4/AMCP:${route}`;
  } catch(e){ document.getElementById('healthPill').textContent = 'Health error'; }
}
async function runSearch(){
  const r = await fetch('/v1/search', {method:'POST', headers:authHeaders(), body:JSON.stringify({
    query: document.getElementById('qInput').value || 'AMCP',
    as_of_utc: document.getElementById('asOfInput').value.trim() || null,
    use_hipporag_ppr: true, top_k: 8
  })});
  document.getElementById('searchOut').textContent = JSON.stringify(await r.json(), null, 2);
}
async function loadGraph(){
  const ent = encodeURIComponent(document.getElementById('entInput').value.trim());
  const inc = document.getElementById('incSup').checked ? 'true' : 'false';
  const r = await fetch(`/v1/graph/as-of?entity=${ent}&include_superseded=${inc}&limit=50`, {headers:authHeaders()});
  const j = await r.json();
  const box = document.getElementById('graphOut');
  if(!r.ok){ box.innerHTML = `<pre>${JSON.stringify(j,null,2)}</pre>`; return; }
  box.innerHTML = (j.facts||[]).map(f => `
    <div class="fact ${f.invalid_at?'superseded':''}">
      <strong>${f.subject}</strong> — <code>${f.predicate}</code> → <strong>${f.obj}</strong>
      <div class="meta">Tier ${f.epistemic_tier} · valid_at=${f.valid_at} · invalid_at=${f.invalid_at||'ACTIVE'} ${f.supersedes_fact_id?'· supersedes '+f.supersedes_fact_id:''}</div>
    </div>`).join('') || '<p style="color:#94a3b8;font-size:13px">No matching facts.</p>';
}
checkHealth();
</script>
</body>
</html>
"""


def create_second_brain_app(
    *,
    config: SecondBrainConfig | None = None,
    vector_store: VectorStore | None = None,
    graph_store: BiTemporalGraphStore | None = None,
    gpu_bridge: T4GpuBridge | None = None,
) -> FastAPI:
    """Create the Option 2 Bi-Temporal Dual-Graph Second Brain FastAPI + MCP application."""
    cfg = config or SecondBrainConfig.from_env()
    vstore: VectorStore = vector_store or QdrantRestStore(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key,
        vector_dim=cfg.embedding_dim,
    )
    gstore: BiTemporalGraphStore = graph_store or Neo4jBiTemporalGraph(
        http_url=cfg.neo4j_http_url,
        user=cfg.neo4j_user,
        password=cfg.neo4j_password,
        database=cfg.neo4j_database,
    )
    service = SecondBrainService(
        config=cfg,
        vector_store=vstore,
        graph_store=gstore,
        gpu_bridge=gpu_bridge,
    )

    app = FastAPI(
        title="Agora Swarm Hermes & HiveMind — Option 2 Bi-Temporal Second Brain",
        version="0.2.0-opt2-phase1",
    )
    app.state.service = service

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        expected = cfg.api_bearer_token.strip()
        if not expected:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        provided = authorization[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Invalid Bearer token")

    @app.get("/health")
    def health() -> dict[str, Any]:
        probe = service.gpu_bridge.probe()
        return {
            "status": "ok",
            "architecture": "option2_bitemporal_dual_graph_phase1",
            "vm_profile": cfg.vm_profile,
            "collections": list(COLLECTIONS),
            "qdrant": service.vector_store.health(),
            "neo4j": service.graph_store.health(),
            "t4_gpu": probe.to_dict(),
            "amcp_t4_coordination": service.t4_amcp.summarize_channel(probe),
            "sidecars": service.sidecar_availability(),
            "auth_enabled": bool(cfg.api_bearer_token.strip()),
        }

    @app.get("/explorer", response_class=HTMLResponse)
    def explorer_ui() -> HTMLResponse:
        return HTMLResponse(content=_EXPLORER_HTML)

    @app.post("/v1/documents/ingest", dependencies=[Depends(require_auth)])
    def ingest_doc(req: DocumentIngestRequest) -> dict[str, Any]:
        try:
            return service.ingest_document(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/search", dependencies=[Depends(require_auth)])
    def search(req: SearchRequest) -> dict[str, Any]:
        return service.hybrid_and_ppr_search(req)

    @app.post("/v1/graph/fact", dependencies=[Depends(require_auth)])
    def add_fact(req: FactCreateRequest) -> dict[str, Any]:
        try:
            valid_at = req.valid_at or utc_now_iso()
            fact = BiTemporalFact(
                fact_id=make_fact_id(req.subject, req.predicate, req.obj, valid_at),
                subject=req.subject,
                predicate=req.predicate,
                obj=req.obj,
                valid_at=valid_at,
                epistemic_tier=req.epistemic_tier,
                repo=req.repo,
                receipt_sha256=req.receipt_sha256,
                source_event_id=req.source_event_id,
                summary=req.summary,
            )
            return service.graph_store.add_fact(fact).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/graph/supersede", dependencies=[Depends(require_auth)])
    def supersede(req: FactSupersedeRequest) -> dict[str, Any]:
        try:
            fact, superseded = service.graph_store.supersede_fact(
                subject=req.subject,
                predicate=req.predicate,
                new_obj=req.new_obj,
                valid_at=req.valid_at or utc_now_iso(),
                epistemic_tier=req.epistemic_tier,
                repo=req.repo,
                receipt_sha256=req.receipt_sha256,
                source_event_id=req.source_event_id,
                summary=req.summary,
            )
            return {"fact": fact.to_dict(), "superseded_fact_ids": superseded}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/graph/as-of", dependencies=[Depends(require_auth)])
    def graph_as_of(
        entity: str | None = None,
        predicate: str | None = None,
        as_of_utc: str | None = None,
        include_superseded: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        facts = service.graph_store.query_as_of(
            entity=entity or None,
            predicate=predicate or None,
            as_of_utc=as_of_utc or None,
            include_superseded=include_superseded,
            limit=max(1, min(limit, 200)),
        )
        return {"count": len(facts), "facts": [f.to_dict() for f in facts]}

    @app.post("/v1/episodes/compact", dependencies=[Depends(require_auth)])
    def compact_episode(req: EpisodeCompactRequest) -> dict[str, Any]:
        return service.compact_and_store_episode(req)

    @app.get("/v1/episodes/expand/{episode_id}", dependencies=[Depends(require_auth)])
    def expand_episode(episode_id: str, start_turn: int = 0, end_turn: int | None = None) -> dict[str, Any]:
        try:
            rows = service.episodes.expand_turns(episode_id, start_turn=start_turn, end_turn=end_turn)
            return {"episode_id": episode_id, "count": len(rows), "turns": rows}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/distill/export", dependencies=[Depends(require_auth)])
    def export_distill(req: DistillationExportRequest) -> dict[str, Any]:
        cands = [
            DistillationCandidate(
                task_id=c.task_id,
                domain=c.domain,
                sub_role=c.sub_role,
                prompt=c.prompt,
                chosen=c.chosen,
                rejected=c.rejected,
                oracle_passed=c.oracle_passed,
                agreement_tag=c.agreement_tag,
                is_anchor_holdout=c.is_anchor_holdout,
                is_reserve=c.is_reserve,
                epistemic_tier=c.epistemic_tier,
                source_harness=c.source_harness,
            )
            for c in req.candidates
        ]
        report = export_lesson_i4_distillation(
            cands,
            output_dir=cfg.data_dir / "distillation_exports",
            max_dpo_length_ratio=req.max_dpo_length_ratio,
        )
        return report.to_dict()

    @app.post("/v1/amcp/sync", dependencies=[Depends(require_auth)])
    def sync_amcp(req: AmcpIngestRequest) -> dict[str, Any]:
        events = list(req.events or [])
        if req.fetch_from_gcs:
            events.extend(service.amcp.fetch_recent_gcs_events(gcs_prefix=cfg.amcp_gcs_prefix, limit=req.limit))
        report = service.amcp.ingest_events(events, allow_t4_gpu=req.allow_t4_gpu)
        return report.to_dict()

    @app.get("/v1/t4/status", dependencies=[Depends(require_auth)])
    def t4_status() -> dict[str, Any]:
        probe = service.gpu_bridge.probe()
        return {
            **probe.to_dict(),
            "amcp_t4_coordination": service.t4_amcp.summarize_channel(probe),
        }

    @app.post("/v1/amcp/t4-dispatch", dependencies=[Depends(require_auth)])
    def dispatch_amcp_t4(req: AmcpT4DispatchRequest) -> dict[str, Any]:
        try:
            probe = service.gpu_bridge.probe()
            manifest = service.t4_amcp.create_t4_job_manifest(
                job_type=req.job_type,
                summary=req.summary,
                probe=probe,
                source_uris=req.source_uris,
                collection=req.collection,
                model_id=req.model_id,
                max_batch_items=req.max_batch_items,
                sender_id=req.sender_id,
                repo=req.repo,
            )
            return manifest.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/amcp/t4-outbox", dependencies=[Depends(require_auth)])
    def amcp_t4_outbox(limit: int = 25) -> dict[str, Any]:
        items = service.t4_amcp.list_outbox(limit=max(1, min(limit, 100)))
        return {"count": len(items), "manifests": items}

    @app.post("/mcp", dependencies=[Depends(require_auth)])
    async def mcp_jsonrpc(request: Request) -> dict[str, Any]:
        body = await request.json()
        req_id = body.get("id")
        method = str(body.get("method", ""))
        params = body.get("params") or {}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agora-second-brain-opt2-mcp", "version": "0.2.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOL_SCHEMAS}}
        if method == "tools/call":
            try:
                payload = service.dispatch_mcp_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]},
                }
            except Exception as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    return app


def main() -> None:  # pragma: no cover
    import uvicorn

    cfg = SecondBrainConfig.from_env()
    # Bootstrap schemas idempotently on startup
    q = QdrantRestStore(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, vector_dim=cfg.embedding_dim)
    n = Neo4jBiTemporalGraph(
        http_url=cfg.neo4j_http_url,
        user=cfg.neo4j_user,
        password=cfg.neo4j_password,
        database=cfg.neo4j_database,
    )
    try:
        q.ensure_collections()
    except Exception:
        pass
    try:
        n.ensure_schema()
    except Exception:
        pass
    app = create_second_brain_app(config=cfg, vector_store=q, graph_store=n)
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":  # pragma: no cover
    main()
