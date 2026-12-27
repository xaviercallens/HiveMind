"""Unit & integration tests for Option 2 Phase 1: Bi-Temporal Dual-Graph Second Brain."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from hivemind.second_brain.amcp_ingestor import AmcpDeltaIngestor
from hivemind.second_brain.bitemporal_graph import (
    BiTemporalFact,
    InMemoryBiTemporalGraph,
    Neo4jBiTemporalGraph,
    make_fact_id,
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
    rrf_fuse,
    stable_point_uuid,
)
from hivemind.second_brain.scrubber import assert_zero_secrets, scrub_text
from hivemind.second_brain.server import create_second_brain_app
from hivemind.second_brain.t4_gpu_bridge import T4GpuBridge, deterministic_cpu_embed


def test_scrubber_enforces_theorem_3_5() -> None:
    fake_gh = "ghp_" + "1234567890abcdef1234567890abcd"
    fake_ant = "sk-" + "ant-1234567890abcdefghijklmnop"
    fake_hf = "hf_" + "abcdefghijklmnopqrstuvwxyz1234"
    fake_hm = "hm-" + "abcdef1234567890abcdef"
    fake_bearer = "Bearer " + "abcdefghijklmnopqrstuvwxyz012345"
    raw = (
        f"token={fake_gh} openai={fake_ant} hf={fake_hf} hm={fake_hm} "
        f"mail=alice.researcher@example.org Authorization: {fake_bearer}"
    )
    res = scrub_text(raw)
    assert res.persistence_allowed is True
    assert res.remaining_secret_hits == 0
    assert "github_token" in res.redacted_kinds
    assert "email_pii" in res.redacted_kinds
    assert fake_gh not in res.scrubbed_text
    assert "alice.researcher@example.org" not in res.scrubbed_text
    assert assert_zero_secrets("safe text only") == "safe text only"


def test_bitemporal_supersession_and_time_travel() -> None:
    g = InMemoryBiTemporalGraph()
    f1 = BiTemporalFact(
        fact_id=make_fact_id("JEPA-X2", "STATUS", "RANKING_ONLY", "2026-12-24T00:00:00+00:00"),
        subject="JEPA-X2",
        predicate="STATUS",
        obj="RANKING_ONLY",
        valid_at="2026-12-24T00:00:00+00:00",
        epistemic_tier="X",
        repo="AgoraSwarmHermes",
    )
    g.add_fact(f1)
    # Tier A/B without receipt_sha256 must fail closed (Theorem 3.3)
    with pytest.raises(ValueError, match="Theorem 3.3"):
        g.add_fact(
            BiTemporalFact(
                fact_id="bad-tier-a",
                subject="LeanThm",
                predicate="PROVED",
                obj="true",
                valid_at="2026-12-27T00:00:00+00:00",
                epistemic_tier="A",
                receipt_sha256="",
            )
        )

    f2, superseded = g.supersede_fact(
        subject="JEPA-X2",
        predicate="STATUS",
        new_obj="NOT_MET_AUROC_0.271",
        valid_at="2026-12-27T11:12:37+00:00",
        epistemic_tier="B",
        receipt_sha256="deadbeef1234",
        source_event_id="PR#57",
    )
    assert superseded == [f1.fact_id]
    assert f2.supersedes_fact_id == f1.fact_id

    # Query as-of Dec 25 -> returns old fact ONLY
    past = g.query_as_of(entity="JEPA-X2", as_of_utc="2026-12-25T12:00:00+00:00")
    assert len(past) == 1 and past[0].obj == "RANKING_ONLY"

    # Query current active -> returns new fact ONLY
    now_facts = g.query_as_of(entity="JEPA-X2")
    assert len(now_facts) == 1 and now_facts[0].obj == "NOT_MET_AUROC_0.271"

    # Include superseded -> audit history has both
    all_facts = g.query_as_of(entity="JEPA-X2", include_superseded=True)
    assert len(all_facts) == 2
    assert g.health()["superseded_facts"] == 1
    assert len(g.get_neighborhood(["JEPA-X2"], max_hops=2)) == 1


def test_hipporag2_ppr_multi_hop_boosts_connected_evidence() -> None:
    ppr = HippoRAGRetriever(damping=0.5, max_iter=50)
    with pytest.raises(ValueError):
        HippoRAGRetriever(damping=1.0)

    empty = ppr.rank(seed_passages=[], facts=[])
    assert empty.graph_nodes == 0 and empty.converged is True

    passages = [
        {"id": "p1", "title": "K3 Sylvester Hessian", "text": "DualScaleSimulator proves sylvester_criterion_2x2", "epistemic_tier": "A", "score": 0.6},
        {"id": "p2", "title": "Unrelated note", "text": "misc random note without links", "epistemic_tier": "C", "score": 0.6},
    ]
    facts = [
        BiTemporalFact(
            fact_id="f1",
            subject="DualScaleSimulator",
            predicate="USES_THEOREM",
            obj="sylvester_criterion_2x2",
            valid_at="2026-12-20T00:00:00+00:00",
            epistemic_tier="A",
            receipt_sha256="abc123",
        ),
        BiTemporalFact(
            fact_id="f2",
            subject="sylvester_criterion_2x2",
            predicate="VERIFIED_IN",
            obj="LeanMaster",
            valid_at="2026-12-21T00:00:00+00:00",
            epistemic_tier="A",
            receipt_sha256="def456",
        ),
    ]
    res = ppr.rank(seed_passages=passages, facts=facts, top_k_passages=2, top_k_entities=4)
    assert res.converged is True
    assert res.graph_nodes == 5
    assert res.ranked_passages[0].node_id == "passage:p1"
    assert res.ranked_passages[0].ppr_score > res.ranked_passages[1].ppr_score
    assert any(e.metadata["name"] == "LeanMaster" for e in res.ranked_entities)


def test_qdrant_in_memory_hybrid_and_holdout_isolation() -> None:
    store = InMemoryQdrantStore(vector_dim=64)
    assert set(store.ensure_collections()) == set(COLLECTIONS)
    assert len(stable_point_uuid("doc-1")) == 36

    doc_train = VectorDocument(
        doc_id="d1",
        collection="agora_docs_papers",
        title="Lean 4 Tadpole",
        text="K3 tadpole flux + n = 24 zero sorry proof",
        repo="DualScaleSimulator",
        domain="lean4",
        epistemic_tier="A",
        receipt_sha256="sha111",
        is_anchor_holdout=False,
    )
    doc_anchor = VectorDocument(
        doc_id="d_anchor",
        collection="agora_docs_papers",
        title="Loop 1 Anchor Task",
        text="K3 tadpole flux + n = 24 zero sorry proof anchor",
        repo="DualScaleSimulator",
        domain="lean4",
        epistemic_tier="X",
        is_anchor_holdout=True,
    )
    store.upsert(doc_train, deterministic_cpu_embed(doc_train.text, 64))
    store.upsert(doc_anchor, deterministic_cpu_embed(doc_anchor.text, 64))

    hits = store.hybrid_search(
        query_text="K3 tadpole flux",
        query_vector=deterministic_cpu_embed("K3 tadpole flux", 64),
        exclude_holdouts=True,
        top_k=5,
    )
    assert [h["id"] for h in hits] == ["d1"]
    all_hits = store.hybrid_search(
        query_text="K3 tadpole flux",
        query_vector=deterministic_cpu_embed("K3 tadpole flux", 64),
        exclude_holdouts=False,
        top_k=5,
    )
    assert len(all_hits) == 2
    assert rrf_fuse([{"id": "a"}], [{"id": "b"}, {"id": "a"}], top_k=2)[0]["id"] == "a"

    with pytest.raises(ValueError, match="Unknown collection"):
        store.upsert(VectorDocument(doc_id="x", collection="bad_col", title="t", text="x"), [0.0] * 64)
    with pytest.raises(ValueError, match="Theorem 3.3"):
        store.upsert(VectorDocument(doc_id="x", collection="agora_docs_papers", title="t", text="x", epistemic_tier="B"), [0.0] * 64)


def test_knowledge_triage_compactor_5_rounds_and_reversibility(tmp_path: Path) -> None:
    invariants = [
        "Preserve >= 4300 MiB free VRAM on Tesla T4.",
        "Never modify /opt/hivemind/t4/ or agora-wiki/raw/.",
        "Human owner merges all PRs (auto_merge_eligible: false).",
    ]
    fake_gh = "ghp_" + "1234567890abcdef1234567890abcd"
    turns = [
        EpisodeTurn(0, "user", "Check PR #57 and src/agora_control/second_brain/wiki_engine.py"),
        EpisodeTurn(1, "assistant", "ERROR: FAIL[lint] in amcp-561c9613de144ffd receipt " + "a" * 64),
        EpisodeTurn(2, "user", f"Secret leak test {fake_gh} must be scrubbed."),
    ]
    ep_store = EpisodeStore(tmp_path / "episodes")
    meta = ep_store.save_episode(episode_id="sess-01", turns=turns)
    assert meta["turn_count"] == 3
    expanded = ep_store.expand_turns("sess-01", start_turn=1, end_turn=2)
    assert len(expanded) == 2
    assert "ghp_" not in expanded[1]["content"]

    compactor = KnowledgeTriageCompactor(max_summary_chars=300)
    prev = None
    for rnd in range(1, 6):
        prev = compactor.compact(
            episode_id="sess-01",
            turns=turns,
            pinned_invariants=invariants,
            compaction_round=rnd,
            prior_compacted=prev,
        )
    assert prev is not None
    # 100% invariant preservation across 5 compaction rounds (solves Compaction Cliff arXiv:2608.22752)
    assert list(prev.lane1_pinned_invariants) == invariants
    assert "src/agora_control/second_brain/wiki_engine.py" in prev.lane2_mechanical_ledger.file_paths
    assert "amcp-561c9613de144ffd" in prev.lane2_mechanical_ledger.amcp_events
    assert "PR #57" in prev.lane2_mechanical_ledger.pr_refs
    assert "[episode:sess-01:turns:0-2]" in prev.pointer_ref


def test_lesson_i4_distillation_blocks_anchors_and_length_bias(tmp_path: Path) -> None:
    candidates = [
        DistillationCandidate("T1", "lean4", "code_or_proof", "prove A", "by ring", oracle_passed=True, agreement_tag="AGREED"),
        DistillationCandidate("T2", "lean4", "code_or_proof", "prove B", "by simp", oracle_passed=False),
        DistillationCandidate("ANCHOR-1", "lean4", "code_or_proof", "anchor", "by rfl", oracle_passed=True, is_anchor_holdout=True),
        DistillationCandidate("RES-1", "rust", "code_or_proof", "reserve", "ok", oracle_passed=True, is_reserve=True),
        # Length-matched DPO pair (ratio 1.1 <= 1.25) -> exported
        DistillationCandidate("D1", "python", "review_dpo", "review diff", "diff misses edge case X", "diff looks totally fine!", agreement_tag="AGREED"),
        # Severely length-biased DPO pair (ratio > 1.25) -> dropped to prevent PR #57 inversion
        DistillationCandidate("D2", "python", "review_dpo", "review diff", "ok", "very long detailed rejection text exceeding length ratio limit easily"),
        # Missing rejected -> dropped
        DistillationCandidate("D3", "python", "review_dpo", "review diff", "ok", ""),
    ]
    rep = export_lesson_i4_distillation(candidates, output_dir=tmp_path / "distill", max_dpo_length_ratio=1.25)
    assert rep.sft_exported == 1
    assert rep.dpo_exported == 1
    assert rep.dropped_holdout_or_reserve == 2
    assert rep.dropped_length_biased_dpo == 1
    assert rep.dropped_failed_oracle == 2


def test_amcp_delta_ingestor_filters_heartbeats_and_gcs_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    vstore = InMemoryQdrantStore(vector_dim=64)
    gstore = InMemoryBiTemporalGraph()
    bridge = T4GpuBridge(SecondBrainConfig(embedding_dim=64))
    ingestor = AmcpDeltaIngestor(vector_store=vstore, graph_store=gstore, gpu_bridge=bridge)

    events = [
        {
            "event_id": "amcp-hb1",
            "sender_id": "junior-loop-supervisor",
            "issued_at": 1798370000,
            "payload": {"kind": "loop", "summary": "L2 merged 20", "data": {"run": "junior_loop_L2", "state": "READY", "prs": {"merged": 20, "opened": 39}}},
        },
        {
            "event_id": "amcp-hb2",
            "sender_id": "junior-loop-supervisor",
            "issued_at": 1798370300,
            "payload": {"kind": "loop", "summary": "L2 merged 20", "data": {"run": "junior_loop_L2", "state": "READY", "prs": {"merged": 20, "opened": 39}}},
        },
        {
            "event_id": "amcp-hb3",
            "sender_id": "junior-loop-supervisor",
            "issued_at": 1798370600,
            "payload": {"kind": "loop", "summary": "L2 merged 22", "data": {"run": "junior_loop_L2", "state": "READY", "prs": {"merged": 22, "opened": 39}}},
        },
        {
            "event_id": "amcp-res1",
            "sender_id": "claude-code-hermes",
            "issued_at": 1798370700,
            "payload": {
                "kind": "result",
                "summary": "T4 micro-slots 4-6 single model residency",
                "files": [{"name": "slot6.json", "sha256": "abc123"}, "README.md"],
            },
        },
        {
            "event_id": "amcp-noise",
            "sender_id": "unknown",
            "issued_at": "bad-ts",
            "payload": {"kind": "ping", "summary": "noop"},
        },
    ]
    rep = ingestor.ingest_events(events, allow_t4_gpu=False)
    assert rep.events_seen == 5
    assert rep.events_ingested == 3
    assert rep.heartbeats_skipped == 2
    assert rep.facts_written == 3
    assert rep.facts_superseded == 1

    # Re-ingesting identical heartbeat-only batch yields 0 ingested
    rep2 = ingestor.ingest_events([events[2]], allow_t4_gpu=False)
    assert rep2.events_ingested == 0 and rep2.heartbeats_skipped == 1

    # Mock gcloud storage ls/cat for fetch_recent_gcs_events
    def fake_run(cmd: list[str], **kw: Any) -> Any:
        class P:
            def __init__(self, rc: int, out: str) -> None:
                self.returncode = rc
                self.stdout = out

        if "ls" in cmd:
            return P(0, "gs://bucket/events/1_a.json\ngs://bucket/events/2_bad.json\n")
        if "1_a.json" in cmd[-2]:
            return P(0, json.dumps({"event_id": "amcp-gcs1", "payload": {"kind": "doc", "summary": "ok"}}))
        return P(0, "not-json")

    monkeypatch.setattr(subprocess, "run", fake_run)
    fetched = ingestor.fetch_recent_gcs_events(gcs_prefix="gs://bucket", limit=10)
    assert len(fetched) == 1 and fetched[0]["event_id"] == "amcp-gcs1"


def test_t4_gpu_bridge_window_lean4_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SecondBrainConfig.from_env()
    assert cfg.t4_min_free_vram_mib == 4300
    bridge = T4GpuBridge(SecondBrainConfig(embedding_dim=32), timeout_s=0.1)
    day_dt = datetime.datetime(2026, 12, 27, 13, 0, tzinfo=datetime.timezone.utc)
    night_dt = datetime.datetime(2026, 12, 27, 22, 0, tzinfo=datetime.timezone.utc)
    assert bridge.is_daytime_window(day_dt) is True
    assert bridge.is_daytime_window(night_dt) is False
    assert bridge.embed_texts([]) == ([], "empty")
    assert deterministic_cpu_embed("", dim=8) == [0.0] * 8

    class FailClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def __enter__(self) -> FailClient:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def get(self, *a: Any, **kw: Any) -> Any:
            raise httpx.ConnectError("unreachable")

        def post(self, *a: Any, **kw: Any) -> Any:
            raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(httpx, "Client", FailClient)
    status = bridge.probe(now_utc=day_dt)
    assert status.active_embed_backend == "local_cpu_fallback_0vram"
    vecs, backend = bridge.embed_texts(["Lean 4 proof"], domain="lean4", now_utc=day_dt)
    assert backend == "local_cpu_fallback_0vram" and len(vecs[0]) == 32

    class OkT4Client(FailClient):
        def get(self, url: str, *a: Any, **kw: Any) -> Any:
            req = httpx.Request("GET", url)
            if ":8099/health" in url:
                return httpx.Response(200, json={"ok": True}, request=req)
            if ":8096/health" in url:
                return httpx.Response(200, json={"ok": True}, request=req)
            if ":11434/api/tags" in url:
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]}, request=req)
            return httpx.Response(404, request=req)

        def post(self, url: str, *a: Any, **kw: Any) -> Any:
            req = httpx.Request("POST", url)
            if ":8096/v1/embeddings" in url:
                return httpx.Response(200, json={"data": [{"embedding": [0.5] * 16}]}, request=req)
            if ":8099/v1/embeddings" in url:
                return httpx.Response(200, json={"data": [{"embedding": [1.0] * 64}]}, request=req)
            return httpx.Response(404, request=req)

    monkeypatch.setattr(httpx, "Client", OkT4Client)
    status_ok = bridge.probe(now_utc=day_dt)
    assert status_ok.vllm_pooling_ok is True
    assert status_ok.active_embed_backend == "t4_vllm_pooling_fp16"
    vecs_lean, backend_lean = bridge.embed_texts(["theorem foo"], domain="lean4", now_utc=day_dt)
    assert backend_lean == "t4_node1_jepa_leanlm_cpu_0vram" and len(vecs_lean[0]) == 32
    vecs_t4, backend_t4 = bridge.embed_texts(["test doc"], domain="general", now_utc=day_dt)
    assert backend_t4 == "t4_vllm_pooling_fp16" and len(vecs_t4[0]) == 32


def test_rest_clients_neo4j_and_qdrant_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeHttp:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def __enter__(self) -> FakeHttp:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def get(self, url: str, *a: Any, **kw: Any) -> httpx.Response:
            req = httpx.Request("GET", url)
            if url.endswith("/collections"):
                return httpx.Response(200, json={"result": {"collections": []}}, request=req)
            if "/collections/agora_docs_papers" in url:
                return httpx.Response(404, request=req)
            return httpx.Response(200, json={"result": {"points_count": 3}}, request=req)

        def put(self, url: str, *a: Any, **kw: Any) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("PUT", url))

        def post(self, url: str, *a: Any, **kw: Any) -> httpx.Response:
            req = httpx.Request("POST", url)
            if "/tx/commit" in url:
                stmt = kw["json"]["statements"][0]["statement"]
                if "count(f)" in stmt:
                    return httpx.Response(200, json={"results": [{"columns": ["total", "active"], "data": [{"row": [2, 1]}]}], "errors": []}, request=req)
                if "RETURN properties(f)" in stmt:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "columns": ["f"],
                                    "data": [
                                        {
                                            "row": [
                                                {
                                                    "fact_id": "fact-1",
                                                    "subject": "HiveMind",
                                                    "predicate": "USES",
                                                    "obj": "Qdrant",
                                                    "valid_at": "2026-12-27T00:00:00+00:00",
                                                    "invalid_at": None,
                                                    "epistemic_tier": "X",
                                                }
                                            ]
                                        }
                                    ],
                                }
                            ],
                            "errors": [],
                        },
                        request=req,
                    )
                return httpx.Response(200, json={"results": [{"columns": ["fact_id"], "data": [{"row": ["fact-old"]}]}], "errors": []}, request=req)
            if "/points/query" in url:
                return httpx.Response(
                    200,
                    json={"result": {"points": [{"id": "u1", "score": 0.9, "payload": {"doc_id": "d1", "title": "HiveMind", "text": "Qdrant"}}]}},
                    request=req,
                )
            if "/points/scroll" in url:
                return httpx.Response(
                    200,
                    json={"result": {"points": [{"id": "u1", "payload": {"doc_id": "d1", "title": "HiveMind", "text": "Qdrant"}}]}},
                    request=req,
                )
            return httpx.Response(200, json={"result": {"points": []}}, request=req)

    monkeypatch.setattr(httpx, "Client", FakeHttp)
    q = QdrantRestStore(url="http://127.0.0.1:6333", api_key="k", vector_dim=16)
    assert "agora_docs_papers" in q.ensure_collections()
    q.upsert(VectorDocument(doc_id="d1", collection="agora_docs_papers", title="HiveMind", text="Qdrant"), [0.1] * 16)
    with pytest.raises(ValueError, match="Unknown collection"):
        q.upsert(VectorDocument(doc_id="d1", collection="bad", title="t", text="x"), [0.1] * 16)
    with pytest.raises(ValueError, match="Theorem 3.3"):
        q.upsert(VectorDocument(doc_id="d1", collection="agora_docs_papers", title="t", text="x", epistemic_tier="A"), [0.1] * 16)
    res = q.hybrid_search(query_text="Qdrant", query_vector=[0.1] * 16, collections=["agora_docs_papers"], repo="HiveMind", domain="general")
    assert len(res) == 1 and q.health()["ok"] is True

    n = Neo4jBiTemporalGraph(http_url="http://127.0.0.1:7474", password="pw")
    n.ensure_schema()
    f, sup = n.supersede_fact(subject="HiveMind", predicate="USES", new_obj="Neo4j", valid_at="2026-12-27T00:00:00+00:00")
    assert sup == ["fact-old"] and f.obj == "Neo4j"
    assert len(n.query_as_of(entity="HiveMind", predicate="USES", as_of_utc="2026-12-27T12:00:00+00:00")) == 1
    assert len(n.get_neighborhood(["HiveMind"], as_of_utc="2026-12-27T12:00:00+00:00", max_hops=2)) == 1
    assert n.get_neighborhood([]) == []
    assert n.health()["active_facts"] == 1


def test_fastapi_server_auth_rest_explorer_and_all_mcp_tools(tmp_path: Path) -> None:
    cfg = SecondBrainConfig(data_dir=tmp_path, api_bearer_token="test-secret-token", embedding_dim=64)
    app = create_second_brain_app(
        config=cfg,
        vector_store=InMemoryQdrantStore(vector_dim=64),
        graph_store=InMemoryBiTemporalGraph(),
        gpu_bridge=T4GpuBridge(cfg, timeout_s=0.05),
    )
    client = TestClient(app)
    hdr = {"Authorization": "Bearer test-secret-token"}

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["qdrant"]["ok"] is True
    assert client.get("/explorer").status_code == 200

    assert client.post("/v1/search", json={"query": "x"}).status_code == 401
    assert client.post("/v1/search", headers={"Authorization": "Bearer wrong"}, json={"query": "x"}).status_code == 403

    r_doc = client.post(
        "/v1/documents/ingest",
        headers=hdr,
        json={
            "doc_id": "doc-1",
            "collection": "agora_docs_papers",
            "title": "Option 2 Bi-Temporal",
            "text": "Graphiti on Neo4j 5.26 tracks valid_at and invalid_at for AgoraSwarmHermes.",
            "repo": "HiveMind",
            "allow_t4_gpu": False,
        },
    )
    assert r_doc.status_code == 200
    assert client.post("/v1/documents/ingest", headers=hdr, json={"doc_id": "b", "collection": "bad", "title": "t", "text": "x"}).status_code == 400
    assert client.post("/v1/graph/fact", headers=hdr, json={"subject": "X", "predicate": "P", "obj": "Y", "epistemic_tier": "A"}).status_code == 400
    assert client.post("/v1/graph/supersede", headers=hdr, json={"subject": "X", "predicate": "P", "new_obj": "Y", "epistemic_tier": "B"}).status_code == 400

    assert client.post(
        "/v1/graph/fact",
        headers=hdr,
        json={"subject": "AgoraSwarmHermes", "predicate": "MEMORY_ENGINE", "obj": "LegacyWiki", "valid_at": "2026-12-20T00:00:00+00:00"},
    ).status_code == 200
    r_sup = client.post(
        "/v1/graph/supersede",
        headers=hdr,
        json={"subject": "AgoraSwarmHermes", "predicate": "MEMORY_ENGINE", "new_obj": "Option2GraphitiNeo4j", "valid_at": "2026-12-27T13:30:00+00:00"},
    )
    assert r_sup.status_code == 200 and len(r_sup.json()["superseded_fact_ids"]) == 1
    assert client.get("/v1/graph/as-of?entity=AgoraSwarmHermes", headers=hdr).json()["count"] == 1

    r_search = client.post("/v1/search", headers=hdr, json={"query": "AgoraSwarmHermes Neo4j", "use_hipporag_ppr": True, "allow_t4_gpu": False})
    assert r_search.status_code == 200 and r_search.json()["hipporag_ppr"]["converged"] is True

    r_ep = client.post(
        "/v1/episodes/compact",
        headers=hdr,
        json={
            "episode_id": "ep-42",
            "turns": [{"turn_index": 0, "role": "user", "content": "check src/hivemind/second_brain/server.py"}],
            "pinned_invariants": ["VRAM >= 4300 MiB"],
        },
    )
    assert r_ep.status_code == 200
    assert client.get("/v1/episodes/expand/ep-42", headers=hdr).json()["count"] == 1
    assert client.get("/v1/episodes/expand/missing", headers=hdr).status_code == 404

    r_dist = client.post(
        "/v1/distill/export",
        headers=hdr,
        json={"candidates": [{"task_id": "HM-1", "domain": "python", "prompt": "p", "chosen": "c", "oracle_passed": True}]},
    )
    assert r_dist.status_code == 200 and r_dist.json()["sft_exported"] == 1

    r_amcp = client.post(
        "/v1/amcp/sync",
        headers=hdr,
        json={"events": [{"event_id": "amcp-e1", "sender_id": "agy-hivemind", "issued_at": 1798376000, "payload": {"kind": "doc", "summary": "Option 2 spec"}}], "allow_t4_gpu": False},
    )
    assert r_amcp.status_code == 200 and r_amcp.json()["events_ingested"] == 1
    assert client.get("/v1/t4/status", headers=hdr).status_code == 200

    # Exercise every MCP JSON-RPC 2.0 tool + error handling
    assert client.post("/mcp", headers=hdr, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).json()["result"]["serverInfo"]["name"] == "agora-second-brain-opt2-mcp"
    tools = client.post("/mcp", headers=hdr, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()["result"]["tools"]
    assert len(tools) == 8
    for idx, (tool_name, args) in enumerate(
        [
            ("brain_hybrid_search", {"query": "AgoraSwarmHermes"}),
            ("brain_hipporag_ppr", {"query": "AgoraSwarmHermes"}),
            ("brain_graph_as_of", {"entity": "AgoraSwarmHermes"}),
            ("brain_graph_supersede", {"subject": "Loop", "predicate": "PHASE", "new_obj": "P2"}),
            ("brain_episode_compact", {"episode_id": "mcp-ep", "turns": [{"turn_index": 0, "role": "user", "content": "hi"}], "pinned_invariants": ["R1"]}),
            ("brain_episode_expand", {"episode_id": "mcp-ep", "start_turn": 0, "end_turn": 0}),
            ("brain_t4_status", {}),
            ("brain_amcp_t4_dispatch", {"job_type": "t4_worker_activate", "summary": "Start leased T4 FP16 pooling worker"}),
        ],
        start=10,
    ):
        resp = client.post("/mcp", headers=hdr, json={"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tool_name, "arguments": args}}).json()
        assert "result" in resp, f"MCP tool {tool_name} failed: {resp}"

    r_disp = client.post(
        "/v1/amcp/t4-dispatch",
        headers=hdr,
        json={"job_type": "paddleocr_pdf_batch", "summary": "Parse Lean 4 math PDFs on T4", "source_uris": ["gs://bucket/paper.pdf"]},
    )
    assert r_disp.status_code == 200 and r_disp.json()["schema"] == "agora.second_brain.t4_job/1.0"
    assert client.post("/v1/amcp/t4-dispatch", headers=hdr, json={"job_type": "invalid_job", "summary": "bad"}).status_code == 400
    r_outbox = client.get("/v1/amcp/t4-outbox", headers=hdr)
    assert r_outbox.status_code == 200 and r_outbox.json()["count"] >= 2

    assert client.post("/mcp", headers=hdr, json={"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}).json()["error"]["code"] == -32000
    assert client.post("/mcp", headers=hdr, json={"jsonrpc": "2.0", "id": 100, "method": "unknown/method"}).json()["error"]["code"] == -32601


def test_amcp_t4_coordinator_routing_guards_and_lowcost_compose(tmp_path: Path) -> None:
    import yaml

    from hivemind.second_brain.amcp_t4_coordinator import AmcpT4Coordinator, recommend_t4_execution_route
    from hivemind.second_brain.t4_gpu_bridge import T4ProbeStatus

    gstore = InMemoryBiTemporalGraph()
    cfg = SecondBrainConfig(data_dir=tmp_path, vm_profile="lowcost", amcp_sender_id="agy-hivemind")
    coord = AmcpT4Coordinator(config=cfg, graph_store=gstore)

    probe_day_idle = T4ProbeStatus("10.150.0.6", 14, True, False, False, False, False, (), "local_cpu_fallback_0vram", 4300)
    probe_day_live = T4ProbeStatus("10.150.0.6", 14, True, True, True, True, True, ("qwen3.5:9b",), "t4_vllm_pooling_fp16", 4300)
    probe_night = T4ProbeStatus("10.150.0.6", 22, False, False, False, False, False, (), "local_cpu_fallback_0vram", 4300)

    assert recommend_t4_execution_route(probe_day_live, "vllm_pooling_embed") == "vpc_t4_direct"
    assert recommend_t4_execution_route(probe_day_live, "jepa_lean_verify") == "vpc_t4_direct"
    assert recommend_t4_execution_route(probe_day_live, "graph_extract_ollama") == "vpc_t4_direct"
    assert recommend_t4_execution_route(probe_day_idle, "vllm_pooling_embed") == "amcp_t4_dispatch_daytime"
    assert recommend_t4_execution_route(probe_night, "vllm_pooling_embed") == "amcp_t4_queue_next_daytime_window"
    with pytest.raises(ValueError, match="Unsupported T4 job_type"):
        recommend_t4_execution_route(probe_day_idle, "unknown")

    manifest = coord.create_t4_job_manifest(
        job_type="vllm_pooling_embed",
        summary="Embed Option 2 docs on T4 with float16 pooling",
        probe=probe_day_idle,
        source_uris=["github://xaviercallens/HiveMind/docs/architecture/SECOND_BRAIN_OPTION2_BITEMPORAL_DUAL_GRAPH.md"],
        now_utc=datetime.datetime(2026, 12, 27, 15, 0, tzinfo=datetime.timezone.utc),
    )
    assert manifest.execution_route == "amcp_t4_dispatch_daytime"
    assert manifest.hardware_guards["min_free_vram_mib"] == 4300
    assert manifest.governance["goal_id"] == "G3"
    assert manifest.governance["auto_merge_eligible"] is False
    assert "goal_id: G3" in manifest.agora_task_yaml
    assert len(coord.list_outbox()) == 1
    assert coord.summarize_channel(probe_day_idle)["outbox_manifests"] == 1

    # Corrupt file in outbox is safely skipped
    (coord.outbox_dir / "sb-t4-corrupt.json").write_text("{not-json", encoding="utf-8")
    assert len(coord.list_outbox()) == 1

    # Validation guardrails: sender allow-list, VRAM floor, empty summary, invalid job type
    with pytest.raises(ValueError, match="Unsupported T4 job_type"):
        coord.create_t4_job_manifest(job_type="bad", summary="ok", probe=probe_day_idle)
    with pytest.raises(ValueError, match="allow-list"):
        coord.create_t4_job_manifest(job_type="vllm_pooling_embed", summary="ok", probe=probe_day_idle, sender_id="rogue-agent")
    with pytest.raises(ValueError, match="non-empty"):
        coord.create_t4_job_manifest(job_type="vllm_pooling_embed", summary="   ", probe=probe_day_idle)

    bad_vram_coord = AmcpT4Coordinator(config=SecondBrainConfig(data_dir=tmp_path, t4_min_free_vram_mib=1000), graph_store=gstore)
    with pytest.raises(ValueError, match=">= 4300"):
        bad_vram_coord.create_t4_job_manifest(job_type="vllm_pooling_embed", summary="ok", probe=probe_day_idle)

    # Validate low-cost e2-standard-2 Docker Compose profile stays strictly loopback-bound and <= 5.5 GiB
    lowcost_compose = Path("deploy/second_brain/docker-compose.opt2-lowcost.yml")
    if lowcost_compose.is_file():
        doc = yaml.safe_load(lowcost_compose.read_text(encoding="utf-8"))
        assert doc["services"]["qdrant"]["mem_limit"] == "1536m"
        assert doc["services"]["neo4j"]["mem_limit"] == "2560m"
        assert doc["services"]["second-brain-api"]["mem_limit"] == "1536m"
        for p in doc["services"]["qdrant"]["ports"] + doc["services"]["neo4j"]["ports"]:
            assert str(p).startswith("127.0.0.1:")


def test_second_brain_client_cli_and_mcp_stdio(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import io
    import sys

    from scripts import second_brain_client as cli

    class FakeClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def get(self, url: str, *a: Any, **kw: Any) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok", "url": url}, request=httpx.Request("GET", url))

        def post(self, url: str, *a: Any, **kw: Any) -> httpx.Response:
            if url.endswith("/mcp"):
                req_id = kw["json"]["id"]
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}, request=httpx.Request("POST", url))
            return httpx.Response(200, json={"hits": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "Client", FakeClient)
    assert cli.main(["--url", "https://example.sslip.io", "health"]) == 0
    assert cli.main(["--url", "https://example.sslip.io", "--token", "t", "t4-status"]) == 0
    assert cli.main(["--url", "https://example.sslip.io", "--token", "t", "search", "Neo4j"]) == 0
    assert cli.main(["--url", "https://example.sslip.io", "--token", "t", "as-of", "--entity", "JEPA"]) == 0
    assert cli.main(["--url", "https://example.sslip.io", "--token", "t", "t4-dispatch", "--job-type", "t4_worker_activate", "--summary", "Start T4 pooling"]) == 0
    capsys.readouterr()

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"jsonrpc":"2.0","id":7,"method":"initialize"}\n\n{"jsonrpc":"2.0","method":"notify"}\n'))
    assert cli.main(["--url", "https://example.sslip.io", "--token", "t", "mcp-stdio"]) == 0
    out_line = capsys.readouterr().out.strip()
    assert json.loads(out_line)["id"] == 7


