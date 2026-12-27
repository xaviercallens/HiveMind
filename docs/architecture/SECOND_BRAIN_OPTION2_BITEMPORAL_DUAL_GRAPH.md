# Second Brain Memory Architecture — Option 2 Specification (Active Phase 1 Target)
## Bi-Temporal Dual-Graph Research Brain: Cognee + Graphiti Sidecar on Neo4j 5.26 + Qdrant 1.20+ + HippoRAG 2 PPR on Dedicated GCP Spot VM

- **Status:** **Selected for Phase 1 Implementation** (`2026-12-27`, Owner Decision)
- **Target GCP Compute Host:** Dedicated Spot VM `agora-second-brain-opt2` (`e2-standard-4`, 4 vCPU, 16 GB RAM, `us-east4-b`, `100 GB pd-standard`, ephemeral IP, **zero static IP fee**, same zone as `socreateai-agora-hermes-node1` `10.150.0.6` for `$0.00/GB` VPC traffic and `< 0.5 ms` RTT)
- **Primary Batch GPU Host (Phase 1):** Existing GCP Tesla T4 GPU on `socreateai-agora-hermes-node1` (`10.150.0.6`, daytime `07:00–16:59 UTC` via `gpu_lease.py`, `>= 4,300 MiB` free VRAM floor, `--dtype float16`), with automatic CPU fallback and future RTX 2070 (`10.77.0.5`) overflow via `hm-fed-master` (`10.77.0.10`).
- **Epistemic Tier:** `Tier C (PROPOSED)` -> promotes to `Tier B` after live pre-registered gates `M-0..M-4` pass.

---

## 1. Why Option 2 Was Selected for Phase 1

Across 30+ active SocrateAI repositories, facts change continuously:
- Lean toolchains and theorem bridges evolve (`v4.15` in `AEGIS-JEPA-X`, `v4.34.0-rc2` and `v4.35.0` in `LeanMaster` / `DualScaleSimulator`);
- Experimental verdicts supersede earlier assumptions (`PR #57` `JEPA-X²` judge `NOT_MET` `AUROC=0.271`, `LL-23` unpromoted `gwaya_latest.pt`, lifted `G4` reserves 2–5 in `SYNTHESIS_G0_G5`);
- Hardware topology shifts (`hm-fed-master` replacing T4 WireGuard hub, `amcp-561c9613de144ffd` single-model Ollama constraint).

Isolating **Neo4j 5.26 Community + Qdrant + Cognee + Graphiti + HippoRAG 2 PPR** on a dedicated 16 GB Spot VM (`agora-second-brain-opt2`):
1. **Eliminates OOM blast radius** on `socreateai-agora-hermes-node1` (critical after the Dec 24 OOM incident `incident_20261224.md`);
2. **Provides native 4-timestamp bi-temporal truth tracking** (`valid_at`, `invalid_at`, `created_at`, `expired_at`, per `Zep/Graphiti`, `arXiv:2501.13956`) so superseded lemmas, checkpoints, and verdicts are automatically invalidated without erasing audit history;
3. **Delivers HippoRAG 2 Personalized PageRank** (`ICML 2025`) over coupled entity + passage graphs for multi-hop cross-repo scientific synthesis;
4. **Reuses the live GCP Tesla T4 GPU** on `10.150.0.6` over internal VPC (`default-allow-internal`, `$0` egress) before introducing local RTX 2070 synchronization.

---

## 2. Physical & Network Topology (Phase 1 Live Deployment)

```text
+-------------------------------------------------------------------------+
| GCP us-east4-b (VPC default 10.150.0.0/20, $0.00/GB intra-zone traffic) |
|                                                                         |
|  +---------------------------------+    +----------------------------+  |
|  | agora-second-brain-opt2 (SPOT)  |    | socreateai-agora-hermes-   |  |
|  | e2-standard-4 (4 vCPU, 16GB)    |    | node1 (T4 16GB SPOT)       |  |
|  | 100GB pd-standard               |    | 10.150.0.6                 |  |
|  |                                 |    |                            |  |
|  | [Caddy TLS :443 -> :8088]       |<-->| Ollama (:11434)            |  |
|  |   https://<ip>.sslip.io         |VPC | JEPA-LeanLM (:8094/:8096)  |  |
|  |   - /health (public liveness)   |    | Leased vLLM Pooling (:8099)|  |
|  |   - /mcp (Bearer JSON-RPC 2.0)  |    |   (--dtype float16,        |  |
|  |   - /v1/* (Bearer REST API)     |    |    gpu_lease.py,           |  |
|  |   - /explorer (Graph UI)        |    |    >= 4300 MiB free floor) |  |
|  |                                 |    +----------------------------+  |
|  | [Docker Stack - 127.0.0.1 only] |                                    |
|  |   - Neo4j 5.26 Community (:7687)|    +----------------------------+  |
|  |     (2G heap + 2G pagecache)    |<-->| hm-fed-master (us-east4-a) |  |
|  |   - Qdrant 1.x (:6333/:6334)    |VPC | 10.150.0.10 / WG 10.77.0.10|  |
|  |     (2.5G limit, TurboQuant)    |    |   -> XAVGAMSRV 10.77.0.5   |  |
|  |   - Second Brain API (:8088)    |    +----------------------------+  |
|  |     Cognee + Graphiti + PPR +   |                                    |
|  |     Compactor + AMCP Ingestor   |                                    |
|  +---------------------------------+                                    |
+-------------------------------------------------------------------------+
```

### Hard Security & Isolation Controls
- **Host UFW Firewall:** Denies all public inbound traffic except `22/tcp` (SSH/IAP), `443/tcp` (Caddy TLS), `80/tcp` (ACME challenge), `51820/udp` (WireGuard); allows internal VPC `10.150.0.0/20` and WireGuard `10.77.0.0/24`.
- **Loopback Database Binding:** Neo4j (`7474`, `7687`) and Qdrant (`6333`, `6334`) bind **exclusively to `127.0.0.1`** inside Docker host/bridge network — NEVER reachable from the public internet (even if project-wide firewall rules like `allow-xavuntu-web-remote` exist on unrelated ports).
- **Zero-Trust Auth & Secret Scrubbing:** All mutating and query APIs (`/mcp`, `/v1/*`, `/explorer`) enforce constant-time 256-bit Bearer token auth generated on-host (`/var/lib/agora-second-brain/secrets/api_token`, `chmod 600`, never printed or committed). Every ingested payload passes `second_brain.scrubber.scrub_text()` (`remainingSecretHits == 0`, mirroring `SecondBrainWiki.lean` Thm 3.5).

---

## 3. Dual-Graph Data Model & Retrieval Engine

### 3.1 Bi-Temporal Episodic & Decision Graph (Neo4j 5.26 + Graphiti Sidecar)
Every fact node/edge (`(:Entity)-[:FACT {id, predicate, valid_at, invalid_at, created_at, expired_at, epistemic_tier, receipt_sha256, source_event_id}]->(:Entity)`) enforces:
1. **Valid Time (`valid_at`, `invalid_at`):** When the claim was true in the real engineering/math world.
2. **Transaction Time (`created_at`, `expired_at`):** When the Second Brain recorded or corrected it.
3. **Non-Destructive Supersession:** Calling `supersede_fact(...)` closes the previous active edge (`invalid_at = new_valid_at`), creates the new active edge, and links `(:FactNew)-[:SUPERSEDES]->(:FactOld)` so full audit history survives.
4. **Graphiti Sidecar Mode:** When an OpenAI-compatible LLM endpoint (GCP T4 Ollama `10.150.0.6:11434`, HiveMind OpenRouter, or frontier API) is attached, `graphiti-core` runs incremental episode entity/edge extraction directly into the same Neo4j 5.26 instance while deterministic AMCP/Lean/PR ingestors write zero-token typed facts directly via Cypher.

### 3.2 Document, Paper & Premise Vector Backbone (Qdrant + Cognee)
Five typed Qdrant collections with scalar INT8 quantization and filterable payload indexes:
1. `agora_docs_papers` (PDFs via T4 `PaddleOCR-VL`, arXiv papers, specs)
2. `agora_wiki_compiled` (`agora-wiki/wiki/` pages + frontmatter + receipt SHA-256)
3. `agora_amcp_events` (delta-filtered AMCP `doc`, `result`, `skill`, `review_verdict`, state diffs — **0 raw heartbeats**)
4. `agora_lean_premises` (SocrateAI Lean 4 declarations + `JEPA-LeanLM v2` 1536d vectors)
5. `agora_episodes_compact` (scrubbed conversation episodes + mechanical ledgers + reversible GCS URIs)

Hard server-side filter on `junior_loop` / `opentrainer` queries: `is_anchor_holdout == false AND is_reserve == false`.

### 3.3 HippoRAG 2 Personalized PageRank (PPR) Multi-Hop Synthesis
1. Stage 1 retrieves top-$K$ seed passages via Qdrant hybrid (dense cosine + BM25 lexical RRF) and top-$M$ seed entities via Neo4j full-text/exact index.
2. Stage 2 expands a 2-hop bipartite subgraph connecting `Entity` nodes (`FACT` / `SUPERSEDES` / `VERIFIED_BY` edges, filtered by `as_of_utc`) and `Passage` nodes (`MENTIONS` / `DERIVED_FROM` edges).
3. Stage 3 runs power-iteration Personalized PageRank ($\alpha = 0.5$, restart vector weighted by Stage-1 RRF scores + epistemic tier priority `A > B > X > C`), fusing multi-hop graph authority with exact passage grounding (`ICML 2025`).

---

## 4. Conversation Compaction & Lesson-I4 Distillation Specification

1. **3-Lane Knowledge Triage Compactor (`arXiv:2608.22752` + `arXiv:2610.31710` + `arXiv:2607.08032`):**
   - **Lane 1 (Verbatim Invariants):** `AGENTS.md` rules, Tier A/B caps, VRAM floor `>= 4,300 MiB`, active `agora_task` contract (`0%` loss across repeated compactions).
   - **Lane 2 (Deterministic Mechanical Ledger):** File paths, line spans, git commits, pytest/Lean error lines, SHA-256 receipts, AMCP event IDs.
   - **Lane 3 (Reversible Narrative Compression):** Condensed narrative tagged with `[episode:<id>:turns:<start>-<end>]`, expandable on demand via `brain_episode_expand`.
2. **Length-Debiased Lesson-I4 Distillation Exporter:**
   - Splits `code_or_proof` (SFT) vs `review_dpo` (DPO), records `diff_tokens`, `diff_chars`, `agreement_tag` (`AGREED` / `SINGLE`), enforces length-matched DPO pairs (`max(len_c, len_r) / min(len_c, len_r) <= 1.25`) to prevent `PR #57` length inversion, and excludes all anchor/reserve tasks (`is_anchor_holdout == false`).

---

## 5. GCP T4 GPU Integration Protocol (Use First)

- **VPC Primary Target:** `socreateai-agora-hermes-node1` (`10.150.0.6`, same zone `us-east4-b`).
- **Priority Order:**
  1. `JEPA-LeanLM v2` CPU Embedder (`http://10.150.0.6:8096/v1/embeddings`, `0 MiB` VRAM, 24/7 safe for Lean 4 queries);
  2. Leased T4 `vLLM` Pooling Worker (`http://10.150.0.6:8099/v1/embeddings` & `/v1/rerank`, started via `deploy/second_brain/t4_vllm_pooling_worker.sh` under `gpu_lease.py` during `07:00–16:59 UTC` with `--dtype float16 --enforce-eager --gpu-memory-utilization 0.45`, preserving `>= 4,300 MiB` free VRAM);
  3. Leased T4 Ollama (`http://10.150.0.6:11434`, `keep_alive: "2m"`, `qwen3.5:9b` / `qwen3:1.7b`, only when `gpu_lease.py` is free);
  4. Automatic CPU-local fallback on `agora-second-brain-opt2` (`0 MiB` VRAM) when T4 is in night queue (`17:00–07:00 UTC`), leased by another job, or `< 4,300 MiB` free.

---

## 6. GCP FinOps Estimate (Phase 1 Spot VM)

| Resource | Spec | Est. Monthly USD (24/7 Spot) | Est. Monthly USD (12h/day Scheduled) |
| :--- | :--- | :---: | :---: |
| `agora-second-brain-opt2` VM | `e2-standard-4` SPOT (`us-east4-b`, 4 vCPU, 16 GB) | `~$26.20` | `~$13.10` |
| Persistent Boot+Data Disk | `100 GB pd-standard` | `$4.00` | `$4.00` |
| Ephemeral External IPv4 | In-use ephemeral (`0` reserved static IP) | `$3.65` | `$1.83` |
| Intra-zone VPC traffic to T4 (`us-east4-b`) | Internal `10.150.0.0/20` | `$0.00` | `$0.00` |
| **Phase 1 Incremental Total** | | **`~$33.85/mo`** | **`~$18.93/mo`** |

*(With existing audited fleet `~$118.50/mo`, running `agora-second-brain-opt2` on a 12h/day schedule keeps total spend at `~$137.43/mo <= $150.00/mo`; running 24/7 puts total spend at `~$152.35/mo`, so a Cloud Scheduler off-hours stop/start or snapshot pruning keeps the `$150/mo` FinOps theorem green!)*
