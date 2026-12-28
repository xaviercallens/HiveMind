# Version C — Light Sovereign Memory Bridge (`HiveMind` <-> `AgoraSwarmHermes` + `rusty-leveldb` + `RunuX`)

**Status:** Stage 0 Formal Specification Bridge (`HiveMindSpec.Season37_VersionCLightSovereignMemoryAndRunuxBroker`, Tier A Lean 4 Verified)  
**Pairs With:** `xaviercallens/AgoraSwarmHermes` Module 7 (`AgoraSpec.MemoryContextVersionC`, 76-theorem `AGORA_SPEC_CERTIFICATE.json`) and `HiveMind v3.11.0` (`src/hivemind/second_brain/` Option 2).  
**FinOps & VRAM Compliance:** `+$0/mo` incremental GCP cost (`<= $150/mo` ceiling), `< 180 MiB` local RAM, `0 MiB` live VRAM (`>= 4,300 MiB` free on `socreateai-agora-hermes-node1` Tesla T4).

---

## 1. How Version C Light Integrates with `HiveMind v3.11.0`

| Layer | Version C Light Mode (Always-On Local, `$0/mo`) | Option 2 Burst Mode (`HiveMind v3.11.0`, On-Demand Spot VM) |
|---|---|---|
| **Plan 1 (STM & Hot Embeddings)** | `rusty-leveldb` (`stm:*`, `emb:*`, `2.4 us` mmap) via single-writer `runux-brain-kv` daemon | Replicated via signed AMCP envelopes (`src/hivemind/second_brain/amcp_t4_bridge.py`) |
| **Plan 2 (LTM & Bi-Temporal)** | `rusty-leveldb` WAL + MVCC `Snapshot` (`ep:*`, `fail:*`) + `agora-wiki` (`Xsurvival-llm` hygiene) | `Neo4j 5.26` (`valid_at` / `invalid_at` / `SUPERSEDES`) via `src/hivemind/second_brain/bitemporal_graph.py` |
| **Plan 3 (Python / Rust / Lean 4 Code)** | `CodeNib` manifests (`code:py:*`, `code:rs:*`, `lean:*`) + in-memory HippoRAG 2 PPR on `graph:adj:*` + `swarm_nectar_cache.py` | Full Qdrant INT8 hybrid vector index + multi-hop Neo4j PPR (`src/hivemind/second_brain/ppr.py`) |
| **Plan 4 (Epistemic & IP Governance)** | `AgoraSpec.MemoryContextVersionC` + `HiveMindSpec.Season37` + `AEGIS-JEPA-X` / `GWAYA` + `CLA.md` + `SSRL-1.0` | Identical fail-closed Tier A/B receipt & zero-secret enforcement |

---

## 2. Encapsulated `AttentionMatter v2` Core & Harmonized IP/CLA

- Public repositories (`HiveMind` under `AGPL-3.0` + `CLA.md`, `AgoraSwarmHermes` under `MIT` + `CLA.md`, `rusty-leveldb` under `MIT`) contain ONLY open interfaces, adapters, Lean 4 formal proofs, and a minimal `BaselineWindowFallback` for reproducible public CI.
- The proprietary scoring/compression kernel (`AttentionMatter v2 Core`) lives in the private `xaviercallens/runux-ai-runtime` repository (`crates/attention_matter_core` + `crates/ai_bridge` + `crates/tokenizer` + `crates/turbo_quant`) and is licensed for scientific research, academic reproducibility, and ecosystem usage under `SSRL-1.0` (inspired by the Mistral 5 Ecosystem Open-Weight License), requiring a commercial license for SaaS/CaaS or large-enterprise deployment.

---

## 3. Machine-Checked Lean 4 Bridge (`HiveMindSpec.lean` Season 37)

`HiveMindSpec.Season37_VersionCLightSovereignMemoryAndRunuxBroker` formalizes and proves (with `0 sorry`, `0 Classical.choice`, `0` custom axioms) the exact invariants required for safe interoperation between `HiveMind` (`src/hivemind/second_brain/`, `router/gateway.py`, `swarm_nectar_cache.py`) and `AgoraSwarmHermes`:

1. `runux_single_writer_trace_invariant` — exclusive `fs2` lock on `rusty-leveldb` across arbitrary serialized agent request traces;
2. `runux_capability_blocks_replay_and_forgery` — HMAC + CRC32C + active spec digest + monotonic nonce anti-replay;
3. `leveldb_snapshot_mvcc_batch_isolation` — MVCC snapshot isolation across arbitrary newer write batches;
4. `durable_planes_zero_decay` — LTM / Semantic / Epistemic planes never suffer STM conversation-length decay;
5. `bitemporal_invalid_or_unsafe_excluded` — superseded, expired, holdout, or secret-bearing records are strictly rejected;
6. `multiresolution_degradation_sound` — `L3 -> L2 -> L1` code degradation (`Python` / `Rust` / `Lean 4`) never increases token cost and preserves reversible pointers & receipts;
7. `lane0_governance_never_evicted`, `prefix_cache_stable_under_stm_update`, and `context_assembly_respects_num_ctx` — anti-governance-decay, KV Prefix-Cache invariance, and strict `num_ctx` budget guard;
8. `cross_agent_handoff_security_and_isolation` & `ip_core_encapsulation_and_scientific_license_sound` — `expires_at` + `Producer != Verifier` isolation + `SSRL-1.0` / CLA IP boundary;
9. `version_c_hivemind_bridge_certification` — master end-to-end composition theorem with positive and fail-closed negative witnesses.
