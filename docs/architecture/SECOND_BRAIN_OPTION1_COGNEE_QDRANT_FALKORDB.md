# Second Brain Memory Architecture — Option 1 Specification
## Unified Cognee + Qdrant 1.20+ + FalkorDB Hub with Hybrid CPU-Live / Leased-GPU-Batch Serving

- **Status:** Stored Architecture Reference (`2026-12-27`, paired with Option 2 active Phase 1 rollout)
- **Scope:** AgoraSwarmHermes + Project HiveMind + AEGIS-JEPA-X + 30+ SocrateAI GitHub Repositories
- **Epistemic Tier:** `Tier C (PROPOSED)` — preserves all 5 Tier-A Lean 4 invariants in `AgoraSpec.SecondBrainWiki` (`raw/` immutability, Tier A/B `oracle_receipt_sha256`, `/second-brain-lint` zero-defects, zero-trust `scrub_text`).

---

## 1. Architecture Summary

Option 1 consolidates the Second Brain onto a **single graph-and-vector hub** co-located on Disk 2 (`/mnt/disks/disk-socrateai-local-1/agora_second_brain/`) of `socreateai-agora-hermes-node1` (or `hm-fed-master`), connected to the local Linux dev box (`XAVGAMSRV`, `10.77.0.5`) over the private WireGuard overlay (`10.77.0.0/24` via `hm-fed-master` `10.77.0.10`), while keeping formal Lean 4 and Python/Rust AST tools strictly local next to `.olean` and git build caches.

### Component Matrix

| Layer | Open-Source Pick | License | Host & Resource Budget | Role |
| :--- | :--- | :---: | :--- | :--- |
| **Memory Core** | `Cognee v1.x` + `cognee-mcp` | Apache 2.0 | GCP Disk 2 (`MemoryMax=2G`, `CPUAffinity=2-7`) | ECL (`add -> cognify -> memify`) + typed SocrateAI Pydantic ontology + MCP server + Graph Explorer UI |
| **Vector Store** | `Qdrant 1.20+` (`cognee-community-vector-adapter-qdrant`) | Apache 2.0 | GCP Disk 2 (`MemoryMax=3G`, TurboQuant INT8) | Dense + native full-text BM25 + code tokenizer + server-side RRF + anti-contamination filters (`is_anchor_holdout=false`) |
| **Graph Store** | `FalkorDB` (Cypher, Redis-module; avoids archived Kuzu & single-writer LadybugDB) | SSPLv1 / Redis-module | GCP Disk 2 (`MemoryMax=2G`) | Multi-writer property graph for entities, provenance, `SUPERSEDES` edges, and `WIKILINKS_TO` |
| **Compiled Human Layer** | `agora-wiki/` (Git Markdown + YAML frontmatter) | MIT | Local Git + GCP mirror | Tier-1 human- and agent-readable compiled scientific wiki (validated by CAMP-II `arXiv:2611.14009`) |
| **Live Query Models (24/7)** | `Qwen3-Embedding-0.6B` (Q8_0) + `BGE-Reranker-v2-M3` (ONNX INT8) + `JEPA-LeanLM v2 :8096` | Apache 2.0 / MIT | GCP CPU (`0 MiB` T4 VRAM, `MemoryMax=2G`) | Sub-200 ms live queries with zero T4 VRAM contention |
| **Batch Indexing & PDF OCR** | `vLLM --runner pooling --dtype float16` + `PaddleOCR-VL` (0.9B) + local `qwen3.5:9b`/`qwen3:4b` | Apache 2.0 | Leased T4 (`gpu_lease.py`, `>= 4,300 MiB` free floor) or RTX 2070 (`10.77.0.5`) | Math-heavy LaTeX PDF parsing, bulk re-embedding, and batched Cognee `cognify()` with `$0` frontier tokens |
| **Lean 4 Local MCPs** | `lean-lsp-mcp` + `LeanExplore` + `JEPA-LeanLM v2` | MIT / Apache 2.0 | Local Linux Dev Box | Live Lean 4 LSP goal states, Mathlib/PhysLean hybrid+PageRank search, and SocrateAI Run-6F InfoNCE + `J_stp` trap scoring |
| **Python/Rust Local MCP** | `CocoIndex Code` (Rust Tree-sitter) | Apache 2.0 | Local Linux Dev Box | Incremental AST chunking with exact `file:start_line-end_line` spans |

---

## 2. Bi-Temporal Compatibility & Compaction Pipeline (Option 1)

- **Soft Bi-Temporal Metadata:** Even without Graphiti, every Qdrant point and FalkorDB edge carries `valid_from`, `valid_until`, `recorded_at`, and `superseded_by`, reconciled during the nightly `04:45–07:00 UTC` Dream/REM cycle.
- **Zero-Trust 3-Lane Knowledge Triage Compactor (`arXiv:2608.22752`, `arXiv:2610.31710`, `arXiv:2607.08032`):**
  1. **Lane 1 (Pinned verbatim):** `AGENTS.md`, `Tier A/B` invariants, active `agora_task` contract (`0%` compression).
  2. **Lane 2 (Deterministic mechanical extraction):** file paths, git SHAs, Lean/pytest diagnostics, SHA-256 receipts (`79.1%` recurring-detail recall).
  3. **Lane 3 (Reversible narrative summary):** episode pointers `[episode:<id>:turns:<a-b>]` expandable via `brain_episode_expand`.
- **Delta-Filtered AMCP Ingestor:** Permanently indexes `doc`, `result`, `skill`, `review_verdict`, and state transitions from `gs://gen-lang-client-0625573011-agora-checkpoints/agora_swarm/` while dropping repetitive 5-min `junior-loop-supervisor` heartbeats.
- **Length-Debiased Lesson-I4 Distillation:** Separates `code_or_proof` SFT from `review_dpo` DPO, enforces `diff_length_ratio <= 1.25` (remediating Loop-1 `PR #57` judge inversion), and strictly excludes Loop 1/2 anchors and reserves.

---

## 3. FinOps, Resource Envelope & Pros/Cons

- **Total 24/7 RAM Cap on `socreateai-agora-hermes-node1`:** `<= 9 GB` (`3G` Qdrant + `2G` FalkorDB + `2G` Cognee MCP + `2G` CPU Embed/Rerank) under systemd cgroups on Disk 2 (`0 B` on Disk 1).
- **Live T4 VRAM Overhead:** `0 MiB` (leased batch only; enforces `>= 4,300 MiB` free VRAM floor).
- **Incremental GCP Monthly Cost:** `+$5 to +$12/mo` (Disk-2 / GCS snapshots only; total fleet `~$124–130/mo <= $150/mo` hard cap).
- **Pros:** Lowest cost and ops footprint among automated-KG architectures; 100% Apache 2.0/MIT core; zero extra VM to manage; clean upgrade path to Option 2.
- **Cons:** Co-resides on the shared T4 VM (needs strict cgroup discipline after the Dec 24 OOM incident); soft bi-temporal reconciliation runs asynchronously in Dream rather than real-time per-episode invalidation; relies on community Qdrant/FalkorDB adapters for Cognee.
