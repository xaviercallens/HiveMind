# Second Brain Memory Literature Review, AMCP Needs Audit & 3-Option Decision Matrix

- **Date:** `2026-12-27`
- **Companion Specifications:**
  - [Option 1 — Unified Cognee + Qdrant + FalkorDB Hub](SECOND_BRAIN_OPTION1_COGNEE_QDRANT_FALKORDB.md)
  - [Option 2 — Bi-Temporal Dual-Graph Research Brain (Selected for Phase 1)](SECOND_BRAIN_OPTION2_BITEMPORAL_DUAL_GRAPH.md)

---

## 1. Cross-Session & AMCP Empirical Needs Audit (`2026-12-27`)

Audited from `gs://gen-lang-client-0625573011-agora-checkpoints/agora_swarm/` (`594` events, read-only), `xaviercallens/AgoraSwarmHermes v1.0.0` + `PR #57`, `HiveMind`, `AEGIS-JEPA-X`, and live GCP inventory:

1. **90-Day AMCP TTL & Heartbeat Flood:** >85% of the `594` AMCP events are repetitive 5-min `junior-loop-supervisor` heartbeats (`L1` 100 opened / 94 merged; `L2` 39 opened / 22 merged), while `doc`, `result`, `skill`, and `review_verdict` events auto-delete after 90 days. Delta-filtered ingestion is mandatory.
2. **T4 Single-Model Residency (`amcp-561c9613de144ffd`, Dec 27):** `claude-code-hermes` measured live on the T4 that Ollama loads one model at a time and hit load-time aborts; `AGENTS.md` mandates `>= 4,300 MiB` free VRAM. Never pin an unleased always-on GPU worker on `socreateai-agora-hermes-node1`.
3. **OOM Isolation (`incident_20261224.md`, Dec 24):** Runaway processes on `node1` (30 GB RAM) OOM-killed Redis, `llama-server`, Kafka, `agy`, and crashed the T4 NVIDIA driver. Moving Neo4j 5.26 + Qdrant + Cognee + Graphiti onto a **separate 16 GB Spot VM (`agora-second-brain-opt2`)** completely isolates memory spikes from the T4 VM.
4. **Judge Length Bias (`PR #57`, Dec 27):** Loop-1 `JEPA-X²` judge replay returned `NOT_MET` (`AUROC = 0.271`, inverted vs `0.722` shorter-is-better), while `AGREED` draws hit `82%` ok vs `45%` `SINGLE`. Stored distillation trajectories MUST carry `diff_tokens`, `agreement_tag`, length-matched DPO pairs (`<= 1.25x`), and strict `is_anchor_holdout=false` filters.
5. **Night Reviewer Cost & False Descriptions (`IMPROVEMENTS_NEXT.md`):** `19/99` (`19.2%`) Loop-1 PRs had false descriptions; 9 night-reviewer frontier sessions burned `$14.64/day`; `FEWSHOT_MAX_GUIDE_CHARS = 1500` dropped 100% of test/improvement examples. AST/LSP MCP grounding (`CocoIndex Code`, `lean-lsp-mcp`) + local compaction directly address all three.

---

## 2. Literature Review Synthesis (2024–2026)

| Research Pillar | Key Systems & Papers | Core Takeaway for Agora / HiveMind |
| :--- | :--- | :--- |
| **Graph & Temporal Memory** | **Cognee v1.x** (Apache 2.0; LadybugDB/FalkorDB/Neo4j + Qdrant adapter); **Graphiti / Zep** (Rasmussen et al., `arXiv:2501.13956`, `71.2%` LongMemEval vs `60.2%`); **HippoRAG 2** (Gutiérrez et al., ICML 2025, PPR over entity+passage nodes, `+7%` associative lift); **A-MEM** (`arXiv:2502.12110`); **Basic Memory** (AGPL-3.0). | KuzuDB was archived Oct 2025 (Apple acqui-hire). Pairing **Qdrant** + **Neo4j 5.26** (Graphiti bi-temporal + Cognee ECL + HippoRAG 2 PPR) provides both exact supersession history and multi-hop retrieval without single-writer locks. |
| **Context Compaction & Reversibility** | **The Compaction Cliff** (Zerhoudi et al., `arXiv:2608.22752`, CIKM 2026: type-blind `/compact` drops safety rule recall from `53%` to `10%` by round 5; **Knowledge Triage** keeps `96%`); **Compact-Bench** (`arXiv:2610.31710`, Oct 2026: LLM summaries lose `5–64%` repairs & keep `<=16%` recurring details vs `79.1%` mechanical extraction); **Rate–Distortion Memory Compaction** (`arXiv:2607.08032`, Jul 2026: reversibility dominates). | Implement a **3-Lane Knowledge Triage Compactor**: Lane 1 pins invariants verbatim, Lane 2 mechanically extracts paths/SHAs/errors, Lane 3 stores pointer-backed reversible summaries. |
| **Sleep-Time & File-Prior Learning** | **Sleep-time Compute** (Lin et al., Letta, Apr 2025: `~5x` lower test-time compute or `+13–18%` accuracy); **CAMP-II** (`arXiv:2611.14009`, Nov 2026: file-interface memory invoked `21.6%` vs `7.8%` MCP tools, `2.97x` OPD gain). | Consolidate asynchronously during `04:45–07:00 UTC` Dream/REM and preserve `agora-wiki/` Markdown alongside MCP tools. |
| **Hybrid & Low-Storage Vector Retrieval** | **Qdrant 1.20** (Oct 2026: native full-text BM25, code tokenizer, server-side RRF, TurboQuant 8/4/2/1-bit); **LEANN** (Wang et al., `arXiv:2506.08276`, MLSys 2026: 20–50x smaller indexes, ~1.5–2.5 s recompute). | Use **Qdrant** as the central low-latency source of truth; reserve **LEANN** for optional portable HiveMind S22 Bee Knowledge Packs (`docs/S22_LIGHT_MEMORY.md`). |
| **Formal Math & Code MCPs** | **`lean-lsp-mcp`** (Dressler 2025, MIT); **LeanExplore** (Asher, `arXiv:2506.11085`, hybrid + BM25+ + PageRank); **`JEPA-LeanLM v2`** (`:8096` CPU 1536d, `0 MiB` VRAM); **`CocoIndex Code`** (Apache 2.0, Rust incremental Tree-sitter AST, ~70% token savings). | Keep Lean 4 LSP/LeanExplore and CocoIndex AST local next to `.olean` and git caches; never force raw formal proofs through generic text chunkers. |
| **T4 SM 7.5 Open-Weight Models** | `Qwen3-Embedding-0.6B/4B` (Apache 2.0, 64.33/69.45 MTEB); `BGE-Reranker-v2-M3` (MIT, 568M); `Qwen3-Reranker-0.6B/4B` (Apache 2.0); `Jina Reranker v3.5` (**CC-BY-NC-4.0** ⚠️); `PaddleOCR-VL` (Apache 2.0, 0.9B, 92.9–96.3 OmniDocBench); `GLM-OCR` (`arXiv:2603.10910`, 0.9B). | T4 (Turing SM 7.5) lacks BF16 and FlashAttention-2 -> always pass `--dtype float16 --enforce-eager` on vLLM pooling; default to Apache 2.0 / MIT rerankers (`BGE-Reranker-v2-M3` / `Qwen3-Reranker`) to avoid CC-BY-NC-4.0 friction. |

---

## 3. Three-Option Comparison Matrix

| Criterion | Option 1 (Stored): Cognee + Qdrant + FalkorDB on `node1` Disk 2 | Option 2 (Active Phase 1): Bi-Temporal Dual-Graph (Cognee + Graphiti + Neo4j 5.26 + Qdrant + HippoRAG 2 PPR) on Separate Spot VM | Option 3 (Lightweight Alt): Git `agora-wiki` + Basic Memory/SQLite + Qdrant + LEANN |
| :--- | :---: | :---: | :---: |
| **Bi-Temporal Supersession (`valid_at/invalid_at`)** | Medium (payload + Dream) | **Native / Best-in-Class** | Low (Git history only) |
| **Multi-Hop Scientific Synthesis** | High (Cognee KG) | **Very High** (Dual KG + HippoRAG 2 PPR) | Low (explicit wikilinks) |
| **Blast-Radius Isolation from T4 VM** | Shared VM (cgroups only) | **Full Dedicated Low-Cost Spot VM Isolation** | Shared VM / `hm-fed-master` |
| **Live T4 VRAM Overhead** | `0 MiB` live (leased batch) | `0 MiB` live (T4-first VPC + AMCP leased batch) | `0 MiB` live |
| **Incremental GCP Cost (Spot)** | `+$5–12/mo` | **`+$11.86–$13.86/mo`** (`e2-standard-2` 12h sched, `<= $15` G3 cap) to `+$23.71/mo` (24/7) | `+$2–5/mo` |
| **License Hygiene** | 100% Apache 2.0 / MIT core | Apache 2.0 / MIT + Neo4j Community GPLv3 server | Watch AGPL-3.0 (`Basic Memory`) |

---

## 4. Pre-Registered Validation Gates (`M-0` .. `M-4`)

- **M-0 (VM & FinOps Gate):** `agora-second-brain-opt2` Spot VM boots healthy, Qdrant + Neo4j 5.26 + MCP API pass `/health`, loopback DB isolation verified (`0` public DB ports), `0 MiB` live T4 VRAM leak.
- **M-1 (Retrieval Lift):** Paired A/B over 100 cross-repo queries (`>= +15 pts` Recall@5 over lexical baseline, `p95 <= 400 ms`, `0` anchor leaks).
- **M-2 (Compaction Cliff):** 5-round compaction replay keeps `>= 95%` invariant rule recall, `>= 75%` mechanical artifact recall, `0` secret escapes (`Thm 3.5`).
- **M-3 (Bi-Temporal Supersession):** `>= 85%` accuracy on 40 temporal `as-of` queries covering superseded checkpoints (`LL-23`), `PR #57`, lifted `G4` reserves, and Lean toolchain transitions.
- **M-4 (Distillation Non-Inversion):** Length-matched Lesson-I4 pairs (`<= 1.25x`) achieve judge `AUROC >= 0.65` (lower 95% CI `> 0.50`, beating length-only baseline).
