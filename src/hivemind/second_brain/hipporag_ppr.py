# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""HippoRAG 2-style Personalized PageRank (PPR) over coupled Entity + Passage graphs.

Based on Gutiérrez et al., "From RAG to Memory: Non-Parametric Continual Learning for
Large Language Models" (ICML 2025). Bridges phrase/entity nodes from Neo4j/Graphiti with
full passage nodes from Qdrant so multi-hop associative queries retrieve connected evidence
without degrading single-hop factual precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hivemind.second_brain.bitemporal_graph import BiTemporalFact


_TIER_WEIGHT: dict[str, float] = {
    "A": 1.25,
    "B": 1.12,
    "X": 1.00,
    "C": 0.90,
}


@dataclass(frozen=True)
class HippoRAGNode:
    """Ranked passage or entity node output from HippoRAG 2 PPR."""

    node_id: str
    node_kind: str  # "passage" | "entity"
    ppr_score: float
    epistemic_tier: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PPRResult:
    """Output bundle containing top passages, top entities, and graph walk diagnostics."""

    ranked_passages: tuple[HippoRAGNode, ...]
    ranked_entities: tuple[HippoRAGNode, ...]
    iterations: int
    converged: bool
    graph_nodes: int
    graph_edges: int


class HippoRAGRetriever:
    """Deterministic power-iteration Personalized PageRank over entity-passage graphs."""

    def __init__(self, *, damping: float = 0.5, max_iter: int = 40, tol: float = 1e-6) -> None:
        if not (0.0 < damping < 1.0):
            raise ValueError("damping must lie strictly in (0, 1)")
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

    def rank(
        self,
        *,
        seed_passages: list[dict[str, Any]],
        facts: list[BiTemporalFact],
        top_k_passages: int = 8,
        top_k_entities: int = 8,
    ) -> PPRResult:
        """Build coupled entity-passage graph and solve PPR: pi = (1-d)*p + d*P^T*pi."""
        node_index: dict[str, int] = {}
        node_kind: list[str] = []
        node_tier: list[str] = []
        node_meta: list[dict[str, Any]] = []
        restart_weights: list[float] = []

        def ensure_node(nid: str, kind: str, tier: str, meta: dict[str, Any], seed_w: float = 0.0) -> int:
            if nid in node_index:
                idx = node_index[nid]
                restart_weights[idx] += max(0.0, seed_w)
                return idx
            idx = len(node_index)
            node_index[nid] = idx
            node_kind.append(kind)
            node_tier.append(tier)
            node_meta.append(meta)
            restart_weights.append(max(0.0, seed_w))
            return idx

        edges: list[tuple[int, int, float]] = []

        # 1. Insert seed passages from Qdrant hybrid retrieval
        passage_texts: list[tuple[int, str]] = []
        for idx_p, passage in enumerate(seed_passages):
            pid = f"passage:{passage.get('id', idx_p)}"
            tier = str(passage.get("epistemic_tier", "X")).upper()
            score = float(passage.get("score", 0.5)) * _TIER_WEIGHT.get(tier, 1.0)
            p_idx = ensure_node(pid, "passage", tier, passage, seed_w=max(score, 0.05))
            haystack = (
                f"{passage.get('title', '')} {passage.get('text', '')} "
                f"{passage.get('repo', '')} {passage.get('source_event_id', '')}"
            ).lower()
            passage_texts.append((p_idx, haystack))

        # 2. Insert bi-temporal entity nodes & fact edges from Neo4j/Graphiti
        entity_name_to_idx: dict[str, int] = {}
        for fact in facts:
            tier_mult = _TIER_WEIGHT.get(fact.epistemic_tier.upper(), 1.0)
            s_id = f"entity:{fact.subject}"
            o_id = f"entity:{fact.obj}"
            s_idx = ensure_node(
                s_id,
                "entity",
                fact.epistemic_tier,
                {"name": fact.subject, "repo": fact.repo},
                seed_w=0.15 * tier_mult,
            )
            o_idx = ensure_node(
                o_id,
                "entity",
                fact.epistemic_tier,
                {"name": fact.obj, "repo": fact.repo},
                seed_w=0.10 * tier_mult,
            )
            entity_name_to_idx[fact.subject.lower()] = s_idx
            entity_name_to_idx[fact.obj.lower()] = o_idx
            edges.append((s_idx, o_idx, tier_mult))
            edges.append((o_idx, s_idx, 0.8 * tier_mult))

        # 3. Couple passage nodes to mentioned entity nodes (HippoRAG 2 passage integration)
        for p_idx, text_low in passage_texts:
            for ent_low, e_idx in entity_name_to_idx.items():
                if len(ent_low) >= 3 and ent_low in text_low:
                    edges.append((p_idx, e_idx, 1.0))
                    edges.append((e_idx, p_idx, 1.0))

        n = len(node_index)
        if n == 0:
            return PPRResult(
                ranked_passages=(),
                ranked_entities=(),
                iterations=0,
                converged=True,
                graph_nodes=0,
                graph_edges=0,
            )

        p = np.array(restart_weights, dtype=np.float64)
        p_sum = float(p.sum())
        p = p / p_sum if p_sum > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

        adj = np.zeros((n, n), dtype=np.float64)
        for u, v, w in edges:
            adj[u, v] += w

        row_sums = adj.sum(axis=1)
        trans = np.zeros_like(adj)
        for i in range(n):
            if row_sums[i] > 0.0:
                trans[i] = adj[i] / row_sums[i]
            else:
                trans[i] = p  # dangling node teleports to personalization vector

        pi = p.copy()
        converged = False
        iters = 0
        for iters in range(1, self.max_iter + 1):
            next_pi = (1.0 - self.damping) * p + self.damping * (trans.T @ pi)
            delta = float(np.abs(next_pi - pi).sum())
            pi = next_pi
            if delta < self.tol:
                converged = True
                break

        inv_index = {idx: nid for nid, idx in node_index.items()}
        passages_out: list[HippoRAGNode] = []
        entities_out: list[HippoRAGNode] = []
        for idx in range(n):
            item = HippoRAGNode(
                node_id=inv_index[idx],
                node_kind=node_kind[idx],
                ppr_score=round(float(pi[idx]), 6),
                epistemic_tier=node_tier[idx],
                metadata=node_meta[idx],
            )
            if node_kind[idx] == "passage":
                passages_out.append(item)
            else:
                entities_out.append(item)

        passages_out.sort(key=lambda x: (-x.ppr_score, x.node_id))
        entities_out.sort(key=lambda x: (-x.ppr_score, x.node_id))

        return PPRResult(
            ranked_passages=tuple(passages_out[:top_k_passages]),
            ranked_entities=tuple(entities_out[:top_k_entities]),
            iterations=iters,
            converged=converged,
            graph_nodes=n,
            graph_edges=len(edges),
        )
