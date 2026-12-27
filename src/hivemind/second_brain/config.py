# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Runtime configuration for the Option 2 Bi-Temporal Dual-Graph Second Brain."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class SecondBrainConfig:
    """Configuration for Qdrant, Neo4j 5.26 (Graphiti/Cognee), T4 GPU bridge, and storage."""

    host: str = "127.0.0.1"
    port: int = 8088
    data_dir: Path = Path("/var/lib/agora-second-brain")
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str = ""
    neo4j_http_url: str = "http://127.0.0.1:7474"
    neo4j_bolt_url: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    # GCP T4 GPU node (socreateai-agora-hermes-node1, us-east4-b internal VPC)
    t4_vpc_host: str = "10.150.0.6"
    t4_vllm_pooling_url: str = "http://10.150.0.6:8099"
    t4_jepa_embed_url: str = "http://10.150.0.6:8096"
    t4_jepa_daemon_url: str = "http://10.150.0.6:8094"
    t4_ollama_url: str = "http://10.150.0.6:11434"
    t4_min_free_vram_mib: int = 4300
    t4_daytime_start_utc: int = 7
    t4_daytime_end_utc: int = 17
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_dim: int = 384
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    amcp_gcs_prefix: str = "gs://gen-lang-client-0625573011-agora-checkpoints/agora_swarm"
    amcp_topic: str = "agora.amcp.secondbrain.v1"
    amcp_sender_id: str = "agy-hivemind"
    vm_profile: str = "lowcost"
    api_bearer_token: str = ""
    enable_graphiti_sidecar: bool = True
    enable_cognee_sidecar: bool = True

    @classmethod
    def from_env(cls) -> SecondBrainConfig:
        """Load configuration from environment variables with safe local defaults."""
        t4_host = os.environ.get("AGORA_SB_T4_VPC_HOST", "10.150.0.6").strip() or "10.150.0.6"
        return cls(
            host=os.environ.get("AGORA_SB_HOST", "127.0.0.1"),
            port=int(os.environ.get("AGORA_SB_PORT", "8088")),
            data_dir=Path(os.environ.get("AGORA_SB_DATA_DIR", "/var/lib/agora-second-brain")),
            qdrant_url=os.environ.get("AGORA_SB_QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
            qdrant_api_key=os.environ.get("AGORA_SB_QDRANT_API_KEY", ""),
            neo4j_http_url=os.environ.get("AGORA_SB_NEO4J_HTTP_URL", "http://127.0.0.1:7474").rstrip("/"),
            neo4j_bolt_url=os.environ.get("AGORA_SB_NEO4J_BOLT_URL", "bolt://127.0.0.1:7687"),
            neo4j_user=os.environ.get("AGORA_SB_NEO4J_USER", "neo4j"),
            neo4j_password=os.environ.get("AGORA_SB_NEO4J_PASSWORD", ""),
            neo4j_database=os.environ.get("AGORA_SB_NEO4J_DATABASE", "neo4j"),
            t4_vpc_host=t4_host,
            t4_vllm_pooling_url=os.environ.get("AGORA_SB_T4_VLLM_URL", f"http://{t4_host}:8099").rstrip("/"),
            t4_jepa_embed_url=os.environ.get("AGORA_SB_T4_JEPA_EMBED_URL", f"http://{t4_host}:8096").rstrip("/"),
            t4_jepa_daemon_url=os.environ.get("AGORA_SB_T4_JEPA_DAEMON_URL", f"http://{t4_host}:8094").rstrip("/"),
            t4_ollama_url=os.environ.get("AGORA_SB_T4_OLLAMA_URL", f"http://{t4_host}:11434").rstrip("/"),
            t4_min_free_vram_mib=int(os.environ.get("AGORA_SB_T4_MIN_FREE_VRAM_MIB", "4300")),
            embedding_model=os.environ.get("AGORA_SB_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            embedding_dim=int(os.environ.get("AGORA_SB_EMBEDDING_DIM", "384")),
            reranker_model=os.environ.get("AGORA_SB_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"),
            amcp_gcs_prefix=os.environ.get(
                "AGORA_SB_AMCP_GCS_PREFIX",
                "gs://gen-lang-client-0625573011-agora-checkpoints/agora_swarm",
            ).rstrip("/"),
            amcp_topic=os.environ.get("AGORA_SB_AMCP_TOPIC", "agora.amcp.secondbrain.v1"),
            amcp_sender_id=os.environ.get("AGORA_SB_AMCP_SENDER", "agy-hivemind"),
            vm_profile=os.environ.get("AGORA_SB_VM_PROFILE", "lowcost"),
            api_bearer_token=os.environ.get("AGORA_SB_API_TOKEN", ""),
            enable_graphiti_sidecar=os.environ.get("AGORA_SB_ENABLE_GRAPHITI", "1") == "1",
            enable_cognee_sidecar=os.environ.get("AGORA_SB_ENABLE_COGNEE", "1") == "1",
        )
