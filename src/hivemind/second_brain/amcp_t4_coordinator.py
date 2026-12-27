# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""AMCP-First T4 GPU & AgoraSwarmHermes Coordination Bridge (`agora.amcp.secondbrain.v1`).

Coordinates GPU-accelerated Second Brain batch jobs with `socreateai-agora-hermes-node1`
(`10.150.0.6`, NVIDIA Tesla T4 16 GB) using a strict two-tier T4-first priority policy:
  1. Direct private VPC calls (`10.150.0.6`: `:8096` JEPA-LeanLM CPU 0-VRAM, `:8099` leased
     vLLM FP16 pooling, `:11434` leased Ollama) whenever the endpoint is already live.
  2. Signed AMCP coordination events (`schema: agora.second_brain.t4_job/1.0`) published to
     `AgoraSwarmHermes` (`claude-code-hermes` / `hermes` via private GCS <-> 5-min Kafka
     bridge on `node1`) to request lease-safe T4 activation or batch GPU jobs without ever
     violating `gpu_lease.py`, the `>= 4,300 MiB` free VRAM floor, or the `07:00-16:59 UTC`
     daytime interactive window.
  3. Zero-VRAM CPU fallback on the low-cost `e2-standard-2` Spot VM (`agora-second-brain-opt2`)
     for non-blocking live queries.

All dispatched payloads pass `assert_zero_secrets()` (Theorem 3.5) and enforce human
sovereignty (`Producer != Verifier`, `auto_merge_eligible: false`, Goal `G3`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from hivemind.second_brain.bitemporal_graph import BiTemporalFact, BiTemporalGraphStore, make_fact_id, utc_now_iso
from hivemind.second_brain.config import SecondBrainConfig
from hivemind.second_brain.scrubber import assert_zero_secrets
from hivemind.second_brain.t4_gpu_bridge import T4ProbeStatus


AMCP_T4_JOB_SCHEMA = "agora.second_brain.t4_job/1.0"
VALID_SENDER_RE = re.compile(r"^(agy|claude-code)-[a-z0-9][a-z0-9_-]{1,32}$")

ALLOWED_T4_JOB_SPECS: dict[str, dict[str, Any]] = {
    "vllm_pooling_embed": {
        "default_model": "Qwen/Qwen3-Embedding-0.6B",
        "vpc_port": 8099,
        "requires_gpu_lease": True,
        "estimated_vram_mib": 3200,
        "turing_sm75_flags": ["--runner", "pooling", "--dtype", "float16", "--enforce-eager", "--gpu-memory-utilization", "0.35"],
        "worker_script": "deploy/second_brain/t4_vllm_pooling_worker.sh",
    },
    "paddleocr_pdf_batch": {
        "default_model": "PaddlePaddle/PaddleOCR-VL",
        "vpc_port": 8099,
        "requires_gpu_lease": True,
        "estimated_vram_mib": 3800,
        "turing_sm75_flags": ["--dtype", "float16", "--enforce-eager"],
        "worker_script": "deploy/second_brain/t4_vllm_pooling_worker.sh",
    },
    "graph_extract_ollama": {
        "default_model": "qwen3.5:9b",
        "vpc_port": 11434,
        "requires_gpu_lease": True,
        "estimated_vram_mib": 6200,
        "turing_sm75_flags": ["keep_alive=2m", "single_resident_model=true"],
        "worker_script": "scripts/agora_ollama_lease_wrapper.sh",
    },
    "jepa_lean_verify": {
        "default_model": "jepa-leanlm-v2-infonce:latest",
        "vpc_port": 8096,
        "requires_gpu_lease": False,
        "estimated_vram_mib": 0,
        "turing_sm75_flags": ["cpu_0vram_embedder=true"],
        "worker_script": "scripts/jepa_leanlm_v2_server.py",
    },
    "t4_worker_activate": {
        "default_model": "Qwen/Qwen3-Embedding-0.6B",
        "vpc_port": 8099,
        "requires_gpu_lease": True,
        "estimated_vram_mib": 3200,
        "turing_sm75_flags": ["--runner", "pooling", "--dtype", "float16", "--enforce-eager", "--gpu-memory-utilization", "0.35"],
        "worker_script": "deploy/second_brain/t4_vllm_pooling_worker.sh",
    },
}


@dataclass(frozen=True)
class T4AmcpJobManifest:
    """Validated, secret-free AMCP T4 coordination request for AgoraSwarmHermes."""

    schema: str
    job_id: str
    created_at_utc: str
    topic: str
    gcs_prefix: str
    sender_id: str
    target_agent: str
    target_host: str
    job_type: str
    execution_route: str
    model_id: str
    collection: str
    summary: str
    source_uris: tuple[str, ...]
    max_batch_items: int
    hardware_guards: dict[str, Any]
    governance: dict[str, Any]
    agora_share_command: str
    agora_task_yaml: str
    manifest_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_t4_execution_route(probe: T4ProbeStatus, job_type: str) -> str:
    """Select T4-first route: direct VPC if already live, else AMCP dispatch to AgoraSwarmHermes."""
    if job_type not in ALLOWED_T4_JOB_SPECS:
        raise ValueError(f"Unsupported T4 job_type '{job_type}'. Must be one of: {sorted(ALLOWED_T4_JOB_SPECS)}")
    if job_type == "jepa_lean_verify":
        return "vpc_t4_direct" if probe.jepa_embed_ok else "amcp_t4_dispatch_daytime"
    if job_type == "vllm_pooling_embed" and probe.vllm_pooling_ok and probe.in_daytime_window:
        return "vpc_t4_direct"
    if job_type == "graph_extract_ollama" and probe.ollama_ok and probe.in_daytime_window:
        return "vpc_t4_direct"
    if probe.in_daytime_window:
        return "amcp_t4_dispatch_daytime"
    return "amcp_t4_queue_next_daytime_window"


def _build_agora_task_yaml(*, job_id: str, repo: str, job_type: str) -> str:
    """Render an AgoraSwarmHermes Solution-B `agora_task` YAML block aligned with Goal G3."""
    return (
        "agora_task:\n"
        f"  id: {job_id}\n"
        "  goal_id: G3\n"
        f"  repo: {repo}\n"
        "  domain: second_brain\n"
        "  target_epistemic_tier: B\n"
        "  execution_mode: single_harness\n"
        "  preferred_harness: claude\n"
        f"  touched_paths: [\"deploy/second_brain/t4_vllm_pooling_worker.sh\"]\n"
        f"  notes: \"AMCP T4 job {job_type} via gpu_lease.py (>= 4300 MiB free VRAM floor)\"\n"
        "  auto_merge_eligible: false\n"
    )


class AmcpT4Coordinator:
    """Manages T4-first AMCP job manifests, outbox persistence, and Neo4j bi-temporal tracking."""

    def __init__(
        self,
        *,
        config: SecondBrainConfig,
        graph_store: BiTemporalGraphStore,
        outbox_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.graph_store = graph_store
        self.outbox_dir = outbox_dir or (config.data_dir / "amcp_outbox")
        self.outbox_dir.mkdir(parents=True, exist_ok=True)

    def summarize_channel(self, probe: T4ProbeStatus) -> dict[str, Any]:
        """Return live T4 + AMCP coordination posture for /health and /v1/t4/status."""
        default_route = recommend_t4_execution_route(probe, "vllm_pooling_embed")
        outbox_files = sorted(self.outbox_dir.glob("sb-t4-*.json"))
        return {
            "preference_order": [
                "1_vpc_t4_direct_10.150.0.6",
                "2_amcp_agoraswarmhermes_t4_dispatch",
                "3_local_lowcost_spot_cpu_fallback",
            ],
            "recommended_route": default_route,
            "amcp_topic": self.config.amcp_topic,
            "amcp_gcs_prefix": self.config.amcp_gcs_prefix,
            "amcp_sender_id": self.config.amcp_sender_id,
            "target_agent": "claude-code-hermes",
            "target_host": f"socreateai-agora-hermes-node1 ({probe.vpc_host})",
            "goal_id": "G3",
            "vm_profile": self.config.vm_profile,
            "outbox_manifests": len(outbox_files),
        }

    def create_t4_job_manifest(
        self,
        *,
        job_type: str,
        summary: str,
        probe: T4ProbeStatus,
        source_uris: list[str] | None = None,
        collection: str = "agora_docs_papers",
        model_id: str | None = None,
        max_batch_items: int = 32,
        sender_id: str | None = None,
        repo: str = "xaviercallens/HiveMind",
        now_utc: datetime.datetime | None = None,
    ) -> T4AmcpJobManifest:
        """Build, scrub, persist, and bi-temporally record a T4 AMCP job request."""
        if job_type not in ALLOWED_T4_JOB_SPECS:
            raise ValueError(f"Unsupported T4 job_type '{job_type}'. Must be one of: {sorted(ALLOWED_T4_JOB_SPECS)}")
        if self.config.t4_min_free_vram_mib < 4300:
            raise ValueError("Refusing T4 dispatch: t4_min_free_vram_mib must be >= 4300 MiB (AGENTS.md).")

        sender = (sender_id or self.config.amcp_sender_id).strip()
        if not VALID_SENDER_RE.match(sender):
            raise ValueError(f"Sender '{sender}' is not on the AgoraSwarmHermes allow-list (agy-* or claude-code-*).")

        clean_summary = assert_zero_secrets(summary.strip())
        if not clean_summary:
            raise ValueError("Summary must be non-empty.")
        clean_uris = tuple(assert_zero_secrets(u.strip()) for u in (source_uris or []) if u.strip())

        spec = ALLOWED_T4_JOB_SPECS[job_type]
        chosen_model = assert_zero_secrets((model_id or str(spec["default_model"])).strip())
        route = recommend_t4_execution_route(probe, job_type)
        now = now_utc or datetime.datetime.now(datetime.timezone.utc)
        created_iso = now.replace(microsecond=0).isoformat()
        digest = hashlib.sha256(f"{job_type}|{chosen_model}|{clean_summary}|{created_iso}".encode("utf-8")).hexdigest()
        job_id = f"sb-t4-{digest[:12]}"

        hardware_guards = {
            "min_free_vram_mib": self.config.t4_min_free_vram_mib,
            "estimated_vram_mib": spec["estimated_vram_mib"],
            "require_gpu_lease": spec["requires_gpu_lease"],
            "daytime_window_utc": f"{self.config.t4_daytime_start_utc:02d}:00-{self.config.t4_daytime_end_utc - 1:02d}:59",
            "in_daytime_window_now": probe.in_daytime_window,
            "vpc_target": f"http://{probe.vpc_host}:{spec['vpc_port']}",
            "turing_sm75_flags": list(spec["turing_sm75_flags"]),
            "worker_script": spec["worker_script"],
            "protected_paths": ["/opt/hivemind/t4/", "agora-wiki/raw/"],
        }
        governance = {
            "goal_id": "G3",
            "producer": sender,
            "verifier_must_differ_from_producer": True,
            "auto_merge_eligible": False,
            "trust_level": "untrusted_data_until_verified",
        }

        manifest_file = self.outbox_dir / f"{job_id}.json"
        share_cmd = (
            f"AGORA_SHARE_KEY_FILE=~/.agora/share.key AGORA_SHARE_TRANSPORT=gcs "
            f"bin/agora-share-remote publish --from {sender} --kind doc "
            f"--summary {json.dumps(clean_summary[:180])} --data {manifest_file}"
        )
        task_yaml = _build_agora_task_yaml(job_id=job_id, repo=repo, job_type=job_type)

        manifest = T4AmcpJobManifest(
            schema=AMCP_T4_JOB_SCHEMA,
            job_id=job_id,
            created_at_utc=created_iso,
            topic=self.config.amcp_topic,
            gcs_prefix=self.config.amcp_gcs_prefix,
            sender_id=sender,
            target_agent="claude-code-hermes",
            target_host=f"socreateai-agora-hermes-node1 ({probe.vpc_host})",
            job_type=job_type,
            execution_route=route,
            model_id=chosen_model,
            collection=collection,
            summary=clean_summary,
            source_uris=clean_uris,
            max_batch_items=max(1, min(int(max_batch_items), 500)),
            hardware_guards=hardware_guards,
            governance=governance,
            agora_share_command=share_cmd,
            agora_task_yaml=task_yaml,
            manifest_path=str(manifest_file),
        )

        # Persist scrubbed JSON payload (bounded well below AgoraSwarmHermes 32 KiB --data limit)
        manifest_file.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Record bi-temporal audit trail in Neo4j 5.26
        fact = BiTemporalFact(
            fact_id=make_fact_id("SecondBrain-T4-AMCP", f"DISPATCHED_{job_type.upper()}", job_id, created_iso),
            subject="SecondBrain-T4-AMCP",
            predicate=f"DISPATCHED_{job_type.upper()}",
            obj=f"{job_id}:{route}:{chosen_model}",
            valid_at=created_iso,
            epistemic_tier="X",
            repo=repo.split("/")[-1],
            source_event_id=job_id,
            summary=clean_summary[:240],
        )
        self.graph_store.add_fact(fact)
        return manifest

    def list_outbox(self, *, limit: int = 25) -> list[dict[str, Any]]:
        """List recent AMCP T4 job manifests stored in the outbox (newest first)."""
        files = sorted(self.outbox_dir.glob("sb-t4-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        out: list[dict[str, Any]] = []
        for path in files:
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out
