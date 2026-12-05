# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU-only unit tests for JEPA-X v2 Ollama packaging & dual-channel publication."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deploy_jepa_x_hivemind_inference import render_qwen25_ollama_modelfile  # noqa: E402
from publish_jepa_x_model_bundle_hf import scan_bundle_zero_private_tokens  # noqa: E402
from publish_jepa_x_ollama import (  # noqa: E402
    OLLAMA_PUBLICATION_SPECS,
    RECEIPT_REPO_PATH,
    run_ollama_publication,
)


def test_qwen25_ollama_modelfile_contains_chatml_fim_and_stops() -> None:
    mf = render_qwen25_ollama_modelfile(
        "hf.co/callensxavier/jepa-x-swarm-v2-gguf",
        "You are JEPA-X Swarm v2.",
        temperature=0.15,
        num_ctx=4096,
    )
    assert "FROM hf.co/callensxavier/jepa-x-swarm-v2-gguf" in mf
    assert "<|im_start|>user" in mf
    assert "<|im_start|>assistant" in mf
    assert "<|fim_prefix|>" in mf
    assert 'PARAMETER stop "<|im_end|>"' in mf
    assert 'PARAMETER stop "<|endoftext|>"' in mf
    assert "AGPL-3.0" in mf


def test_stage_ollama_bundles_cpu_only_tmp(tmp_path: Path) -> None:
    disk2_mock = tmp_path / "disk2"
    for sp in OLLAMA_PUBLICATION_SPECS:
        gguf = disk2_mock / sp.gguf_relpath
        gguf.parent.mkdir(parents=True, exist_ok=True)
        if not gguf.exists():
            gguf.write_bytes(b"GGUF-MOCK-HEADER-" + sp.slug.encode("ascii"))

    staging = tmp_path / "ollama_stage"
    receipt_out = tmp_path / "receipt.json"
    receipt = run_ollama_publication(
        disk2_dir=disk2_mock,
        staging_root=staging,
        namespace="callensxavier",
        register_local=False,
        push_ollama_hub=False,
        publish_hf_gguf=False,
        receipt_paths=(receipt_out,),
    )
    assert receipt["gpu_vram_mib"] == 0
    assert receipt["zero_private_tokens"] is True
    assert len(receipt["staged_ollama_hub"]["models"]) == 8
    assert Path(receipt["staged_ollama_hub"]["push_script"]).is_file()
    assert scan_bundle_zero_private_tokens(staging) == []

    sample_dir = staging / "jepa-x-swarm"
    for fname in ("Modelfile", "Modelfile.local", "Modelfile.hf", "system", "template", "params.json", "README_ollama_hub.md"):
        assert (sample_dir / fname).is_file(), f"Missing {fname}"
    assert "FROM hf.co/callensxavier/jepa-x-swarm-v2-gguf" in (sample_dir / "Modelfile.hf").read_text(encoding="utf-8")


def test_sealed_ollama_publication_receipt_integrity() -> None:
    assert RECEIPT_REPO_PATH.is_file()
    data = json.loads(RECEIPT_REPO_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "hivemind.jepa_x.ollama_publication_receipt/1"
    assert data["gpu_vram_mib"] == 0
    assert data["zero_private_tokens"] is True
    assert len(data["staged_ollama_hub"]["models"]) == 8
    hf_repos = {r["hf_repo_id"]: r for r in data["hf_gguf_ollama_repos"]["repos"]}
    assert {
        "callensxavier/jepa-x-swarm-v2-gguf",
        "callensxavier/jepa-leanlm-v3-7b-gguf",
        "callensxavier/jepa-leanlm-v3-1.5b-gguf",
    } <= set(hf_repos)
    for r in hf_repos.values():
        assert r["hf_ollama_registry_check"]["http_status"] == 200
        assert r["hf_ollama_registry_check"]["manifest_ready"] is True
