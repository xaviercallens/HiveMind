# Copyright (c) 2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Verification tests for HiveMind Season 37 Version C Light Sovereign Memory Lean 4 bridge."""

from __future__ import annotations

from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "lean4" / "HiveMindSpec.lean"
DOC_PATH = REPO_ROOT / "docs" / "VERSION_C_LIGHT_SOVEREIGN_MEMORY_BRIDGE.md"

EXPECTED_SEASON37_THEOREMS = (
    "runux_single_writer_step",
    "runux_single_writer_trace_invariant",
    "runux_capability_blocks_replay_and_forgery",
    "leveldb_writebatch_crc_fail_closed",
    "leveldb_snapshot_mvcc_isolation",
    "leveldb_snapshot_mvcc_batch_isolation",
    "durable_planes_zero_decay",
    "bitemporal_invalid_or_unsafe_excluded",
    "multiresolution_degradation_sound",
    "lane0_governance_never_evicted",
    "prefix_cache_stable_under_stm_update",
    "context_assembly_respects_num_ctx",
    "cross_agent_handoff_security_and_isolation",
    "ip_core_encapsulation_and_scientific_license_sound",
    "version_c_hivemind_bridge_certification",
)


def _strip_lean_comments(source: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_season37_namespace_and_theorems_present_and_zero_sorry() -> None:
    text = SPEC_PATH.read_text(encoding="utf-8")
    ns_marker = "namespace Season37_VersionCLightSovereignMemoryAndRunuxBroker"
    assert ns_marker in text
    section = text.split(ns_marker, 1)[1]
    stripped = _strip_lean_comments(section)

    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"\badmit\b", stripped)
    assert not re.search(r"\bnative_decide\b", stripped)
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE)

    for thm in EXPECTED_SEASON37_THEOREMS:
        assert re.search(rf"\btheorem\s+{re.escape(thm)}\b", stripped), f"Missing theorem {thm}"
        audit_line = f"#print axioms HiveMindSpec.Season37_VersionCLightSovereignMemoryAndRunuxBroker.{thm}"
        assert audit_line in text, f"Missing #print axioms line for {thm}"


def test_version_c_bridge_doc_and_second_brain_module_exist() -> None:
    assert DOC_PATH.exists()
    doc_text = DOC_PATH.read_text(encoding="utf-8")
    assert "rusty-leveldb" in doc_text
    assert "SSRL-1.0" in doc_text
    assert "Season37_VersionCLightSovereignMemoryAndRunuxBroker" in doc_text
    assert (REPO_ROOT / "src" / "hivemind" / "second_brain" / "__init__.py").exists()
    assert (REPO_ROOT / "CLA.md").exists()
