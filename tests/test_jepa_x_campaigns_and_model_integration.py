# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Tests for JEPA-X loop hardening, newly integrated HiveMind models, and Xmas/LeCun/l'X-Robotics campaigns."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import re
import sys

from fastapi.testclient import TestClient
import pytest

from hivemind.jepa.jepa_x_specialist_router import (
    JEPA_X_SPECIALIST_REGISTRY,
    resolve_jepa_x_inference_route,
)
from hivemind.jepa.small_case_gpu_validator import run_small_case_specialist_brick
from hivemind.router.accounts import RouterStore
from hivemind.router.catalog import PREWIRED_PARTNER_MODELS, normalize_model_alias
from hivemind.router.gateway import create_router_app, link_typo_target
from hivemind.router.jepa_x_campaigns_page import (
    build_jepa_x_campaigns_payload,
    jepa_x_campaigns_csp,
    pick_campaigns_language,
    render_jepa_x_campaigns_page,
    render_jepa_x_xmas_ics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class _StubTask:
    task_id: str
    split: str


def test_small_case_validator_amp_dtype_and_rankme_gate(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    brick = run_small_case_specialist_brick(
        "cpu-dry-run",
        "rtx2070_controllm_reachy",
        device="cpu",
        steps=24,
        seed=42,
    )
    assert brick["amp_dtype"] == "float32"
    assert brick["rankme_effective_dim"] > 20.0
    assert brick["rankme_gate_passed"] is True
    assert brick["p0_annihilation_norm"] < 1e-5
    assert brick["collapsed_dims_pct"] == 0.0

    with pytest.raises(ValueError, match="Unsupported amp_dtype"):
        run_small_case_specialist_brick(
            "cpu-dry-run",
            "t4_lean4_monge",
            device="cpu",
            steps=4,
            amp_dtype="int4",
        )


def test_v2_loop_validation_splitter_enforces_strict_disjointness() -> None:
    v2_loop = _load_mod(
        "jepa_x_v2_autonomous_improvement_loop_valtest",
        SCRIPTS_DIR / "jepa_x_v2_autonomous_improvement_loop.py",
    )

    # Explicit validation split preserved verbatim
    tasks_explicit = [
        _StubTask("tr1", "train"),
        _StubTask("tr2", "train"),
        _StubTask("val1", "validation"),
        _StubTask("te1", "test"),
    ]
    tr, va, te = v2_loop.split_train_validation_tasks(tasks_explicit)
    assert [t.task_id for t in tr] == ["tr1", "tr2"]
    assert [t.task_id for t in va] == ["val1"]
    assert [t.task_id for t in te] == ["te1"]

    # Implicit split carves disjoint validation tasks out of train without ever touching test
    tasks_inferred = [_StubTask(f"tr{i}", "train") for i in range(12)] + [
        _StubTask(f"te{i}", "test") for i in range(4)
    ]
    tr2, va2, te2 = v2_loop.split_train_validation_tasks(tasks_inferred, val_fraction=0.25, seed=20261214)
    assert len(tr2) == 9 and len(va2) == 3 and len(te2) == 4
    assert set(t.task_id for t in tr2).isdisjoint({t.task_id for t in va2})
    assert set(t.task_id for t in va2).isdisjoint({t.task_id for t in te2})

    # Edge case: single train task
    tr3, va3, te3 = v2_loop.split_train_validation_tasks([_StubTask("only", "train"), _StubTask("te", "test")])
    assert len(tr3) == 1 and len(va3) == 1 and len(te3) == 1

    # Small-n AUROC is flagged as uninformative
    mw = v2_loop.compute_mann_whitney_auroc_and_null_p([0.9, 0.8], [0.1, 0.2], n_perm=50)
    assert mw["small_n_not_informative"] is True


def test_new_jepa_x_models_integrated_in_catalog_and_router() -> None:
    by_pub = {m.public_id: m for m in PREWIRED_PARTNER_MODELS}
    for pub_id, expected_tier in (
        ("hivemind/jepa-controllm-v2", "bee-rusty-sundials"),
        ("hivemind/jepa-reachy-mini-v1", "coder-lite"),
        ("hivemind/jepa-crashlm-v1", "bee-rusty-sundials"),
    ):
        assert pub_id in by_pub
        entry = by_pub[pub_id]
        assert entry.published is True
        assert entry.tier_id == expected_tier
        assert normalize_model_alias(pub_id) == expected_tier

    assert resolve_jepa_x_inference_route("hivemind/jepa-controllm-v2", "hi")["adapter_id"] == "controllm_dynamics_p0"
    assert resolve_jepa_x_inference_route("hivemind/jepa-reachy-mini-v1", "hi")["adapter_id"] == "reachy_mini_jepa_p0"
    assert resolve_jepa_x_inference_route("hivemind/jepa-crashlm-v1", "hi")["adapter_id"] == "crash_elastoplastic_p0"
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11


def test_campaigns_page_unit_helpers_and_validation() -> None:
    csp = jepa_x_campaigns_csp("AbCd1234EfGh5678")
    assert "default-src 'none'" in csp and "nonce-AbCd1234EfGh5678" in csp
    with pytest.raises(ValueError, match="nonce"):
        jepa_x_campaigns_csp("bad")
    with pytest.raises(ValueError, match="nonce"):
        jepa_x_campaigns_csp(True)  # type: ignore[arg-type]

    assert pick_campaigns_language("en", None) == "en"
    assert pick_campaigns_language("fr-FR", None) == "fr"
    assert pick_campaigns_language(None, "en-US,en;q=0.9") == "en"
    assert pick_campaigns_language(None, "fr-FR,fr;q=0.9") == "fr"
    assert pick_campaigns_language(None, None, default="fr") == "fr"
    with pytest.raises(ValueError, match="default language"):
        pick_campaigns_language(None, None, default="de")

    with pytest.raises(ValueError, match="lang"):
        render_jepa_x_campaigns_page(lang="de", nonce="AbCd1234EfGh5678")
    with pytest.raises(ValueError, match="nonce"):
        render_jepa_x_campaigns_page(lang="en", nonce="!")

    html_en = render_jepa_x_campaigns_page(
        lang="en",
        nonce="AbCd1234EfGh5678",
        gateway_url="not-a-valid-url",
        path="/challenge-x",
        live_telemetry={"active_producers": 4, "active_trainers": 2},
        live_models={"hivemind/jepa-reachy-mini-v1"},
    )
    assert "Christmas 2026 Campaign" in html_en
    assert "Yann LeCun" in html_en
    assert "CHALLENGE-X2" in html_en
    assert "hivemind/jepa-reachy-mini-v1" in html_en
    assert "hivemind/jepa-crashlm-v1" in html_en

    payload = build_jepa_x_campaigns_payload(live_models={"hivemind/jepa-controllm-v2"})
    assert payload["models_integrated"]["specialist_count"] == 11
    ctrl_row = next(
        s for s in payload["models_integrated"]["specialists"] if s["adapter_id"] == "controllm_dynamics_p0"
    )
    assert ctrl_row["live_on_swarm"] is True

    ics = render_jepa_x_xmas_ics()
    assert "BEGIN:VCALENDAR" in ics and "END:VCALENDAR" in ics
    assert ics.count("BEGIN:VEVENT") == 5
    assert "DTSTART:20261215T180000Z" in ics


def test_gateway_jepa_x_and_campaign_routes_end_to_end(tmp_path: Path) -> None:
    import secrets as _secrets

    store = RouterStore(tmp_path / "router.db", _secrets.token_bytes(32))
    app = create_router_app(store)
    client = TestClient(app)

    assert link_typo_target("/xmas-jepa)") == "/xmas-jepa"
    assert link_typo_target("/challenge-x.") == "/challenge-x"

    r_models = client.get("/v1/hivemind/jepa-x/models")
    assert r_models.status_code == 200
    m_body = r_models.json()
    assert m_body["specialist_count"] == 11
    assert any(s["public_model_id"] == "hivemind/jepa-reachy-mini-v1" for s in m_body["specialists"])

    r_route = client.post(
        "/v1/hivemind/jepa-x/route",
        json={"prompt": "Plan non-clamping Stewart-Gough head_yaw and body_yaw on Reachy Mini MuJoCo"},
    )
    assert r_route.status_code == 200
    assert r_route.json()["adapter_id"] == "reachy_mini_jepa_p0"

    r_route_bad = client.post("/v1/hivemind/jepa-x/route", json={"prompt": "   "})
    assert r_route_bad.status_code == 400

    r_rep = client.post(
        "/v1/hivemind/jepa-x/repair-prompt",
        json={
            "prompt": "Verify Clausius-Duhem elastoplastic plastic dissipation for Mistral Crash Armadillo",
            "turn1_candidate": "dissipation = -0.5",
            "verifier_diagnostic": "AssertionError: Clausius-Duhem plastic dissipation must be >= 0",
        },
    )
    assert r_rep.status_code == 200
    assert r_rep.json()["route"]["adapter_id"] == "crash_elastoplastic_p0"

    r_rep_bad = client.post(
        "/v1/hivemind/jepa-x/repair-prompt",
        json={"prompt": "", "turn1_candidate": "x", "verifier_diagnostic": "err"},
    )
    assert r_rep_bad.status_code == 400

    r_xmas = client.get("/xmas-jepa?lang=fr")
    assert r_xmas.status_code == 200
    assert "Content-Security-Policy" in r_xmas.headers
    assert "Campagne Massive de Noel" in r_xmas.text

    r_cx = client.get("/challenge-x?lang=en")
    assert r_cx.status_code == 200
    assert "Ecole Polytechnique" in r_cx.text

    r_json = client.get("/v1/hivemind/campaigns/jepa-x-2026")
    assert r_json.status_code == 200
    c_body = r_json.json()
    assert set(c_body["campaigns"].keys()) == {
        "xmas_massive_2026",
        "yann_lecun_support",
        "polytechnique_x_and_robotics",
    }

    r_ics = client.get("/calendar/jepa-x-xmas-2026.ics")
    assert r_ics.status_code == 200
    assert "text/calendar" in r_ics.headers["content-type"]
    assert "BEGIN:VCALENDAR" in r_ics.text


def test_campaign_kits_exist_and_have_zero_private_tokens() -> None:
    pub = _load_mod("publish_jepa_x_model_bundle_hf_camp", SCRIPTS_DIR / "publish_jepa_x_model_bundle_hf.py")
    private_re = re.compile(
        "|".join(["Elen" + "chus", "Lean" + "Flow", "nSymbo" + "Coder", "attention" + "matter", "Optimal" + "Energy", "Numer" + "ica", "runux-" + "ai-runtime"]),
        re.IGNORECASE,
    )
    targets = [
        REPO_ROOT / "docs" / "campaigns" / "XMAS_2026_MASSIVE_CAMPAIGN_KIT.md",
        REPO_ROOT / "docs" / "campaigns" / "YANN_LECUN_SUPPORT_CAMPAIGN_KIT.md",
        REPO_ROOT / "docs" / "campaigns" / "POLYTECHNIQUE_X_STUDENTS_AND_ROBOTICS_KIT.md",
        REPO_ROOT / "src" / "hivemind" / "router" / "jepa_x_campaigns_page.py",
        REPO_ROOT / "src" / "hivemind" / "jepa" / "jepa_x_specialist_router.py",
    ]
    for path in targets:
        assert path.is_file(), f"Missing deliverable: {path}"
        txt = path.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == [], f"PRIVATE_TOKEN_RE hit in {path}"
        assert private_re.findall(txt) == [], f"Private repo token hit in {path}"


def test_producer_agent_jepa_x_presets_resolve_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import httpx
    from hivemind.router import hivemind_producer_agent as agent

    monkeypatch.setenv("HIVEMIND_API_KEY", "hm-test-key")
    monkeypatch.setenv("HIVEMIND_ENDPOINT_TOKEN", "s" * 24)
    seen_heartbeats: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/hivemind/catalog"):
            return httpx.Response(
                200,
                json={
                    "tiers": [
                        {
                            "tier_id": "bee-rusty-sundials",
                            "ollama_tag": "bee-sundials:latest",
                            "suggested_cost_per_1k": 0.4,
                            "suggested_capacity_1k": 50.0,
                        },
                        {
                            "tier_id": "coder-lite",
                            "ollama_tag": "coder-lite:latest",
                            "suggested_cost_per_1k": 0.2,
                            "suggested_capacity_1k": 80.0,
                        },
                        {
                            "tier_id": "bee-lean-prover",
                            "ollama_tag": "jepa-leanlm:latest",
                            "suggested_cost_per_1k": 0.5,
                            "suggested_capacity_1k": 40.0,
                        },
                    ]
                },
            )
        if request.url.path.endswith("/v1/hivemind/producer/heartbeat"):
            seen_heartbeats.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    for preset, expected_tier, expected_local in (
        ("jepa-controllm-v2", "bee-rusty-sundials", "hivemind-jepa-controllm:v2"),
        ("jepa-reachy-mini-v1", "coder-lite", "hivemind-jepa-reachy-mini:v1"),
        ("jepa-crashlm-v1", "bee-rusty-sundials", "hivemind-jepa-crashlm:v1"),
        ("jepa-leanlm-v2", "bee-lean-prover", "jepa-leanlm:v2"),
    ):
        rc = agent.main(
            [
                "--gateway",
                "https://gw.example.com",
                "--endpoint",
                "https://node.example.com",
                "--preset",
                preset,
                "--skip-preflight",
                "--no-residency",
                "--once",
            ],
            transport=transport,
        )
        assert rc == 0
        last = seen_heartbeats[-1]
        assert last["models"][0]["id"] == expected_tier
        assert last["models"][0]["local_name"] == expected_local

