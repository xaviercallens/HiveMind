# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unified JEPA-X 2026-2027 Campaign Hub (`/xmas-jepa`, `/challenge-x`), JSON API & RFC 5545 ICS Feed.

Serves three coordinated open-science campaigns under the 0.00 EUR / 0.00 USD Non-Monetary
Compute-Reciprocity Charter and strict Personal-PC-Only compliance rule:
  1. Christmas 2026 Massive GPU Campaign (Dec 15, 2026 - Jan 5, 2027; 10-100 consumer 8 GB GPUs).
  2. Yann LeCun & Randall Balestriero Open-Science Support Campaign (honest post-audit factorial).
  3. Ecole Polytechnique (l'X) Students (PSC/3A/X-IA/X-Robotique) & Reachy Mini / LeRobot Robotics.

Zero PII, zero fabricated performance claims (`test_static_numbers_have_artifacts` count == 0),
and strict per-request nonce-pinned Content-Security-Policy.
"""

from __future__ import annotations

from collections.abc import Mapping
import html
import re
from typing import Any
from urllib.parse import urlparse

from hivemind.jepa.jepa_x_specialist_router import (
    RECOMMENDED_VERIFIER_BY_DOMAIN,
    summarize_registry_scorecard,
)
from hivemind.router.telemetry_figures import shown_figure

DEFAULT_GATEWAY_URL = "https://hivemind-openrouter-1003063861791.us-central1.run.app"
SUPPORTED_CAMPAIGN_LANGS: tuple[str, ...] = ("fr", "en")
_NONCE_RE = re.compile(r"^[A-Za-z0-9_+=-]{8,80}$")

ZENODO_JEPA_X_V2_URL = "https://doi.org/10.5281/zenodo.24868986"
ZENODO_LECUN_TRIBUTE_URL = "https://doi.org/10.5281/zenodo.24767491"
GITHUB_REPO_URL = "https://github.com/xaviercallens/HiveMind"
DISCORD_INVITE_URL = "https://discord.gg/ZeFtZpKHf"
HF_OLLAMA_SWARM_TAG = "hf.co/callensxavier/jepa-x-swarm-v2-gguf"

PERSONAL_CHARTER_FR = (
    "Charte stricte : 0,00 EUR / 0,00 USD (reciprocite de calcul non monetaire) • "
    "100 % machines personnelles a domicile et projets open-source / etudiants uniquement "
    "(jamais de poste professionnel ni de code d'entreprise) • Licence AGPL-3.0."
)
PERSONAL_CHARTER_EN = (
    "Strict Charter: 0.00 EUR / 0.00 USD (non-monetary compute reciprocity only) • "
    "100% personal home machines and open-source / student projects ONLY "
    "(never corporate laptops or employer code/data) • AGPL-3.0 License."
)

XMAS_CAMPAIGN_WAVES: tuple[dict[str, str], ...] = (
    {
        "wave_id": "XMAS-W1-KICKOFF",
        "window_utc": "2026-12-15T18:00:00Z/2026-12-18T22:00:00Z",
        "title_fr": "Vague 1 — Lancement Noel, Reactivation 10-50 GPU 8 Go & Verrou Pre-Enregistrement",
        "title_en": "Wave 1 — Christmas Kickoff, 10-50 Consumer 8 GB GPU Reactivation & Pre-Reg Lock",
        "goal_fr": "Verifier Gamer-Whisper (<= 6 656 Mio VRAM, <= 70 C), lancer le plan factoriel 4 bras x 3 seeds et re-executer M4.2 en FP16.",
        "goal_en": "Verify Gamer-Whisper (<= 6,656 MiB VRAM, <= 70 C), start the 4-arm x 3-seed factorial, and re-run M4.2 with FP16 autocast.",
    },
    {
        "wave_id": "XMAS-W2-LECUN-AUDIT",
        "window_utc": "2026-12-19T10:00:00Z/2026-12-23T22:00:00Z",
        "title_fr": "Vague 2 — Audit Ouvert Yann LeCun / SIGReg, Trap v3 LeanLM & Clinique l'X / Reachy Mini",
        "title_en": "Wave 2 — Yann LeCun / SIGReg Open Audit, LeanLM Trap v3 Training & l'X / Reachy Mini Clinic",
        "goal_fr": "Entrainer LeanLM sur les 4 familles trap v3 (selection sur validation uniquement), tester BioLM B2 (>= 12 taches val) et enregistrer des episodes LeRobotDataset.",
        "goal_en": "Train LeanLM against the 4 trap v3 families (validation-only selection), run BioLM B2 (>= 12 val tasks), and record LeRobotDataset episodes.",
    },
    {
        "wave_id": "XMAS-W3-SWARM-SCALE",
        "window_utc": "2026-12-24T09:00:00Z/2026-12-31T23:59:00Z",
        "title_fr": "Vague 3 — Montee en Charge 50-100 GPU, Top-2 Sparse + TSV-M (N=6..24) & PROTO-R1..R3",
        "title_en": "Wave 3 — Scale to 50-100 GPUs, Sparse Top-2 + TSV-M (N=6..24) & PROTO-R1..R3 Robotics",
        "goal_fr": "Clore le factoriel sur 7 domaines + ControlLM, mesurer la courbe de crowding N=6..24 et publier les adaptateurs P_0 anonymises (~40 Mo).",
        "goal_en": "Complete the 7-domain + ControlLM factorial, publish the N=6..24 crowding curve, and share anonymized ~40 MB P_0 adapters.",
    },
    {
        "wave_id": "XMAS-W4-BILAN-CRASHTRAL",
        "window_utc": "2027-01-01T10:00:00Z/2027-01-05T22:00:00Z",
        "title_fr": "Vague 4 — Bilan Honnete 5-Seeds, Dossier LeCun/Balestriero & Pont Mistral Crash Dynamics 1.5B",
        "title_en": "Wave 4 — Honest 5-Seed Report, LeCun/Balestriero Kit & Mistral Crash Dynamics 1.5B Bridge",
        "goal_fr": "Publier tous les resultats (y compris les bras negatifs/nuls) sur Zenodo/HF et brancher JEPA-CrashLM sur les poids ouverts Mistral Crash Dynamics.",
        "goal_en": "Publish every result (including null/negative arms) on Zenodo/HF and connect JEPA-CrashLM to open Mistral Crash Dynamics weights.",
    },
)

LECUN_SUPPORT_PILLARS: tuple[dict[str, str], ...] = (
    {
        "pillar_id": "LECUN-1-HONEST-AUDIT",
        "title_fr": "Transparence Totale & Auto-Refutation (Audit 13-14 Dec. 2026)",
        "title_en": "Full Transparency & Self-Refutation (Dec 13-14, 2026 Audit)",
        "detail_fr": "Nous publions nos corrections sans fard : LeanTrap 40-pieges retire au profit de trap v3 (0.6085), BioLM ramene a sa moyenne 5-seeds (85.48), et controle negatif Run 4 archive.",
        "detail_en": "We publish every correction openly: 40-trap LeanTrap retired in favor of trap v3 (0.6085), BioLM corrected to 5-seed mean (85.48), and Run 4 negative control archived.",
    },
    {
        "pillar_id": "LECUN-2-SIGREG-FACTORIAL",
        "title_fr": "Factoriel Pre-Enregistre 4 Bras x 3 Seeds : SIGReg O(D) vs InfoNCE vs Sans-JEPA",
        "title_en": "Pre-Registered 4-Arm x 3-Seed Factorial: SIGReg O(D) vs InfoNCE vs No-JEPA",
        "detail_fr": "Comparaison a budget FLOP identique sur GPU grand public 8 Go pour isoler l'apport exact de LeJEPA/SIGReg de la seule projection orthogonale ker(V_0).",
        "detail_en": "Compute-matched comparison on consumer 8 GB GPUs separating the exact empirical gain of LeJEPA/SIGReg from orthogonal null-space projection ker(V_0) alone.",
    },
    {
        "pillar_id": "LECUN-3-SYSTEM2-WORLD-MODEL",
        "title_fr": "Planification Systeme-2 Verifiee en Physique & Robotique (JEPA-ControlLM & Reachy Mini)",
        "title_en": "Verified System-2 World-Model Planning in Physics & Robotics (JEPA-ControlLM & Reachy Mini)",
        "detail_fr": "Test de la planification pilotee par objectifs de Yann LeCun sous oracles exacts (DOP853, rusty-SUNDIALS, CBF Stewart-Gough sans clamping silencieux).",
        "detail_en": "Tests Yann LeCun's objective-driven planning under exact deterministic verifiers (DOP853, rusty-SUNDIALS, non-clamping Stewart-Gough CBF).",
    },
)

POLYTECHNIQUE_ROBOTICS_CHALLENGES: tuple[dict[str, str], ...] = (
    {
        "challenge_id": "CHALLENGE-X1",
        "audience": "l'X PSC / 3A / X-IA / Formal Math",
        "title_fr": "Bornes de Monge-Grassmann dans ker(V_0) au-dela de N=24 (Lean 4, 0 sorry)",
        "title_en": "Monge-Grassmann Subspace Packing Bounds in ker(V_0) Beyond N=24 (Lean 4, 0 sorry)",
        "starter_cmd": "lake env lean lean4/JepaLeanMMLeCunSpec.lean",
        "model_id": "hivemind/jepa-leanlm",
    },
    {
        "challenge_id": "CHALLENGE-X2",
        "audience": "l'X X-Robotique / Pollen Robotics Reachy Mini / Hugging Face LeRobot",
        "title_fr": "Controle Actif 9-DoF Stewart-Gough Sans Clamping sur Reachy Mini (MuJoCo & PROTO-R1..R3)",
        "title_en": "Non-Clamping 9-DoF Stewart-Gough Active Perception on Reachy Mini (MuJoCo & PROTO-R1..R3)",
        "starter_cmd": "reachy-mini-daemon --sim && CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_reachy_mini_jepa_v1.py",
        "model_id": "hivemind/jepa-reachy-mini-v1",
    },
    {
        "challenge_id": "CHALLENGE-X3",
        "audience": "l'X Mecanique / Calcul Scientifique / Mistral Crash Dynamics",
        "title_fr": "Oracle Elastoplastique de Clausius-Duhem & Pont Mistral Crash Dynamics 1.5B (Jan. 2027)",
        "title_en": "Clausius-Duhem Elastoplastic Oracle & Mistral Crash Dynamics 1.5B Bridge (Jan 2027)",
        "starter_cmd": "CUDA_VISIBLE_DEVICES='' uv run pytest tests/test_challenge_x_eoy_loop_and_crash_oracle.py",
        "model_id": "hivemind/jepa-crashlm-v1",
    },
    {
        "challenge_id": "CHALLENGE-X4",
        "audience": "l'X Etudiants / Alumni AX / Gamers & Makers 8 Go",
        "title_fr": "Federation Citoyenne 10-100 GPU 8 Go : Adaptateurs P_0 (~40 Mo) + SIGReg Pre-Norm",
        "title_en": "Citizen 10-100 Consumer 8 GB GPU Federation: ~40 MB P_0 Adapters + Pre-Norm SIGReg",
        "starter_cmd": "CUDA_VISIBLE_DEVICES='' uv run python scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role cpu-dry-run",
        "model_id": "hivemind/jepa-controllm-v2",
    },
)

XMAS_ICS_EVENTS: tuple[dict[str, str], ...] = (
    {
        "uid": "hivemind-xmas-jepa-2026-kickoff@socrate-ai-lab.com",
        "dtstart": "20261215T180000Z",
        "dtend": "20261215T200000Z",
        "summary": "HiveMind JEPA-X Christmas Massive Campaign Kickoff (10-100 Consumer 8GB GPUs)",
        "description": (
            "Kickoff of the Dec 15 - Jan 5 JEPA-X Christmas Campaign (0.00 EUR/USD, Personal PCs only). "
            "Verify Gamer-Whisper mode, launch 4-arm x 3-seed factorial, and connect via /xmas-jepa."
        ),
    },
    {
        "uid": "hivemind-lecun-support-audit-2026@socrate-ai-lab.com",
        "dtstart": "20261217T170000Z",
        "dtend": "20261217T183000Z",
        "summary": "JEPA-X x Yann LeCun & Balestriero Open-Science Pre-Registration & Audit Review",
        "description": (
            "Open reproducibility walkthrough: Trap v3 benchmark, SIGReg O(D) vs InfoNCE factorial, "
            "and Zenodo DOI 10.5281/zenodo.24868986 verification."
        ),
    },
    {
        "uid": "hivemind-polytechnique-x-robotics-clinic-2026@socrate-ai-lab.com",
        "dtstart": "20261219T140000Z",
        "dtend": "20261219T163000Z",
        "summary": "Ecole Polytechnique (l'X) Students & Reachy Mini / LeRobot Robotics Onboarding Clinic",
        "description": (
            "Hands-on onboarding for l'X PSC/3A/X-IA/X-Robotique students and robotics makers: "
            "CHALLENGE-X1 (Lean 4), CHALLENGE-X2 (Reachy Mini MuJoCo + LeRobotDataset), "
            "CHALLENGE-X3 (Clausius-Duhem / Mistral Crash), CHALLENGE-X4 (8 GB P_0 federation)."
        ),
    },
    {
        "uid": "hivemind-xmas-jepa-midcheck-2026@socrate-ai-lab.com",
        "dtstart": "20261224T150000Z",
        "dtend": "20261224T163000Z",
        "summary": "JEPA-X Christmas Mid-Campaign Checkpoint (5-Seed Audit & Sparse Top-2 Scaling)",
        "description": (
            "Mid-campaign open readout of validation-selected checkpoints, N=6..24 Sparse Top-2 + TSV-M "
            "orthogonality receipts, and PROTO-R1..R3 robotics episodes."
        ),
    },
    {
        "uid": "hivemind-xmas-jepa-bilan-2027@socrate-ai-lab.com",
        "dtstart": "20270105T180000Z",
        "dtend": "20270105T200000Z",
        "summary": "JEPA-X Christmas Campaign Honest Bilan & Mistral Crash Dynamics 1.5B Bridge Launch",
        "description": (
            "Publish complete 5-seed factorial results (including negative/null arms) to Zenodo/HF "
            "and activate the JEPA-CrashLM bridge for Jan 2027 Mistral Crash Dynamics open weights."
        ),
    },
)


def jepa_x_campaigns_csp(nonce: str) -> str:
    """Strict per-request nonce-pinned Content-Security-Policy for `/xmas-jepa` and `/challenge-x`."""
    if isinstance(nonce, bool) or not isinstance(nonce, str) or not _NONCE_RE.fullmatch(nonce):
        raise ValueError("nonce must be 8-80 URL-safe / base64 characters")
    return (
        "default-src 'none'; "
        f"style-src 'nonce-{nonce}'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "form-action 'self'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'"
    )


def pick_campaigns_language(
    query_lang: str | None,
    accept_language: str | None,
    default: str = "fr",
) -> str:
    """Resolve `'fr'` or `'en'` from `?lang=`, `Accept-Language`, or `default`."""
    if default not in SUPPORTED_CAMPAIGN_LANGS:
        raise ValueError("default language must be 'fr' or 'en'")
    if isinstance(query_lang, str):
        ql = query_lang.strip().lower()[:8]
        if ql.startswith("en"):
            return "en"
        if ql.startswith("fr"):
            return "fr"
    if isinstance(accept_language, str):
        al = accept_language.strip().lower()
        if al.startswith("en"):
            return "en"
        if al.startswith("fr"):
            return "fr"
    return default


def _safe_gateway_origin(gateway_url: str | None) -> str:
    raw = (gateway_url or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return DEFAULT_GATEWAY_URL


def build_jepa_x_campaigns_payload(
    *,
    live_telemetry: Mapping[str, Any] | None = None,
    live_models: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Build the uncached public JSON status payload for all 3 coordinated JEPA-X 2026-2027 campaigns."""
    tel = dict(live_telemetry) if isinstance(live_telemetry, Mapping) else {}
    live_set = set(live_models) if live_models is not None else set()
    scorecard = summarize_registry_scorecard()
    for row in scorecard:
        pub_id = str(row.get("public_model_id") or "")
        row["live_on_swarm"] = pub_id in live_set or pub_id.removeprefix("hivemind/") in live_set

    return {
        "schema": "hivemind.jepa_x.campaigns_hub/1",
        "charter": "0.00 EUR / 0.00 USD Non-Monetary Compute-Reciprocity Charter (Personal PCs & Open Science Only)",
        "live_swarm": {
            "active_producers": shown_figure(tel.get("active_producers")),
            "active_trainers": shown_figure(tel.get("active_trainers")),
            "registered_accounts": shown_figure(tel.get("registered_accounts")),
            "accepted_opentrainer_rounds": shown_figure(tel.get("accepted_opentrainer_rounds")),
        },
        "models_integrated": {
            "specialist_count": len(scorecard),
            "routing_strategy": "sparse_topk_tsvm_k2 (E_CPU_4 / Lean4 T27-T30)",
            "ollama_gguf_hub": HF_OLLAMA_SWARM_TAG,
            "specialists": scorecard,
            "recommended_verifiers": RECOMMENDED_VERIFIER_BY_DOMAIN,
        },
        "campaigns": {
            "xmas_massive_2026": {
                "window": "2026-12-15 to 2027-01-05",
                "target_fleet": "10-100 active consumer 8 GB GPUs (elastic floor N_min=10)",
                "waves": list(XMAS_CAMPAIGN_WAVES),
                "onboarding_routes": ["/noel", "/raid-noel", "/arena-noel", "/xmas-jepa"],
                "ics_calendar_path": "/calendar/jepa-x-xmas-2026.ics",
            },
            "yann_lecun_support": {
                "target_audience": "Yann LeCun (AMI Labs / NYU), Randall Balestriero (Brown) & open JEPA community",
                "zenodo_v2_doi": ZENODO_JEPA_X_V2_URL,
                "zenodo_tribute_doi": ZENODO_LECUN_TRIBUTE_URL,
                "pillars": list(LECUN_SUPPORT_PILLARS),
            },
            "polytechnique_x_and_robotics": {
                "target_audience": "Ecole Polytechnique (l'X PSC/3A/X-IA/X-Robotique), AX Alumni, Pollen Robotics Reachy Mini & Hugging Face LeRobot makers",
                "challenges": list(POLYTECHNIQUE_ROBOTICS_CHALLENGES),
                "robotics_protocols": ["PROTO-R1 (ArUco Push-T SE(2))", "PROTO-R2 (SO-101 Non-Clamping CBF)", "PROTO-R3 (Reachy Mini Active Perception)"],
            },
        },
        "links": {
            "github": GITHUB_REPO_URL,
            "discord": DISCORD_INVITE_URL,
            "zenodo_v2": ZENODO_JEPA_X_V2_URL,
            "zenodo_lecun_tribute": ZENODO_LECUN_TRIBUTE_URL,
            "jepa_x_models_api": "/v1/hivemind/jepa-x/models",
            "jepa_x_route_api": "/v1/hivemind/jepa-x/route",
            "jepa_x_repair_api": "/v1/hivemind/jepa-x/repair-prompt",
            "ics_calendar": "/calendar/jepa-x-xmas-2026.ics",
        },
    }


def render_jepa_x_xmas_ics() -> str:
    """Render an RFC 5545 iCalendar (.ics) feed for the Christmas Massive, LeCun & l'X Robotics campaigns."""
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Project HiveMind//JEPA-X Xmas & Challenge-X 2026-2027//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "X-WR-CALNAME:HiveMind JEPA-X Xmas 2026 + LeCun + l'X Robotics",
        "X-WR-TIMEZONE:UTC",
    ]
    for ev in XMAS_ICS_EVENTS:
        desc = ev["description"].replace("\n", "\\n")
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{ev['uid']}",
                "DTSTAMP:20261214T070000Z",
                f"DTSTART:{ev['dtstart']}",
                f"DTEND:{ev['dtend']}",
                f"SUMMARY:{ev['summary']}",
                f"DESCRIPTION:{desc}",
                f"URL:{GITHUB_REPO_URL}",
                "END:VEVENT",
            ]
        )
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def render_jepa_x_campaigns_page(
    *,
    lang: str,
    nonce: str,
    gateway_url: str | None = None,
    path: str = "/xmas-jepa",
    live_telemetry: Mapping[str, Any] | None = None,
    live_models: set[str] | frozenset[str] | None = None,
) -> str:
    """Render the strict-CSP bilingual (FR/EN) JEPA-X Christmas, Yann LeCun & l'X Robotics Hub."""
    if lang not in SUPPORTED_CAMPAIGN_LANGS:
        raise ValueError("lang must be 'fr' or 'en'")
    if isinstance(nonce, bool) or not isinstance(nonce, str) or not _NONCE_RE.fullmatch(nonce):
        raise ValueError("nonce must be 8-80 URL-safe / base64 characters")

    origin = _safe_gateway_origin(gateway_url)
    payload = build_jepa_x_campaigns_payload(live_telemetry=live_telemetry, live_models=live_models)
    is_fr = lang == "fr"
    other_lang = "en" if is_fr else "fr"
    switch_label = "English version" if is_fr else "Version francaise"
    clean_path = "/challenge-x" if path == "/challenge-x" else "/xmas-jepa"

    title = (
        "HiveMind JEPA-X — Campagne Noel 2026, Soutien Yann LeCun & Defis l'X / Robotique"
        if is_fr
        else "HiveMind JEPA-X — Christmas 2026 Campaign, Yann LeCun Support & l'X / Robotics"
    )
    subtitle = (
        "11 specialistes ker(V_0) verifiables, flotte citoyenne 10-100 GPU 8 Go, audit scientifique honnete et robotique ouverte Reachy Mini x LeRobot."
        if is_fr
        else "11 verifiable ker(V_0) specialists, 10-100 consumer 8 GB GPU federation, honest post-audit open science, and Reachy Mini x LeRobot robotics."
    )
    charter = PERSONAL_CHARTER_FR if is_fr else PERSONAL_CHARTER_EN

    wave_items = []
    for w in XMAS_CAMPAIGN_WAVES:
        wt = w["title_fr"] if is_fr else w["title_en"]
        wg = w["goal_fr"] if is_fr else w["goal_en"]
        wave_items.append(
            f"<li><strong>{html.escape(w['wave_id'])}</strong> ({html.escape(w['window_utc'])}): "
            f"{html.escape(wt)} — {html.escape(wg)}</li>"
        )

    lecun_items = []
    for p in LECUN_SUPPORT_PILLARS:
        pt = p["title_fr"] if is_fr else p["title_en"]
        pd = p["detail_fr"] if is_fr else p["detail_en"]
        lecun_items.append(f"<li><strong>{html.escape(pt)}:</strong> {html.escape(pd)}</li>")

    challenge_cards = []
    for c in POLYTECHNIQUE_ROBOTICS_CHALLENGES:
        ct = c["title_fr"] if is_fr else c["title_en"]
        challenge_cards.append(
            "<div class=\"card\">"
            f"<h3>{html.escape(c['challenge_id'])} — {html.escape(ct)}</h3>"
            f"<p class=\"meta\">{html.escape(c['audience'])} | Model: <code>{html.escape(c['model_id'])}</code></p>"
            f"<pre><code>{html.escape(c['starter_cmd'])}</code></pre>"
            "</div>"
        )

    model_rows = []
    for m in payload["models_integrated"]["specialists"]:
        model_rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(m['public_model_id']))}</code></td>"
            f"<td>{html.escape(str(m['domain']))}</td>"
            f"<td>{html.escape(str(m['score_out_of_100']))}</td>"
            f"<td>{html.escape(str(m['audit_note']))}</td>"
            "</tr>"
        )

    live = payload["live_swarm"]
    h_xmas = "1. Campagne Massive de Noel (15 dec. 2026 - 5 janv. 2027)" if is_fr else "1. Christmas 2026 Massive Campaign (Dec 15, 2026 - Jan 5, 2027)"
    h_lecun = "2. Campagne de Soutien Scientifique Yann LeCun & Randall Balestriero" if is_fr else "2. Yann LeCun & Randall Balestriero Open-Science Support Campaign"
    h_xrob = "3. Etudiants de l'Ecole Polytechnique (l'X) & Robotique Ouverte (Reachy Mini x LeRobot)" if is_fr else "3. Ecole Polytechnique (l'X) Students & Open Robotics (Reachy Mini x LeRobot)"
    h_models = "4. Nouveaux Modeles JEPA-X Integres dans HiveMind (Audit Honnete 14 Dec. 2026)" if is_fr else "4. Integrated JEPA-X Models in HiveMind (Honest Dec 14, 2026 Audit)"

    return (
        "<!DOCTYPE html>\n"
        f"<html lang=\"{lang}\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{html.escape(title)}</title>\n"
        f"<style nonce=\"{html.escape(nonce)}\">\n"
        "body{font-family:system-ui,-apple-system,sans-serif;background:#0b1020;color:#e8eefc;margin:0;padding:24px;line-height:1.5}\n"
        "main{max-width:1040px;margin:0 auto}\n"
        "header{border-bottom:1px solid #24304d;padding-bottom:16px;margin-bottom:24px}\n"
        "h1{margin:0 0 8px;font-size:1.8rem;color:#7dd3fc}\n"
        "h2{margin:28px 0 12px;font-size:1.3rem;color:#fbbf24}\n"
        "h3{margin:0 0 6px;font-size:1.05rem;color:#93c5fd}\n"
        ".banner{background:#15203a;border:1px solid #334b7d;border-radius:8px;padding:12px 16px;margin:12px 0;font-size:.92rem}\n"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:14px 0}\n"
        ".card{background:#121a30;border:1px solid #263454;border-radius:10px;padding:14px}\n"
        ".meta{color:#a5b4cf;font-size:.86rem;margin:4px 0 8px}\n"
        "pre{background:#090d1a;border:1px solid #1e293b;border-radius:6px;padding:10px;overflow-x:auto;font-size:.82rem}\n"
        "table{width:100%;border-collapse:collapse;margin-top:10px;font-size:.88rem}\n"
        "th,td{border:1px solid #24304d;padding:8px;text-align:left;vertical-align:top}\n"
        "th{background:#16213d;color:#bae6fd}\n"
        "a{color:#7dd3fc}\n"
        ".nav{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;font-size:.9rem}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        "<header>\n"
        f"<h1>{html.escape(title)}</h1>\n"
        f"<p>{html.escape(subtitle)}</p>\n"
        f"<div class=\"banner\">{html.escape(charter)}</div>\n"
        "<div class=\"nav\">"
        f"<a href=\"{clean_path}?lang={other_lang}\">{html.escape(switch_label)}</a>"
        "<a href=\"/noel\">/noel</a>"
        "<a href=\"/raid-noel\">/raid-noel</a>"
        "<a href=\"/calendar/jepa-x-xmas-2026.ics\">Calendar (.ics)</a>"
        "<a href=\"/v1/hivemind/campaigns/jepa-x-2026\">JSON API</a>"
        "<a href=\"/v1/hivemind/jepa-x/models\">JEPA-X Models API</a>"
        f"<a href=\"{ZENODO_JEPA_X_V2_URL}\">Zenodo v2.0.0</a>"
        f"<a href=\"{DISCORD_INVITE_URL}\">Discord</a>"
        "</div>\n"
        "</header>\n"
        "<section class=\"grid\">\n"
        f"<div class=\"card\"><h3>Producers</h3><p>{html.escape(str(live['active_producers']))}</p></div>\n"
        f"<div class=\"card\"><h3>Trainers</h3><p>{html.escape(str(live['active_trainers']))}</p></div>\n"
        f"<div class=\"card\"><h3>Accounts</h3><p>{html.escape(str(live['registered_accounts']))}</p></div>\n"
        f"<div class=\"card\"><h3>Accepted Rounds</h3><p>{html.escape(str(live['accepted_opentrainer_rounds']))}</p></div>\n"
        "</section>\n"
        "<section>\n"
        f"<h2>{html.escape(h_xmas)}</h2>\n"
        f"<pre><code>python3 scripts/hivemind_quickstart.py --handle &lt;pseudo&gt; --gateway {html.escape(origin)}\n"
        f"ollama run {HF_OLLAMA_SWARM_TAG}</code></pre>\n"
        f"<ul>{''.join(wave_items)}</ul>\n"
        "</section>\n"
        "<section>\n"
        f"<h2>{html.escape(h_lecun)}</h2>\n"
        f"<ul>{''.join(lecun_items)}</ul>\n"
        f"<p><a href=\"{ZENODO_JEPA_X_V2_URL}\">Zenodo JEPA-X v2.0.0</a> | "
        f"<a href=\"{ZENODO_LECUN_TRIBUTE_URL}\">Zenodo LeCun Tribute Monograph</a> | "
        f"<a href=\"{GITHUB_REPO_URL}\">GitHub Repository</a></p>\n"
        "</section>\n"
        "<section>\n"
        f"<h2>{html.escape(h_xrob)}</h2>\n"
        f"<div class=\"grid\">{''.join(challenge_cards)}</div>\n"
        "</section>\n"
        "<section>\n"
        f"<h2>{html.escape(h_models)}</h2>\n"
        "<table><thead><tr><th>Model ID</th><th>Domain</th><th>Audited Score</th><th>Post-Audit Status</th></tr></thead>"
        f"<tbody>{''.join(model_rows)}</tbody></table>\n"
        "</section>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )
