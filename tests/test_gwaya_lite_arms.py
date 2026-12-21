"""Opt-in arms of the gateway (scripts/gwaya_lite.py --judge differential / --router jx-h4), shared code in scripts/gwaya_arms.py.  CPU only, fake Ollama."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_BEFORE = os.environ.get("CUDA_VISIBLE_DEVICES")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # imports only; restored right after
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e15_gate as gate_mod  # noqa: E402
import e16_fake_ollama as fk  # noqa: E402
import e16_ollama as oll  # noqa: E402
import gwaya_arms as A  # noqa: E402
import gwaya_lite as G  # noqa: E402
from hivemind.jepa.autoresearch_verify import JEPA_X_SPECIALIST_REGISTRY, OOD_FALLBACK_ADAPTER_ID  # noqa: E402

if _BEFORE is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _BEFORE


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


PROMPT = "Write a function add_two(a, b) that returns the sum of a and b."
REF = "def add_two(a, b):\n    return a + b\n"
CHEAT = "def add_two(a, b):\n    return 3\n"  # passes the visible test, disagrees with REF elsewhere
T1 = "assert add_two(1, 2) == 3"
needs_sandbox = pytest.mark.skipif(not gate_mod.gate_available(), reason="E15 sandbox unavailable on this host")


class TwoFaced(fk.FakeOllama):
    """Greedy answer is REF; every temperature>0 draw (the judge's second candidates) is ``second``: 'ref' | 'cheat' | 'none'."""

    second = "ref"

    def _answer(self, model, content, temperature, seed):
        if temperature == 0:
            return f"```python\n{REF.strip()}\n```"
        return {"ref": f"```python\n{REF.strip()}\n```", "cheat": f"```python\n{CHEAT.strip()}\n```", "none": "no code here"}[self.second]


@pytest.fixture
def fake():
    made = []

    def make(second="ref"):
        f = TwoFaced({PROMPT: REF})
        f.second = second
        f.url = f.start()
        made.append(f)
        return f

    yield make
    for f in made:
        f.stop()


def assistant(f, **kw):
    return G.Assistant(oll.Client(f.url, retries=0), ("1.5b",), 4096, 3, **kw)


class FixedRouter:
    def __init__(self, aid):
        self.aid, self.calls = aid, 0

    def decide(self, prompt):
        self.calls += 1
        return {"adapter_id": self.aid, "confidence": 0.9, "margin": 0.5, "specialist": self.aid != OOD_FALLBACK_ADAPTER_ID}


# ------------------------------------------------------------------ default unchanged
@needs_sandbox
def test_default_result_has_no_arm_fields_and_judge_makes_no_extra_call(fake):
    f = fake("cheat")
    r = assistant(f).solve(PROMPT, [T1])
    assert r.verdict == G.VERIFIED and r.judge is None and r.route is None
    d = r.as_dict()
    assert "judge" not in d and "route" not in d and "judge" not in G.gwaya_field(r) and "route" not in G.gwaya_field(r)
    assert len(f.calls) == 1  # one greedy call; no second-candidate draws
    assert "judge A" not in G.render_provenance(r) and "router" not in G.render_provenance(r)


def test_arm_flags_default_to_off_and_import_nothing():
    args = G.build_parser().parse_args(["ask", "x"])
    assert args.judge is None and args.router is None and G.build_arms(args) == {}
    args = G.build_parser().parse_args(["serve"])
    assert args.judge is None and args.router is None and G.build_arms(args) == {}


# ------------------------------------------------------------------ judge A
@needs_sandbox
def test_judge_confirms_when_second_candidate_agrees(fake):
    r = assistant(fake("ref"), judge="differential").solve(PROMPT, [T1])
    assert r.verdict == G.VERIFIED and r.judge["status"] == "VERIFIED" and "judge A" in r.detail


@needs_sandbox
def test_judge_turns_an_unconfirmed_pass_into_audited(fake):
    r = assistant(fake("cheat"), judge="differential").solve(PROMPT, [T1])
    assert r.verdict == G.AUDITED and r.judge["status"] != "VERIFIED"
    assert r.detail.startswith("AUDITED") and "NOT verified" in r.detail
    assert "VERIFIED" not in G.render_provenance(r).split("NOTE:")[0].replace("NOT verified", "")  # never presented as verified
    assert G.EXIT_CODES[r.verdict] == 0 and r.code  # abstain, code still shown


@needs_sandbox
def test_judge_without_second_candidate_is_audited(fake):
    r = assistant(fake("none"), judge="differential").solve(PROMPT, [T1])
    assert r.verdict == G.AUDITED and r.judge["second_candidate_found"] is False


@needs_sandbox
def test_judge_error_fails_closed_to_unverified(fake, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(A, "run_judge_a", boom)
    r = assistant(fake("ref"), judge="differential").solve(PROMPT, [T1])
    assert r.verdict == G.UNVERIFIED and G.EXIT_CODES[r.verdict] == 2 and "secret" not in r.detail + r.error


@needs_sandbox
def test_judge_never_upgrades_failed_or_untested(fake):
    r = assistant(fake("ref"), judge="differential").solve(PROMPT, [])  # no tests: AUDITED stays AUDITED, judge not run
    assert r.verdict == G.AUDITED and r.judge is None
    f = fk.FakeOllama({PROMPT: REF}, ability={"1.5b": 0.0}, wrong="zero")
    f.url = f.start()
    try:
        r = G.Assistant(oll.Client(f.url, retries=0), ("1.5b",), 4096, 0, judge="differential").solve(PROMPT, [T1])
    finally:
        f.stop()
    assert r.verdict == G.FAILED and r.judge is None


def test_unknown_judge_refused(fake):
    with pytest.raises(G.GwayaLiteError):
        assistant(fake(), judge="oracle")


@needs_sandbox
def test_cli_judge_flag_json(fake, capsys):
    f = fake("cheat")
    rc = G.main(["ask", PROMPT, "--test", T1, "--ladder", "1.5b", "--json", "--judge", "differential", "--ollama-url", f.url], oll.Client(f.url, retries=0))
    d = json.loads(capsys.readouterr().out)
    assert rc == 0 and d["verdict"] == "AUDITED" and d["judge"]["mode"] == "differential"


@needs_sandbox
def test_gateway_response_carries_judge_and_caveat(fake):
    f = fake("cheat")
    gw = G.Gateway(assistant(f, judge="differential"), None, False, True, lambda m: None)
    code, body = gw.chat({"messages": [{"role": "user", "content": PROMPT + "\n```tests\n" + T1 + "\n```"}]})
    assert code == 200 and body["gwaya"]["verdict"] == "AUDITED" and body["gwaya"]["judge"]["mode"] == "differential"
    assert "never 'correct'" in body["gwaya"]["caveat"] and "never 'correct'" in body["choices"][0]["message"]["content"]


# ------------------------------------------------------------------ router
def test_registry_has_eleven_specialists():
    assert len(JEPA_X_SPECIALIST_REGISTRY) == 11


def test_safe_route_stays_inside_registry_and_falls_back():
    some = next(iter(JEPA_X_SPECIALIST_REGISTRY))
    r = A.safe_route(FixedRouter(some), "p")
    assert r["adapter_id"] == some and r["specialist"] and r["served"] is False and r["domain"]
    for bad in ("not_in_registry", "", None, "quantum_p0 "):
        r = A.safe_route(FixedRouter(bad), "p")
        assert r["adapter_id"] == OOD_FALLBACK_ADAPTER_ID and r["specialist"] is False  # negative control
    assert A.safe_route(FixedRouter(OOD_FALLBACK_ADAPTER_ID), "p")["adapter_id"] == OOD_FALLBACK_ADAPTER_ID

    class Broken:
        def decide(self, prompt):
            raise ValueError("x")

    assert A.safe_route(Broken(), "p")["adapter_id"] == OOD_FALLBACK_ADAPTER_ID


@needs_sandbox
def test_router_on_never_changes_generation_or_verdict(fake):
    f1, f2 = fake("ref"), fake("ref")
    base = assistant(f1).solve(PROMPT, [T1])
    rt = FixedRouter(next(iter(JEPA_X_SPECIALIST_REGISTRY)))
    routed = assistant(f2, router=rt).solve(PROMPT, [T1])
    assert rt.calls == 1 and routed.route["adapter_id"] in JEPA_X_SPECIALIST_REGISTRY
    assert (routed.verdict, routed.code, routed.tier, routed.candidates) == (base.verdict, base.code, base.tier, base.candidates)
    assert [c["model"] for c in f2.calls] == [c["model"] for c in f1.calls]  # same base models only: no adapter tag is ever requested


@needs_sandbox
def test_router_outside_registry_or_erroring_falls_back_to_plain_ladder(fake):
    r = assistant(fake("ref"), router=FixedRouter("evil_adapter")).solve(PROMPT, [T1])
    assert r.route["adapter_id"] == OOD_FALLBACK_ADAPTER_ID and r.verdict == G.VERIFIED


@needs_sandbox
def test_real_router_routes_inside_registry(fake):
    router = A.Router()
    r = assistant(fake("ref"), router=router).solve(PROMPT, [T1])
    aid = r.route["adapter_id"]
    assert aid in JEPA_X_SPECIALIST_REGISTRY or aid == OOD_FALLBACK_ADAPTER_ID
    assert r.verdict == G.VERIFIED


@needs_sandbox
def test_judge_and_router_together_is_arm_t(fake):
    r = assistant(fake("cheat"), judge="differential", router=FixedRouter(OOD_FALLBACK_ADAPTER_ID)).solve(PROMPT, [T1])
    assert r.verdict == G.AUDITED and r.route is not None and r.judge is not None


def test_router_construction_failure_refuses_to_start(monkeypatch):
    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(A, "Router", boom)
    args = G.build_parser().parse_args(["serve", "--router", "jx-h4"])
    with pytest.raises(G.GwayaLiteError):
        G.build_arms(args)


def test_nonlocal_ollama_still_refused_with_arms_on():
    with pytest.raises(Exception):
        oll.Client("http://example.com:11434")


def test_harness_shares_the_code():
    import x4_gwaya_e2e_eval as X

    assert X.Router is A.Router and X.run_judge_a is A.run_judge_a and X.registry_domain is A.registry_domain
