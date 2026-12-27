# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""The context window of a producer: reported by the agent, checked and returned by the gateway.

Ollama's OpenAI endpoint ignores ``options.num_ctx``. Before this, a request for 8,192 tokens was served with 4,096 and nobody was told
(docs/DOGFOOD_PARITY_RESULTS_2026-12-27.md, defect 1).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from hivemind.router import hivemind_producer_agent as agent
from hivemind.router.gateway import MAX_CONTEXT_TOKENS, requested_context
from tests.test_router_gateway import COST, World, _build_world

LOCAL = "http://127.0.0.1:11434"
ARGS = ["--gateway", "https://gateway.example", "--endpoint", "https://gpu.example.com", "--model", "m=q", "--cost-per-1k", "0.4", "--capacity-1k", "5",
        "--gpu-vram-mib", "15360", "--skip-preflight", "--once"]


@pytest.fixture()
def world() -> World:
    return _build_world()


def _report(world: World, key: str, host: str, **fields: Any) -> httpx.Response:
    return world.app_client.post("/v1/hivemind/producer/heartbeat", headers={"Authorization": f"Bearer {key}"}, json={
        "endpoint_url": f"https://{host}", "models": [{"id": "qwen", "local_name": "q", **fields}], "cost_per_1k": COST, "capacity_1k": 100.0})


def _producer(world: World, host: str, **fields: Any) -> tuple[str, Any]:
    account, key, fake = world.producer(host, {"qwen": "q"})
    assert _report(world, key, host, **fields).status_code == 200
    return account, fake


# ---------------------------------------------------------------------------------------------- gateway
@pytest.mark.parametrize("stream", [False, True])
def test_the_answer_says_which_context_was_used(world: World, stream: bool) -> None:
    _producer(world, "a.test", context_tokens=4096)
    _, key = world.consumer()
    reply = world.chat(key, stream=stream)
    assert reply.status_code == 200
    blocks = [json.loads(line[6:]) for line in reply.text.splitlines() if line.startswith("data: {")] if stream else [reply.json()]
    assert [b["hivemind"]["context_tokens"] for b in blocks if "hivemind" in b] == [4096]


def test_an_unknown_context_is_served_and_not_invented(world: World) -> None:
    world.producer("a.test", {"qwen": "q"})
    _, key = world.consumer()
    reply = world.chat(key, options={"num_ctx": 8192})
    assert reply.status_code == 200 and "context_tokens" not in reply.json()["hivemind"]


@pytest.mark.parametrize("ask", [{"options": {"num_ctx": 8192}}, {"num_ctx": 8192}])
def test_a_request_no_producer_can_fit_is_refused_before_any_charge(world: World, ask: dict[str, Any]) -> None:
    _, small = _producer(world, "a.test", context_tokens=4096)
    account, key = world.consumer()
    before = world.store.balance(account)
    reply = world.chat(key, **ask)
    assert reply.status_code == 400 and reply.json()["error"]["code"] == "context_not_available"
    assert "8192" in reply.json()["error"]["message"] and "4096" in reply.json()["error"]["message"]
    assert small.calls == [] and world.store.balance(account) == before
    assert world.chat(key).status_code == 200  # the same producer still serves a request that asks for nothing


@pytest.mark.parametrize("size, served", [(8191, False), (8192, True), (32768, True)])
def test_the_limit_is_inclusive(world: World, size: int, served: bool) -> None:
    _producer(world, "a.test", context_tokens=size)
    _, key = world.consumer()
    assert (world.chat(key, options={"num_ctx": 8192}).status_code == 200) is served


def test_only_producers_with_enough_context_are_called(world: World) -> None:
    _, small = _producer(world, "small.test", context_tokens=4096)
    large_id, large = _producer(world, "large.test", context_tokens=8192)
    _, key = world.consumer()
    for _ in range(6):
        reply = world.chat(key, options={"num_ctx": 8192})
        assert reply.status_code == 200 and reply.json()["hivemind"]["producer_id"] == large_id and reply.json()["hivemind"]["context_tokens"] == 8192
    assert small.calls == [] and len(large.calls) == 6


def test_a_reported_context_is_tried_before_an_unknown_one(world: World) -> None:
    _, unknown = _producer(world, "unknown.test", loaded=True)
    _, known = _producer(world, "known.test", loaded=True, context_tokens=8192)
    _, key = world.consumer()
    for _ in range(4):
        assert world.chat(key, options={"num_ctx": 8192}).status_code == 200
    assert unknown.calls == [] and len(known.calls) == 4
    known.explode = True
    assert world.chat(key, options={"num_ctx": 8192}).status_code == 200 and len(unknown.calls) == 1  # still a fallback


def test_one_account_with_two_servers_uses_the_large_one(world: World) -> None:
    _, key, small = world.producer("small.test", {"qwen": "q"})
    large = world.producers["large.test"] = type(small)()
    assert _report(world, key, "small.test", context_tokens=4096).status_code == 200
    assert _report(world, key, "large.test", context_tokens=8192).status_code == 200
    _, consumer = world.consumer()
    for _ in range(4):
        assert world.chat(consumer, options={"num_ctx": 8192}).json()["hivemind"]["context_tokens"] == 8192
    assert small.calls == [] and len(large.calls) == 4


def test_a_heartbeat_without_the_field_clears_it(world: World) -> None:
    _, key, _ = world.producer("a.test", {"qwen": "q"})
    assert _report(world, key, "a.test", context_tokens=4096).status_code == 200
    assert _report(world, key, "a.test").status_code == 200
    _, consumer = world.consumer()
    assert world.chat(consumer, options={"num_ctx": 8192}).status_code == 200


@pytest.mark.parametrize("bad", [0, -1, True, "8192", 1.5, MAX_CONTEXT_TOKENS + 1])
def test_a_senseless_context_is_refused(world: World, bad: object) -> None:
    _, key, _ = world.producer("a.test", {"qwen": "q"})
    assert _report(world, key, "a.test", context_tokens=bad).status_code == 400


@pytest.mark.parametrize("body, expected", [
    ({}, None), ({"options": {"num_ctx": 8192}}, 8192), ({"num_ctx": 2048}, 2048), ({"options": {"num_ctx": 8192}, "num_ctx": 2048}, 8192),
    ({"options": {"num_ctx": True}}, None), ({"options": {"num_ctx": "8192"}}, None), ({"options": {"num_ctx": 0}}, None), ({"options": [1]}, None)])
def test_requested_context(body: dict[str, Any], expected: int | None) -> None:
    assert requested_context(body) == expected


# ---------------------------------------------------------------------------------------------- agent
def _ps(models: list[dict[str, Any]], seen: list[str] | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request.url.path)
        return httpx.Response(200, json={"models": models})
    return httpx.MockTransport(handler)


def test_the_probe_reads_the_context_of_loaded_models() -> None:
    listed = [{"name": "q", "size_vram": 1048576, "context_length": 8192}, {"name": "old", "size_vram": 0}, {"name": "bad", "context_length": True},
              {"name": "zero", "context_length": 0}]
    assert agent.probe_local_models(LOCAL, transport=_ps(listed)) == ({"q": 1, "old": 0, "bad": 0, "zero": 0}, {"q": 8192})


@pytest.mark.parametrize("contexts, declared, expected", [
    ({"q": 8192}, None, 8192), ({"q:latest": 8192}, None, 8192), ({"q": 8192}, 4096, 8192), ({}, 4096, 4096), (None, 4096, 4096), ({}, None, None), (None, None, None)])
def test_apply_context(contexts: dict[str, int] | None, declared: int | None, expected: int | None) -> None:
    payload = {"models": [{"id": "m", "local_name": "q"}]}
    assert agent.apply_context(payload, contexts, declared=declared)["models"][0].get("context_tokens") == expected


@pytest.mark.parametrize("payload, contexts, declared, error", [
    ([], None, None, TypeError), ({"models": []}, 3, None, TypeError), ({"models": []}, None, 0, ValueError), ({"models": []}, None, True, ValueError)])
def test_apply_context_checks_its_inputs(payload: Any, contexts: Any, declared: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        agent.apply_context(payload, contexts, declared=declared)


def _run(monkeypatch: pytest.MonkeyPatch, answers: list[httpx.Response], models: list[dict[str, Any]], extra: list[str] | None = None) -> tuple[int, list[dict[str, Any]], list[str]]:
    monkeypatch.setenv(agent.API_KEY_ENV, "hm-test")
    sent: list[dict[str, Any]] = []
    probed: list[str] = []

    def gateway(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return answers[len(sent) - 1]
    code = agent.main([*ARGS, *(extra or [])], transport=httpx.MockTransport(gateway), residency_transport=_ps(models, probed))
    return code, sent, probed


def test_the_heartbeat_carries_the_observed_context_from_one_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    code, sent, probed = _run(monkeypatch, [httpx.Response(200, json={"status": "live"})], [{"name": "q", "size_vram": 1048576, "context_length": 4096}])
    assert code == 0 and probed == ["/api/ps"]
    assert sent[0]["models"] == [{"id": "m", "local_name": "q", "loaded": True, "vram_mib": 1, "context_tokens": 4096}]


def test_a_declared_context_works_without_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    code, sent, probed = _run(monkeypatch, [httpx.Response(200, json={"status": "live"})], [], ["--no-residency", "--context-tokens", "16384"])
    assert code == 0 and probed == [] and sent[0]["models"] == [{"id": "m", "local_name": "q", "context_tokens": 16384}]


@pytest.mark.parametrize("refusal", [400, 422])
def test_an_older_gateway_gets_the_heartbeat_without_the_field(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], refusal: int) -> None:
    loaded = [{"name": "q", "size_vram": 1048576, "context_length": 4096}]
    code, sent, _ = _run(monkeypatch, [httpx.Response(refusal, json={}), httpx.Response(200, json={"status": "live"})], loaded)
    assert code == 0 and "context_tokens" in sent[0]["models"][0]
    assert sent[1]["models"] == [{"id": "m", "local_name": "q", "loaded": True, "vram_mib": 1}]
    assert "does not accept context_tokens" in capsys.readouterr().err


@pytest.mark.parametrize("answers, models", [
    ([httpx.Response(400, json={}), httpx.Response(400, json={})], [{"name": "q", "context_length": 4096}]),  # refused for another reason
    ([httpx.Response(400, json={})], []),  # nothing to remove: no second try
    ([httpx.Response(500, json={})], [{"name": "q", "context_length": 4096}])])
def test_other_refusals_are_still_failures(monkeypatch: pytest.MonkeyPatch, answers: list[httpx.Response], models: list[dict[str, Any]]) -> None:
    code, sent, _ = _run(monkeypatch, answers, models)
    assert code == 1 and len(sent) == len(answers)


def test_a_context_that_is_not_positive_stops_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        _run(monkeypatch, [], [], ["--context-tokens", "0"])


def test_the_gateway_really_refuses_an_unknown_field_with_400(world: World) -> None:
    """The status the agent's fallback relies on: an older gateway sees ``context_tokens`` exactly as this one sees ``future_field``."""
    _, key, _ = world.producer("a.test", {"qwen": "q"})
    assert _report(world, key, "a.test", future_field=1).status_code == 400
