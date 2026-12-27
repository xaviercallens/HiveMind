# Dogfood parity: results (27 December 2026)

We sent our own coding loop's requests through HiveMind's own stack and compared them with the direct calls the loop makes today.
Protocol, frozen before the first GPU request: [DOGFOOD_PARITY_PROTOCOL_2026-12-27.md](DOGFOOD_PARITY_PROTOCOL_2026-12-27.md).
Receipt: `artifacts/experiments/E_DOGFOOD_PARITY_2026-12-27.json`,
`receipt_sha256` `4bc0ef20ccc865496f2099af56345c5c04a46d0e82901663c701675438660c7b`.
Tool: `scripts/hivemind_dogfood_parity.py`. In this page `main` always means commit `9aae7751`, also for file and line numbers. PR #1316 was merged afterwards (27 December), so `reasoning_effort: "none"` is no longer dropped on `main`.

## In short

- **The gateway and the shield do not change answers or token counts.** With the same body, 10 of 10 answers were identical with and without them. They
  added at most 22 to 41 ms per request.
- **The route through HiveMind does change answers, in 10 of 10 cases**, because Ollama's OpenAI endpoint ignores the context size we ask for. It used 4,096
  tokens, not 8,192. Two of the ten answers were cut, and a 6,285-token test prompt was cut to 2,050 tokens, with HTTP 200 and no warning.
- **On `main`, thinking cannot be turned off through the gateway.** The setting is dropped without a word, and the consumer pays for the thinking. One-line fix:
  PR #1316.
- **With both corrected, HiveMind gives exactly the loop's answers: 10 of 10.** The 8,192-token context was the default of a private Ollama process.
- **The ledger was right in every case**, also when we killed the producer. Errors are the weak part: a busy producer, a bad request and a dead producer
  all look the same to the client (502).
- **The loop could not switch today.** Section 5 lists what is missing.

## 1. What happens to each setting

Every spelling was sent once through the real gateway and shield to a recording stub (CPU). The last column comes from requests sent to Ollama 0.34.1 without
HiveMind on the T4, or, where marked "source", from reading its code (`openai/openai.go`).

| the loop's setting | sent as | after the gateway | after the shield | honoured by Ollama's OpenAI endpoint |
|---|---|---|---|---|
| messages | `messages` | same | same | yes (same prompt token count) |
| temperature 0.2 | `temperature` | same | same | yes (source) |
| seed | `seed` | same | same | yes (same text as the direct call, at equal context size) |
| `num_predict` 2048 | `max_tokens` | same, also as `max_completion_tokens` | same | yes (source) |
| `num_predict` 2048 | `options.num_predict` only | **dropped; `max_tokens` becomes 1024** | same | the limit is then 1024 |
| `num_ctx` 8192 | `options.num_ctx` | same | same | **no: 4,096 used** |
| `num_ctx` 8192 | `num_ctx` | dropped | - | no such field (source) |
| `think` false | `think` | dropped | - | **no: it thinks** |
| `think` false | `reasoning_effort: "none"` | **dropped** (kept with PR #1316) | same | **yes** |
| `keep_alive` 10m | `keep_alive` | dropped | - | no such field (source); the server's default applies |
| model name | `hivemind/qwen35-core` | the producer's local name | same | yes |
| `top_p`, never sent by the loop | absent | absent | absent | set to 1.0 (source), where the native endpoint uses the model file's 0.95; no effect on the three prompts tested |

The client gets no notice of any dropped field.

## 2. Answers on the T4 (`qwen3.5:9b`, ten loop-1 prompts)

The control came first: two direct runs with the same seed gave the same text for 10 of 10 prompts, so a difference between routes means something.

| comparison | identical texts | reading |
|---|---|---|
| direct, run 1 and run 2 | 10 of 10 | the model is repeatable under these conditions |
| Ollama's OpenAI endpoint and HiveMind with PR #1316 | 10 of 10 | gateway and shield change nothing |
| direct and HiveMind with PR #1316 | **0 of 10** | the route changes every answer |
| direct with a 4,096-token context and Ollama's OpenAI endpoint | 3 of 3 | the context size explains it |
| direct and HiveMind as on `main` | 0 of 3 | thinking is on as well |
| direct and HiveMind with PR #1316 and an 8,192-token server | **10 of 10** | parity (amendment 1; predicted before the run) |

- **The context size changes the text even when nothing is cut.** Eight of the ten answers fit easily in 4,096 tokens and still differ, from character 38 to 276
  on. We did not establish why.
- **Two answers were cut** at exactly 4,096 tokens (LM-T08 and LM-M04, `finish_reason` `length`). Directly, both finish by themselves.
- **The long prompt lost its first line.** Direct: 6,285 prompt tokens, code word found. Through HiveMind: 2,050 prompt tokens, code word not found, HTTP 200, charged.
  With the 8,192-token server: 6,285 tokens, found. No real loop-1 prompt is this long (the longest main prompt has 3,193 tokens); this prompt is synthetic.
- **Thinking on `main`**, three prompts: 2,616 completion tokens where 1,144 were needed, 104 s where 50 s were needed, 3.57 HMT where 2.84 were due.
- **Token counts.** The gateway's counts equal Ollama's own in 24 of 25 requests, and every charge is price x count. The exception is a four-byte answer: Ollama
  counted 5 tokens, the gateway billed 4, because it never bills more tokens than bytes.
- **Time added by gateway and shield:** at most 22 to 41 ms, median 28 ms, on requests of 3 to 69 s, all on one machine. This is the client's time minus the
  model server's time, so it includes our test client's own set-up, about 7 ms (measured separately).
- **The stored loop-1 answers were not reproduced:** 0 of 10, with the same prompts, seeds and settings and the same prompt token counts. A seed therefore repeats an
  answer only under equal conditions. We controlled those between our runs (model freshly loaded, same order of prompts) and did not search for the cause.

## 3. When things break (CPU, stub model server, real processes)

After every case, all entries of the ledger add up to the minted amount, no hold is left and the hash chain is valid.

| what we did | the client sees | charged |
|---|---|---|
| kill the producer before a request | 502 `upstream_failure`, at once | nothing |
| kill it during a blocking request | 502 `upstream_failure`, as soon as the connection breaks | nothing |
| kill it during a stream | the pieces so far, an error event, then `[DONE]` | **the prompt and the part received** (estimated) |
| start it again | the next request works | normal |
| leave it dead while its agent runs | the model stays in the list and requests keep failing | nothing |
| six requests at once, shield admits two | two answers, four times **502** within 0.1 s, no `Retry-After` | the two answers |
| an answer that takes 135 s | **504 after 120 s**; the model server works on to the end, its slot stays taken, and the retry gets 502 | nothing |
| the model server answers 400 | 502 `upstream_failure` | nothing |
| a 1.2 MB request | 502 `upstream_failure` (the shield's 413 is hidden) | nothing |
| no heartbeat for 130 s (gateway clock moved forward) | **404** `model_not_found` | nothing |
| the model is not loaded | 503 `model_loading`, `Retry-After: 60` | nothing |
| two producers, one public name, two local models | answers alternate between the two; only `hivemind.local_model` tells | normal |

## 4. Defects, by consequence

1. **The context size is lost and nobody is told.** The gateway forwards `options` (`gateway.py:404`) although Ollama's OpenAI endpoint ignores it, and the producer
   agent reads `/api/ps` but does not report the context length it contains (`hivemind_producer_agent.py:71`). So the gateway cannot refuse a request that
   does not fit. The guide mentions the 4,096-token default in one line (`docs/HIVEMIND_OPENROUTER.md:431`), but its sample client configuration declares
   8,192 (`:108`). It needs a design decision: producers report their context, the gateway checks it.
2. **`reasoning_effort: "none"` is dropped** (`gateway.py:410` and `1785`). Fixed in PR #1316.
3. **One public name can mean two models.** The catalogue maps `qwen35-core` to `qwen3:8b` (`catalog.py:83`), while the self-dogfooding page mounts `qwen3.5:9b` under the
   same name. The answer carries the producer's own label, and no digest.
4. **Time limits do not fit together.** The gateway gives up after 120 s (`gateway.py:251`), the shield after 300 s (`hivemind_producer_shield.py:43`), and the shield does not
   stop the model server when the gateway has gone (`:220`). The card keeps working on an answer nobody will read. One of the 468 main requests of loop 1 took longer than 120 s.
5. **Busy, wrong request and dead producer are all 502** (`gateway.py:1939` and `1908`). A client cannot tell "try again in a moment" from "do not send this again".
6. **A dead producer stays advertised.** The agent checks its own endpoint only at the start (`hivemind_producer_agent.py:402`); after that a heartbeat says "live" even if
   the shield is gone.
7. **A broken stream is charged** (`gateway.py:2077`), a broken blocking answer is not. This may be intended, since the producer did work, but the guide does not say it.
8. **`options.num_predict` silently becomes 1,024** (`gateway.py:1796`, `1788`, `257`). 62 of the 468 main answers of loop 1 were longer than that.
9. **An expired heartbeat gives 404** (`gateway.py:1627`), which clients read as permanent.
10. **Very short answers are billed one token short** (`gateway.py:377`).

## 5. Could the loop use HiveMind today?

No. With the two corrections the answers are the same, so the way is short, but these are missing:

1. **A producer whose default context is 8,192 tokens.** For Ollama this is `OLLAMA_CONTEXT_LENGTH=8192` (tested) or a model file with `num_ctx` (not tested). It applies to every
   model of that server and uses more memory. Better, in addition: defect 1.
2. **PR #1316** (merged on 27 December).
3. **A small client in the loop.** The loop speaks Ollama's native format, refuses an answer whose model name differs from the one asked (HiveMind returns the public name), and
   removes `OPENAI_*` variables from its environment.
4. **Proof of the model.** The loop freezes the model's digest; HiveMind has none to give.
5. **Loading state and unloading.** The loop reads `/api/ps` and `/api/tags` and unloads the model when it ends, so that the card is free. Gateway and shield answer 404 to all of
   these. This has to become a task of the producer's side.
6. **More than 120 s for a blocking request**, or streaming, and an error that says "busy, wait".

For a first trial, a loopback gateway with a fixed producer is enough. The public gateway was not tested here.

## 6. The proof merged in PR #1307

It uses the real gateway, ledger and OpenTrainer endpoints, but the producer is a stub with fixed sentences and token counts, without shield, agent or Ollama. That is why it could not
see defects 1, 2, 4, 5 and 6. Its 7,345 MiB of free memory is a sum, not a measurement. PR #1317 adds this to its page. We reused none of its
code: `scripts/router_live_e2e.py`, already in the repository, was closer to what we needed.

## 7. What this does not show

- Nothing about the quality of the answers: identical or different, not better or worse.
- Not measured: the public gateway, https and tunnels, streaming and parallel requests on the GPU, model servers other than Ollama.
- One model, one card, ten prompts at temperature 0.2. The causes were isolated on three prompts, and parity was then confirmed on ten.
- Section 3 is a CPU test with a stub, not a GPU test.

GPU use: 32.0 minutes in two leases (24.6 and 7.4), at least 8,445 MiB free at all times (floor 4,300). The card was left as it was found.

## 8. Run it again

```bash
uv run python scripts/hivemind_dogfood_parity.py params --out params.json      # CPU, seconds
uv run python scripts/hivemind_dogfood_parity.py failures --out failures.json  # CPU, about 2.5 minutes
uv run pytest tests/test_dogfood_parity.py
```

`--code-root` points both commands at another checkout, for example a branch with a fix. The GPU part needs the stored prompts, which are not published.
