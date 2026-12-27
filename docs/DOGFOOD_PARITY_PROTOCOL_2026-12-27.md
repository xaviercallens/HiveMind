# Dogfood parity: protocol (frozen before the first GPU request, 27 December 2026)

Status: **frozen**. Later changes go under "Amendments" at the end; the text above that heading is not edited.

## Question

Our own coding loop calls a local Ollama directly (`POST /api/chat`). If the same requests go through HiveMind's own stack
(gateway, producer shield, Ollama), what changes: the parameters, the answers, the token counts, the charge, the behaviour on failure?

Everything runs on one machine, on loopback, with a temporary database: the gateway app, `scripts/hivemind_producer_shield.py` and
`scripts/hivemind_producer_agent.py`, each in its own process, started by `scripts/hivemind_dogfood_parity.py`. No live service is used or changed.

Two differences from the public deployment are known and accepted: `allow_private_producers=True` (loopback endpoints; the deployment wants
https and public addresses) and `warmup_unloaded=False` (this test must never load a model by itself).

## Part 1 and part 3: CPU only, stub model server

Part 1 sends every spelling of every setting of the loop and records the request after the gateway and after the shield.
Part 3 kills the shield (SIGKILL) before, during a blocking and during a streaming request, restarts it, sends six requests at once to a
shield that admits two, lets a generation outlast the gateway's time limit (3 s injected, and the product's own default), expires the heartbeat,
reports the model as not loaded, and lets two producers advertise one public name with two different local models.
After every case the ledger must satisfy: sum of all entries = minted amount, no active hold, hash chain valid.

Part 1 and a first run of part 3 were done while the tool was being written, before this file. They have no pass threshold; they are descriptions.

## Part 2: Tesla T4, `qwen3.5:9b`, Ollama 0.34.1

### Prompts

Ten prompts of loop 1, set `main` only (no anchor task is read), candidate 0, rebuilt from the stored prompt files; each rebuilt prompt must have
the `prompt_sha256` stored in its draw. Rule: the two draws with the most stored prompt + completion tokens (one per task), and the first eight
other tasks (first attempt) in the order of `sha256("dogfood-parity-20261227:" + task id)`.

| run order | task | attempt | stored prompt tokens | stored completion tokens | seed |
|---|---|---|---|---|---|
| 1 | LM-M07 | 1 | 1141 | 417 | 20261224 |
| 2 | ONC-I02 | 1 | 2574 | 623 | 20261224 |
| 3 | LM-M10 | 1 | 892 | 280 | 20261224 |
| 4 | HM-M18 | 1 | 1516 | 774 | 20261224 |
| 5 | ONC-M09 | 1 | 1505 | 400 | 20261224 |
| 6 | RS-M07 | 1 | 1014 | 203 | 20261224 |
| 7 | ONC-T12 | 1 | 2212 | 815 | 20261224 |
| 8 | HM-M04 | 1 | 772 | 141 | 20261224 |
| 9 | LM-T08 | 2 | 2374 | 2048 (cut) | 20261324 |
| 10 | LM-M04 | 2 | 3189 | 1068 | 20261324 |

SHA-256 of the public selection file (ids, settings, hashes): `47a38da0fb72e3f7918bf64df61e70368258a6727368f33cfa63ae737c95bee5`.

No main prompt of loop 1 is longer than 3,193 tokens, so these prompts cannot show a cut prompt. One **synthetic** prompt of about 6,000 tokens
(a code word in the first line, filler, then the question) is added for that and is reported separately.

### Settings and arms, in this order

The loop's settings: temperature 0.2, `num_ctx` 8192, `num_predict` 2048, `think` false, `keep_alive` 10m, the draw's own seed.

| step | route | what it isolates |
|---|---|---|
| probes | Ollama `/v1/chat/completions`, no HiveMind | are `think`, `reasoning_effort: "none"` and `options.num_ctx` honoured there? |
| A1, A2 | native `/api/chat`, ten prompts, twice | the control: is the model repeatable at all? |
| B | Ollama `/v1` directly, with the body a gateway that drops nothing would send | A against B = the effect of Ollama's OpenAI endpoint |
| C_fix | gateway and shield, from the branch that forwards `reasoning_effort: "none"` | B against C_fix = the effect of HiveMind |
| C_main | gateway and shield as on `main`, first three prompts | what a user gets today |
| long | the synthetic prompt, native and through HiveMind | silent cut |
| B_no_top_p | B without `top_p`, first three prompts | the endpoint's own default (below) |
| A_ctx4096 | native with `num_ctx` 4096, first three prompts | does the context size alone change the text? |

Read in Ollama's source before the run (`openai/openai.go` at tag v0.34.1): the request type of the OpenAI endpoint has no `options`, `think` or
`keep_alive` field; `reasoning_effort: "none"` means `think: false`; and when `top_p` is absent the endpoint sets **1.0**, while the native
endpoint uses the model file's value (0.95 for this model). The loop never sends `top_p`. Arms B and C therefore send `top_p` 0.95.

Before every arm the model is unloaded and loaded again with the loop's own warm-up request, sent over the arm's own route, and the prompts are
sent one at a time in the same order, so that the prompt cache is in the same state.

### Decision rules

1. **Control.** A prompt whose texts in A1 and A2 differ supports no claim about a route and is left out of every comparison of texts. If fewer
   than 8 of 10 agree, no claim about text equality is made at all.
2. **HiveMind changes answers** if B and C_fix differ on any stable prompt. **Ollama's endpoint changes answers** if A1 and B differ on any stable
   prompt; A_ctx4096 and B_no_top_p say which setting does it, on three prompts only.
3. **Metering is right** if the gateway's prompt and completion counts equal the model server's own counts (read by the recording tap between
   shield and Ollama) for every request, and the charge equals price x count.
4. **The one-line fix** (`"none"` in the gateway's list of reasoning efforts) is proposed only if the probe with `reasoning_effort: "none"` returns no
   thinking text and the probe without it does.
5. **Latency overhead** is the client's time minus the model server's time for the same request, not a difference between arms.
6. **The loop could switch today** only if C_main equals A1 on every stable prompt, the context really used is 8192, and the loop needs no function
   that the stack does not offer.

### Limits and stop rules

GPU lease holder `hivemind-dogfood`, at most 36 minutes of requests in one lease, only if no model is loaded at the start; stop at once if free
memory falls below 4,300 MiB, if another model appears or if the time is up; unload only our own model; release the lease in a `finally`. A run that
stops early is reported as it is; arms are ordered by importance.

Published: task ids, hashes, counts, times. Not published: prompts and answers.

## Amendments

### Amendment 1 (27 December 2026, after the first GPU run, before the second)

What the first run showed: A1 = A2 on 10 of 10 prompts, C_fix = B on 10 of 10, but B differs from A1 on 10 of 10. On the three prompts tested, native
with a 4,096-token context equals B exactly. So the context size, which Ollama's OpenAI endpoint does not take from the request, is the candidate cause.

Question of the amendment: if the producer's model server has the loop's 8,192 tokens as its default context, are the answers through HiveMind equal
to the loop's own? A private Ollama process of the same binary is started on a free loopback port with `OLLAMA_CONTEXT_LENGTH=8192` and the other
settings of the service; the service itself is not changed and must hold no model meanwhile. Same prompts, same order, same rules, at most 12 minutes,
so that both runs together stay under 40 minutes.

- D_native: the loop's own requests to the private server, first three prompts (does this server answer like the service?);
- D_hivemind: gateway and shield of the fix branch, ten prompts;
- D_long: the synthetic prompt through HiveMind.

Prediction, written before the run: D_hivemind equals A1 on 10 of 10, and the code word is found. Any difference means that the context size is not
the only cause.
