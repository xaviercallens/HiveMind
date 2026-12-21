# GWAYA-Lite gateway: opt-in arms S and T

`scripts/gwaya_lite.py ask|serve` runs arm **R** by default (ladder 1.5b -> 3b -> 7b, E16 loop, verdict from the visible test). Two opt-in flags make the gateway able to serve the other arms the end-to-end harness (`scripts/x4_gwaya_e2e_eval.py`) evaluates. Both are **off by default**; without them the output is unchanged.

| Flag | Arm | Behaviour |
|---|---|---|
| `--judge differential` | S = R + judge A | After a candidate is VERIFIED against your test(s), up to 3 more samples (indices 200-202, T = 0.7) are drawn from the same tier; the first that passes your first test is the second candidate and `gwaya_property_layer.differential_check` compares both on generated inputs. Confirmed -> VERIFIED. Not confirmed (disagreement, no second candidate, unsupported assert) -> **AUDITED** (abstain, code still shown). Any error in the judge -> **UNVERIFIED**. The judge never upgrades anything and does not run without tests. |
| `--router jx-h4` | T = S + router | The JX-H4 CPU routing head names a specialist from the 11-entry `JEPA_X_SPECIALIST_REGISTRY`, or the plain-ladder fallback when unsure, when the name is outside the registry, or on any router error. The route is reported in `gwaya.route` (and `--json`), as information only: with no adapter served, generation and verdict are exactly those of the plain ladder (as in the harness, T = S by construction). The router never generates. If the head cannot be built, `serve`/`ask` refuse to start. |

Shared with the harness (`scripts/gwaya_arms.py`): `run_judge_a` (second-candidate rule + differential check), `Router`, `registry_domain`, `safe_route`. The harness imports them; its behaviour and `gwaya_property_layer.py` (sha256 `a92145...`) are unchanged.

Unchanged: loopback-only binding and the refusal of non-local Ollama URLs (no frontier URL), and the caveat: **VERIFIED means "audit clean and your tests passed in the sandbox" (with judge A: and a second sample agreed on generated inputs); it is not "correct"** (E16: 5-7 % of VERIFIED failed hidden tests; GW-H1/H2 per-tier confirmation was NOT MET).

## Not done here: adapter serving
The gateway still cannot serve LoRA adapters. A separate step would need: (1) a change to `TIER_MODELS` in `gwaya_lite.py` (today a fixed tier -> base Ollama tag map; the harness uses `RemapClient` + `promoted` entries `{tier, ollama_tag, receipt_sha256}` from `load_promoted`) so a route to a *promoted* adapter maps to its Ollama tag, with the ladder starting at the adapter's base tier and the plain ladder as fallback; (2) VRAM residency/planning numbers for each adapter tag (`FALLBACK_MIB`, `Residency`) under the 4,300 MiB free-VRAM floor; (3) a generation benchmark (arm U of the pre-registration) showing the adapter beats the plain ladder at equal or lower false-VERIFIED before any adapter is enabled. Until then T is information only.
