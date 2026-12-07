---
name: jepa-leanlm-prover
description: >-
  Use this skill whenever proving Lean 4 theorems, closing sorry obligations,
  scoring epistemic traps, or searching for existing lemmas across public
  scientific repositories (DualScaleSimulator, K3-DarkMatter,
  MechanicaFluidorum, and open mathematical frontier corpora) using JEPA-LeanLM
  v2 (`jepa-leanlm:v2` Run 6E DeepWave-12 1.54B Q8_0 + `jepa-leanlm-v2-infonce:latest`
  Run 6F 1536-dim CPU embedder on 127.0.0.1:8096 + `/v2/jepa/*` on 127.0.0.1:8094)
  or v1 Option B (`jepa-leanlm:latest` DeepSeek-Prover-V2-7B on 127.0.0.1:11434
  with Stage-14 J_pairs and J_stp Tri-Axial Epistemic Trap Gate). Compatible
  with both Claude Code and Google Antigravity sessions.
---

# JEPA-LeanLM v2 & Option B Prover Skill (`jepa-leanlm-prover`)

This skill equips **Claude Code** and **Google Antigravity (`agy`)** sessions with **JEPA-LeanLM v2** (Monograph v5.0.0, Zenodo DOI [`10.5281/zenodo.24710551`](https://doi.org/10.5281/zenodo.24710551)) alongside backward-compatible **v1 Option B** (`jepa-leanlm:latest`).

---

## 1. Available Models & Live Loopback Services

| Service / Model Tag | Backbone & Training | Endpoint / Runtime | VRAM Policy | Primary Use |
| :--- | :--- | :--- | :--- | :--- |
| **`jepa-leanlm:v2`** (`jepa-leanlm-v2:latest`) | `Qwen2.5-Coder-1.5B-Instruct` + 6L `r=32` $P_0$ Run 6E DeepWave 12 (`12,000` steps, `6` domains, `Q8_0`) | Ollama `127.0.0.1:11434` & FastAPI `127.0.0.1:8094/v2/jepa/prove` | `~1.7 GiB` (`keep_alive: 2m`) | Fast multi-domain Lean 4 tactic & scientific synthesis (`prover_tier: "v2"`) |
| **`jepa-leanlm-v2-infonce:latest`** | `Qwen2.5-Coder-1.5B-Instruct` + 6L `r=32` Run 6F symmetric InfoNCE+$P_0$ (`2,400` steps, `Q8_0`) | CPU Embed Daemon `127.0.0.1:8096/v1/embeddings` & Ollama `:11434` | **`0 MiB` GPU VRAM** (`-ngl 0`) | `1536`-dim mean-pooled premise retrieval (`71.0%` held-out pure-latent R@5) & latent trap energy scoring (`0.9308` held-out swapped-trap AUROC; `0.8781` 40-trap Lean 4 AUROC) |
| **`jepa-leanlm:latest`** (v1 Option B) | `DeepSeek-Prover-V2-7B-GGUF:Q8_0` + Stage-14 `J_pairs` + `J_stp` | Ollama `127.0.0.1:11434` & `127.0.0.1:8094/v1/jepa/prove` (or `/v2/jepa/prove` with `prover_tier: "7b"`) | `num_gpu: 26`, `num_ctx: 2048` (`>= 5,500 MiB` free) | Deep 7B Lean 4 tactic synthesis for harder goals |
| **Dual v1 + v2 Neuro-Symbolic Daemon** | `hivemind-jepa-leanlm.service` (`1,582` zero-`sorry` theorems + pre-computed `1536`-dim Disk-2 bank) | `http://127.0.0.1:8094` (`/v2/health`, `/v2/jepa/*`, `/v1/jepa/*`, `/v1/chat/completions`) | **`0 MiB` steady-state** | Sub-second retrieval, proof synthesis, and Tri-Axial + Run 6F latent trap verification |

### Critical Rules
1. **Raw Tactic Completion (`raw=True`)**: When calling Ollama `/api/generate` directly (`jepa-leanlm:v2` or `jepa-leanlm:latest`), pass `"raw": true`, a prompt ending at ````lean4\nimport Mathlib\n\n<theorem_signature> := by\n  ````, and `"stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]`.
2. **Tesla T4 VRAM Headroom Guard (`>= 4,300 MiB` Free VRAM)**:
   - `:8096` (`hivemind-jepa-leanlm-v2-embed.service`) runs strictly CPU-only (`CUDA_VISIBLE_DEVICES=` and `-ngl 0`, **`0 MiB` GPU VRAM**).
   - Always pass `"keep_alive": "2m"` on Ollama calls; for `jepa-leanlm:latest` (7B) also pass `"num_gpu": 26, "num_ctx": 2048`.
3. **Tri-Axial Epistemic + Run 6F Latent Trap Gate**:
   - Deterministic `J_stp` blocks `sorry`, `admit`, `sorryAx`, `native_decide`, `unsafe`, `implemented_by`, `partial def`, custom `axiom`, Type-I Semantic Drift, and Type-II Physical Vacuity.
   - `/v2/jepa/score_trap` additionally computes the Run 6F `1536`-dim latent prediction energy `||f_phi(z_ctx) - z_tgt||_2^2` against the calibrated threshold (`0.82667` on the `1,582`-theorem bank; valid mean `0.541` vs swapped-proof trap mean `1.245`).

---

## 2. Indexed Public Scientific Research Domains (`domain_filter`)

| `domain_filter` | Repository | Primary Topics |
| :--- | :--- | :--- |
| `hivemind_spec_lean4` | `HiveMind/lean4/HiveMindSpec.lean` | HiveMind consensus, routing, and epistemic governance specs |
| `user_string_vacua_dualscale` | `SocrateAI-Scientific-DualScaleSimulator` | $K3 \times T^2$ Tadpole (`flux + n = 24`), T-Duality, Mathieu $M_{24}$ Moonshine, Toric Fano `VacuaFilter` |
| `user_k3_darkmatter_swampland` | `SocrateAI-Scientific-Agora-K3-DarkMatter` | $K3$ Fuzzy Dark Matter, Swampland LVS $2\times 2$ Sylvester Hessian (`sylvester_criterion_2x2`), Bimodal Hamiltonian stability |
| `user_navierstokes_mechanica` | `SocrateAI-Scientific-MechanicaFluidorum` | Katz–Pavlović dyadic shell flux (`DyadicShells.lean`), Leray projection (`FourierStateZ3.lean`), Sobolev activation cones |
| `anthropics_alpoge_rh` | `anthropics-alpoge-riemann-hypothesis` | Modular Riemann Hypothesis & Dirichlet $L$-functions (`New/Main.lean`) |
| `anthropics_flt` | `anthropics-flt` | Fermat's Last Theorem Frey curve & Mazur torsion reductions |
| `openai_navierstokes` / `openai_euler` | `openai-navierstokes` | 3D Navier-Stokes & Euler vorticity blowup criteria |

---

## 3. Step-by-Step Execution Runbook (Claude Code & Antigravity)

### Workflow 1 (Recommended) — JEPA-LeanLM v2 Persistent Daemon (`127.0.0.1:8094`)
1. Check v2 health, bank alignment, and `RankMe` (`153.35`):
   ```bash
   curl -s http://127.0.0.1:8094/v2/health
   ```
2. Retrieve Top-K premises via Run 6F `1536`-dim mean-pooled latent + lexical hybrid (`0 MiB` VRAM):
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v2/jepa/retrieve \
     -H "Content-Type: application/json" \
     -d '{"query": "theorem tadpole_conservation (flux n : ℕ) (h : flux + n = 24)", "domain_filter": "user_string_vacua_dualscale", "top_k": 5}'
   ```
3. Synthesize & audit a proof with v2 (`prover_tier`: `"v2"` for fast 1.54B Wave 12, `"v2-infonce"` for 1.54B Run 6F, or `"7b"` for DeepSeek-Prover-V2-7B):
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v2/jepa/prove \
     -H "Content-Type: application/json" \
     -d '{
       "target_signature": "theorem sylvester_trace_positive (a b c : ℝ) (h : sylvester_criterion_2x2 a b c) : a + c > 0",
       "domain_filter": "user_k3_darkmatter_swampland",
       "use_ollama": true,
       "prover_tier": "v2"
     }'
   ```
4. Score a candidate proof for both Tri-Axial safety and Run 6F latent epistemic traps:
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v2/jepa/score_trap \
     -H "Content-Type: application/json" \
     -d '{
       "target_signature": "theorem dyadic_shell_flux_telescope (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2",
       "candidate_proof": ":= by ring"
     }'
   ```
5. OpenAI-compatible `/v1/chat/completions` (selects v2 via `"model": "jepa-leanlm:v2"` or `"options": {"version": "v2"}`):
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "jepa-leanlm:v2",
       "messages": [{"role": "user", "content": "theorem dyadic_shell_flux_telescope_two (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2"}],
       "options": {"use_ollama": true, "prover_tier": "v2", "top_k": 3}
     }'
   ```

### Workflow 2 — Direct Local Ollama Call (`127.0.0.1:11434`)
- **v2 1.54B Q8_0 (`jepa-leanlm:v2`, fast ~1.7 GiB VRAM, or `num_gpu: 0` on CPU)**:
  ```bash
  curl -s http://127.0.0.1:11434/api/generate -d '{
    "model": "jepa-leanlm:v2",
    "prompt": "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n```lean4\nimport Mathlib\n\ntheorem dyadic_shell_flux_telescope_two (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2 := by\n  ",
    "raw": true,
    "stream": false,
    "keep_alive": "2m",
    "options": {
      "temperature": 0.05,
      "num_ctx": 4096,
      "num_gpu": 28,
      "num_predict": 160,
      "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]
    }
  }'
  ```
- **v1 Option B 7B Q8_0 (`jepa-leanlm:latest`)**: swap `"model": "jepa-leanlm:latest"`, `"num_ctx": 2048`, `"num_gpu": 26`, `"num_predict": 96`.

### Workflow 3 — Direct `1536`-Dim Run 6F Embeddings (`127.0.0.1:8096`, `0 MiB` VRAM)
Use this in any session for custom Lean 4 similarity search, clustering, or trap scoring without touching the GPU:
```bash
curl -s -X POST http://127.0.0.1:8096/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "jepa-leanlm-v2-infonce:latest", "input": ["theorem add_comm_nat (a b : ℕ) : a + b = b + a"]}'
```

### Workflow 4 — Remote / CPU-Only Linux Machine via GCP HiveMind OpenRouter (`--v2`)
On any machine without a local GPU, route v2 requests through GCP **HiveMind OpenRouter** (`https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app`, using `model="hivemind/jepa-leanlm"` with `options: {"version": "v2"}` or `--v2`):
1. One-time credentials:
   ```bash
   export HIVEMIND_GATEWAY="https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
   export HIVEMIND_API_KEY="hm-..."   # saved in ~/.config/hivemind/credentials.env (0600)
   ```
2. Start the zero-GPU local loopback bridge (`127.0.0.1:8094` supporting `/v2/jepa/*` and `/v1/jepa/*`):
   ```bash
   python3 scripts/hivemind_jepa_leanlm_client.py serve --host 127.0.0.1 --port 8094 &
   ```
3. Or invoke JEPA-LeanLM v2 directly via CLI:
   ```bash
   # v2 Run 6F 1536-dim premise retrieval:
   python3 scripts/hivemind_jepa_leanlm_client.py retrieve "tadpole cancellation K3" --v2 --top-k 5

   # v2 proof synthesis (Wave 12 1.54B default, or --prover-tier 7b):
   python3 scripts/hivemind_jepa_leanlm_client.py prove "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b" --v2 --use-ollama

   # v2 Tri-Axial + Run 6F latent trap audit:
   python3 scripts/hivemind_jepa_leanlm_client.py audit --v2 \
     --signature "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b" \
     --code "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b := by simp [h]"
   ```

---

## 4. Mandatory Kernel & Axiom Gate Verification

After `jepa-leanlm:v2` or `jepa-leanlm:latest` synthesizes a tactic block and passes the Tri-Axial + Run 6F Trap Gate:
1. Compile with `lake env lean` and verify `#print axioms` reports only `{propext, Classical.choice, Quot.sound}`.
2. Release idle Ollama VRAM when switching to GPU training jobs:
   ```bash
   curl -s http://127.0.0.1:11434/api/generate -d '{"model": "jepa-leanlm:v2", "keep_alive": 0}'
   curl -s http://127.0.0.1:11434/api/generate -d '{"model": "jepa-leanlm:latest", "keep_alive": 0}'
   ```

---

## 5. `JEPA-LeanLM v3` (`v3.5.6` / `v3.6.0`) & Structural Vacuity Hardening

- **Public HF/Ollama `Q4_K_M` / `Q8_0` CPU-Ready Canaries (`0 MiB` VRAM on CPU):**
  - `ollama run hf.co/callensxavier/jepa-leanlm-v3-7b-gguf` (`7.62B Q4_K_M`, `4,466.1 MiB`, `MiniF2F-Test` `P0-Kernel-GRPO` `12.5%` `3.00x` Base).
  - Local tags: `jepa-leanlm:v3-canary` (`1.54B Q8_0`) and `jepa-leanlm-7b:v3-canary` (`7.62B Q4_K_M`).
- **Mandatory Tri-Axial Structural Vacuity Audit (`src/hivemind/jepa/lean4_kernel_cache_optimizer.py`):**
  - Run `audit_comparator_and_nanoda_safety(challenge_signature=..., solution_code=...)` before promoting any proof; blocks `vacuous_true_conclusion`, `vacuous_prop_def_true`, `constant` bypasses, and planted control `sorry` markers.
- **Multi-Domain Swarm Companion (`jepa-x-swarm-and-reachy-mini`):**
  - For cross-domain proofs/patches or `/v2/jepa-x/repair-prompt` 2-turn loops alongside `RustLM/Verus`, `SecLM`, `BioLM`, `PhysLM`, `QuantumLM`, and `ControlLM` / `Reachy Mini`, activate `jepa-x-swarm-and-reachy-mini`.

