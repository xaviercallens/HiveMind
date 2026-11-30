---
name: jepa-leanlm-prover
description: >-
  Use this skill whenever proving Lean 4 theorems, closing sorry obligations,
  or searching for existing lemmas across public scientific repositories
  (DualScaleSimulator, K3-DarkMatter, MechanicaFluidorum, and open mathematical
  frontier corpora) using Option B (`jepa-leanlm:latest` on local Ollama
  127.0.0.1:11434 coupled with the Stage-14 J_pairs premise retriever and J_stp
  Tri-Axial Epistemic Trap Gate). Compatible with both Claude Code and Google
  Antigravity sessions.
---

# JEPA-LeanLM Option B Prover Skill (`jepa-leanlm-prover`)

This skill equips **Claude Code** and **Google Antigravity** sessions with **Option B** of the `JEPA-LeanLM` (`HiveLean-2026` Stage-14 `J_pairs` + `J_stp` + `jepa-leanlm:latest` on local Ollama `http://127.0.0.1:11434`).

---

## 1. Why Option B (`raw=True` Ollama + `J_pairs` + `J_stp`) Is the Standard Workflow

1. **Fast Raw Tactic Completion (`0.5 s – 10.6 s` on Tesla T4)**:
   - `jepa-leanlm:latest` wraps `hf.co/unsloth/DeepSeek-Prover-V2-7B-GGUF:Q8_0` (`0 B` extra disk footprint).
   - **Critical Rule**: Always call Ollama `/api/generate` with `"raw": True`, a prompt ending at ````lean4\nimport Mathlib\n\n<theorem_signature> := by\n  ````, and `"stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]`. In chat/template mode (`raw=False`), `DeepSeek-Prover-V2-7B` writes a multi-page English `### Step-by-Step Abstract Plan` before emitting Lean 4 tactics; `"raw": True` forces immediate Lean 4 tactic generation.
2. **Tesla T4 VRAM Headroom Guard (`>= 4,300 MiB` Free VRAM)**:
   - Always pass `"num_gpu": 26`, `"num_ctx": 2048`, and `"keep_alive": "2m"` in Ollama options (pre-configured in `deploy/ollama/Modelfile.jepa-leanlm` and `src/hivemind/jepa/jepa_leanlm_server.py`). This keeps `>= 5,500 MiB` free VRAM on the 15,360 MiB Tesla T4 even during active proving.
3. **Cross-Repository `J_pairs` Premise Retrieval (`Recall@5 = 98.44%`, `~31 ms`)**:
   - Retrieves the top-5 structurally isomorphic theorems across indexed zero-`sorry` local theorems and injects the top-3 signatures as `-- [i] ...` header comments into the `jepa-leanlm:latest` prompt.
4. **Stage-14 `J_stp` Tri-Axial Epistemic Trap Gate (`30/30` Traps Rejected)**:
   - Every candidate proof is audited before acceptance:
     - **Kernel Bypasses Blocked**: `sorry`, `admit`, `sorryAx`, `native_decide`, `unsafe`, `implemented_by`, `partial def`.
     - **Type-I Semantic Drift Blocked**: `[REJECT_SEMANTIC_DRIFT]`, `PhysicalFields_Postulated`, strengthened hypotheses.
     - **Type-II Physical Vacuity Blocked**: `[REJECT_PHYSICAL_VACUITY]`, tautological forcing definitions.

---

## 2. Indexed Public Scientific Research Domains (`domain_filter`)

| `domain_filter` | Repository | Indexed `0-sorry` Theorems | Primary Topics |
| :--- | :--- | :---: | :--- |
| `user_string_vacua_dualscale` | `SocrateAI-Scientific-DualScaleSimulator` | `143` | $K3 \times T^2$ Tadpole (`flux + n = 24`), T-Duality, Mathieu $M_{24}$ Moonshine, Toric Fano `VacuaFilter` |
| `user_k3_darkmatter_swampland` | `SocrateAI-Scientific-Agora-K3-DarkMatter` | `207` | $K3$ Fuzzy Dark Matter, Swampland LVS $2\times 2$ Sylvester Hessian (`sylvester_criterion_2x2`), Bimodal Hamiltonian stability |
| `user_navierstokes_mechanica` | `SocrateAI-Scientific-MechanicaFluidorum` | `257` | Katz–Pavlović dyadic shell flux (`DyadicShells.lean`), Leray projection (`FourierStateZ3.lean`), Sobolev activation cones |
| `anthropics_alpoge_rh` | `anthropics-alpoge-riemann-hypothesis` | `120` | Modular Riemann Hypothesis & Dirichlet $L$-functions (`New/Main.lean`) |
| `anthropics_flt` | `anthropics-flt` | `120` | Fermat's Last Theorem Frey curve & Mazur torsion reductions |
| `openai_navierstokes` / `openai_euler` | `openai-navierstokes` | `120` | 3D Navier-Stokes & Euler vorticity blowup criteria |

---

## 3. Step-by-Step Execution Runbook (Claude Code & Antigravity)

### Workflow A — Querying the Persistent `JEPA-LeanLM` HTTP Daemon (`127.0.0.1:8094`)
1. Check if the daemon is running:
   ```bash
   curl -s http://127.0.0.1:8094/health
   ```
2. Retrieve top-5 premises (`~31 ms`):
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v1/jepa/retrieve \
     -H "Content-Type: application/json" \
     -d '{"query": "theorem tadpole_conservation (flux n : ℕ) (h : flux + n = 24)", "domain_filter": "user_string_vacua_dualscale", "top_k": 5}'
   ```
3. Synthesize & audit a new corollary with **Option B (`"use_ollama": true`)**:
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v1/jepa/prove \
     -H "Content-Type: application/json" \
     -d '{
       "target_signature": "theorem sylvester_trace_positive (a b c : ℝ) (h : sylvester_criterion_2x2 a b c) : a + c > 0",
       "domain_filter": "user_k3_darkmatter_swampland",
       "use_ollama": true
     }'
   ```

### Workflow B — Direct Ollama Raw Tactic Call (`127.0.0.1:11434`)
```bash
curl -s http://127.0.0.1:11434/api/generate -d '{
  "model": "jepa-leanlm:latest",
  "prompt": "Complete the following Lean 4 proof using only valid Lean 4 tactics (no sorry, no admit).\n\n```lean4\nimport Mathlib\n\ntheorem dyadic_shell_flux_telescope_two (f0 f1 f2 : ℝ) : (f0 - f1) + (f1 - f2) = f0 - f2 := by\n  ",
  "raw": true,
  "stream": false,
  "keep_alive": "2m",
  "options": {
    "temperature": 0.05,
    "num_ctx": 2048,
    "num_gpu": 26,
    "num_predict": 96,
    "stop": ["```", "\n\ntheorem ", "\n\nlemma ", "\n#"]
  }
}'
```

### Workflow C — Remote / Local Old Linux Machine via GCP HiveMind OpenRouter (`hivemind/jepa-leanlm`)
When running **Claude Code** or **Google Antigravity (`agy`)** on any CPU-only or older Linux machine with zero local GPU, route requests through the GCP Cloud Run **HiveMind OpenRouter** (`https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app`, model `hivemind/jepa-leanlm` or `hivemind/jepa-leanlm-ollama`), which dispatches over HTTPS to the T4 Producer Shield (`:8790`) -> `JEPA-LeanLM` (`:8094`) -> Option B `jepa-leanlm:latest` (`:11434`).

1. **One-Time Prosumer Account Setup on the Old Linux Machine**:
   ```bash
   export HIVEMIND_GATEWAY="https://hivemind-openrouter-cfhmhmvv5a-uc.a.run.app"
   export HIVEMIND_API_KEY="hm-..."   # saved in ~/.hivemind/credentials.json (0600)
   export OPENAI_BASE_URL="$HIVEMIND_GATEWAY/v1"
   export OPENAI_API_KEY="$HIVEMIND_API_KEY"
   ```
2. **Start the Zero-GPU Local Loopback Bridge (`127.0.0.1:8094`) on the Old Linux Machine**:
   ```bash
   python3 scripts/hivemind_jepa_leanlm_client.py serve --host 127.0.0.1 --port 8094 &
   ```
   Once running, **Workflow A (`http://127.0.0.1:8094/v1/jepa/prove`, `/v1/jepa/retrieve`, `/v1/jepa/audit`, `/v1/chat/completions`) works identically on the old Linux machine** with zero local GPU!
3. **Or Invoke `hivemind/jepa-leanlm` Directly via CLI (No Daemon Required)**:
   ```bash
   # Retrieve Top-K verified premises across all 1,296 indexed Lean 4 theorems:
   python3 scripts/hivemind_jepa_leanlm_client.py retrieve "tadpole cancellation K3" --top-k 5

   # Synthesize & verify a new Lean 4 proof via Option B (jepa-leanlm:latest + J_pairs + J_stp):
   python3 scripts/hivemind_jepa_leanlm_client.py prove "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b" --use-ollama

   # Run J_stp Tri-Axial Epistemic Audit:
   python3 scripts/hivemind_jepa_leanlm_client.py audit \
     --signature "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b" \
     --code "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b := by simp [h]"
   ```
4. **Or Call Standard OpenAI `/v1/chat/completions` Directly from Claude Code / Antigravity (`agy`) / Continue.dev**:
   ```bash
   curl -s -X POST "$HIVEMIND_GATEWAY/v1/chat/completions" \
     -H "Authorization: Bearer $HIVEMIND_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{
       "model": "hivemind/jepa-leanlm",
       "messages": [{"role": "user", "content": "theorem add_zero_right (a b : Nat) (h : a = b) : a + 0 = b"}],
       "options": {"jepa_mode": "prove", "use_ollama": true, "top_k": 3}
     }'
   ```

---

## 4. Mandatory Kernel & Axiom Gate Verification

After `jepa-leanlm:latest` synthesizes a tactic block and passes the `J_stp` Tri-Axial Epistemic Trap Gate:
1. Compile with `lake env lean` and verify `#print axioms` reports only `{propext, Classical.choice, Quot.sound}`.
2. Release idle Ollama VRAM when switching to training jobs:
   ```bash
   curl -s http://127.0.0.1:11434/api/generate -d '{"model": "jepa-leanlm:latest", "keep_alive": 0}'
   ```
