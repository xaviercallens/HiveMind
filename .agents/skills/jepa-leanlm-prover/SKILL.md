---
name: jepa-leanlm-prover
description: >-
  Use this skill whenever proving Lean 4 theorems, closing sorry obligations,
  searching for existing lemmas across local scientific repositories, or
  certifying C-to-Rust numerical solvers (Veridials / rusty-SUNDIALS) using
  Option B (`jepa-leanlm:latest` on local Ollama 127.0.0.1:11434 coupled with
  the Stage-14 J_pairs premise retriever and J_stp Tri-Axial Epistemic Trap
  Gate). Compatible with both Claude Code and Google Antigravity sessions.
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
   - Retrieves the top-5 structurally isomorphic theorems across **`1,288` verified zero-`sorry` local theorems** and injects the top-3 signatures as `-- [i] ...` header comments into the `jepa-leanlm:latest` prompt.
4. **Stage-14 `J_stp` Tri-Axial Epistemic Trap Gate (`30/30` Traps Rejected)**:
   - Every candidate proof is audited before acceptance:
     - **Kernel Bypasses Blocked**: `sorry`, `admit`, `sorryAx`, `native_decide`, `unsafe`, `implemented_by`, `partial def`.
     - **Type-I Semantic Drift Blocked**: `[REJECT_SEMANTIC_DRIFT]`, `PhysicalFields_Postulated`, strengthened hypotheses.
     - **Type-II Physical Vacuity Blocked**: `[REJECT_PHYSICAL_VACUITY]`, tautological forcing definitions.

---

## 2. Indexed Local Research Domains (`domain_filter`)

| `domain_filter` | Local Repository Path | Indexed `0-sorry` Theorems | Primary Topics |
| :--- | :--- | :---: | :--- |
| `user_string_vacua_dualscale` | `/home/callensxavier_gmail_com/DualScaleSimulator-wt-vacua-filter` | `143` | $K3 \times T^2$ Tadpole (`flux + n = 24`), T-Duality, Mathieu $M_{24}$ Moonshine, Toric Fano `VacuaFilter` |
| `user_k3_darkmatter_swampland` | `/home/callensxavier_gmail_com/K3-DarkMatter-wt-zenodo-v2/lean4_formal_proofs` | `207` | $K3$ Fuzzy Dark Matter, Swampland LVS $2\times 2$ Sylvester Hessian (`sylvester_criterion_2x2`), Bimodal Hamiltonian stability |
| `user_navierstokes_mechanica` | `/mnt/disks/disk-socrateai-local-1/callensxavier_home_data/SocrateAI-Scientific-Agora-LeanMaster/lean4basesource/xaviercallens-mechanica-fluidorum` | `257` | Katz–Pavlović dyadic shell flux (`DyadicShells.lean`), Leray projection (`FourierStateZ3.lean`), Sobolev activation cones |
| `user_optimal_universality_triangular` | `/home/callensxavier_gmail_com/triangular-universal-optimality-lean/lean` | `74` | CKMRV Triangular Lattice Universal Optimality (`UniversallyOptimal`), completely monotone Riesz kernels |
| `user_veridials_rust_sundials` | `/home/callensxavier_gmail_com/rusty-SUNDIALS/proofs/lean4` & `/home/callensxavier_gmail_com/numerica_repo/phase0/lean_gate/stage` | `247` | `Veridials` C-to-Rust SUNDIALS equivalence (`cvode.lean`, `equiv_sundials_math.lean`), Port-Hamiltonian Lyapunov L-stability |
| `anse_formal` | `/home/callensxavier_gmail_com/AutoevolveAI/formal/ANSE` | `85+` | ANSE JEPA VICReg non-collapse, Banach contraction, BAO/DESI cosmology, RunuX kernel invariants |

---

## 3. Step-by-Step Execution Runbook (Claude Code & Antigravity)

### Workflow A — Querying the Persistent `JEPA-LeanLM` HTTP Daemon (`127.0.0.1:8094`)
1. Check if the daemon is running (or launch it from `/home/callensxavier_gmail_com/HiveMind`):
   ```bash
   curl -s http://127.0.0.1:8094/health || \
     PYTHONPATH=/home/callensxavier_gmail_com/HiveMind/src \
     /mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11 \
     /home/callensxavier_gmail_com/HiveMind/scripts/run_jepa_leanlm_endpoint.py --host 127.0.0.1 --port 8094 &
   ```
2. Retrieve top-5 premises (`~31 ms`):
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v1/jepa/retrieve \
     -H "Content-Type: application/json" \
     -d '{"query": "theorem triangular_universally_optimal", "domain_filter": "user_optimal_universality_triangular", "top_k": 5}'
   ```
3. Synthesize & audit a new corollary with **Option B (`"use_ollama": true`)**:
   ```bash
   curl -s -X POST http://127.0.0.1:8094/v1/jepa/prove \
     -H "Content-Type: application/json" \
     -d '{
       "target_signature": "theorem veridials_suni_power_equiv (base exponent : Int) : (if exponent < 1 then 1 else base ^ (Int.toNat exponent)) = (if h : exponent < 1 then 1 else base ^ (Int.toNat exponent))",
       "domain_filter": "user_veridials_rust_sundials",
       "use_ollama": true
     }'
   ```

### Workflow B — Native Python CLI in `HiveMind` or `AutoevolveAI`
- **Run all 5 research use cases with Option B (`--use-ollama`) in `HiveMind`**:
  ```bash
  PYTHONPATH=/home/callensxavier_gmail_com/HiveMind/src \
    /mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11 \
    /home/callensxavier_gmail_com/HiveMind/scripts/run_jepa_leanlm_endpoint.py \
    --test-use-cases-only --use-ollama
  ```
- **Prove a custom signature in `AutoevolveAI`**:
  ```bash
  /mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11 \
    -m anse.formal.jepa_leanlm_prover \
    --prove "theorem tadpole_flux_bound_24 (flux n : ℕ) (h : flux + n = 24) : flux ≤ 24 ∧ (n = 0 → flux = 24)"
  ```

### Workflow C — Direct Ollama Raw Tactic Call (`127.0.0.1:11434`)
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

---

## 4. Mandatory Kernel & Axiom Gate Verification

After `jepa-leanlm:latest` synthesizes a tactic block and passes the `J_stp` Tri-Axial Epistemic Trap Gate:
1. **In `HiveMind`**: Compile with `lake env lean`:
   ```bash
   cd /home/callensxavier_gmail_com/HiveMind/lean4 && lake env lean HiveMindSpec.lean
   ```
2. **In `AutoevolveAI`**: Run `anse.formal.lean_runner` (`compile + #print axioms`, whitelist `{propext, Classical.choice, Quot.sound}`):
   ```bash
   /mnt/disks/disk-socrateai-local-1/offload_from_boot/autoevolve-venv/bin/python3.11 \
     -m anse.formal.lean_runner path/to/File.lean
   ```
3. **Release Idle Ollama VRAM When Done**:
   ```bash
   curl -s http://127.0.0.1:11434/api/generate -d '{"model": "jepa-leanlm:latest", "keep_alive": 0}'
   ```
