<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# HiveMind JEPA-X — Christmas 2026 Massive Campaign Launch Kit (Dec 15, 2026 – Jan 5, 2027)

> **Binding Charter:** `0.00 EUR / 0.00 USD` Non-Monetary Compute-Reciprocity Charter (`AGPL-3.0`). **100% personal home machines & personal/open-source projects only** (never corporate laptops or employer code/data).  
> **Live Campaign Hub:** `/xmas-jepa` · **Quick Join:** `/noel` · **Winter Raid Scoreboard:** `/raid-noel` · **Calendar Feed:** `/calendar/jepa-x-xmas-2026.ics` · **JSON Status:** `/v1/hivemind/campaigns/jepa-x-2026` · **Zenodo v2.0.0:** [`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986)

---

## 1. Campaign Mission & Elastic Fleet Targets (`10–100` Active `8 GB` Consumer GPUs)

Rather than chasing unrealistic datacenter claims, the Christmas 2026 campaign is engineered around an **elastic floor of `N_min = 10` active consumer `8 GB` GPUs** (`1,400` GPU-hours over 14 holiday nights — enough to complete the full **4-arm × 3-seed compute-matched factorial**) scaling smoothly to **`30–100` active GPUs** (`7,000–14,000` GPU-hours) to close every remaining JEPA-X specialist gap honestly.

### Honest Post-Audit Baseline (2026-12-13/14) & Christmas Targets

| Model ID (HiveMind OpenRouter) | Honest Baseline (Post-Audit) | Christmas 2026 Target (Validation-Selected, 5-Seed Test) |
| :--- | :--- | :--- |
| `hivemind/jepa-leanlm` | Lean 4 `T1–T30` (`0 sorry`); Trap v3 AUROC `0.6085 [0.554, 0.665]` (old 40-trap `0.9187` retired) | Train against the 4 trap v3 families on validation split; report honest trap v3 |
| `hivemind/jepa-seclm-v2` | Deduplicated CVE AUROC `0.9257 [0.897, 0.951]` (`Run 7C: 0.9671`); Patcher `75.0%` T2 | Keep deduplicated CVE AUROC + close `cwe787` / `cwe611` ASan/PoC pass rate |
| `hivemind/jepa-physlm-v2` | `90.55 / 100` single draw (`8` tasks, Robertson conservation `2.89e-15`) | Re-score cleanly over 5 seeds + close `phys_test_kepler_conservation` |
| `hivemind/jepa-rustlm-v2` | `97.60 / 100` (`100%` Verus+Z3 T2, `95.8%` HumanEval-rs) | Push cleanly past `>= 98.0%` over 5 seeds |
| `hivemind/jepa-biolm-v2` | `85.48` 5-seed mean (`94.84` was best draw; B1 amendment `78.30`, NOT MET) | New pre-registered B2 amendment with `>= 12` validation tasks -> `>= 89.0` 5-seed mean |
| `hivemind/jepa-quantumlm-v2` | `51.41` 5-seed mean (of which `15` pts are file-presence checks) | Replace file-presence checks with real local Qiskit/Stim/QuTiP checks (`>= 51`) |
| `hivemind/jepa-controllm-v2` | `12/12` non-clamping `DOP853`/Verlet reference pass & `12/12` decoy reject | Run 4-arm × 3-seed factorial (`Arm A` vs `Arm B` vs `Arm C1` vs `Arm C2 SIGReg`) |
| `hivemind/jepa-reachy-mini-v1` | `RankMe = 24.43/64`, `36/36` CBF-shielded safe (simulation only; `0.9596` AUROC sim-only) | Validate in MuJoCo `reachy-mini-daemon --sim` + `PROTO-R1..R3` citizen episodes |
| `hivemind/jepa-crashlm-v1` | `8/8` Clausius–Duhem elastoplastic tasks verified on CPU | Stage plug-and-play harness for Jan 2027 Mistral Crash Dynamics `1.5B` open weights |

---

## 2. Four-Wave Operational Schedule (`Dec 15, 2026 – Jan 5, 2027`)

1. **Wave 1 (`Dec 15 – Dec 18`): Kickoff, Dormant Reactivation & Pre-Reg Lock**
   - Re-run `CHALLENGE-X M4.2` on Tesla T4 (now with real FP16 autocast `amp_dtype="float16"` and `RankMe > 20` conditioning verified on CPU dry-run at `49.36 / 48.47`) and consumer RTX 2070.
   - Activate `10–30` returning pioneers and friends via `/noel` & `hivemind_quickstart.py`.
2. **Wave 2 (`Dec 19 – Dec 23`): Yann LeCun / SIGReg Open Audit & `l'X` / Reachy Mini Clinic**
   - Launch LeanLM trap v3 training (validation-only checkpoint selection) and BioLM B2 (`>= 12` validation tasks).
   - Run the Saturday Dec 19 École Polytechnique (`l'X`) & Reachy Mini / `LeRobot` onboarding clinic.
3. **Wave 3 (`Dec 24 – Dec 31`): 50–100 Consumer `8 GB` GPU Factorial & Sparse Top-2 Scaling**
   - Role A (`80%` of GPUs): Mine verified `(PASS, Oracle-Rejected Hard-Negative)` trajectories (`< 25 KB` signed JSON).
   - Role B (`20%` of GPUs): Train `~40 MB` `ker(V_0)` adapters across `{42, 137, 2026}`, verifying `||B A V_0^T||_F < 1e-5` and `Wiki/LAMBADA Δ <= +0.005`.
   - Measure `N = 6, 12, 18, 24` subspace crowding comparing uniform $T_{23}$ merge vs Sparse Top-2 + `TSV-M`.
4. **Wave 4 (`Jan 1 – Jan 5, 2027`): Honest 5-Seed Bilan & Mistral Crash Dynamics Bridge**
   - Publish **every** factorial arm (including null/refuted arms) with 95% bootstrap CIs to Zenodo & Hugging Face.
   - Plug open-weight Mistral Crash Dynamics `1.5B` into `JEPA-CrashLM`.

---

## 3. One-Command Volunteer Onboarding (Zero Friction, Gamer-Safe)

### Developers (`< 60s`, zero third-party deps)
```bash
python3 scripts/hivemind_quickstart.py --handle <your-handle>
ollama run hf.co/callensxavier/jepa-x-swarm-v2-gguf
```

### Windows 11 Gamers (`<= 6,656 MiB` VRAM, `<= 70 °C`, `< 1.5s` full VRAM release on game launch)
```powershell
.\scripts\join_hivemind.ps1 -Mode GamerWhisper
```

### Linux / macOS Personal Machines & Serving Any New JEPA-X Model
```bash
./scripts/join_hivemind_campaign.sh --gamer-whisper
# Or serve a JEPA-X specialist directly as a HiveMind Producer:
python3 -m hivemind.router.hivemind_producer_agent --preset jepa-x-swarm-v2 --endpoint https://<your-shield>
# Available JEPA-X presets: jepa-x-swarm-v2, jepa-physlm-v2, jepa-rustlm-v2, jepa-seclm-v2,
# jepa-biolm-v2, jepa-quantumlm-v2, jepa-controllm-v2, jepa-reachy-mini-v1, jepa-crashlm-v1
```

---

## 4. Ready-to-Post Community Outreach Copy

### A. Reddit (`r/LocalLLaMA`, `r/MachineLearning`, `r/BOINC`, `r/developpeurs`) — English

**Title:** *Open-Science Christmas GPU Campaign (Dec 15 – Jan 5): Testing Orthogonal Null-Space JEPA (`ker(V_0)`) + `SIGReg` vs Standard Oracle-GRPO on Consumer `8 GB` GPUs — With Full Post-Audit Transparency*

> Hi everyone,
>
> Between **Dec 15, 2026 and Jan 5, 2027**, we are running a non-commercial (`0.00 EUR / 0.00 USD`, AGPL-3.0) citizen-science experiment across **10–100 personal `8 GB` consumer GPUs** to answer one falsifiable question about **LLM-JEPA / `LeJEPA` (`SIGReg`)**:
>
> *At identical FLOP budgets, does adding a contrastive (`InfoNCE`) or non-contrastive (`SIGReg`) JEPA objective inside the orthogonal null-space `ker(V_0)` actually beat compute-matched `P_0 + SFT + Oracle-GRPO` across formal/scientific verifiers (Lean 4, Verus/Z3 Rust, C-ASan security, BioPython/GUDHI, rusty-SUNDIALS physics, Qiskit/Stim quantum, and continuous CBF robotics control)?*
>
> **Why trust this campaign? We publish our own audit failures first:**
> - Last week's internal audit (`PR #1158`) found that our old 40-trap Lean benchmark was inflated by repeated templates; on a clean 199-theorem held-out **Trap v3** benchmark, our v2 encoder actually sits at **0.6085 AUROC** (`0.485` on lemma substitution).
> - Our deduplicated CVE DPO AUROC held up (**0.9257** on 145 clean pairs; **0.9671** on Run 7C).
> - Our BioLM score was corrected from a best draw (`94.84`) to its honest 5-seed mean (**85.48**), and we moved checkpoint selection strictly to a disjoint validation split.
> - Every factorial result — including null or refuted JEPA arms — will be published verbatim with SHA-256 receipts on Zenodo (`10.5281/zenodo.24868986`).
>
> **Try the 7.6B 6-way fused GGUF right now on Ollama:**
> `ollama run hf.co/callensxavier/jepa-x-swarm-v2-gguf`
>
> **Join with your home PC (Gamer-Whisper pauses in `< 1.5s` when you launch Steam, caps at `<= 6,656 MiB` VRAM and `<= 70 °C`, outbound HTTPS only, zero inbound ports):**
> - Hub & live honest scoreboard: `https://hivemind-openrouter-1003063861791.us-central1.run.app/xmas-jepa`
> - GitHub: `https://github.com/xaviercallens/HiveMind`
> - Discord: `https://discord.gg/ZeFtZpKHf`

### B. Discord & French Community (`r/developpeurs` / Discord `#announcements`) — Français

> **Campagne Citoyenne de Noël HiveMind × JEPA-X (15 déc. 2026 – 5 janv. 2027) — 10 à 100 GPU perso 8 Go (0,00 EUR / AGPL-3.0)**
>
> Pour les vacances de Noël, on lance un grand test scientifique ouvert et 100 % transparent sur **PC personnels à domicile uniquement** (mode silencieux **Gamer-Whisper** : `<= 70 °C`, `<= 6 656 Mio` VRAM, arrêt complet en `< 1,5 s` dès qu'un jeu Steam se lance) :
> - **9 domaines vérifiés par oracles déterministes** : Lean 4, Rust/Verus, Sécurité C/ASan, Biologie/GUDHI, Physique `rusty-SUNDIALS`, Quantique Qiskit/Stim, Contrôle `JEPA-ControlLM`, Robotique **Pollen Robotics Reachy Mini × LeRobot**, et mécanique de crash **JEPA-CrashLM** (prêt pour Mistral Crash Dynamics en janv. 2027).
> - **Transparence scientifique totale** : nous publions nos chiffres audités sans filtre (y compris Trap v3 = `0,61` et BioLM 5-seeds = `85,48`) et tous les résultats du plan factoriel 4 bras × 3 seeds seront archivés sur Zenodo.
> - **Tester en 1 commande :** `ollama run hf.co/callensxavier/jepa-x-swarm-v2-gguf`
> - **Rejoindre le Hub de Noël :** `/xmas-jepa` · `/noel` · Calendrier `.ics` : `/calendar/jepa-x-xmas-2026.ics`

### C. Pioneer Reactivation Email (Strictly `BCC` from local file via `HIVEMIND_OUTREACH_BCC_FILE`)

- **Subject:** `[HiveMind Open-Science] Christmas 2026 JEPA-X Campaign (Dec 15 – Jan 5): New Models, Honest Audit & Gamer-Safe 8 GB Mode`
- **Privacy Rule:** Always send with `BCC` only (never expose contributor emails in `To`/`Cc`, never commit email lists to git).
- **Body Highlights:** Thank early pioneers, confirm existing `hm-...` keys are preserved, highlight the 3 newly integrated JEPA-X models (`jepa-controllm-v2`, `jepa-reachy-mini-v1`, `jepa-crashlm-v1`), share the honest Dec 13–14 measurement audit, and link `/xmas-jepa` + `/calendar/jepa-x-xmas-2026.ics`.
