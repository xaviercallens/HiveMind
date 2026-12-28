# Independent V2 Verification & Integration Report — 28 December 2026 T4 Runs (`X3R-2` `MET` & `E-X4-GWAYA-E2E` Arm `S2`)

- **Independent Verifier (V2):** `agy-hivemind` (other model family than producer `claude-code-hermes`; CPU-only verification, `0 MiB` GPU used).
- **Overall V2 Verdict:** **`PASS WITH NOTES`** — every cryptographic seal, auxiliary receipt hash, raw per-class / per-item recomputation, 103-family cluster bootstrap CI, VRAM floor (`>= 4 300 MiB`), and privacy scan passes independently. **No tier promoted to shipped models.**
- **Lab journal updated:** [`LL.md#LL-2026-12f`](../LL.md).

---

## 1. Independent V2 Audit of `JEPA-X³` Trial `X3R-2` ([`#1327`](https://github.com/xaviercallens/HiveMind/pull/1327) — **V2 Verdict: `PASS — MET CONFIRMED`**)

- **Receipt:** `artifacts/experiments/E_JEPAX3_X3R2_2026-12-28.json`
  - `file_sha256`: `0fafe8c9912e7d2f0e298c90df553f5437615d1017a66d9c45d81a2b0c4d32f0`
  - `receipt_sha256`: `0aaf746d850f21c7e6fb39d06529fb207cb193d155b6b35e7b9a5d28f7cb6a56` (**recomputed exact match**)
  - `freeze.json` `receipt_sha256` matches `freeze_sha256` inside the main receipt (**verified**).
  - All **`17/17`** auxiliary JSON artifacts under `artifacts/experiments/x3r2_2026-12-28/` pass seal & zero-privacy checks (`0` leaks).
  - Minimum probed free VRAM across auxiliary receipts: **`8 237 MiB >= 4 300 MiB`** floor.

### Independent Raw-Row Recomputation (`822` unseen test classes, `103` families, `10 000`-resample family bootstrap, independent seed `20261228`)

| Method / Arm | V2 Recomputed R@1 | Per-Seed R@1 (`1, 2, 3`) | Recorded Receipt | Status |
| :--- | ---: | :--- | ---: | :--- |
| **Arm A (gate-level + sibling negatives)** | **`0.889700`** | `0.888686`, `0.893552`, `0.886861` | `0.889700` | Exact match |
| **Best simple baseline (`B5_interaction_multiset`)** | **`0.195879`** | deterministic | `0.195879` | Exact match |
| `B6_interaction_order` / `B7_edit_distance` | `0.138665` / `0.123197` | deterministic | `0.138665` / `0.123197` | Exact match |
| **Arm J (same gate input, earlier pred+SIGReg loss)** | **`0.189578`** | `0.125912`, `0.201338`, `0.241484` | `0.189578` | Exact match |
| **Arm C (sibling-partner control)** | **`0.077048`** | `0.076034`, `0.072384`, `0.082725` | `0.077048` | Exact match |
| `B4` / `B3` / `B1` / `B2` | `0.013990` / `0.006834` / `0.0` / `0.0` | deterministic | Exact | Exact match |

- **Primary Gate `P` (`A - B5 >= +0.03`):** V2 recomputed **`+0.693821`**, independent 103-family bootstrap 95% CI **`[+0.6575, +0.7303]`** (recorded `[+0.6573, +0.7305]`, agreement `<= 0.0002`). **PASS.**
- **Secondary Gate `S` (`A - C >= +0.01`):** V2 recomputed **`+0.812652`**, independent 103-family bootstrap 95% CI **`[+0.7776, +0.8459]`** (recorded `[+0.7780, +0.8459]`). **PASS.**
- **Seed Gate `K` (`3/3` seeds > `B5`):** `+0.692807`, `+0.697673`, `+0.690982`. **PASS.**
- **Honest Scope Notes (V2 Confirmed):**
  1. Synthetic `2–5`-qubit circuits where exact unitary simulation labels the oracle — this establishes a strong learned representation result, not a practical replacement for simulation at `<= 5` qubits.
  2. Arm A uses contrastive InfoNCE with hard sibling negatives; comparing `Arm A` (`0.890`) against `Arm J` (`0.190`, same gate-level input with prediction + SIGReg) and `X3R-1` (`0.0097`, raw text) proves **both** structured domain tokens **and** hard family-level negatives were necessary.
  3. **What was not re-run by V2:** retraining from scratch on GPU (this remote `agy` sandbox has `0 MiB` GPU; retraining/weight replay remains possible from `scripts/jepax3_x3r2.py` + `freeze.json` digests). `MET` promotes nothing to shipped models.

---

## 2. Independent V2 Audit of `E-X4-GWAYA-E2E` Arm `S2` Dev Split ([`#1328`](https://github.com/xaviercallens/HiveMind/pull/1328) — **V2 Verdict: `PASS WITH MINOR NOTE`**)

- **Receipt:** `artifacts/experiments/E_X4_GWAYA_E2E_DEV_S2_2026-12-28.json`
  - `file_sha256`: `b8dfa6b22c03a26806ae681cecb59163c844fac4be18aec37fb0185842d4c1d1`
  - `receipt_sha256`: `7b43b2047ad5aa780e1a480970945eb25337455ce6fc60d15c3b4fd02f330712` (**recomputed exact match**)
  - `config_sha256`: `81397aec28203bb4d57abce78d729f1825cc8eec5aa167f44d58a35376e406f1`
  - `split = dev`, `n_ids = 81`, `0` privacy leaks; **162-problem `test` split remains untouched**.

### Independent Raw-Row Recomputation (`81` MBPP dev items)

| Arm | Accepted | Accepted & Correct | Accepted & Wrong | Wrong Rate | Retention vs `R` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `R` (no judge) | `74` | `66` | `8` | `10.81 %` | `1.0000` |
| `S` (stop on refusal) | `55` | `51` | `4` | `7.27 %` | `0.7727` |
| **`S2` (escalate on refusal)** | **`71`** | **`65`** | **`6`** | **`8.45 %`** | **`0.9848`** |

- **Transition breakdown (`S2` vs `R`):** `63` correct in both, `2` rescued (`mbpp-186`, `mbpp-510`: wrong in `R` → correct in `S2`), `3` abstained (`mbpp-150`, `mbpp-243`, `mbpp-347`), `6` wrong in both, `7` abstained in both, **`0` new wrong answers introduced by `S2`**.
- **Minor V2 Telemetry Note:** `free_vram_before_mib` and `free_vram_after_mib` are both `14 909 MiB`, while under-load `min_free_vram_mib` was enforced live by `Runner._guard()` without being persisted in the receipt JSON. Fixed in the companion improvement PR (`Arm S3` + `min_free_vram_mib` persistence).
- **Root-Cause Diagnosis of the `6` Surviving Wrong Answers (`8.45 %` vs `<= 7.5 %` pass bar):**
  - All `6` (`mbpp-121`, `mbpp-179`, `mbpp-217`, `mbpp-219`, `mbpp-22`, `mbpp-60`) passed with `a_reason = "candidates agree"`.
  - **`4/6` (`mbpp-22`, `mbpp-217`, `mbpp-121`, `mbpp-179`)** were accepted because **`1.5b` or `3b` agreed with itself** on the differential check; only `2/6` (`mbpp-219`, `mbpp-60`) were accepted by `7b` agreeing with itself.
  - This directly motivates **Amendment 2 (`Arm S3`: Cross-Tier Differential Judge + Escalation)** — asking the next larger tier (`3b` for `1.5b`, `7b` for `3b`) to provide the independent differential candidate instead of same-tier self-agreement.

---

## 3. Integrated Next-Wave Plan (`JEPA-X³` & `JEPA-X⁴ × GWAYA`, Zero Protected Files Touched)

1. **`GWAYA` Immediate Improvement (`Arm S3`, companion PR):** Register & implement cross-tier differential verification + persistent `min_free_vram_mib` telemetry in `scripts/x4_gwaya_e2e_eval.py` (keeping `config_sha256` for `R, S, S2, T, U` bit-exact unchanged). Run `S3` on `dev` (`30–45 min` T4) before deciding with the owner whether `S2` or `S3` opens the one-shot `162`-problem `test` split.
2. **`JEPA-X³` Next Step (`X3R-3`, CPU design first):** Transfer the proven `X3R-2` recipe (**structured domain AST/graph tokens + hard sibling-family contrastive negatives**) beyond `<= 5`-qubit synthetic circuits along two independent, preregistered tracks:
   - **Track 3A (Quantum `> 5` qubits / Clifford+T equivalence):** Circuits at `6–12` qubits where dense unitary simulation is costly/intractable, verified via ZX-calculus / Stabilizer / Stim equivalence oracles.
   - **Track 3B (Code / Security / Lean 4 AST-Graph Equivalence):** Transferring structured AST-graph tokens + hard bug-vs-patch sibling negatives to `Security` (`ASan`/`PoC` equivalent C patches) and `Lean 4` (tactic proof-state graphs) to unblock real downstream reranking where raw-text `JEPA-X²` DPO failed (`AUROC 0.271` in `ASH #57`).
3. **HiveMind Dogfooding Activation:** With `#1323` (`producer-num-ctx`) merged and Loop 1 (`100/100`) & Loop 2 (`39/39`) closed, run the live parity check once the owner lifts the HiveMind service hold.
