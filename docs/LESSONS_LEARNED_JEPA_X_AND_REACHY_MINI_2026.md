# Lessons Learned — `JEPA-X v3.6.0`, CPU Scaling Pilot & Pollen `Reachy Mini` (`2026-12-07`)

> **Scope:** Scientific, algorithmic, robotics, and CI/security lessons validated through **PR `#1149` (`50afc7d0`)** and **Release [`v3.6.0`](https://github.com/xaviercallens/HiveMind/releases/tag/v3.6.0)** (`0.00 EUR / 0.00 USD` Non-Monetary Compute-Reciprocity Charter).

---

## Part I — Scientific, Algorithmic & Robotics Lessons (`L1`–`L6`)

### `L1` — Apply `SIGReg` ($\mathcal{O}(D)$) *Before* Predictor Normalization
- **Observation (`E_CPU_1` vs `JEPA-ReachyMini-v1`):** On `B=16, D=256`, applying Cramér–Wold 1D Epps–Pulley `SIGReg` ($\lambda=0.25$) *after* normalizing predicted embeddings eliminated dead dims (`93.23% -> 0.0%`) and doubled symmetry retrieval (`Sym R@5 = 9.90%` vs `4.17%` `VICReg`), yet kept `RankMe` low (`2.12`).
- **Fix Validated (`JEPA_REACHY_MINI_V1_CPU_RECEIPT.json`):** Applying `sigreg_prenorm_epps_pulley_loss` ($\lambda=0.40$ + per-slice variance uniformity) directly on **unnormalized** `z_raw` (`latent_dim = 64`, batch `B = 128`) lifted `RankMe` **`11.5x`** to **`24.433`** across a `22`-DoF phase manifold with **`0.0%` dead dimensions**, `next_latent_cosine = 0.978`, and `unsafe_breach_auroc = 0.9596`.

### `L2` — Lie-Tangent Incremental Actions ($\Delta q$) Make Residual JEPA MPC Generalize
- **Observation:** In a residual latent dynamics predictor $z_{t+1} = z_t + f_\theta(z_t, a_t)$, global absolute target poses caused out-of-distribution `cbf_head` over-optimism (`69.44%` safe rate, `34.17°` gaze error on first `Reachy Mini` CPU run).
- **Fix Validated (`src/hivemind/jepa/reachy_mini_jepa.py`):** Parametrizing $a_t$ in local Lie-tangent step coordinates ($q_{\text{des}} = q_t + a_t \odot \text{STEP\_SCALE}$) raised **`jepa_reachy_mini_v1_learned_mpc`** (100% learned critic, zero analytical CBF at inference, `6.836 ms` CPU) to **`88.89%` (`32/36`) safe** and **`21.40°`** mean gaze error, while **`jepa_reachy_mini_v1_cbf_shielded`** (`13.384 ms` CPU $\approx 75\text{ Hz}$) achieved **`100.0%` (`36/36`) safe, `16.09°` gaze error** (`min_observed_cbf_margin = +0.1967`) versus **`46.69°`** error when `reachy-mini-daemon` silently clamps `head_yaw` at `±65°`.

### `L3` — Refuse Silent Clamping in Continuous Physics & Robotics Verifiers
- **Rule:** Never clamp state trajectories post-hoc inside dynamic or barrier checks. Integrating exact 2nd-order dynamics (`SciPy DOP853`, adaptive Dormand–Prince RK45 fallback, and symplectic Störmer–Verlet in `scripts/controllm_dynamics_oracle_verifier.py` and `reachy_mini_jepa.py`) without clamping exposes true neck/Stewart/obstacle violations (`12/12` `JEPA-ControlLM` decoys explicitly rejected; `0.0%` head-only safety on `Reachy Mini`).

### `L4` — Real `7.62B` Subspace Crowding Beyond $N = 6$ Requires Sparse Top-$k$ + `TSV-M`
- **Measurement (`E_CPU_4` on all `6` promoted `7.62B` checkpoints, `layers.22.gate_proj`):** While uniform $T_{23}$ linear fusion retains `99.77%` rank-64 SVD energy (`0.3628` target cosine) at $N=6$, uniform dilution drops energy to `83.55%` and cosine to `0.1387` at $N=24$. **Sparse Top-2 centroid routing sustains `0.9610` target alignment at $N=24$ (`6.93x` uniform)**, motivating sparse routing (`IMPL-05`) and `TSV-M` whitening for citizen scaling (`10–100` to `1,000` GPUs).

### `L5` — Multi-Layer *AlphaEdit* Sequential Calibration Reduces Upstream Key Drift
- **Measurement (`E_CPU_3`, 6-layer residual stack, 3 seeds):** Recalibrating $V_{0,\ell}$ sequentially bottom-up ($P_{0,\ell}^{\text{seq}}$) cuts disjoint anchor drift by **`-33.6%`** relative to frozen simultaneous $P_0$ (`0.2388` vs `0.3594`, `-46.2%` vs unprojected `0.4436`), while explicitly quantifying the plasticity trade-off (`Target MSE = 1.1014` vs `0.6549`).

### `L6` — Honest Benchmarks Reveal Corridor Hardness Requirements (`E_CPU_2`)
- **Lesson:** On single-obstacle `SO-101` Bezier arches, random shooting succeeded in `2.00` oracle calls (`77.8%` Safe@2), masking `jepa_sigreg_system2` (`1.99` mean calls, `1.00` call on `2/3` seeds). Phase 1 benchmarks must enforce tighter multi-obstacle corridors where `Random@4 < 20%`, alongside modular $\ker(V_0)$ decoupling (`Lesson I4`) and 2-turn verifier repair (`/v2/jepa-x/repair-prompt`).

---

## Part II — HiveMind CI, Security & Hardware Engineering Lessons (`E1`–`E5`)

| ID | Failure / Trap Encountered | Permanent Fix / Standard Practice |
| :--- | :--- | :--- |
| **`E1`** | Editing `ROADMAP.md` in PR `#1149` triggered `OWN-01` (`risk_score=100`) in `pr_security_gate.yml` because GitHub API metadata omits `author_email`. | Never touch `_PROTECTED_ORDER_PATHS` (`ROADMAP.md`, `SECURITY.md`, `CODEOWNERS`, `pyproject.toml`, charter, security modules) in PRs; update `docs/roadmap/JEPA_X_MULTI_DOMAIN_ROADMAP_2026.md` instead. |
| **`E2`** | Top-level `os.environ["CUDA_VISIBLE_DEVICES"] = ""` in test/script imports broke `tests/test_collection_has_no_env_side_effects.py`. | Only set `CUDA_VISIBLE_DEVICES` inside `main()` / worker CLI entrypoints or shell environment (`CUDA_VISIBLE_DEVICES="" pytest ...`), never at module import time. |
| **`E3`** | GitHub CI `.venv` lacked `scipy` (`ModuleNotFoundError`) and Python 3.10 lacks `datetime.UTC`. | Always implement a pure-NumPy adaptive Dormand–Prince RK45 fallback when `scipy.integrate` is absent, and import `timezone` (`datetime.now(timezone.utc)`) instead of `UTC`. |
| **`E4`** | `ZeroStubAudit` blocked an empty `else: pass` in `src/hivemind/`, `CB-01` blocks `.coverage` / binaries in git, and CI enforces `--fail-under=95`. | Keep `0` `pass` stubs in `src/hivemind/`, never commit `.coverage` or `.pt` weights, and keep unit coverage on new modules `>= 95%` (`96%` achieved in PR `#1149`). |
| **`E5`** | Tesla T4 shared with external inference (`>= 4,300 MiB` free VRAM guard) & private repository firewall (`PRIVATE_TOKEN_RE`). | Run all pilot training and verification strictly on CPU (`0 MiB` GPU VRAM), and scan all public files against `publish_jepa_x_model_bundle_hf.PRIVATE_TOKEN_RE` (never commit private repo tokens or names). |

---

## Synthèse Rapide (Français)

1. **`SIGReg` pré-normalisation (`L1`) + actions tangentes (`L2`)** font passer le modèle monde `JEPA-ReachyMini-v1` à `RankMe = 24,433` (`0,0 %` dimensions mortes) et **`100,0 %` de suivi sûr grand azimut (`±75°..145°`, `13,38 ms` CPU)** face aux `46,69°` d'erreur du *clamping* silencieux.
2. **Routage Top-2 épars (`L4`)** résout la dilution à $N=24$ experts sur nos vrais poids `7,62B` (`0,9610` vs `0,1387`, facteur **`6,93×`**), tandis qu'*AlphaEdit* séquentiel (`L5`) réduit la dérive hors-ancre de **`-33,6 %`**.
3. **Hygiène CI/Sécurité (`E1`–`E5`)** : ne jamais modifier `ROADMAP.md` dans une PR (`OWN-01`), zéro mutation `CUDA_VISIBLE_DEVICES` à l'import, repli NumPy RK45 sans `scipy`, zéro `pass` dans `src/hivemind/`, couverture `>= 95 %`, et **`0 Mio` VRAM GPU** sur T4.
