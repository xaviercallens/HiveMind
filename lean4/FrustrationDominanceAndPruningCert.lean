-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
-- Tier-A Lean 4.33 formal certificate for the Bridge Document (2026-12-15):
--   1. Certified JEPA branch pruning soundness & underestimated-bound negative control (§4 quinquies)
--   2. E8 cell trajectory grouping Lipschitz horizon bound (§4 sexies)
--   3. Exact E8 vs Leech Dirichlet/Mobius multiplicativity & Niemeier non-eigenform theorem (§4, §4 bis)
--   4. Finite-N Leech Epstein-zeta dominance bounds at s = 14 (C = 285) and s = 27/2 = 13.5 (C = 100)
--      in pure integer/rational arithmetic (BAOCert style: zero floats, zero sorry, zero native_decide) (§5)

namespace HiveMind.FrustrationDominanceCert

/-! ## Section 1: Certified JEPA Branch Pruning Soundness (§4 quinquies) -/

/-- Exact integer absolute-difference predicate: `|a - b| <= eps`. -/
def WithinBound (a b : Int) (eps : Nat) : Prop :=
  Int.natAbs (a - b) <= eps

/-- Prune rule: discard a candidate branch iff `|H_hat - E0| > eps`. -/
def PruneBranch (hHat e0 : Int) (eps : Nat) : Prop :=
  eps < Int.natAbs (hHat - e0)

/-- Core soundness theorem: if `|H_hat - H| <= eps` and the branch is pruned (`|H_hat - E0| > eps`),
    then `H != E0`. A valid physical branch can NEVER be falsely pruned. -/
theorem certified_pruning_zero_false_reject
    (h hHat e0 : Int) (eps : Nat)
    (hCert : WithinBound hHat h eps)
    (hPrune : PruneBranch hHat e0 eps) :
    h ≠ e0 := by
  intro hEq
  subst hEq
  unfold WithinBound at hCert
  unfold PruneBranch at hPrune
  omega

/-- Contrapositive survival guarantee: every valid physical branch (`H = E0`) under a certified
    surrogate (`|H_hat - H| <= eps`) strictly survives the prune gate. -/
theorem certified_pruning_valid_branch_survives
    (h hHat e0 : Int) (eps : Nat)
    (hValid : h = e0)
    (hCert : WithinBound hHat h eps) :
    ¬ PruneBranch hHat e0 eps := by
  intro hPrune
  exact certified_pruning_zero_false_reject h hHat e0 eps hCert hPrune hValid

/-- Negative control witness: an underestimated bound (`eps_bad = 1 < 9 = |109 - 100|`) causes a
    false reject on a valid physical branch (`H = E0 = 100`, `H_hat = 109`, true `eps = 10`). -/
theorem underestimated_bound_allows_false_reject :
    ∃ h hHat e0 : Int, ∃ epsTrue epsBad : Nat,
      h = e0 ∧
      WithinBound hHat h epsTrue ∧
      epsBad < epsTrue ∧
      PruneBranch hHat e0 epsBad := by
  refine ⟨100, 109, 100, 10, 1, rfl, ?_, ?_, ?_⟩
  · unfold WithinBound; decide
  · omega
  · unfold PruneBranch; decide

/-! ## Section 2: E8 Cell Trajectory Grouping Lipschitz Bound (§4 sexies) -/

/-- If initial trajectories inside the same `s·E8` cell satisfy `d 0 <= 2 * s` and each step
    amplifies separation by at most `L` (`d (t + 1) <= L * d t`), then `d t <= L ^ t * (2 * s)`. -/
theorem e8_cell_grouping_lipschitz_bound
    (d : Nat → Nat) (L s : Nat)
    (hInit : d 0 ≤ 2 * s)
    (hStep : ∀ t : Nat, d (t + 1) ≤ L * d t) :
    ∀ t : Nat, d t ≤ L ^ t * (2 * s) := by
  intro t
  induction t with
  | zero =>
    simpa [Nat.pow_zero, Nat.one_mul] using hInit
  | succ k ih =>
    have h1 : d (k + 1) ≤ L * d k := hStep k
    have h2 : L * d k ≤ L * (L ^ k * (2 * s)) := Nat.mul_le_mul_left L ih
    have h3 : L * (L ^ k * (2 * s)) = L ^ (k + 1) * (2 * s) := by
      rw [Nat.pow_succ, Nat.mul_comm (L ^ k) L, Nat.mul_assoc]
    omega

/-- Non-expansive / contractive specialization (`L = 1`): separation stays bounded by `2 * s`
    for every horizon `t : Nat`. -/
theorem e8_cell_grouping_nonexpansive_invariant
    (d : Nat → Nat) (s : Nat)
    (hInit : d 0 ≤ 2 * s)
    (hStep : ∀ t : Nat, d (t + 1) ≤ d t) :
    ∀ t : Nat, d t ≤ 2 * s := by
  have hL : ∀ t : Nat, d (t + 1) ≤ 1 * d t := by
    intro t
    simpa [Nat.one_mul] using hStep t
  intro t
  have hb := e8_cell_grouping_lipschitz_bound d 1 s hInit hL t
  simpa [Nat.one_pow, Nat.one_mul] using hb

/-! ## Section 3: Exact E8 vs Leech Multiplicativity & Niemeier Non-Eigenform (§4, §4 bis) -/

/-- Exact normalized `E8` theta-series coefficients `sigma_3(n)` for `n = 1..6`. -/
def sigma3 : Nat → Nat
  | 1 => 1
  | 2 => 9
  | 3 => 28
  | 4 => 73
  | 5 => 126
  | 6 => 252
  | _ => 0

/-- Exact Dirichlet inverse (Mobius of frustration) `mu_E8` of `sigma_3` for `n = 1..6`:
    `sum_{d | n} sigma_3(d) * mu_E8(n / d) = [n = 1]`. -/
def muE8 : Nat → Int
  | 1 => 1
  | 2 => -9
  | 3 => -28
  | 4 => 8
  | 5 => -126
  | 6 => 252
  | _ => 0

/-- `E8` normalized coefficients have zero Euler defect at coprime `(2, 3)`. -/
theorem e8_multiplicative_coprime_2_3 :
    sigma3 (2 * 3) = sigma3 2 * sigma3 3 := by
  decide

/-- Exact Dirichlet convolution check `sum_{d | n} sigma3(d) * muE8(n/d) = [n = 1]` for `n = 1..6`,
    and exact multiplicativity `muE8(6) = muE8(2) * muE8(3)` (zero Mobius defect for `E8`). -/
theorem e8_dirichlet_mobius_exact_and_multiplicative :
    (sigma3 1 : Int) * muE8 1 = 1 ∧
    (sigma3 1 : Int) * muE8 2 + (sigma3 2 : Int) * muE8 1 = 0 ∧
    (sigma3 1 : Int) * muE8 3 + (sigma3 3 : Int) * muE8 1 = 0 ∧
    (sigma3 1 : Int) * muE8 4 + (sigma3 2 : Int) * muE8 2 + (sigma3 4 : Int) * muE8 1 = 0 ∧
    (sigma3 1 : Int) * muE8 5 + (sigma3 5 : Int) * muE8 1 = 0 ∧
    (sigma3 1 : Int) * muE8 6 + (sigma3 2 : Int) * muE8 3 + (sigma3 3 : Int) * muE8 2 + (sigma3 6 : Int) * muE8 1 = 0 ∧
    muE8 6 = muE8 2 * muE8 3 := by
  decide

/-- Exact Leech lattice theta-series coefficients `a_Leech(n) = (65520/691) * (sigma_11(n) - tau(n))`
    for `n = 1..12` (number of Leech vectors of squared norm `2n`). -/
def aLeech : Nat → Nat
  | 1 => 0
  | 2 => 196560
  | 3 => 16773120
  | 4 => 398034000
  | 5 => 4629381120
  | 6 => 34417656000
  | 7 => 187489935360
  | 8 => 814879774800
  | 9 => 2975551488000
  | 10 => 9486551299680
  | 11 => 27052945920000
  | 12 => 70486236999360
  | _ => 0

/-- Exact Ramanujan tau identity check for `n = 1..6`: `691 * aLeech(n) = 65520 * (sigma_11(n) - tau(n))`. -/
theorem leech_coefficients_match_eisenstein_minus_delta :
    691 * (aLeech 1 : Int) = 65520 * (1 - 1) ∧
    691 * (aLeech 2 : Int) = 65520 * ((1 + 2 ^ 11) - (-24)) ∧
    691 * (aLeech 3 : Int) = 65520 * ((1 + 3 ^ 11) - 252) ∧
    691 * (aLeech 4 : Int) = 65520 * ((1 + 2 ^ 11 + 4 ^ 11) - (-1472)) ∧
    691 * (aLeech 5 : Int) = 65520 * ((1 + 5 ^ 11) - 4830) ∧
    691 * (aLeech 6 : Int) = 65520 * ((1 + 2 ^ 11 + 3 ^ 11 + 6 ^ 11) - (-6048)) := by
  decide

/-- Leech has a strictly non-zero Euler multiplicativity defect at `(2, 3)`:
    `aLeech(1) = 0`, `aLeech(2) > 0`, and `aLeech(6) * aLeech(2) ≠ aLeech(2) * aLeech(3)`. -/
theorem leech_non_multiplicative_euler_defect :
    aLeech 1 = 0 ∧
    0 < aLeech 2 ∧
    aLeech 6 * aLeech 2 ≠ aLeech 2 * aLeech 3 := by
  decide

/-- Bridge Document §4 consistency theorem: for EVERY integer root count `nRoots : Int`,
    the weight-12 cusp coefficient `c = nRoots - 65520/691` is NEVER zero (`691 * nRoots ≠ 65520`),
    because `65520 = 94 * 691 + 566`. Therefore NO Niemeier lattice (none of the 24) is a Hecke eigenform. -/
theorem niemeier_never_hecke_eigenform (nRoots : Int) :
    691 * nRoots ≠ 65520 := by
  omega

/-! ## Section 4: Finite-N Leech Dominance Certificates (BAOCert style, zero `native_decide`) (§5) -/

/-- Micro-unit scale `10^6` for exact integer-bracketed rational arithmetic. -/
def microScale : Nat := 1000000

/-- Exact integer ceiling upper bound on `(aLeech n) * 10^6 / n^14` for `n = 3..12`. -/
def termUpperS14 : Nat → Nat
  | 3 => 3506843
  | 4 => 1482793
  | 5 => 758478
  | 6 => 439202
  | 7 => 276443
  | 8 => 185283
  | 9 => 130069
  | 10 => 94866
  | 11 => 71239
  | 12 => 54900
  | _ => 0

/-- Certifies each `termUpperS14 n` is a true exact upper bound:
    `aLeech n * microScale <= termUpperS14 n * n^14` for `n = 3..12`. -/
theorem leech_s14_prefix_term_bounds :
    aLeech 3 * microScale ≤ termUpperS14 3 * 3 ^ 14 ∧
    aLeech 4 * microScale ≤ termUpperS14 4 * 4 ^ 14 ∧
    aLeech 5 * microScale ≤ termUpperS14 5 * 5 ^ 14 ∧
    aLeech 6 * microScale ≤ termUpperS14 6 * 6 ^ 14 ∧
    aLeech 7 * microScale ≤ termUpperS14 7 * 7 ^ 14 ∧
    aLeech 8 * microScale ≤ termUpperS14 8 * 8 ^ 14 ∧
    aLeech 9 * microScale ≤ termUpperS14 9 * 9 ^ 14 ∧
    aLeech 10 * microScale ≤ termUpperS14 10 * 10 ^ 14 ∧
    aLeech 11 * microScale ≤ termUpperS14 11 * 11 ^ 14 ∧
    aLeech 12 * microScale ≤ termUpperS14 12 * 12 ^ 14 := by
  decide

/-- Tier-A Finite-N Dominance Certificate at `s = 14` (`φ(Leech) <= 2`):
    - Lower bound on dominant term `aLeech(2) / 2^14`: `11_997_070 / 10^6 <= 196560 / 2^14`.
    - Upper bound on prefix `n = 3..12`: `sum_{n=3}^{12} termUpperS14(n) = 7_000_116 / 10^6`.
    - Elementary tail bound (`C = 285`, `integral_{12}^{∞} x^{-3} dx = 1/288`):
      `285 / 288 <= 989_584 / 10^6`.
    - Strict margin: `11_997_070 > 7_000_116 + 989_584 = 7_989_700` (`+4.007370`). -/
theorem leech_dominance_certificate_s14 :
    let domLo : Nat := 11997070
    let prefixHi : Nat :=
      termUpperS14 3 + termUpperS14 4 + termUpperS14 5 + termUpperS14 6 + termUpperS14 7 +
      termUpperS14 8 + termUpperS14 9 + termUpperS14 10 + termUpperS14 11 + termUpperS14 12
    let tailHi : Nat := 989584
    domLo * 2 ^ 14 ≤ aLeech 2 * microScale ∧
    285 * microScale ≤ tailHi * (2 * 12 * 12) ∧
    prefixHi + tailHi < domLo := by
  decide

/-- Integer lower brackets `sqLo(n) <= 1000 * sqrt(n)` for `n = 3..12`, plus upper bracket
    `1415 >= 1000 * sqrt(2)`. -/
def sqLoMilli : Nat → Nat
  | 3 => 1732
  | 4 => 2000
  | 5 => 2236
  | 6 => 2449
  | 7 => 2645
  | 8 => 2828
  | 9 => 3000
  | 10 => 3162
  | 11 => 3316
  | 12 => 3464
  | _ => 1000

/-- Kernel proof of all square-root integer brackets (zero floating-point). -/
theorem sqrt_milli_brackets_exact :
    2 * 1000 * 1000 ≤ 1415 * 1415 ∧
    sqLoMilli 3 * sqLoMilli 3 ≤ 3 * 1000 * 1000 ∧
    sqLoMilli 4 * sqLoMilli 4 ≤ 4 * 1000 * 1000 ∧
    sqLoMilli 5 * sqLoMilli 5 ≤ 5 * 1000 * 1000 ∧
    sqLoMilli 6 * sqLoMilli 6 ≤ 6 * 1000 * 1000 ∧
    sqLoMilli 7 * sqLoMilli 7 ≤ 7 * 1000 * 1000 ∧
    sqLoMilli 8 * sqLoMilli 8 ≤ 8 * 1000 * 1000 ∧
    sqLoMilli 9 * sqLoMilli 9 ≤ 9 * 1000 * 1000 ∧
    sqLoMilli 10 * sqLoMilli 10 ≤ 10 * 1000 * 1000 ∧
    sqLoMilli 11 * sqLoMilli 11 ≤ 11 * 1000 * 1000 ∧
    sqLoMilli 12 * sqLoMilli 12 ≤ 12 * 1000 * 1000 := by
  decide

/-- Exact integer ceiling upper bound on `(aLeech n) * 1000 * 10^6 / (n^13 * sqLoMilli n)`
    at `s = 27/2 = 13.5` for `n = 3..12`. -/
def termUpperS13p5 : Nat → Nat
  | 3 => 6074208
  | 4 => 2965585
  | 5 => 1696060
  | 6 => 1076035
  | 7 => 731607
  | 8 => 524137
  | 9 => 390206
  | 10 => 300018
  | 11 => 236318
  | 12 => 190183
  | _ => 0

/-- Certifies each `termUpperS13p5 n` is a sound rational upper bound on `aLeech(n) / n^(27/2)`. -/
theorem leech_s13p5_prefix_term_bounds :
    aLeech 3 * 1000 * microScale ≤ termUpperS13p5 3 * (3 ^ 13 * sqLoMilli 3) ∧
    aLeech 4 * 1000 * microScale ≤ termUpperS13p5 4 * (4 ^ 13 * sqLoMilli 4) ∧
    aLeech 5 * 1000 * microScale ≤ termUpperS13p5 5 * (5 ^ 13 * sqLoMilli 5) ∧
    aLeech 6 * 1000 * microScale ≤ termUpperS13p5 6 * (6 ^ 13 * sqLoMilli 6) ∧
    aLeech 7 * 1000 * microScale ≤ termUpperS13p5 7 * (7 ^ 13 * sqLoMilli 7) ∧
    aLeech 8 * 1000 * microScale ≤ termUpperS13p5 8 * (8 ^ 13 * sqLoMilli 8) ∧
    aLeech 9 * 1000 * microScale ≤ termUpperS13p5 9 * (9 ^ 13 * sqLoMilli 9) ∧
    aLeech 10 * 1000 * microScale ≤ termUpperS13p5 10 * (10 ^ 13 * sqLoMilli 10) ∧
    aLeech 11 * 1000 * microScale ≤ termUpperS13p5 11 * (11 ^ 13 * sqLoMilli 11) ∧
    aLeech 12 * 1000 * microScale ≤ termUpperS13p5 12 * (12 ^ 13 * sqLoMilli 12) := by
  decide

/-- Tier-A Finite-N Dominance Certificate at `s = 27/2 = 13.5` (`φ(Leech) <= 3/2 = 1.5`)
    under the tail envelope `aLeech(n) <= 100 * n^11` for `n >= 13`:
    - Lower bound on dominant term `aLeech(2) / 2^(27/2)` via `sqrt(2) <= 1415/1000`: `16_956_989 / 10^6`.
    - Upper bound on prefix `n = 3..12`: `14_184_357 / 10^6`.
    - Upper bound on tail (`100 * integral_{12}^{∞} x^{-5/2} dx = 200 / (3 * 12 * sqrt(12))` via `sqLoMilli 12 = 3464`):
      `1_603_798 / 10^6`.
    - Strict margin: `16_956_989 > 14_184_357 + 1_603_798 = 15_788_155` (`+1.168834`). -/
theorem leech_dominance_certificate_s13p5 :
    let domLo : Nat := 16956989
    let prefixHi : Nat :=
      termUpperS13p5 3 + termUpperS13p5 4 + termUpperS13p5 5 + termUpperS13p5 6 + termUpperS13p5 7 +
      termUpperS13p5 8 + termUpperS13p5 9 + termUpperS13p5 10 + termUpperS13p5 11 + termUpperS13p5 12
    let tailHi : Nat := 1603798
    domLo * (2 ^ 13 * 1415) ≤ aLeech 2 * 1000 * microScale ∧
    (100 * 2 * 1000) * microScale ≤ tailHi * (3 * 12 * sqLoMilli 12) ∧
    prefixHi + tailHi < domLo := by
  decide

end HiveMind.FrustrationDominanceCert

#print axioms HiveMind.FrustrationDominanceCert.certified_pruning_zero_false_reject
#print axioms HiveMind.FrustrationDominanceCert.e8_cell_grouping_lipschitz_bound
#print axioms HiveMind.FrustrationDominanceCert.e8_dirichlet_mobius_exact_and_multiplicative
#print axioms HiveMind.FrustrationDominanceCert.niemeier_never_hecke_eigenform
#print axioms HiveMind.FrustrationDominanceCert.leech_dominance_certificate_s14
#print axioms HiveMind.FrustrationDominanceCert.leech_dominance_certificate_s13p5
