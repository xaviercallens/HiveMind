/-!
# JepaNestingSpec.lean — small, machine-checked statements behind the GWAYA / JEPA-X nesting vision paper

Core Lean 4 only (no Mathlib, no custom axioms, no unproven holes).  Status of what is proved:

* Part A (why the original E17 gate G0 was unsatisfiable):
  A1  the weighted graph Laplacian annihilates the indicator of any adjacency-closed vertex set
      (so each connected component contributes a kernel vector);
  A2  arithmetic core: if the first `c` ordered eigenvalues are `0`, every gap `mu (k+1) - mu k`
      with `k + 1 < c` is `0`, so a gate `delta >= 0.05` (here `5 <= 100 * delta`) cannot hold.
  NOT proved here: that `c` components give `c` linearly independent kernel vectors, nor the
  spectral theorem that identifies "multiplicity of 0" with the number of components.
* Part B (GWAYA composition): with outcomes in a finite weighted space (no independence assumed),
  if the composed system accepts only when the deterministic judge accepts, the mass of
  "accepted and wrong" for the composed system is at most the judge's own.  A fail-closed router
  (route outside the registry => reject) preserves this.  An escalation ladder of `k` attempts
  has false-accept mass at most the sum of the per-attempt judge false-accept masses.
  NOT proved: any bound on the judge's own false-accept mass (that is empirical: 5-7 % in E16),
  and nothing about how the router changes the candidate distribution the judge sees.
-/

namespace HiveMind.JepaNestingSpec

/-! ## Part A -/

/-- `sumTo n f = f 0 + ... + f (n-1)` over `Int`. -/
def sumTo (n : Nat) (f : Nat → Int) : Int := ((List.range n).map f).sum

theorem sumTo_zero_of_all_zero (n : Nat) (f : Nat → Int) (h : ∀ j, j < n → f j = 0) :
    sumTo n f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    unfold sumTo at *
    rw [List.range_succ, List.map_append, List.sum_append]
    have h1 : ((List.range k).map f).sum = 0 := ih (fun j hj => h j (Nat.lt_succ_of_lt hj))
    rw [h1]
    simp [h k (Nat.lt_succ_self k)]

/-- Weighted graph Laplacian applied to `x`: `(L x)_i = sum_j w i j * (x i - x j)`. -/
def lap (n : Nat) (w : Nat → Nat → Int) (x : Nat → Int) (i : Nat) : Int :=
  sumTo n (fun j => w i j * (x i - x j))

/-- 0/1 indicator of a vertex predicate. -/
def ind (S : Nat → Prop) [DecidablePred S] (i : Nat) : Int := if S i then 1 else 0

/-- A1: if no edge of positive/nonzero weight leaves `S`, then `L (1_S) = 0`. -/
theorem lap_indicator_closed (n : Nat) (w : Nat → Nat → Int) (S : Nat → Prop) [DecidablePred S]
    (hclosed : ∀ i j, i < n → j < n → w i j ≠ 0 → (S i ↔ S j)) :
    ∀ i, i < n → lap n w (ind S) i = 0 := by
  intro i hi
  unfold lap
  apply sumTo_zero_of_all_zero
  intro j hj
  by_cases hw : w i j = 0
  · simp [hw]
  · have hiff := hclosed i j hi hj hw
    unfold ind
    by_cases hs : S i
    · have hs' : S j := hiff.mp hs
      simp [hs, hs']
    · have hs' : ¬ S j := fun h => hs (hiff.mpr h)
      simp [hs, hs']

/-- A2: if the first `c` eigenvalues are all `0`, every consecutive gap below index `c` is `0`. -/
theorem gap_zero_of_kernel_prefix (mu : Nat → Int) (c : Nat) (h : ∀ i, i < c → mu i = 0) :
    ∀ k, k + 1 < c → mu (k + 1) - mu k = 0 := by
  intro k hk
  rw [h (k + 1) hk, h k (Nat.lt_of_succ_lt hk)]
  rfl

/-- A2': hence a gate `delta >= 0.05` (written `5 <= 100 * delta`) at any `k` with `k + 1 < c` fails.
    For G0 at `k = 16` this is exactly the case `c >= 18` (the pre-registration used `c >= 64`). -/
theorem gate_unsatisfiable (mu : Nat → Int) (c : Nat) (h : ∀ i, i < c → mu i = 0) :
    ∀ k, k + 1 < c → ¬ (5 ≤ 100 * (mu (k + 1) - mu k)) := by
  intro k hk hge
  rw [gap_zero_of_kernel_prefix mu c h k hk] at hge
  omega

/-! ## Part B -/

/-- Mass of the outcomes of a finite list satisfying `p`, with natural-number weights `w`.
    No independence between events is assumed anywhere. -/
def mass {α : Type} (w : α → Nat) (p : α → Bool) : List α → Nat
  | [] => 0
  | a :: t => (if p a then w a else 0) + mass w p t

theorem mass_mono {α : Type} (w : α → Nat) (p q : α → Bool) (hpq : ∀ a, p a = true → q a = true) :
    ∀ Ω : List α, mass w p Ω ≤ mass w q Ω := by
  intro Ω
  induction Ω with
  | nil => exact Nat.le_refl 0
  | cons a t ih =>
    simp only [mass]
    by_cases hp : p a = true
    · have hq := hpq a hp
      simp [hp, hq]; exact ih
    · by_cases hq : q a = true
      · simp [hp, hq]; omega
      · simp [hp, hq]; exact ih

theorem mass_false {α : Type} (w : α → Nat) :
    ∀ Ω : List α, mass w (fun _ => false) Ω = 0 := by
  intro Ω
  induction Ω with
  | nil => rfl
  | cons a t ih => simp [mass, ih]

theorem mass_or {α : Type} (w : α → Nat) (p q : α → Bool) :
    ∀ Ω : List α, mass w (fun a => p a || q a) Ω ≤ mass w p Ω + mass w q Ω := by
  intro Ω
  induction Ω with
  | nil => simp [mass]
  | cons a t ih =>
    simp only [mass]
    by_cases hp : p a = true <;> by_cases hq : q a = true <;> simp [hp, hq] <;> omega

/-- B1 (GWAYA composition).  `sysAcc` is the composed system's acceptance, `judgeAcc` the
    deterministic judge's acceptance of the same outcome, `ok` the (unknown) ground truth.
    If acceptance requires the judge's acceptance, then false-accept mass of the system
    is at most the judge's. -/
theorem composed_false_accept_le_judge {α : Type} (w : α → Nat)
    (sysAcc judgeAcc ok : α → Bool)
    (hreq : ∀ a, sysAcc a = true → judgeAcc a = true) (Ω : List α) :
    mass w (fun a => sysAcc a && !ok a) Ω ≤ mass w (fun a => judgeAcc a && !ok a) Ω := by
  apply mass_mono
  intro a h
  have h1 : sysAcc a = true := by simpa using (Bool.and_eq_true_iff.mp h).1
  have h2 := hreq a h1
  have h3 : (!ok a) = true := (Bool.and_eq_true_iff.mp h).2
  simp [h2, h3]

/-- B2 (fail-closed router).  The system accepts only if the route is in the registry AND the
    judge accepts.  The router can therefore only lower the false-accept mass. -/
theorem fail_closed_router_le_judge {α : Type} (w : α → Nat)
    (inRegistry judgeAcc ok : α → Bool) (Ω : List α) :
    mass w (fun a => (inRegistry a && judgeAcc a) && !ok a) Ω
      ≤ mass w (fun a => judgeAcc a && !ok a) Ω := by
  apply composed_false_accept_le_judge
  intro a h
  exact (Bool.and_eq_true_iff.mp h).2

/-- B3 (escalation ladder, union bound).  If the system accepts when some attempt `p` in `ps`
    is accepted by the judge, then the false-accept mass is at most the sum over attempts. -/
theorem ladder_false_accept_union {α : Type} (w : α → Nat) (ok : α → Bool)
    (attempts : List (α → Bool)) (Ω : List α) :
    mass w (fun a => attempts.any (fun p => p a) && !ok a) Ω
      ≤ (attempts.map (fun p => mass w (fun a => p a && !ok a) Ω)).sum := by
  induction attempts with
  | nil => simp; exact mass_false w Ω
  | cons p ps ih =>
    have hsplit : ∀ a, ((p :: ps).any (fun p => p a) && !ok a)
        = ((p a && !ok a) || (ps.any (fun p => p a) && !ok a)) := by
      intro a; simp [List.any_cons]; cases p a <;> cases ps.any (fun p => p a) <;> cases ok a <;> simp
    have e : mass w (fun a => (p :: ps).any (fun p => p a) && !ok a) Ω
        = mass w (fun a => (p a && !ok a) || (ps.any (fun p => p a) && !ok a)) Ω := by
      congr 1; funext a; exact hsplit a
    rw [e]
    have := mass_or w (fun a => p a && !ok a) (fun a => ps.any (fun p => p a) && !ok a) Ω
    simp only [List.map_cons, List.sum_cons]
    omega

/-- Control: on `[1, 2, 3, 4]`, each outcome weighing its own value, the even outcomes weigh `2 + 4 = 6`. -/
example : mass (fun n : Nat => n) (fun n => n % 2 == 0) [1, 2, 3, 4] = 6 := by decide

end HiveMind.JepaNestingSpec

open HiveMind.JepaNestingSpec in
#print axioms lap_indicator_closed
open HiveMind.JepaNestingSpec in
#print axioms gap_zero_of_kernel_prefix
open HiveMind.JepaNestingSpec in
#print axioms gate_unsatisfiable
open HiveMind.JepaNestingSpec in
#print axioms composed_false_accept_le_judge
open HiveMind.JepaNestingSpec in
#print axioms fail_closed_router_le_judge
open HiveMind.JepaNestingSpec in
#print axioms ladder_false_accept_union
