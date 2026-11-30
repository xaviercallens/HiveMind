/-!
# JepaLeanMMLeCunSpec.lean — Machine-Checked Matrix-Level Lean 4 Algebra for Null-Space Projected LoRA & JEPA Energy

Machine-checked algebraic soundness properties over finite-dimensional matrices `Mat m n := Fin m → Fin n → Int`
and integer vectors `Vec d := Fin d → Int` (no truncated `Nat` subtraction, no scalar shortcuts, `0 sorry`,
`0 custom axioms`).

Note on empirical scope (referee point M3/M8):
These theorems establish **exact single-layer algebraic identities** on the calibration subspace `col(V_0)`
under exact orthonormality `V_0^T V_0 = I_k`. Finite-rank SVD truncation error outside `col(V_0)` and
generalization to unseen prose are measured empirically on a strictly disjoint held-out prose set
`D_prose_eval` (`D_prose_eval ∩ D_0 = ∅`) in `scripts/run_jepa_leanlm_factorial_run4.py`.
-/

namespace HiveMind.JepaLeanMMLeCunSpec

/-- Finite sum over `Fin n` into `Int`. -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, Int.add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Int.mul_add]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum, ih, Int.add_mul]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_zero n
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    symm
    exact finSum_add (fun j => finSum (fun i : Fin k => f i.castSucc j)) (fun j => f ⟨k, Nat.lt_succ_self k⟩ j)

theorem finSum_delta_left {n : Nat} (a : Fin n) (f : Fin n → Int) :
    finSum (fun i => (if a = i then (1 : Int) else 0) * f i) = f a := by
  induction n with
  | zero => exact Fin.elim0 a
  | succ k ih =>
    simp only [finSum]
    cases a using Fin.lastCases with
    | last =>
      have h0 : finSum (fun i : Fin k => (if Fin.last k = i.castSucc then (1 : Int) else 0) * f i.castSucc) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero k
        · intro i
          have hne : Fin.last k ≠ i.castSucc := by
            intro h
            have hval := congrArg Fin.val h
            exact Nat.ne_of_gt i.isLt hval
          simp [hne]
      rw [h0]
      change 0 + (if Fin.last k = Fin.last k then (1 : Int) else 0) * f (Fin.last k) = f (Fin.last k)
      simp
    | cast j =>
      have hlast : (if j.castSucc = (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) then (1 : Int) else 0) * f ⟨k, Nat.lt_succ_self k⟩ = 0 := by
        have hne : j.castSucc ≠ (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) := by
          intro h
          have hval := congrArg Fin.val h
          exact Nat.ne_of_lt j.isLt hval
        simp [hne]
      rw [hlast, Int.add_zero]
      have hcong : finSum (fun i : Fin k => (if j.castSucc = i.castSucc then (1 : Int) else 0) * f i.castSucc) =
          finSum (fun i : Fin k => (if j = i then (1 : Int) else 0) * f i.castSucc) := by
        apply finSum_congr
        intro i
        by_cases hji : j = i
        · subst hji; simp
        · have hne : j.castSucc ≠ i.castSucc := by
            intro hc
            exact hji (Fin.eq_of_val_eq (by simpa [Fin.val_castSucc] using congrArg Fin.val hc))
          simp [hji, hne]
      rw [hcong]
      exact ih j (fun i => f i.castSucc)

theorem finSum_delta_right {n : Nat} (a : Fin n) (f : Fin n → Int) :
    finSum (fun i => f i * (if i = a then (1 : Int) else 0)) = f a := by
  have h : finSum (fun i => f i * (if i = a then (1 : Int) else 0)) =
      finSum (fun i => (if a = i then (1 : Int) else 0) * f i) := by
    apply finSum_congr
    intro i
    by_cases hia : i = a
    · subst hia; simp [Int.mul_comm]
    · have hai : a ≠ i := Ne.symm hia
      simp [hia, hai]
  rw [h]
  exact finSum_delta_left a f

theorem finSum_nonneg {n : Nat} (f : Fin n → Int) (hf : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have h1 : 0 ≤ finSum (fun i : Fin k => f i.castSucc) := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 : 0 ≤ f ⟨k, Nat.lt_succ_self k⟩ := hf ⟨k, Nat.lt_succ_self k⟩
    omega

theorem finSum_eq_zero_iff_of_nonneg {n : Nat} (f : Fin n → Int) (hf : ∀ i, 0 ≤ f i) :
    finSum f = 0 ↔ ∀ i, f i = 0 := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ k ih =>
    simp only [finSum]
    have h1 : 0 ≤ finSum (fun i : Fin k => f i.castSucc) := finSum_nonneg _ (fun i => hf i.castSucc)
    have h2 : 0 ≤ f ⟨k, Nat.lt_succ_self k⟩ := hf ⟨k, Nat.lt_succ_self k⟩
    constructor
    · intro hsum i
      have hpart1 : finSum (fun j : Fin k => f j.castSucc) = 0 := by omega
      have hpart2 : f ⟨k, Nat.lt_succ_self k⟩ = 0 := by omega
      cases i using Fin.lastCases with
      | last => exact hpart2
      | cast j => exact (ih (fun j => f j.castSucc) (fun j => hf j.castSucc)).mp hpart1 j
    · intro hall
      have hpart1 : finSum (fun j : Fin k => f j.castSucc) = 0 :=
        (ih (fun j => f j.castSucc) (fun j => hf j.castSucc)).mpr (fun j => hall j.castSucc)
      have hpart2 : f ⟨k, Nat.lt_succ_self k⟩ = 0 := hall ⟨k, Nat.lt_succ_self k⟩
      omega

-- ============================================================================
-- Finite-Dimensional Matrix Algebra (`Mat m n := Fin m → Fin n → Int`)
-- ============================================================================

abbrev Mat (m n : Nat) := Fin m → Fin n → Int
abbrev Vec (d : Nat) := Fin d → Int

def matZero (m n : Nat) : Mat m n := fun _ _ => 0
def matId (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0
def matT {m n : Nat} (A : Mat m n) : Mat n m := fun i j => A j i
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def matScale {m n : Nat} (s : Int) (A : Mat m n) : Mat m n := fun i j => s * A i j
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum (fun t => A i t * B t j)

/-- T1: Matrix multiplication is strictly associative across arbitrary dimensions `(m, k, p, n)`. -/
theorem matMul_assoc {m k p n : Nat} (A : Mat m k) (B : Mat k p) (C : Mat p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have hL : finSum (fun t : Fin p => finSum (fun u : Fin k => A i u * B u t) * C t j) =
      finSum (fun t : Fin p => finSum (fun u : Fin k => (A i u * B u t) * C t j)) := by
    apply finSum_congr; intro t; exact (finSum_mul_right _ _).symm
  have hR : finSum (fun u : Fin k => A i u * finSum (fun t : Fin p => B u t * C t j)) =
      finSum (fun u : Fin k => finSum (fun t : Fin p => A i u * (B u t * C t j))) := by
    apply finSum_congr; intro u; exact (finSum_mul_left _ _).symm
  rw [hL, hR, finSum_swap]
  apply finSum_congr; intro u
  apply finSum_congr; intro t
  exact Int.mul_assoc (A i u) (B u t) (C t j)

/-- T2: Left and right matrix identity laws. -/
theorem matMul_id_left {m n : Nat} (A : Mat m n) : matMul (matId m) A = A := by
  funext i j; exact finSum_delta_left i (fun t => A t j)

theorem matMul_id_right {m n : Nat} (A : Mat m n) : matMul A (matId n) = A := by
  funext i j; exact finSum_delta_right j (fun t => A i t)

theorem matMul_zero_right {m k n : Nat} (A : Mat m k) : matMul A (matZero k n) = matZero m n := by
  funext i j
  simp only [matMul, matZero]
  rw [finSum_congr (g := fun _ => 0) (fun t => Int.mul_zero (A i t))]
  exact finSum_zero k

theorem matMul_sub_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub]
  rw [finSum_congr (g := fun t => A i t * C t j - B i t * C t j) (fun t => Int.sub_mul (A i t) (B i t) (C t j))]
  exact finSum_sub (fun t => A i t * C t j) (fun t => B i t * C t j)

theorem matMul_sub_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub]
  rw [finSum_congr (g := fun t => A i t * B t j - A i t * C t j) (fun t => Int.mul_sub (A i t) (B t j) (C t j))]
  exact finSum_sub (fun t => A i t * B t j) (fun t => A i t * C t j)

theorem matSub_self {m n : Nat} (A : Mat m n) : matSub A A = matZero m n := by
  funext i j; simp [matSub, matZero]

/-- T3: Transpose identities `(AB)^T = B^T A^T` and null-space projector symmetry `P_0^T = P_0`. -/
theorem matT_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matT (matMul A B) = matMul (matT B) (matT A) := by
  funext i j
  simp only [matT, matMul]
  apply finSum_congr; intro t
  exact Int.mul_comm (A j t) (B t i)

def nullspaceProjector {d k : Nat} (V : Mat d k) : Mat d d :=
  matSub (matId d) (matMul V (matT V))

theorem projector_symmetric {d k : Nat} (V : Mat d k) :
    matT (nullspaceProjector V) = nullspaceProjector V := by
  funext i j
  simp only [nullspaceProjector, matT, matSub, matId, matMul]
  have hid : (if j = i then (1 : Int) else 0) = (if i = j then 1 else 0) := by
    by_cases h : i = j
    · subst h; simp
    · have hji : j ≠ i := Ne.symm h
      simp [h, hji]
  have hmul : finSum (fun t : Fin k => V j t * V i t) = finSum (fun t : Fin k => V i t * V j t) := by
    apply finSum_congr; intro t; exact Int.mul_comm (V j t) (V i t)
  rw [hid, hmul]

/-- T4: Exact Null-Space Annihilation: if `V^T V = I_k`, then `P_0 V = 0`. -/
theorem projector_annihilates_basis {d k : Nat} (V : Mat d k) (h_orth : matMul (matT V) V = matId k) :
    matMul (nullspaceProjector V) V = matZero d k := by
  unfold nullspaceProjector
  rw [matMul_sub_left, matMul_id_left, matMul_assoc, h_orth, matMul_id_right, matSub_self]

/-- T5: Exact Projector Idempotence: if `V^T V = I_k`, then `P_0 P_0 = P_0`. -/
theorem projector_idempotent {d k : Nat} (V : Mat d k) (h_orth : matMul (matT V) V = matId k) :
    matMul (nullspaceProjector V) (nullspaceProjector V) = nullspaceProjector V := by
  unfold nullspaceProjector
  rw [matMul_sub_right, matMul_id_right]
  have hzero : matMul (matSub (matId d) (matMul V (matT V))) (matMul V (matT V)) = matZero d d := by
    rw [← matMul_assoc]
    have hpa : matMul (matSub (matId d) (matMul V (matT V))) V = matZero d k :=
      projector_annihilates_basis V h_orth
    rw [hpa]
    funext i j
    simp only [matMul, matZero]
    rw [finSum_congr (g := fun _ => 0) (fun t => Int.zero_mul (matT V t j))]
    exact finSum_zero k
  rw [hzero]
  funext i j
  simp [matSub, matZero]

/-- T6: Associative LoRA Projection Identity: `(s B)(A P_0) = ((s B) A) P_0` for arbitrary `d, r`. -/
theorem lora_nullspace_associative_identity {d r : Nat} (s : Int) (B : Mat d r) (A : Mat r d) (P0 : Mat d d) :
    matMul (matScale s B) (matMul A P0) = matMul (matMul (matScale s B) A) P0 := by
  exact (matMul_assoc (matScale s B) A P0).symm

/-- T7: Matrix-Level Single-Layer Null-Space Invariance: `(s B)(A P_0) V = 0` for all `V` with `V^T V = I_k`. -/
theorem lora_nullspace_annihilates_calibration_matrix
    {d r k : Nat} (s : Int) (B : Mat d r) (A : Mat r d) (V : Mat d k)
    (h_orth : matMul (matT V) V = matId k) :
    matMul (matMul (matScale s B) (matMul A (nullspaceProjector V))) V = matZero d k := by
  rw [lora_nullspace_associative_identity, matMul_assoc, projector_annihilates_basis V h_orth, matMul_zero_right]

/-- T8: Invariance extends to every linear combination `X = V C` in the column span of `V`. -/
theorem lora_nullspace_annihilates_colspan
    {d r k m : Nat} (s : Int) (B : Mat d r) (A : Mat r d) (V : Mat d k) (C : Mat k m)
    (h_orth : matMul (matT V) V = matId k) :
    matMul (matMul (matScale s B) (matMul A (nullspaceProjector V))) (matMul V C) = matZero d m := by
  rw [← matMul_assoc, lora_nullspace_annihilates_calibration_matrix s B A V h_orth]
  funext i j
  simp only [matMul, matZero]
  rw [finSum_congr (g := fun _ => 0) (fun t => Int.zero_mul (C t j))]
  exact finSum_zero k

-- ============================================================================
-- True Signed-Integer Vector L2 JEPA Energy & VICReg / Margin Algebra
-- ============================================================================

def vecL2Sq {d : Nat} (z_p z_t : Vec d) : Int :=
  finSum (fun i => (z_p i - z_t i) * (z_p i - z_t i))

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    omega

theorem int_sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    cases Int.mul_eq_zero.mp h with
    | inl hx => exact hx
    | inr hx => exact hx
  · intro h; subst h; rfl

/-- T9: Vector L2 JEPA energy over `Int^d` (no `Nat` truncation) is strictly non-negative. -/
theorem vec_l2_sq_nonneg {d : Nat} (z_p z_t : Vec d) : 0 ≤ vecL2Sq z_p z_t := by
  exact finSum_nonneg _ (fun i => int_sq_nonneg (z_p i - z_t i))

/-- T10: Vector L2 JEPA energy equals zero if and only if `z_p = z_t` coordinate-wise. -/
theorem vec_l2_sq_eq_zero_iff {d : Nat} (z_p z_t : Vec d) : vecL2Sq z_p z_t = 0 ↔ z_p = z_t := by
  unfold vecL2Sq
  rw [finSum_eq_zero_iff_of_nonneg _ (fun i => int_sq_nonneg (z_p i - z_t i))]
  constructor
  · intro hall
    funext i
    have hsub : z_p i - z_t i = 0 := (int_sq_eq_zero_iff (z_p i - z_t i)).mp (hall i)
    omega
  · intro heq i
    subst heq
    simp

/-- T11: Signed VICReg Variance Hinge Floor (`max(0, γ - σ) = 0 ↔ σ ≥ γ`). -/
theorem vicreg_variance_hinge_exact (gamma sigma_j : Int) :
    (if 0 ≤ gamma - sigma_j then gamma - sigma_j else 0) = 0 ↔ gamma ≤ sigma_j := by
  split <;> omega

/-- T12: Signed Contrastive Epistemic-Trap Margin Separation (`max(0, m + E_valid - E_trap) = 0 ↔ E_valid + m ≤ E_trap`). -/
theorem epistemic_trap_margin_exact (e_valid e_trap margin : Int) :
    (if 0 ≤ margin + e_valid - e_trap then margin + e_valid - e_trap else 0) = 0 ↔
      e_valid + margin ≤ e_trap := by
  split <;> omega

#print axioms matMul_assoc
#print axioms projector_symmetric
#print axioms projector_annihilates_basis
#print axioms projector_idempotent
#print axioms lora_nullspace_associative_identity
#print axioms lora_nullspace_annihilates_calibration_matrix
#print axioms lora_nullspace_annihilates_colspan
#print axioms vec_l2_sq_nonneg
#print axioms vec_l2_sq_eq_zero_iff
#print axioms vicreg_variance_hinge_exact
#print axioms epistemic_trap_margin_exact

end HiveMind.JepaLeanMMLeCunSpec
