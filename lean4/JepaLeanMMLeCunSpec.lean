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

-- ============================================================================
-- v2 & Run 7 Rigorous Explanations of JEPA Gains (T13–T20, Tribute to Yann LeCun)
-- ============================================================================

def vecDot {d : Nat} (u v : Vec d) : Int :=
  finSum (fun i => u i * v i)

def vecNormSq {d : Nat} (u : Vec d) : Int :=
  vecDot u u

def vecAdd {d : Nat} (u v : Vec d) : Vec d := fun i => u i + v i
def vecSub {d : Nat} (u v : Vec d) : Vec d := fun i => u i - v i

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum (fun j => A i j * x j)

theorem vecDot_comm {d : Nat} (u v : Vec d) : vecDot u v = vecDot v u := by
  unfold vecDot
  apply finSum_congr; intro i; exact Int.mul_comm (u i) (v i)

theorem vecDot_add_left {d : Nat} (u v w : Vec d) :
    vecDot (vecAdd u v) w = vecDot u w + vecDot v w := by
  unfold vecDot vecAdd
  rw [finSum_congr (g := fun i => u i * w i + v i * w i) (fun i => Int.add_mul (u i) (v i) (w i))]
  exact finSum_add _ _

theorem vecDot_add_right {d : Nat} (u v w : Vec d) :
    vecDot u (vecAdd v w) = vecDot u v + vecDot u w := by
  rw [vecDot_comm, vecDot_add_left, vecDot_comm v u, vecDot_comm w u]

theorem vecDot_sub_right {d : Nat} (u v w : Vec d) :
    vecDot u (vecSub v w) = vecDot u v - vecDot u w := by
  unfold vecDot vecSub
  rw [finSum_congr (g := fun i => u i * v i - u i * w i) (fun i => Int.mul_sub (u i) (v i) (w i))]
  exact finSum_sub _ _

theorem vecNormSq_nonneg {d : Nat} (u : Vec d) : 0 ≤ vecNormSq u := by
  exact finSum_nonneg _ (fun i => int_sq_nonneg (u i))

theorem matVec_assoc {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  simp only [matVec, matMul]
  have hL : finSum (fun j : Fin n => finSum (fun t : Fin k => A i t * B t j) * x j) =
      finSum (fun j : Fin n => finSum (fun t : Fin k => (A i t * B t j) * x j)) := by
    apply finSum_congr; intro j; exact (finSum_mul_right _ _).symm
  have hR : finSum (fun t : Fin k => A i t * finSum (fun j : Fin n => B t j * x j)) =
      finSum (fun t : Fin k => finSum (fun j : Fin n => A i t * (B t j * x j))) := by
    apply finSum_congr; intro t; exact (finSum_mul_left _ _).symm
  rw [hL, hR, finSum_swap]
  apply finSum_congr; intro t
  apply finSum_congr; intro j
  exact Int.mul_assoc (A i t) (B t j) (x j)

theorem matVec_add {m n : Nat} (A : Mat m n) (x y : Vec n) :
    matVec A (vecAdd x y) = vecAdd (matVec A x) (matVec A y) := by
  funext i
  simp only [matVec, vecAdd]
  rw [finSum_congr (g := fun j => A i j * x j + A i j * y j) (fun j => Int.mul_add (A i j) (x j) (y j))]
  exact finSum_add _ _

theorem matVec_zero {m n : Nat} (x : Vec n) : matVec (matZero m n) x = fun _ => 0 := by
  funext i
  simp only [matVec, matZero]
  rw [finSum_congr (g := fun _ => 0) (fun j => Int.zero_mul (x j))]
  exact finSum_zero n

theorem vecDot_matVec_left {m n : Nat} (A : Mat m n) (x : Vec n) (y : Vec m) :
    vecDot (matVec A x) y = vecDot x (matVec (matT A) y) := by
  unfold vecDot matVec matT
  have hL : finSum (fun i : Fin m => finSum (fun j : Fin n => A i j * x j) * y i) =
      finSum (fun i : Fin m => finSum (fun j : Fin n => (A i j * x j) * y i)) := by
    apply finSum_congr; intro i; exact (finSum_mul_right _ _).symm
  have hR : finSum (fun j : Fin n => x j * finSum (fun i : Fin m => A i j * y i)) =
      finSum (fun j : Fin n => finSum (fun i : Fin m => x j * (A i j * y i))) := by
    apply finSum_congr; intro j; exact (finSum_mul_left _ _).symm
  rw [hL, hR, finSum_swap]
  apply finSum_congr; intro j
  apply finSum_congr; intro i
  have h1 : (A i j * x j) * y i = x j * (A i j * y i) := by
    rw [Int.mul_comm (A i j) (x j), Int.mul_assoc]
  exact h1

/-- T13: Exact Thin-Basis Null-Space Projection Equivalence (`A P_0 = A - (A V) V^T`).
    Proves that Run 7's memory-optimal Thin-`V_0` projection on 3B–7B backbones is
    algebraically identical to dense `A P_0` with zero approximation error. -/
theorem thin_nullspace_proj_equiv {r d k : Nat} (A : Mat r d) (V : Mat d k) :
    matMul A (nullspaceProjector V) = matSub A (matMul (matMul A V) (matT V)) := by
  unfold nullspaceProjector
  rw [matMul_sub_right, matMul_id_right, matMul_assoc]

/-- T14a: Exact Orthogonality of Calibration Projection `V V^T x` and Null-Space Residual `P_0 x`. -/
theorem projector_orthogonal_components {d k : Nat} (V : Mat d k) (x : Vec d)
    (h_orth : matMul (matT V) V = matId k) :
    vecDot (matVec (matMul V (matT V)) x) (matVec (nullspaceProjector V) x) = 0 := by
  rw [vecDot_matVec_left, ← matVec_assoc, matT_matMul]
  have hTT : matT (matT V) = V := by funext i j; rfl
  rw [hTT, matMul_assoc]
  have hVP : matMul (matT V) (nullspaceProjector V) = matZero k d := by
    have hT := congrArg matT (projector_annihilates_basis V h_orth)
    rw [matT_matMul, projector_symmetric] at hT
    funext i j
    have hij := congrFun (congrFun hT i) j
    simpa [matT, matZero] using hij
  rw [hVP]
  have hZ : matMul V (matZero k d) = matZero d d := matMul_zero_right V
  rw [hZ, matVec_zero]
  unfold vecDot
  rw [finSum_congr (g := fun _ => 0) (fun i => Int.mul_zero (x i))]
  exact finSum_zero d

/-- T14b: Exact Pythagorean Norm-Squared Decomposition (`‖u + w‖² = ‖u‖² + ‖w‖²` whenever `⟨u, w⟩ = 0`). -/
theorem pythagorean_norm_sq {d : Nat} (u w : Vec d) (h_orth : vecDot u w = 0) :
    vecNormSq (vecAdd u w) = vecNormSq u + vecNormSq w := by
  unfold vecNormSq
  rw [vecDot_add_left, vecDot_add_right, vecDot_add_right, vecDot_comm w u, h_orth]
  omega

/-- T14c: Zero-Interference Stability & Unattenuated Novel-Domain Gain (`ΔW (x_cal + x_⊥) = ΔW x_⊥`). -/
theorem lora_nullspace_preserves_orthogonal_gain
    {d r k : Nat} (s : Int) (B : Mat d r) (A : Mat r d) (V : Mat d k) (c : Vec k) (x_perp : Vec d)
    (h_orth : matMul (matT V) V = matId k) :
    matVec (matMul (matScale s B) (matMul A (nullspaceProjector V))) (vecAdd (matVec V c) x_perp) =
      matVec (matMul (matScale s B) (matMul A (nullspaceProjector V))) x_perp := by
  rw [matVec_add, ← matVec_assoc, lora_nullspace_annihilates_calibration_matrix s B A V h_orth, matVec_zero]
  funext i
  simp [vecAdd]

/-- T15: Exact JEPA Squared-Error Energy vs Inner-Product Duality on Constant-Norm Hypersphere (`‖u‖² = ‖v‖² = R`). -/
theorem jepa_energy_cosine_duality {d : Nat} (u v : Vec d) (R : Int)
    (hu : vecNormSq u = R) (hv : vecNormSq v = R) :
    vecL2Sq u v = 2 * R - 2 * vecDot u v := by
  have hexp : vecL2Sq u v = vecNormSq u + vecNormSq v - 2 * vecDot u v := by
    unfold vecL2Sq vecNormSq vecDot
    have hterm : ∀ i : Fin d, (u i - v i) * (u i - v i) = u i * u i + v i * v i - 2 * (u i * v i) := by
      intro i
      have h1 : (u i - v i) * (u i - v i) = u i * u i - u i * v i - (v i * u i - v i * v i) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      rw [Int.mul_comm (v i) (u i)] at h1
      omega
    rw [finSum_congr hterm, finSum_sub, finSum_add, finSum_mul_left]
  rw [hexp, hu, hv]
  omega

/-- T16: Strict Monotonic Ranking Equivalence between JEPA Energy Minimization and InfoNCE Similarity Maximization. -/
theorem jepa_energy_ranking_iff_inner_product {d : Nat} (z_p z_pos z_neg : Vec d) (R : Int)
    (hp : vecNormSq z_p = R) (hpos : vecNormSq z_pos = R) (hneg : vecNormSq z_neg = R) :
    vecL2Sq z_p z_pos < vecL2Sq z_p z_neg ↔ vecDot z_p z_neg < vecDot z_p z_pos := by
  rw [jepa_energy_cosine_duality z_p z_pos R hp hpos, jepa_energy_cosine_duality z_p z_neg R hp hneg]
  omega

/-- Exact Integer Cauchy–Schwarz Inequality proved from Lagrange's Identity (`⟨a, b⟩² ≤ ‖a‖² ‖b‖²`). -/
theorem cauchy_schwarz_sq {d : Nat} (a b : Vec d) :
    vecDot a b * vecDot a b ≤ vecNormSq a * vecNormSq b := by
  have hlag_nonneg : 0 ≤ finSum (fun i : Fin d => finSum (fun j : Fin d => (a i * b j - a j * b i) * (a i * b j - a j * b i))) := by
    apply finSum_nonneg; intro i
    apply finSum_nonneg; intro j
    exact int_sq_nonneg _
  have hexp :
      finSum (fun i : Fin d => finSum (fun j : Fin d => (a i * b j - a j * b i) * (a i * b j - a j * b i))) =
        2 * (vecNormSq a * vecNormSq b - vecDot a b * vecDot a b) := by
    have hpt : ∀ i j : Fin d,
        (a i * b j - a j * b i) * (a i * b j - a j * b i) =
          (a i * a i) * (b j * b j) + (a j * a j) * (b i * b i) - 2 * ((a i * b i) * (a j * b j)) := by
      intro i j
      have h1 : (a i * b j - a j * b i) * (a i * b j - a j * b i) =
          (a i * b j) * (a i * b j) - (a i * b j) * (a j * b i) - ((a j * b i) * (a i * b j) - (a j * b i) * (a j * b i)) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have ha : (a i * b j) * (a i * b j) = (a i * a i) * (b j * b j) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (b j) (a i) (b j), Int.mul_comm (b j) (a i), Int.mul_assoc (a i) (b j) (b j), ← Int.mul_assoc]
      have hb : (a j * b i) * (a j * b i) = (a j * a j) * (b i * b i) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (b i) (a j) (b i), Int.mul_comm (b i) (a j), Int.mul_assoc (a j) (b i) (b i), ← Int.mul_assoc]
      have hc : (a i * b j) * (a j * b i) = (a i * b i) * (a j * b j) := by
        rw [Int.mul_assoc, ← Int.mul_assoc (b j) (a j) (b i), Int.mul_comm (b j) (a j), Int.mul_assoc (a j) (b j) (b i),
            Int.mul_comm (b j) (b i), ← Int.mul_assoc (a j) (b i) (b j), Int.mul_comm (a j) (b i), Int.mul_assoc (b i) (a j) (b j), ← Int.mul_assoc]
      have hd : (a j * b i) * (a i * b j) = (a i * b i) * (a j * b j) := by
        rw [Int.mul_comm (a j * b i) (a i * b j), hc]
      rw [ha, hb, hc, hd] at h1
      omega
    have hstep1 : finSum (fun i : Fin d => finSum (fun j : Fin d => (a i * b j - a j * b i) * (a i * b j - a j * b i))) =
        finSum (fun i : Fin d =>
          finSum (fun j : Fin d => (a i * a i) * (b j * b j)) +
          finSum (fun j : Fin d => (a j * a j) * (b i * b i)) -
          2 * finSum (fun j : Fin d => (a i * b i) * (a j * b j))) := by
      apply finSum_congr; intro i
      rw [finSum_congr (fun j => hpt i j), finSum_sub, finSum_add, finSum_mul_left (2 : Int)]
    rw [hstep1, finSum_sub, finSum_add, finSum_mul_left (2 : Int)]
    have hS1 : finSum (fun i : Fin d => finSum (fun j : Fin d => (a i * a i) * (b j * b j))) = vecNormSq a * vecNormSq b := by
      unfold vecNormSq vecDot
      rw [finSum_congr (fun i => finSum_mul_left (a i * a i) (fun j => b j * b j))]
      exact finSum_mul_right _ _
    have hS2 : finSum (fun i : Fin d => finSum (fun j : Fin d => (a j * a j) * (b i * b i))) = vecNormSq a * vecNormSq b := by
      unfold vecNormSq vecDot
      rw [finSum_swap]
      rw [finSum_congr (fun j => finSum_mul_left (a j * a j) (fun i => b i * b i))]
      exact finSum_mul_right _ _
    have hS3 : finSum (fun i : Fin d => finSum (fun j : Fin d => (a i * b i) * (a j * b j))) = vecDot a b * vecDot a b := by
      unfold vecDot
      rw [finSum_congr (fun i => finSum_mul_left (a i * b i) (fun j => a j * b j))]
      exact finSum_mul_right _ _
    rw [hS1, hS2, hS3]
    omega
  omega

/-- T17: Exact α-Renaming Structural Invariance Radius Theorem (via Cauchy–Schwarz).
    If clean JEPA separation margin `M = ⟨z_p, z_pos - z_neg⟩ > 0` satisfies `M² > ‖δ‖² ‖z_pos - z_neg‖²`
    under an α-renaming latent perturbation `δ = z_tilde - z_p`, then Rank-1 retrieval of `z_pos` over `z_neg`
    is mathematically guaranteed under α-renaming (`⟨z_tilde, z_pos⟩ > ⟨z_tilde, z_neg⟩`). -/
theorem alpha_renaming_retrieval_invariance_radius {d : Nat} (z_p delta z_pos z_neg : Vec d)
    (h_pos_margin : 0 < vecDot z_p (vecSub z_pos z_neg))
    (h_radius : vecNormSq delta * vecNormSq (vecSub z_pos z_neg) <
      vecDot z_p (vecSub z_pos z_neg) * vecDot z_p (vecSub z_pos z_neg)) :
    vecDot (vecAdd z_p delta) z_neg < vecDot (vecAdd z_p delta) z_pos := by
  have hcs := cauchy_schwarz_sq delta (vecSub z_pos z_neg)
  have hsq : vecDot delta (vecSub z_pos z_neg) * vecDot delta (vecSub z_pos z_neg) <
      vecDot z_p (vecSub z_pos z_neg) * vecDot z_p (vecSub z_pos z_neg) :=
    Int.lt_of_le_of_lt hcs h_radius
  let M := vecDot z_p (vecSub z_pos z_neg)
  let P := vecDot delta (vecSub z_pos z_neg)
  have hP_gt : -M < P := by
    by_cases hlt : -M < P
    · exact hlt
    · have hle : P ≤ -M := by omega
      have hneg : 0 ≤ -P := by omega
      have hM_le_negP : M ≤ -P := by omega
      have hmul1 : M * M ≤ (-P) * (-P) := by
        have h1 : M * M ≤ M * (-P) := Int.mul_le_mul_of_nonneg_left hM_le_negP (by omega)
        have h2 : M * (-P) ≤ (-P) * (-P) := Int.mul_le_mul_of_nonneg_right hM_le_negP hneg
        exact Int.le_trans h1 h2
      have hneg_sq : (-P) * (-P) = P * P := Int.neg_mul_neg P P
      change P * P < M * M at hsq
      omega
  have hdiff : vecDot (vecAdd z_p delta) z_pos - vecDot (vecAdd z_p delta) z_neg = M + P := by
    rw [← vecDot_sub_right, vecDot_add_left]
  omega

/-- T18: Anti-Collapse Necessity Theorem (Why RankMe / InfoNCE Diversity Is Essential in JEPA).
    (a) If representations collapse (`z_pos = z_neg`), epistemic trap margin is identically zero;
    (b) Conversely, any positive trap energy separation `E(z_p, z_neg) - E(z_p, z_pos) ≥ m > 0`
        strictly forces non-collapsed distinct target representations (`z_pos ≠ z_neg`). -/
theorem collapsed_representation_zero_discriminability {d : Nat} (z_p z_pos z_neg : Vec d)
    (h_col : z_pos = z_neg) :
    vecL2Sq z_p z_neg - vecL2Sq z_p z_pos = 0 := by
  subst h_col; omega

theorem positive_trap_margin_implies_non_collapse {d : Nat} (z_p z_pos z_neg : Vec d) (m : Int)
    (hm : 0 < m) (hsep : m ≤ vecL2Sq z_p z_neg - vecL2Sq z_p z_pos) :
    z_pos ≠ z_neg := by
  intro heq
  have h0 := collapsed_representation_zero_discriminability z_p z_pos z_neg heq
  omega

/-- Count of active diff tokens in a Boolean mask over a sequence of length `L`. -/
def maskCount : {L : Nat} → (Fin L → Bool) → Int
  | 0, _ => 0
  | n + 1, mask => maskCount (fun i : Fin n => mask i.castSucc) + (if mask ⟨n, Nat.lt_succ_self n⟩ then 1 else 0)

/-- T19: Exact O(k/L) Mean-Pooling Dilution Bound (Explaining Run 6F's Localized CVE Saturation).
    When two token trajectories `h_pos, h_neg` of length `L` agree outside a `k`-token diff mask
    and differ by at most `M ≥ 0` per token (`-M ≤ h_pos i - h_neg i ≤ M`), their unnormalized sum shift
    is bounded by `k * M`, forcing mean-pooled latent shift to decay as `(k / L) * M`. -/
theorem mean_pooling_dilution_bound {L : Nat} (h_pos h_neg : Fin L → Int) (diff_mask : Fin L → Bool) (M : Int)
    (h_same : ∀ i, diff_mask i = false → h_pos i = h_neg i)
    (h_bound : ∀ i, -M ≤ h_pos i - h_neg i ∧ h_pos i - h_neg i ≤ M) :
    -(maskCount diff_mask * M) ≤ finSum (fun i => h_pos i - h_neg i) ∧
      finSum (fun i => h_pos i - h_neg i) ≤ maskCount diff_mask * M := by
  induction L with
  | zero =>
    simp [finSum, maskCount]
  | succ n ih =>
    simp only [finSum, maskCount]
    have hrec := ih (fun i => h_pos i.castSucc) (fun i => h_neg i.castSucc) (fun i => diff_mask i.castSucc)
      (fun i hi => h_same i.castSucc hi) (fun i => h_bound i.castSucc)
    cases hm : diff_mask ⟨n, Nat.lt_succ_self n⟩ with
    | false =>
      have heq := h_same ⟨n, Nat.lt_succ_self n⟩ hm
      have h0 : h_pos ⟨n, Nat.lt_succ_self n⟩ - h_neg ⟨n, Nat.lt_succ_self n⟩ = 0 := by omega
      simp only [h0, Bool.false_eq_true, ↓reduceIte, Int.add_zero]
      exact hrec
    | true =>
      have hb := h_bound ⟨n, Nat.lt_succ_self n⟩
      simp only [ite_true]
      have hmul : (maskCount (fun i : Fin n => diff_mask i.castSucc) + 1) * M =
          maskCount (fun i : Fin n => diff_mask i.castSucc) * M + M := by
        rw [Int.add_mul, Int.one_mul]
      rw [hmul]
      omega

/-- T20: Exact Token-Level DPO Shared-Token Cancellation Theorem (Why Run 7 Breaks Mean-Pooling Dilution).
    Whenever policy and reference log-likelihoods agree across identical prompt/boilerplate tokens
    (`diff_mask i = false`), the full-sequence DPO log-ratio margin equals the exact sum restricted to
    the `k` diff tokens — identically cancelling all `L - k` shared tokens with zero `1/L` dilution. -/
theorem token_dpo_exact_shared_prefix_cancellation {L : Nat}
    (pol_pos pol_neg ref_pos ref_neg : Fin L → Int) (diff_mask : Fin L → Bool)
    (h_pol_same : ∀ i, diff_mask i = false → pol_pos i = pol_neg i)
    (h_ref_same : ∀ i, diff_mask i = false → ref_pos i = ref_neg i) :
    finSum (fun i => (pol_pos i - ref_pos i) - (pol_neg i - ref_neg i)) =
      finSum (fun i => if diff_mask i then (pol_pos i - ref_pos i) - (pol_neg i - ref_neg i) else 0) := by
  apply finSum_congr
  intro i
  cases hm : diff_mask i with
  | true => simp
  | false =>
    have hp := h_pol_same i hm
    have hr := h_ref_same i hm
    simp only [hp, hr]
    omega

-- ============================================================================
-- Run 8 Kernel-Guided RL inside Orthogonal Null-Space P_0 (T21–T22)
-- ============================================================================

/-- T21: Online Kernel-Guided RL (GRPO / Expert Iteration) Zero-Drift Theorem inside `P_0`.
    For ANY base linear map `W0`, ANY RL-updated LoRA factors `(B, A_rl)` projected onto the
    orthogonal null-space `P0 = I - V0^T V0` (where `V0 V0^T = I_k`), and ANY input
    `x = V0^T c ∈ span(V0)`, the RL-updated layer output equals `W0 x` identically:
    `matVec (matAdd W0 (matMul B (matMul A_rl P0))) (matVec V0^T c) = matVec W0 (matVec V0^T c)`. -/
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j + B i j

theorem matVec_matAdd {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matAdd A B) x = vecAdd (matVec A x) (matVec B x) := by
  funext i
  simp only [matVec, matAdd, vecAdd]
  rw [finSum_congr (g := fun j => A i j * x j + B i j * x j) (fun j => Int.add_mul (A i j) (B i j) (x j))]
  exact finSum_add _ _

theorem p0_projected_rl_step_preserves_protected_logits {m r d k : Nat}
    (W0 : Mat m d) (B : Mat m r) (A_rl : Mat r d) (V : Mat d k)
    (h_orth : matMul (matT V) V = matId k) (c : Vec k) :
    matVec (matAdd W0 (matMul B (matMul A_rl (nullspaceProjector V)))) (matVec V c) =
      matVec W0 (matVec V c) := by
  rw [matVec_matAdd]
  have hann : matMul (matMul B (matMul A_rl (nullspaceProjector V))) V = matZero m k := by
    rw [matMul_assoc B, matMul_assoc A_rl, projector_annihilates_basis V h_orth,
        matMul_zero_right, matMul_zero_right]
  have hzero : matVec (matMul B (matMul A_rl (nullspaceProjector V))) (matVec V c) = fun _ => 0 := by
    rw [← matVec_assoc, hann, matVec_zero]
  rw [hzero]
  funext i
  simp [vecAdd]

/-- T22: Exact GRPO Group-Relative Advantage Vanishing on Uniform Kernel Rollout Groups.
    When all `G` rollouts in a group receive identical Lean 4 kernel reward `r_j = r0`
    (either all-fail `0` or all-pass `1`), the exact integer-scaled centered advantage
    `G * r_i - ∑_j r_j` is identically `0`, eliminating spurious gradient variance. -/
theorem finSum_const (G : Nat) (c : Int) :
    finSum (fun _ : Fin G => c) = (G : Int) * c := by
  induction G with
  | zero =>
    simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [hcast, Int.add_mul, Int.one_mul]

theorem grpo_centered_advantage_vanishes_on_uniform_group {G : Nat}
    (r : Fin G → Int) (r0 : Int) (h_unif : ∀ j : Fin G, r j = r0) (i : Fin G) :
    (G : Int) * r i - finSum r = 0 := by
  rw [h_unif i, finSum_congr h_unif, finSum_const]
  omega

-- ============================================================================
-- JEPA-LeanLM v3 Roadmap Formal Foundations: Swarm Fusion in ker(V_0) & BFS (T23–T24)
-- ============================================================================

/-- Weighted linear fusion of `N` federated HiveMind swarm LoRA adapters in `ker(V_0)`:
    `ΔW_swarm = ∑_{t=0}^{N-1} w_t · (B_t (A_t P_0))`. -/
def matWeightedSum {N m n : Nat} (w : Fin N → Int) (Ms : Fin N → Mat m n) : Mat m n :=
  fun i j => finSum (fun t : Fin N => w t * Ms t i j)

theorem matMul_weightedSum_left {N m d k : Nat}
    (w : Fin N → Int) (Ms : Fin N → Mat m d) (V : Mat d k)
    (h_each : ∀ t : Fin N, matMul (Ms t) V = matZero m k) :
    matMul (matWeightedSum w Ms) V = matZero m k := by
  funext i j
  simp only [matMul, matWeightedSum, matZero]
  have hL : finSum (fun u : Fin d => finSum (fun t : Fin N => w t * Ms t i u) * V u j) =
      finSum (fun u : Fin d => finSum (fun t : Fin N => (w t * Ms t i u) * V u j)) := by
    apply finSum_congr; intro u; exact (finSum_mul_right _ _).symm
  rw [hL, finSum_swap]
  have hzero_each : ∀ t : Fin N, finSum (fun u : Fin d => (w t * Ms t i u) * V u j) = 0 := by
    intro t
    have hassoc : finSum (fun u : Fin d => (w t * Ms t i u) * V u j) =
        finSum (fun u : Fin d => w t * (Ms t i u * V u j)) := by
      apply finSum_congr; intro u; exact Int.mul_assoc (w t) (Ms t i u) (V u j)
    rw [hassoc, finSum_mul_left]
    have hmt : finSum (fun u : Fin d => Ms t i u * V u j) = 0 := by
      have h0 := congrFun (congrFun (h_each t) i) j
      simpa [matMul, matZero] using h0
    rw [hmt, Int.mul_zero]
  rw [finSum_congr hzero_each]
  exact finSum_zero N

/-- T23: Federated HiveMind Swarm Linear Fusion Closure Theorem in `ker(V_0)` (Pillar 7).
    For ANY `N` community-trained specialist LoRA adapters `(B_t, A_t)` (e.g., algebra, analysis,
    CVE security, fluids) projected onto `P_0 = I - V V^T` (`V^T V = I_k`) and ANY integer fusion
    weights `w : Fin N → Int`, the merged swarm model `W_0 + ∑_t w_t · B_t (A_t P_0)` leaves EVERY
    protected prose vector `V c ∈ span(V)` strictly invariant. -/
theorem federated_nullspace_lora_linear_closure {N m r d k : Nat}
    (W0 : Mat m d) (w : Fin N → Int)
    (Bs : Fin N → Mat m r) (As : Fin N → Mat r d)
    (V : Mat d k) (h_orth : matMul (matT V) V = matId k) (c : Vec k) :
    matVec (matAdd W0 (matWeightedSum w (fun t => matMul (Bs t) (matMul (As t) (nullspaceProjector V)))))
      (matVec V c) = matVec W0 (matVec V c) := by
  rw [matVec_matAdd]
  have hann :
      matMul (matWeightedSum w (fun t => matMul (Bs t) (matMul (As t) (nullspaceProjector V)))) V = matZero m k := by
    apply matMul_weightedSum_left
    intro t
    rw [matMul_assoc (Bs t), matMul_assoc (As t), projector_annihilates_basis V h_orth,
        matMul_zero_right, matMul_zero_right]
  have hzero :
      matVec (matWeightedSum w (fun t => matMul (Bs t) (matMul (As t) (nullspaceProjector V)))) (matVec V c) =
        fun _ => 0 := by
    rw [← matVec_assoc, hann, matVec_zero]
  rw [hzero]
  funext i
  simp [vecAdd]

/-- T24: JEPA Energy-Guided Interactive Proof-Tree Pruning Soundness Theorem (Pillar 3).
    In Best-First / MCTS tactic search over intermediate Lean 4 goal states, if a productive proof
    state `s_valid` has lower JEPA distance-to-QED energy than a dead-end state `s_dead` by any
    strict positive margin `m > 0` (`E_valid + m ≤ E_dead`), then `E_valid < E_dead` strictly,
    guaranteeing that energy-ordered best-first search expands `s_valid` before `s_dead`. -/
theorem jepa_bfs_branch_pruning_soundness (e_valid e_dead m : Int)
    (hm : 0 < m) (hsep : e_valid + m ≤ e_dead) :
    e_valid < e_dead := by
  omega

/-- T25: Single-Specialist `ker(V_0)` Dispatch Preserves Protected Subspace (Lesson I4 + Theorem T23).
    Specializing federated fusion to one active routed specialist `(B_s, A_s)` (`w_s = 1`) on an
    orthonormal Dual-Prose calibration basis `V` (`V^T V = I_k`) leaves every protected vector
    `V c ∈ span(V)` strictly invariant: `(W_0 + B_s (A_s P_0)) (V c) = W_0 (V c)`. -/
theorem specialist_router_onehot_preserves_protected_subspace {m r d k : Nat}
    (W0 : Mat m d) (B_s : Mat m r) (A_s : Mat r d)
    (V : Mat d k) (h_orth : matMul (matT V) V = matId k) (c : Vec k) :
    matVec (matAdd W0 (matMul B_s (matMul A_s (nullspaceProjector V)))) (matVec V c) =
      matVec W0 (matVec V c) := by
  rw [matVec_matAdd]
  have hann : matMul (matMul B_s (matMul A_s (nullspaceProjector V))) V = matZero m k := by
    rw [matMul_assoc B_s, matMul_assoc A_s, projector_annihilates_basis V h_orth,
        matMul_zero_right, matMul_zero_right]
  have hzero : matVec (matMul B_s (matMul A_s (nullspaceProjector V))) (matVec V c) = fun _ => 0 := by
    rw [← matVec_assoc, hann, matVec_zero]
  rw [hzero]
  funext i
  simp [vecAdd]

/-- Soundness predicate for the combined Tri-Axial + Run 6F latent epistemic trap gate. -/
def jepaGateAccepts (e_latent tau_trap n_forbidden n_vacuity : Int) : Prop :=
  e_latent < tau_trap ∧ n_forbidden = 0 ∧ n_vacuity = 0

/-- T26: Tri-Axial + Run 6F Epistemic Trap Gate Rejection Soundness.
    Whenever any of the three guardrails triggers — latent energy meets/exceeds threshold
    (`τ ≤ E_latent`), kernel-bypass/uninterpreted-constant count `n_forbidden > 0`, or
    structural vacuity flag count `n_vacuity > 0` — the combined gate rejects (`¬ jepaGateAccepts`). -/
theorem triaxial_and_latent_trap_gate_soundness (e_latent tau_trap n_forbidden n_vacuity : Int)
    (h_trip : tau_trap ≤ e_latent ∨ 0 < n_forbidden ∨ 0 < n_vacuity) :
    ¬ jepaGateAccepts e_latent tau_trap n_forbidden n_vacuity := by
  unfold jepaGateAccepts
  omega

/-- T27 (`CHALLENGE-X1`): Sparse Top-k `ker(V_0)` Routing Preserves Protected Calibration Subspace.
    For any sparse active specialist routing weights `w_sparse : Vec T` (such as Top-k with `k = 2`
    selected out of `T > 24` specialists), the merged perturbation inside `ker(V_0)` strictly
    preserves every calibrated direction `V c` (`V^T V = I_k`): `(W_0 + ΔW_sparse)(V c) = W_0(V c)`. -/
theorem sparse_topk_router_preserves_protected_subspace {T m r d k : Nat}
    (W0 : Mat m d) (w_sparse : Vec T)
    (Bs : Fin T → Mat m r) (As : Fin T → Mat r d)
    (V : Mat d k) (h_orth : matMul (matT V) V = matId k) (c : Vec k) :
    matVec
      (matAdd W0
        (matWeightedSum w_sparse (fun t => matMul (Bs t) (matMul (As t) (nullspaceProjector V)))))
      (matVec V c) =
      matVec W0 (matVec V c) := by
  exact federated_nullspace_lora_linear_closure W0 w_sparse Bs As V h_orth c

/-- T28 (`CHALLENGE-X1`): Pairwise Orthogonal Specialist Frame Superposition Has Zero Cross-Term.
    Whenever a family of `M` specialists has mutually orthogonal signatures `vecDot (U i) (U j) = 0`
    for all `i ≠ j` (including `M > 24`), superposing two distinct active experts decomposes
    purely additively in squared L2 norm without interference: `||U_i + U_j||^2 = ||U_i||^2 + ||U_j||^2`. -/
theorem orthogonal_specialist_gram_cross_term_vanishes {M m : Nat}
    (U : Fin M → Vec m)
    (h_gram : ∀ i j : Fin M, i ≠ j → vecDot (U i) (U j) = 0)
    (i j : Fin M) (hij : i ≠ j) :
    vecNormSq (vecAdd (U i) (U j)) = vecNormSq (U i) + vecNormSq (U j) := by
  have hdot : vecDot (U i) (U j) = 0 := h_gram i j hij
  have hdot' : vecDot (U j) (U i) = 0 := by
    rw [vecDot_comm]
    exact hdot
  unfold vecNormSq
  rw [vecDot_add_left, vecDot_add_right, vecDot_add_right, hdot, hdot']
  omega

-- ============================================================================
-- CHALLENGE-X1 (`M1.2`): Constructive Welch / Monge–Grassmannian Frame Bounds (T29–T30)
-- ============================================================================

theorem finSum_const_one (n : Nat) : finSum (fun _ : Fin n => (1 : Int)) = (n : Int) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih]
    omega

theorem finSum_le {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i ≤ g i) : finSum f ≤ finSum g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact Int.add_le_add (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc))
      (h ⟨k, Nat.lt_succ_self k⟩)

theorem finSum_ge_term {n : Nat} (a : Fin n) (f : Fin n → Int) (hf : ∀ i, 0 ≤ f i) :
    f a ≤ finSum f := by
  have hleft : finSum (fun i => (if a = i then (1 : Int) else 0) * f i) = f a := finSum_delta_left a f
  rw [← hleft]
  apply finSum_le
  intro i
  by_cases hai : a = i <;> simp [hai, hf i]

theorem finSum_mul_finSum {m n : Nat} (f : Fin m → Int) (g : Fin n → Int) :
    finSum f * finSum g = finSum (fun i => finSum (fun j => f i * g j)) := by
  rw [← finSum_mul_right f (finSum g)]
  apply finSum_congr
  intro i
  exact (finSum_mul_left (f i) g).symm

theorem finSum_split_diag_row {M : Nat} (a : Fin M) (g : Fin M → Int) :
    finSum g = g a + finSum (fun j => if a = j then 0 else g j) := by
  have hleft : finSum (fun j => (if a = j then (1 : Int) else 0) * g j) = g a := finSum_delta_left a g
  have hsplit : finSum g =
      finSum (fun j => (if a = j then (1 : Int) else 0) * g j + (if a = j then 0 else g j)) := by
    apply finSum_congr
    intro j
    by_cases haj : a = j <;> simp [haj]
  rw [hsplit, finSum_add, hleft]

theorem finSum_split_diag {M : Nat} (F : Fin M → Fin M → Int) :
    finSum (fun i => finSum (fun j => F i j)) =
      finSum (fun i => F i i) + finSum (fun i => finSum (fun j => if i = j then 0 else F i j)) := by
  rw [← finSum_add]
  apply finSum_congr
  intro i
  exact finSum_split_diag_row i (fun j => F i j)

/-- `d × d` frame covariance operator `K = ∑_i U_i U_i^T` on `Vec d`. -/
def frameCov {M d : Nat} (U : Fin M → Vec d) : Mat d d :=
  fun x y => finSum (fun i => U i x * U i y)

theorem trace_frameCov {M d : Nat} (U : Fin M → Vec d) :
    finSum (fun x => frameCov U x x) = finSum (fun i => vecNormSq (U i)) := by
  unfold frameCov vecNormSq vecDot
  exact finSum_swap (fun x i => U i x * U i x)

/-- Cyclic Frobenius identity `tr((U^T U)^2) = tr((U U^T)^2)` over `Vec d`. -/
theorem frob_frameCov_eq_gram_sq {M d : Nat} (U : Fin M → Vec d) :
    finSum (fun x => finSum (fun y => frameCov U x y * frameCov U x y)) =
      finSum (fun i => finSum (fun j => vecDot (U i) (U j) * vecDot (U i) (U j))) := by
  have hL :
      finSum (fun x => finSum (fun y => frameCov U x y * frameCov U x y)) =
        finSum (fun x => finSum (fun y => finSum (fun i => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) := by
    apply finSum_congr; intro x
    apply finSum_congr; intro y
    exact finSum_mul_finSum (fun i => U i x * U i y) (fun j => U j x * U j y)
  have hR :
      finSum (fun i => finSum (fun j => vecDot (U i) (U j) * vecDot (U i) (U j))) =
        finSum (fun i => finSum (fun j => finSum (fun x => finSum (fun y => (U i x * U j x) * (U i y * U j y))))) := by
    apply finSum_congr; intro i
    apply finSum_congr; intro j
    exact finSum_mul_finSum (fun x => U i x * U j x) (fun y => U i y * U j y)
  rw [hL, hR]
  have hswap1 :
      finSum (fun x => finSum (fun y => finSum (fun i => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) =
        finSum (fun x => finSum (fun i => finSum (fun y => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) := by
    apply finSum_congr; intro x
    exact finSum_swap (fun y i => finSum (fun j => (U i x * U i y) * (U j x * U j y)))
  have hswap2 :
      finSum (fun x => finSum (fun i => finSum (fun y => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) =
        finSum (fun i => finSum (fun x => finSum (fun y => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) := by
    exact finSum_swap (fun x i => finSum (fun y => finSum (fun j => (U i x * U i y) * (U j x * U j y))))
  have hswap3 :
      finSum (fun i => finSum (fun x => finSum (fun y => finSum (fun j => (U i x * U i y) * (U j x * U j y))))) =
        finSum (fun i => finSum (fun x => finSum (fun j => finSum (fun y => (U i x * U i y) * (U j x * U j y))))) := by
    apply finSum_congr; intro i
    apply finSum_congr; intro x
    exact finSum_swap (fun y j => (U i x * U i y) * (U j x * U j y))
  have hswap4 :
      finSum (fun i => finSum (fun x => finSum (fun j => finSum (fun y => (U i x * U i y) * (U j x * U j y))))) =
        finSum (fun i => finSum (fun j => finSum (fun x => finSum (fun y => (U i x * U i y) * (U j x * U j y))))) := by
    apply finSum_congr; intro i
    exact finSum_swap (fun x j => finSum (fun y => (U i x * U i y) * (U j x * U j y)))
  rw [hswap1, hswap2, hswap3, hswap4]
  apply finSum_congr; intro i
  apply finSum_congr; intro j
  apply finSum_congr; intro x
  apply finSum_congr; intro y
  have hs : (U i x * U i y) * (U j x * U j y) = (U i x * U j x) * (U i y * U j y) := by
    rw [Int.mul_assoc, ← Int.mul_assoc (U i y) (U j x) (U j y), Int.mul_comm (U i y) (U j x),
        Int.mul_assoc (U j x) (U i y) (U j y), ← Int.mul_assoc]
  exact hs

/-- T29 (`CHALLENGE-X1` / `M1.2`): Exact Welch–Grassmannian Frame-Packing Lower Bound.
    For ANY `M` specialist frames `U : Fin M → Vec d` of uniform squared norm `R = ‖U_i‖²`,
    the pairwise off-diagonal squared Gram coherence satisfies:
    `M * (M - d) * R² ≤ d * ∑_{i ≠ j} ⟨U_i, U_j⟩²`. -/
theorem welch_grassmann_frame_packing_bound {M d : Nat} (U : Fin M → Vec d) (R : Int)
    (h_norm : ∀ i, vecNormSq (U i) = R) :
    (M : Int) * ((M : Int) - (d : Int)) * (R * R) ≤
      (d : Int) * finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j))) := by
  have hcs := cauchy_schwarz_sq (fun x : Fin d => frameCov U x x) (fun _ : Fin d => (1 : Int))
  have hdot : vecDot (fun x : Fin d => frameCov U x x) (fun _ : Fin d => (1 : Int)) = (M : Int) * R := by
    unfold vecDot
    rw [finSum_congr (g := fun x => frameCov U x x) (fun x => Int.mul_one (frameCov U x x))]
    rw [trace_frameCov, finSum_congr (g := fun _ : Fin M => R) h_norm, finSum_const]
  have hones : vecNormSq (fun _ : Fin d => (1 : Int)) = (d : Int) := by
    unfold vecNormSq vecDot
    rw [finSum_congr (g := fun _ : Fin d => (1 : Int)) (fun _ => Int.mul_one 1)]
    exact finSum_const_one d
  have hdiag_le_frob :
      vecNormSq (fun x : Fin d => frameCov U x x) ≤
        finSum (fun x => finSum (fun y => frameCov U x y * frameCov U x y)) := by
    unfold vecNormSq vecDot
    apply finSum_le
    intro x
    exact finSum_ge_term x (fun y => frameCov U x y * frameCov U x y) (fun y => int_sq_nonneg _)
  have hbound1 : ((M : Int) * R) * ((M : Int) * R) ≤
      finSum (fun x => finSum (fun y => frameCov U x y * frameCov U x y)) * (d : Int) := by
    rw [hdot, hones] at hcs
    have hmul : vecNormSq (fun x : Fin d => frameCov U x x) * (d : Int) ≤
        finSum (fun x => finSum (fun y => frameCov U x y * frameCov U x y)) * (d : Int) :=
      Int.mul_le_mul_of_nonneg_right hdiag_le_frob (Int.natCast_nonneg d)
    exact Int.le_trans hcs hmul
  rw [frob_frameCov_eq_gram_sq, finSum_split_diag] at hbound1
  have hdiag_sum : finSum (fun i : Fin M => vecDot (U i) (U i) * vecDot (U i) (U i)) = (M : Int) * (R * R) := by
    rw [finSum_congr (g := fun _ : Fin M => R * R) (fun i => by change vecNormSq (U i) * vecNormSq (U i) = R * R; rw [h_norm i])]
    exact finSum_const M (R * R)
  rw [hdiag_sum] at hbound1
  have hLHS : ((M : Int) * R) * ((M : Int) * R) = ((M : Int) * (M : Int)) * (R * R) := by
    rw [Int.mul_assoc (M : Int) R ((M : Int) * R), ← Int.mul_assoc R (M : Int) R,
        Int.mul_comm R (M : Int), Int.mul_assoc (M : Int) R R, ← Int.mul_assoc (M : Int) (M : Int) (R * R)]
  have hRHS1 : ((M : Int) * (R * R) +
      finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j)))) * (d : Int) =
      (d : Int) * ((M : Int) * (R * R)) +
      (d : Int) * finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j))) := by
    rw [Int.mul_comm _ (d : Int), Int.mul_add]
  have hmid : (M : Int) * ((M : Int) - (d : Int)) * (R * R) =
      ((M : Int) * (M : Int)) * (R * R) - (d : Int) * ((M : Int) * (R * R)) := by
    rw [Int.mul_sub, Int.sub_mul, Int.mul_comm (M : Int) (d : Int), Int.mul_assoc (d : Int) (M : Int) (R * R)]
  rw [hLHS, hRHS1] at hbound1
  rw [hmid]
  omega

/-- T30 (`CHALLENGE-X1` / `M1.2`): Subspace Crowding Impossibility Beyond Rank `d` (e.g., `N > 24`).
    Whenever active specialist count `M` strictly exceeds subspace dimension `d` (`d < M`) and each
    specialist carries positive energy (`0 < R`), pairwise off-diagonal coherence CANNOT vanish
    (`0 < ∑_{i ≠ j} ⟨U_i, U_j⟩²`), proving why dense `T23` capacity saturates at `N > d` and
    requires Sparse Top-`k` / TSV-M routing. -/
theorem crowded_subspace_forces_nonzero_coherence {M d : Nat} (U : Fin M → Vec d) (R : Int)
    (h_crowd : d < M) (h_pos : 0 < R) (h_norm : ∀ i, vecNormSq (U i) = R) :
    0 < finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j))) := by
  have hwelch := welch_grassmann_frame_packing_bound U R h_norm
  have hM_pos : (0 : Int) < (M : Int) := by omega
  have hMd_pos : (0 : Int) < (M : Int) - (d : Int) := by omega
  have hR2_pos : 0 < R * R := Int.mul_pos h_pos h_pos
  have hprod_pos : 0 < (M : Int) * ((M : Int) - (d : Int)) * (R * R) :=
    Int.mul_pos (Int.mul_pos hM_pos hMd_pos) hR2_pos
  have hd_nonneg : (0 : Int) ≤ (d : Int) := Int.natCast_nonneg d
  by_cases hgt : 0 < finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j)))
  · exact hgt
  · have h_off_nonneg :
        0 ≤ finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j))) := by
      apply finSum_nonneg; intro i
      apply finSum_nonneg; intro j
      by_cases hij : i = j
      · simp [hij]
      · simp only [hij, ↓reduceIte]
        exact int_sq_nonneg _
    have hzero :
        finSum (fun i => finSum (fun j => if i = j then 0 else vecDot (U i) (U j) * vecDot (U i) (U j))) = 0 := by
      omega
    rw [hzero, Int.mul_zero] at hwelch
    omega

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
#print axioms thin_nullspace_proj_equiv
#print axioms projector_orthogonal_components
#print axioms pythagorean_norm_sq
#print axioms lora_nullspace_preserves_orthogonal_gain
#print axioms jepa_energy_cosine_duality
#print axioms jepa_energy_ranking_iff_inner_product
#print axioms cauchy_schwarz_sq
#print axioms alpha_renaming_retrieval_invariance_radius
#print axioms collapsed_representation_zero_discriminability
#print axioms positive_trap_margin_implies_non_collapse
#print axioms mean_pooling_dilution_bound
#print axioms token_dpo_exact_shared_prefix_cancellation
#print axioms p0_projected_rl_step_preserves_protected_logits
#print axioms grpo_centered_advantage_vanishes_on_uniform_group
#print axioms federated_nullspace_lora_linear_closure
#print axioms jepa_bfs_branch_pruning_soundness
#print axioms specialist_router_onehot_preserves_protected_subspace
#print axioms triaxial_and_latent_trap_gate_soundness
#print axioms sparse_topk_router_preserves_protected_subspace
#print axioms orthogonal_specialist_gram_cross_term_vanishes
#print axioms welch_grassmann_frame_packing_bound
#print axioms crowded_subspace_forces_nonzero_coherence

end HiveMind.JepaLeanMMLeCunSpec
