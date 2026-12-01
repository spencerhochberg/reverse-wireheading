/-!
# A hand-set prime net for any number of digits, proved (Lean 4 core, no Mathlib, no sorry, no native_decide)

Checked by `../prime_net_all.py lean`. Definitions and the gate lemma (`sumTo` .. `horner_mod`) are copied unchanged from
CraftedNet97.lean. New here: the net reads D digits for any D, has a node for every m from 2 to B-1, and
`net_correct` proves it right on every n with 1 ≤ n < 10^D whenever 10^D ≤ B·B and B ≤ 10^D.
-/

def sumTo : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | k + 1, f => sumTo k f + f k

/-- rows × cols matrix W times vector v; outputs beyond `rows` are 0 -/
def mv (rows cols : Nat) (W : Nat → Nat → Int) (v : Nat → Int) : Nat → Int :=
  fun o => if o < rows then sumTo cols (fun j => W o j * v j) else 0

def relu (x : Int) : Int := if x < 0 then 0 else x

def onehot (a : Nat) : Nat → Int := fun j => if j = a then 1 else 0

def digit (n place : Nat) : Nat := n / 10 ^ place % 10

/-- W1x[k, j] = [j = k / 10]  (10p × p) -/
def W1x (k j : Nat) : Int := if j = k / 10 then 1 else 0
/-- W1y[k, j] = [j = k % 10]  (10p × 10) -/
def W1y (k j : Nat) : Int := if j = k % 10 then 1 else 0
/-- W2[o, k] = [k % p = o]  (p × 10p) -/
def W2 (p o k : Nat) : Int := if k % p = o then 1 else 0

/-- one Horner step: r ← W2 · relu(W1x · r + W1y · y − 1) -/
def gate (p : Nat) (r y : Nat → Int) : Nat → Int :=
  mv p (10 * p) (W2 p) (fun k => relu (mv (10 * p) p W1x r k + mv (10 * p) 10 W1y y k - 1))


/-! ## The generic gate lemma -/

theorem sumTo_onehot (f : Nat → Int) (i : Nat) :
    ∀ k, sumTo k (fun j => f j * onehot i j) = if i < k then f i else 0
  | 0 => by simp [sumTo]
  | k + 1 => by
    rw [sumTo, sumTo_onehot f i k]
    unfold onehot
    by_cases h1 : i < k
    · have : k ≠ i := by omega
      simp [h1, this, show i < k + 1 by omega]
    · by_cases h2 : k = i
      · subst h2; simp
      · have : ¬ i < k + 1 := by omega
        simp [h1, h2, this]

/-- hidden unit k of the gate fires exactly at k = 10a + d -/
theorem hidden_and (p a d k : Nat) (ha : a < p) (hd : d < 10) :
    relu (mv (10 * p) p W1x (onehot a) k + mv (10 * p) 10 W1y (onehot d) k - 1) = onehot (10 * a + d) k := by
  simp only [mv]
  rw [sumTo_onehot, sumTo_onehot]
  simp only [ha, hd, ite_true, W1x, W1y, onehot, relu]
  repeat' split
  all_goals omega

/-- the Horner gate, for every p > 0: (onehot a, digit d) ↦ onehot ((10a + d) % p) -/
theorem gate_onehot (p a d : Nat) (hp : 0 < p) (ha : a < p) (hd : d < 10) :
    gate p (onehot a) (onehot d) = onehot ((10 * a + d) % p) := by
  unfold gate
  simp only [hidden_and p a d _ ha hd]
  funext o
  simp only [mv]
  rw [sumTo_onehot]
  have hk : 10 * a + d < 10 * p := by omega
  have hm := Nat.mod_lt (10 * a + d) hp
  simp only [W2, onehot, hk, ite_true]
  generalize (10 * a + d) % p = m at *
  repeat' split
  all_goals omega

theorem horner_mod (x d p : Nat) : (10 * (x % p) + d) % p = (10 * x + d) % p := by
  rw [← Nat.mod_add_mod, Nat.mul_mod_mod, Nat.mod_add_mod]


/-! ## The net for any number of digits -/

/-- residue vector after reading the low k digits of n, most significant first -/
def res (p : Nat) : Nat → Nat → (Nat → Int)
  | 0, _ => onehot 0
  | k + 1, n => gate p (res p k (n / 10)) (onehot (n % 10))

/-- wire m: 1 when m divides n -/
def wire (p D n : Nat) : Int := res p D n 0

/-- how many of the low k digits of n equal those of m; each term is a weight row [j = digit of m] times a one-hot digit -/
def cnt : Nat → Nat → Nat → Int
  | 0, _, _ => 0
  | k + 1, n, m => cnt k (n / 10) (m / 10) + sumTo 10 (fun j => (if j = m % 10 then (1:Int) else 0) * onehot (n % 10) j)

/-- 1 when n is m itself -/
def isM (m D n : Nat) : Int := relu (cnt D n m - ((D : Int) - 1))

/-- node m: m divides n and n is not m -/
def node (m D n : Nat) : Int := relu (wire m D n - isM m D n)

/-- the output: 1 when some node m, 2 ≤ m < B, fires -/
def compositeOut (D B n : Nat) : Int := 1 - relu (1 - sumTo (B - 2) (fun i => node (i + 2) D n))

/-! ## Proofs -/

theorem pow_split (n k : Nat) : n % 10 ^ (k + 1) = 10 * (n / 10 % 10 ^ k) + n % 10 := by
  have h : (10:Nat) ^ (k + 1) = 10 * 10 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
  rw [h]
  have a := Nat.div_add_mod (n % (10 * 10 ^ k)) 10
  rw [Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod] at a
  exact a.symm

theorem res_correct (p : Nat) (hp : 0 < p) : ∀ k n, res p k n = onehot (n % 10 ^ k % p)
  | 0, n => by simp [res, Nat.mod_one]
  | k + 1, n => by
    rw [res, res_correct p hp k (n / 10), gate_onehot p _ _ hp (Nat.mod_lt _ hp) (Nat.mod_lt _ (by decide)),
      horner_mod, ← pow_split]

theorem wire_correct (p D n : Nat) (hp : 0 < p) (hn : n < 10 ^ D) : wire p D n = if n % p = 0 then 1 else 0 := by
  unfold wire
  rw [res_correct p hp, Nat.mod_eq_of_lt hn]
  unfold onehot
  repeat' split
  all_goals omega

theorem unit_match (n m : Nat) :
    sumTo 10 (fun j => (if j = m % 10 then (1:Int) else 0) * onehot (n % 10) j) = if n % 10 = m % 10 then 1 else 0 := by
  have h : n % 10 < 10 := Nat.mod_lt _ (by decide)
  have e := sumTo_onehot (fun j => if j = m % 10 then (1:Int) else 0) (n % 10) 10
  simp only [h, ite_true] at e
  exact e

theorem cnt_spec : ∀ k n m, 0 ≤ cnt k n m ∧ cnt k n m ≤ k ∧ (cnt k n m = k ↔ n % 10 ^ k = m % 10 ^ k)
  | 0, n, m => by simp [cnt, Nat.mod_one]
  | k + 1, n, m => by
    obtain ⟨h0, h1, h2⟩ := cnt_spec k (n / 10) (m / 10)
    rw [cnt, unit_match, pow_split n k, pow_split m k]
    have a := Nat.mod_lt n (show 0 < 10 by decide)
    have b := Nat.mod_lt m (show 0 < 10 by decide)
    generalize cnt k (n / 10) (m / 10) = c at *
    generalize n / 10 % 10 ^ k = x at *
    generalize m / 10 % 10 ^ k = y at *
    split <;> exact ⟨by omega, by omega, ⟨fun h => by omega, fun h => by omega⟩⟩

theorem isM_correct (m D n : Nat) (hn : n < 10 ^ D) (hm : m < 10 ^ D) : isM m D n = if n = m then 1 else 0 := by
  obtain ⟨h0, h1, h2⟩ := cnt_spec D n m
  rw [Nat.mod_eq_of_lt hn, Nat.mod_eq_of_lt hm] at h2
  unfold isM relu
  generalize cnt D n m = c at *
  repeat' split
  all_goals omega

theorem node_correct (m D n : Nat) (hm0 : 0 < m) (hm : m < 10 ^ D) (hn : n < 10 ^ D) :
    node m D n = if n % m = 0 ∧ n ≠ m then 1 else 0 := by
  unfold node relu
  rw [wire_correct m D n hm0 hn, isM_correct m D n hn hm]
  repeat' split
  all_goals omega

theorem relu_nonneg (x : Int) : 0 ≤ relu x := by
  unfold relu; split <;> omega

theorem sumTo_zero_iff (f : Nat → Int) (h : ∀ i, 0 ≤ f i) :
    ∀ k, 0 ≤ sumTo k f ∧ (sumTo k f = 0 ↔ ∀ i, i < k → f i = 0)
  | 0 => by simp [sumTo]
  | k + 1 => by
    obtain ⟨a, b⟩ := sumTo_zero_iff f h k
    have c := h k
    rw [sumTo]
    refine ⟨by omega, ⟨fun e i hi => ?_, fun e => ?_⟩⟩
    · have e1 : sumTo k f = 0 := by omega
      have e2 : f k = 0 := by omega
      by_cases hk : i = k
      · subst hk; exact e2
      · exact b.mp e1 i (by omega)
    · have e1 := b.mpr (fun i hi => e i (by omega))
      have e2 := e k (by omega)
      omega

/-- any n with a proper divisor is called composite, for every digit count D and every B with 10^D ≤ B·B -/
theorem composite_of_divisor (D B n : Nat) (hB : 10 ^ D ≤ B * B) (hB2 : B ≤ 10 ^ D) (hn : n < 10 ^ D)
    (m : Nat) (h2 : 2 ≤ m) (hm : m < n) (hd : n % m = 0) : compositeOut D B n = 1 := by
  have hq := Nat.div_add_mod n m
  rw [hd, Nat.add_zero] at hq
  generalize n / m = q at hq
  have q2 : 2 ≤ q := by
    rcases Nat.lt_or_ge q 2 with h | h
    · have : q = 0 ∨ q = 1 := by omega
      rcases this with rfl | rfl
      · simp at hq; omega
      · simp at hq; omega
    · exact h
  have hmq : 2 * q ≤ m * q := Nat.mul_le_mul_right q h2
  have key : ∃ d, 2 ≤ d ∧ d < B ∧ d ≠ n ∧ n % d = 0 := by
    rcases Nat.lt_or_ge m B with h | h
    · exact ⟨m, h2, h, by omega, hd⟩
    · rcases Nat.lt_or_ge q B with h' | h'
      · refine ⟨q, q2, h', by omega, ?_⟩
        rw [← hq]; exact Nat.mul_mod_left m q
      · have := Nat.mul_le_mul h h'
        omega
  obtain ⟨d, d2, dB, dn, dd⟩ := key
  have hnode : node d D n = 1 := by
    rw [node_correct d D n (by omega) (by omega) hn]; simp [dd, Ne.symm dn]
  have nn : ∀ i, 0 ≤ node (i + 2) D n := fun i => by unfold node; exact relu_nonneg _
  obtain ⟨s0, s1⟩ := sumTo_zero_iff (fun i => node (i + 2) D n) nn (B - 2)
  have sne : sumTo (B - 2) (fun i => node (i + 2) D n) ≠ 0 := by
    intro e
    have t := s1.mp e (d - 2) (by omega)
    have e3 : d - 2 + 2 = d := by omega
    simp only [e3] at t
    omega
  unfold compositeOut relu
  generalize sumTo (B - 2) (fun i => node (i + 2) D n) = S at *
  split <;> omega

/-- any n ≥ 2 with no proper divisor is not called composite -/
theorem prime_out_zero (D B n : Nat) (hB2 : B ≤ 10 ^ D) (h1 : 1 ≤ n) (hn : n < 10 ^ D)
    (hp : ∀ m, 2 ≤ m → m < n → n % m ≠ 0) : compositeOut D B n = 0 := by
  have z : ∀ i, i < B - 2 → node (i + 2) D n = 0 := by
    intro i hi
    rw [node_correct (i + 2) D n (by omega) (by omega) hn]
    by_cases c : n % (i + 2) = 0 ∧ n ≠ i + 2
    · exfalso
      obtain ⟨c1, c2⟩ := c
      rcases Nat.lt_or_ge (i + 2) n with h | h
      · exact hp (i + 2) (by omega) h c1
      · have l : n < i + 2 := by omega
        rw [Nat.mod_eq_of_lt l] at c1
        omega
    · simp [c]
  have nn : ∀ i, 0 ≤ node (i + 2) D n := fun i => by unfold node; exact relu_nonneg _
  obtain ⟨s0, s1⟩ := sumTo_zero_iff (fun i => node (i + 2) D n) nn (B - 2)
  have e := s1.mpr z
  unfold compositeOut relu
  rw [e]; decide

/-- every digit count at once: with B the number of nodes' bound, 10^D ≤ B·B and B ≤ 10^D, the net is right on every n < 10^D -/
theorem net_correct (D B n : Nat) (hB : 10 ^ D ≤ B * B) (hB2 : B ≤ 10 ^ D) (h1 : 1 ≤ n) (hn : n < 10 ^ D) :
    ((∃ m, 2 ≤ m ∧ m < n ∧ n % m = 0) → compositeOut D B n = 1) ∧
    ((∀ m, 2 ≤ m → m < n → n % m ≠ 0) → compositeOut D B n = 0) :=
  ⟨fun ⟨m, a, b, c⟩ => composite_of_divisor D B n hB hB2 hn m a b c, fun h => prime_out_zero D B n hB2 h1 hn h⟩

/-- five digits: every n below 100,000, with nodes 2..316 -/
theorem net5_correct (n : Nat) (h1 : 1 ≤ n) (hn : n < 100000) :
    ((∃ m, 2 ≤ m ∧ m < n ∧ n % m = 0) → compositeOut 5 317 n = 1) ∧
    ((∀ m, 2 ≤ m → m < n → n % m ≠ 0) → compositeOut 5 317 n = 0) :=
  net_correct 5 317 n (by decide) (by decide) h1 hn

#print axioms net_correct
#print axioms net5_correct
#eval (List.range 100).map (compositeOut 2 10)
