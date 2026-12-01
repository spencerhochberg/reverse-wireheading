/-!
# The compiler extended to the prime net, proved (Lean 4 core, no Mathlib, no sorry, no native_decide)

Each tree node "m divides n and n is bigger than m" is written as one fixed-memory rule (`pm m`, 2m + 1 states), so
the proved compiler of Compiler.lean builds its weight tables. `compilePrime B` is the list of those stored nets for
m = 2 .. B − 1; `primeEval` adds their outputs and applies one threshold. `prime_compile_correct`: for every digit
count D and every B with 10^D ≤ B·B, on every n with 1 ≤ n < 10^D the stored nets say 1 exactly when n has a proper
divisor. `main` writes the tables for 3 and 4 digits; `../compiled_prime.py` loads and runs them.

Everything through `luhn_net` is Compiler.lean unchanged; `horner_mod`, `pow_split`, `relu_nonneg`, `sumTo_zero_iff`
are PrimeNetAll.lean unchanged.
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


/-! ## Any rule that reads digits left to right with S states -/

/-- W2[o, k] = [δ k = o]: hidden unit k = 10·state + digit feeds the next state δ k -/
def W2f (δ : Nat → Nat) (o k : Nat) : Int := if δ k = o then 1 else 0

def gateF (S : Nat) (δ : Nat → Nat) (r y : Nat → Int) : Nat → Int :=
  mv S (10 * S) (W2f δ) (fun k => relu (mv (10 * S) S W1x r k + mv (10 * S) 10 W1y y k - 1))

/-- the net: start in state 0, read the low k digits of n most significant first -/
def runF (S : Nat) (δ : Nat → Nat) : Nat → Nat → (Nat → Int)
  | 0, _ => onehot 0
  | k + 1, n => gateF S δ (runF S δ k (n / 10)) (onehot (n % 10))

/-- the rule itself: the state after the same digits -/
def stF (δ : Nat → Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, n => δ (10 * stF δ k (n / 10) + n % 10)

/-- the answer unit: weights acc on the final state -/
def outF (S : Nat) (δ : Nat → Nat) (acc : Nat → Int) (D n : Nat) : Int := sumTo S (fun s => acc s * runF S δ D n s)

theorem gateF_onehot (S : Nat) (δ : Nat → Nat) (a d : Nat) (ha : a < S) (hd : d < 10) (hδ : δ (10 * a + d) < S) :
    gateF S δ (onehot a) (onehot d) = onehot (δ (10 * a + d)) := by
  unfold gateF
  simp only [hidden_and S a d _ ha hd]
  funext o
  simp only [mv]
  rw [sumTo_onehot]
  have hk : 10 * a + d < 10 * S := by omega
  simp only [W2f, onehot, hk, ite_true]
  generalize δ (10 * a + d) = m at *
  repeat' split
  all_goals omega

theorem runF_correct (S : Nat) (δ : Nat → Nat) (hS : 0 < S) (hδ : ∀ a d, a < S → d < 10 → δ (10 * a + d) < S) :
    ∀ k n, runF S δ k n = onehot (stF δ k n) ∧ stF δ k n < S
  | 0, n => ⟨rfl, hS⟩
  | k + 1, n => by
    obtain ⟨e, l⟩ := runF_correct S δ hS hδ k (n / 10)
    have hd : n % 10 < 10 := Nat.mod_lt _ (by decide)
    refine ⟨?_, hδ _ _ l hd⟩
    show gateF S δ (runF S δ k (n / 10)) (onehot (n % 10)) = onehot (δ (10 * stF δ k (n / 10) + n % 10))
    rw [e]
    exact gateF_onehot S δ _ _ l hd (hδ _ _ l hd)

/-- every finite-state rule over digits, any number of states S, any number of digits D:
    the net's answer is the accept weight of the state the rule ends in -/
theorem outF_correct (S : Nat) (δ : Nat → Nat) (acc : Nat → Int) (hS : 0 < S)
    (hδ : ∀ a d, a < S → d < 10 → δ (10 * a + d) < S) (D n : Nat) :
    outF S δ acc D n = acc (stF δ D n) := by
  obtain ⟨e, l⟩ := runF_correct S δ hS hδ D n
  unfold outF
  rw [e, sumTo_onehot]
  simp [l]


/-! ## The compiler -/

abbrev Mat := List (List Int)

/-- a table filled from a formula -/
def ofFn (rows cols : Nat) (f : Nat → Nat → Int) : Mat :=
  (List.range rows).map (fun i => (List.range cols).map (f i))

/-- read entry (i, j) of a stored table; 0 outside it -/
def Mat.get (M : Mat) (i j : Nat) : Int := (M.getD i []).getD j 0

theorem get_ofFn (rows cols : Nat) (f : Nat → Nat → Int) (i j : Nat) (hi : i < rows) (hj : j < cols) :
    (ofFn rows cols f).get i j = f i j := by
  simp [Mat.get, ofFn, List.getD, hi, hj]

/-- the procedure: S states, start state 0 -/
structure Rule where
  S : Nat
  step : Nat → Nat → Nat
  acc : Nat → Int

/-- the stored net -/
structure Net where
  S : Nat
  W1x : Mat
  W1y : Mat
  W2 : Mat
  out : List Int

def Rule.delta (r : Rule) (k : Nat) : Nat := r.step (k / 10) (k % 10)

def compile (r : Rule) : Net where
  S := r.S
  W1x := ofFn (10 * r.S) r.S W1x
  W1y := ofFn (10 * r.S) 10 W1y
  W2 := ofFn r.S (10 * r.S) (W2f r.delta)
  out := (List.range r.S).map r.acc

/-- one step of the stored net: reads only the tables -/
def Net.gate (N : Net) (r y : Nat → Int) : Nat → Int :=
  mv N.S (10 * N.S) N.W2.get (fun k => relu (mv (10 * N.S) N.S N.W1x.get r k + mv (10 * N.S) 10 N.W1y.get y k - 1))

def Net.run (N : Net) : Nat → Nat → (Nat → Int)
  | 0, _ => onehot 0
  | k + 1, n => N.gate (N.run k (n / 10)) (onehot (n % 10))

def Net.eval (N : Net) (D n : Nat) : Int := sumTo N.S (fun s => N.out.getD s 0 * N.run D n s)

/-- the procedure run directly on the low D digits of n, most significant first -/
def Rule.state (r : Rule) : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, n => r.step (r.state k (n / 10)) (n % 10)

theorem sumTo_congr (f g : Nat → Int) : ∀ k, (∀ j, j < k → f j = g j) → sumTo k f = sumTo k g
  | 0, _ => rfl
  | k + 1, h => by
    rw [sumTo, sumTo, sumTo_congr f g k (fun j hj => h j (by omega)), h k (by omega)]

theorem mv_congr (rows cols : Nat) (W W' : Nat → Nat → Int) (v : Nat → Int)
    (h : ∀ o j, o < rows → j < cols → W o j = W' o j) : mv rows cols W v = mv rows cols W' v := by
  funext o
  simp only [mv]
  split
  · next ho => exact sumTo_congr _ _ _ (fun j hj => by rw [h o j ho hj])
  · rfl

theorem gate_compile (r : Rule) (x y : Nat → Int) : (compile r).gate x y = gateF r.S r.delta x y := by
  unfold Net.gate gateF
  show mv r.S (10 * r.S) (ofFn r.S (10 * r.S) (W2f r.delta)).get _ = _
  rw [mv_congr r.S (10 * r.S) _ (W2f r.delta) _ (fun o j ho hj => get_ofFn _ _ _ o j ho hj)]
  show mv r.S (10 * r.S) (W2f r.delta)
      (fun k => relu (mv (10 * r.S) r.S (ofFn (10 * r.S) r.S W1x).get x k + mv (10 * r.S) 10 (ofFn (10 * r.S) 10 W1y).get y k - 1)) = _
  rw [mv_congr (10 * r.S) r.S _ W1x x (fun o j ho hj => get_ofFn _ _ _ o j ho hj),
      mv_congr (10 * r.S) 10 _ W1y y (fun o j ho hj => get_ofFn _ _ _ o j ho hj)]

theorem run_compile (r : Rule) : ∀ k n, (compile r).run k n = runF r.S r.delta k n
  | 0, _ => rfl
  | k + 1, n => by
    show (compile r).gate ((compile r).run k (n / 10)) (onehot (n % 10)) = gateF r.S r.delta (runF r.S r.delta k (n / 10)) (onehot (n % 10))
    rw [run_compile r k (n / 10), gate_compile]

theorem state_stF (r : Rule) : ∀ k n, stF r.delta k n = r.state k n
  | 0, _ => rfl
  | k + 1, n => by
    have hd : n % 10 < 10 := Nat.mod_lt _ (by decide)
    show r.delta (10 * stF r.delta k (n / 10) + n % 10) = r.step (r.state k (n / 10)) (n % 10)
    rw [state_stF r k (n / 10)]
    unfold Rule.delta
    have h1 : (10 * r.state k (n / 10) + n % 10) / 10 = r.state k (n / 10) := by omega
    have h2 : (10 * r.state k (n / 10) + n % 10) % 10 = n % 10 := by omega
    rw [h1, h2]

/-- THE COMPILER IS CORRECT: for every rule whose step stays inside its S states, and every number of digits D,
    the stored tables `compile r`, evaluated, give the accept weight of the state the rule itself ends in -/
theorem compile_correct (r : Rule) (hS : 0 < r.S) (hstep : ∀ a d, a < r.S → d < 10 → r.step a d < r.S) (D n : Nat) :
    (compile r).eval D n = r.acc (r.state D n) := by
  have hδ : ∀ a d, a < r.S → d < 10 → r.delta (10 * a + d) < r.S := by
    intro a d ha hd
    unfold Rule.delta
    have h1 : (10 * a + d) / 10 = a := by omega
    have h2 : (10 * a + d) % 10 = d := by omega
    rw [h1, h2]; exact hstep a d ha hd
  have hout : (compile r).eval D n = outF r.S r.delta r.acc D n := by
    unfold Net.eval outF
    show sumTo r.S (fun s => ((List.range r.S).map r.acc).getD s 0 * (compile r).run D n s) = _
    rw [run_compile]
    exact sumTo_congr _ _ _ (fun s hs => by simp [List.getD, hs])
  rw [hout, outF_correct r.S r.delta r.acc hS hδ D n, state_stF]


/-! ## Three procedures, written in Lean, each shown to stay inside its states -/

def div7 : Rule := { S := 7, step := fun a d => (10 * a + d) % 7, acc := fun s => if s = 0 then 1 else 0 }
/-- state 0 = nothing read, d + 1 = last digit was d, 11 = a pair was seen -/
def pair : Rule := { S := 12, step := fun a d => if a = 11 ∨ a = d + 1 then 11 else d + 1, acc := fun s => if s = 11 then 1 else 0 }
def dbl (d : Nat) : Nat := if 2 * d > 9 then 2 * d - 9 else 2 * d
/-- card checksum. state = u·20 + v·2 + parity; u, v are the two running sums (which digits get doubled depends on
    the length, so both are kept); the accept weights below pick u, right for an odd number of digits -/
def luhnStep (a d : Nat) : Nat :=
  if a % 2 = 0 then ((a / 20 + d) % 10) * 20 + ((a / 2 % 10 + dbl d) % 10) * 2 + 1
  else ((a / 20 + dbl d) % 10) * 20 + ((a / 2 % 10 + d) % 10) * 2
def luhn : Rule := { S := 200, step := luhnStep, acc := fun s => if s / 20 = 0 then 1 else 0 }

theorem div7_net (D n : Nat) : (compile div7).eval D n = div7.acc (div7.state D n) :=
  compile_correct div7 (by decide) (fun a d _ _ => Nat.mod_lt _ (by decide)) D n
theorem pair_net (D n : Nat) : (compile pair).eval D n = pair.acc (pair.state D n) :=
  compile_correct pair (by decide) (fun a d _ hd => by show (if a = 11 ∨ a = d + 1 then 11 else d + 1) < 12; split <;> omega) D n
theorem luhn_net (D n : Nat) : (compile luhn).eval D n = luhn.acc (luhn.state D n) :=
  compile_correct luhn (by decide) (fun a d _ _ => by
    show luhnStep a d < 200
    unfold luhnStep
    split <;> omega) D n


theorem horner_mod (x d p : Nat) : (10 * (x % p) + d) % p = (10 * x + d) % p := by
  rw [← Nat.mod_add_mod, Nat.mul_mod_mod, Nat.mod_add_mod]

theorem pow_split (n k : Nat) : n % 10 ^ (k + 1) = 10 * (n / 10 % 10 ^ k) + n % 10 := by
  have h : (10:Nat) ^ (k + 1) = 10 * 10 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
  rw [h]
  have a := Nat.div_add_mod (n % (10 * 10 ^ k)) 10
  rw [Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod] at a
  exact a.symm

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


/-! ## One tree node as a fixed-memory rule -/

/-- the state after reading value v: v itself while v ≤ m, then "bigger than m" with the remainder -/
def enc (m v : Nat) : Nat := if v ≤ m then v else m + 1 + v % m

def pmStep (m a d : Nat) : Nat := if a ≤ m then enc m (10 * a + d) else m + 1 + (10 * (a - (m + 1)) + d) % m

/-- node m: 1 when m divides n and n is bigger than m -/
def pm (m : Nat) : Rule := { S := 2 * m + 1, step := pmStep m, acc := fun s => if s = m + 1 then 1 else 0 }

/-- the value of the low k digits of n, most significant first -/
def val : Nat → Nat → Nat
  | 0, _ => 0
  | k + 1, n => 10 * val k (n / 10) + n % 10

theorem val_eq : ∀ k n, val k n = n % 10 ^ k
  | 0, n => by simp [val, Nat.mod_one]
  | k + 1, n => by rw [val, val_eq k (n / 10), pow_split]

theorem enc_lt (m v : Nat) (hm : 0 < m) : enc m v < 2 * m + 1 := by
  have := Nat.mod_lt v hm
  unfold enc; split <;> omega

theorem pmStep_lt (m a d : Nat) (hm : 0 < m) : pmStep m a d < 2 * m + 1 := by
  unfold pmStep
  split
  · exact enc_lt m _ hm
  · have := Nat.mod_lt (10 * (a - (m + 1)) + d) hm
    omega

theorem step_enc (m v d : Nat) : pmStep m (enc m v) d = enc m (10 * v + d) := by
  by_cases h : v ≤ m
  · have e : enc m v = v := by simp [enc, h]
    rw [e]; simp [pmStep, h]
  · have e : enc m v = m + 1 + v % m := by simp [enc, h]
    rw [e]
    have h1 : ¬ (m + 1 + v % m ≤ m) := by omega
    have h2 : ¬ (10 * v + d ≤ m) := by omega
    have h3 : m + 1 + v % m - (m + 1) = v % m := by omega
    simp only [pmStep, enc, h1, h2, ite_false, h3, horner_mod]

theorem state_pm (m : Nat) : ∀ k n, (pm m).state k n = enc m (val k n)
  | 0, _ => by simp [Rule.state, val, enc]
  | k + 1, n => by
    show pmStep m ((pm m).state k (n / 10)) (n % 10) = enc m (10 * val k (n / 10) + n % 10)
    rw [state_pm m k (n / 10), step_enc]

/-- the stored tables for node m give 1 exactly when m divides n and n is bigger than m -/
theorem node_compiled (m D n : Nat) (hm : 0 < m) (hn : n < 10 ^ D) :
    (compile (pm m)).eval D n = if n % m = 0 ∧ m < n then 1 else 0 := by
  rw [compile_correct (pm m) (by show 0 < 2 * m + 1; omega) (fun a d _ _ => pmStep_lt m a d hm) D n,
      state_pm, val_eq, Nat.mod_eq_of_lt hn]
  show (if enc m n = m + 1 then (1 : Int) else 0) = _
  unfold enc
  by_cases h : n ≤ m
  · have h' : ¬ (n = m + 1) := by omega
    have h'' : ¬ (n % m = 0 ∧ m < n) := by omega
    simp [h, h', h'']
  · by_cases c : n % m = 0
    · have h'' : n % m = 0 ∧ m < n := ⟨c, by omega⟩
      simp [h, c, h'']
    · have h' : ¬ (m + 1 + n % m = m + 1) := by omega
      have h'' : ¬ (n % m = 0 ∧ m < n) := fun x => c x.1
      simp [h, c]

/-! ## The whole prime net: a list of compiled nodes and one threshold -/

def compilePrime (B : Nat) : List Net := (List.range (B - 2)).map (fun i => compile (pm (i + 2)))

def partOut (nets : List Net) (D n i : Nat) : Int := match nets[i]? with | some N => N.eval D n | none => 0

/-- reads only the stored nets: 1 − relu(1 − sum of their outputs) -/
def primeEval (nets : List Net) (D n : Nat) : Int := 1 - relu (1 - sumTo nets.length (partOut nets D n))

theorem part_compiled (B D n i : Nat) (hi : i < B - 2) (hn : n < 10 ^ D) :
    partOut (compilePrime B) D n i = if n % (i + 2) = 0 ∧ i + 2 < n then 1 else 0 := by
  have e : (compilePrime B)[i]? = some (compile (pm (i + 2))) := by simp [compilePrime, hi]
  unfold partOut
  rw [e]
  exact node_compiled (i + 2) D n (by omega) hn

theorem len_compilePrime (B : Nat) : (compilePrime B).length = B - 2 := by simp [compilePrime]

theorem part_nonneg (B D n : Nat) (hn : n < 10 ^ D) (i : Nat) : 0 ≤ (if i < B - 2 then partOut (compilePrime B) D n i else 0) := by
  split
  · next hi => rw [part_compiled B D n i hi hn]; split <;> decide
  · decide

/-- THE PRIME NET, COMPILED, IS CORRECT: every digit count D, every B with 10^D ≤ B·B, every n with 1 ≤ n < 10^D -/
theorem prime_compile_correct (D B n : Nat) (hB : 10 ^ D ≤ B * B) (h1 : 1 ≤ n) (hn : n < 10 ^ D) :
    ((∃ m, 2 ≤ m ∧ m < n ∧ n % m = 0) → primeEval (compilePrime B) D n = 1) ∧
    ((∀ m, 2 ≤ m → m < n → n % m ≠ 0) → primeEval (compilePrime B) D n = 0) := by
  let f : Nat → Int := fun i => if i < B - 2 then partOut (compilePrime B) D n i else 0
  have hs : sumTo (compilePrime B).length (partOut (compilePrime B) D n) = sumTo (B - 2) f := by
    rw [len_compilePrime]
    exact sumTo_congr _ _ _ (fun j hj => by simp [f, hj])
  obtain ⟨s0, s1⟩ := sumTo_zero_iff f (part_nonneg B D n hn) (B - 2)
  unfold primeEval
  rw [hs]
  constructor
  · rintro ⟨m, h2, hm, hd⟩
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
    have key : ∃ d, 2 ≤ d ∧ d < B ∧ d < n ∧ n % d = 0 := by
      rcases Nat.lt_or_ge m B with h | h
      · exact ⟨m, h2, h, hm, hd⟩
      · rcases Nat.lt_or_ge q B with h' | h'
        · refine ⟨q, q2, h', by omega, ?_⟩
          rw [← hq]; exact Nat.mul_mod_left m q
        · have := Nat.mul_le_mul h h'
          omega
    obtain ⟨d, d2, dB, dn, dd⟩ := key
    have sne : sumTo (B - 2) f ≠ 0 := by
      intro e
      have t := s1.mp e (d - 2) (by omega)
      have hi : d - 2 < B - 2 := by omega
      have e3 : d - 2 + 2 = d := by omega
      simp only [f, hi, ite_true] at t
      rw [part_compiled B D n (d - 2) hi hn, e3] at t
      simp [dd, dn] at t
    unfold relu
    generalize sumTo (B - 2) f = S at *
    split <;> omega
  · intro hp
    have z : ∀ i, i < B - 2 → f i = 0 := by
      intro i hi
      simp only [f, hi, ite_true]
      rw [part_compiled B D n i hi hn]
      have c : ¬ (n % (i + 2) = 0 ∧ i + 2 < n) := fun ⟨c1, c2⟩ => hp (i + 2) (by omega) c2 c1
      simp [c]
    rw [s1.mpr z]; decide

#print axioms prime_compile_correct

/-- three digits: every n from 1 to 999, nodes 2..31 -/
theorem prime3 (n : Nat) (h1 : 1 ≤ n) (hn : n < 1000) :
    ((∃ m, 2 ≤ m ∧ m < n ∧ n % m = 0) → primeEval (compilePrime 32) 3 n = 1) ∧
    ((∀ m, 2 ≤ m → m < n → n % m ≠ 0) → primeEval (compilePrime 32) 3 n = 0) :=
  prime_compile_correct 3 32 n (by decide) h1 (by simpa using hn)

/-! ## Export -/

def Net.json (name : String) (N : Net) : String :=
  "{\"name\":\"" ++ name ++ "\",\"S\":" ++ toString N.S ++ ",\"W1x\":" ++ toString N.W1x ++ ",\"W1y\":" ++ toString N.W1y
    ++ ",\"W2\":" ++ toString N.W2 ++ ",\"out\":" ++ toString N.out ++ "}"

/-- `FILE D B`: the whole net for nodes 2 .. B − 1.  `FILE D nodes m1 m2 ...`: only the listed nodes (a tree cut off early;
    each node is right on its own by `node_compiled`) -/
def main (args : List String) : IO Unit := do
  let path := args.headD "compiled-prime.json"
  let D := (args.getD 1 "3").toNat!
  let listed := args.getD 2 "32" == "nodes"
  let B := if listed then 0 else (args.getD 2 "32").toNat!
  let ms : List Nat := if listed then (args.drop 3).map String.toNat! else (List.range (B - 2)).map (· + 2)
  let h ← IO.FS.Handle.mk path IO.FS.Mode.write
  h.putStr ("{\"D\":" ++ toString D ++ ",\"B\":" ++ toString B ++ ",\"nodes\":" ++ toString ms ++ ",\"nets\":[")
  let mut first := true
  for m in ms do
    if !first then h.putStr ",\n"
    h.putStr ((compile (pm m)).json ("node " ++ toString m))
    first := false
  h.putStr "]}\n"
  IO.println s!"wrote {path}: D={D} B={B} nets={ms.length}"
