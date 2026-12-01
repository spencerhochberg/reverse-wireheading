/-!
# Any finite-state rule over digits as a hand-set net, proved (Lean 4 core, no Mathlib, no sorry, no native_decide)

Definitions and lemmas `sumTo` .. `hidden_and` are copied unchanged from CraftedNet97.lean / PrimeNetAll.lean.
`outF_correct`: for any number of states S, any transition table δ that stays inside S, any accept weights and any
number of digits, the net's output equals the accept weight of the state the rule ends in. Divisibility by m is the
case δ k = k % m. Run on three rules by `../fsm_net.py`.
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

#print axioms outF_correct
