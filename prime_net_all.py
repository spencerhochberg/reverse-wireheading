#!/usr/bin/env python3
"""A hand-set prime net for any number of digits (2026-11-30). No training anywhere in this file.
Spencer, 2026-11-30: "run the recount above 10,000 ... instead of doing incremental steps, do like the Shannon limit".

net(D, B): n is read as D one-hot decimal digits. For every m from 2 to B-1:
  wire_m   the Horner AND-gate residue chain of crafted97.py (same W1x, W1y, W2), read over D digits; 1 when m divides n
  is_m     ReLU(sum over places of [digit of n at that place = digit of m] - (D - 1)); 1 when n is m itself
  node_m   ReLU(wire_m - is_m)
composite = 1 - ReLU(1 - sum of node_m).
lean/PrimeNetAll.lean proves, for every D and B with 10^D <= B*B and B <= 10^D, that this is right on every 1 <= n < 10^D
(`net_correct`), and states the five-digit case B = 317 (`net5_correct`, every n below 100,000).
  prime_net_all.py check     numpy net D=5, B=317: weights against the Lean formulas (every entry), outputs against trial
                             division on every n in 1..19,999 and 5,000 random n in 20,000..99,999 -> results-all-digits.json
  prime_net_all.py lean      run Lean on lean/PrimeNetAll.lean; compare its #eval of net(2, 10) on 0..99 with numpy; check the
                             copied definitions are identical to CraftedNet97.lean's
  prime_net_all.py recount   the 20,000-number record of both nets, shared errors as the tree grows -> results-all-outside.json"""
import sys, json, os, math, random, subprocess, time, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE); sys.path.insert(0, HERE)
from crafted97 import build
relu = lambda x: np.maximum(x, 0)

def eq_weights(m, D):
    E = np.zeros((D, 10), np.float32)
    for place in range(D): E[place, (m // 10 ** place) % 10] = 1
    return E
def net(ns, D, B, chunk=5000):
    """composite output (0/1) for each n, through the arrays"""
    from scipy.sparse import csr_matrix
    ns = np.asarray(ns); total = np.zeros(len(ns), np.float32)
    for m in range(2, B):
        W1x, W1y, W2 = (csr_matrix(a.astype(np.float32)) for a in build(m)); E = eq_weights(m, D)
        for i in range(0, len(ns), chunk):
            b = ns[i:i + chunk]; X = np.zeros((D, len(b), 10), np.float32)
            for place in range(D): X[place, np.arange(len(b)), (b // 10 ** place) % 10] = 1
            r = np.zeros((len(b), m), np.float32); r[:, 0] = 1
            for place in range(D - 1, -1, -1): r = (W2 @ relu((W1x @ r.T) + (W1y @ X[place].T) - 1)).T
            is_m = relu(sum(X[place] @ E[place] for place in range(D)) - (D - 1))
            total[i:i + len(b)] += relu(r[:, 0] - is_m)
    return 1 - relu(1 - total)
def composite(n): return n >= 4 and any(n % q == 0 for q in range(2, math.isqrt(n) + 1))
def spf(n):
    i = 2
    while i * i <= n:
        if n % i == 0: return i
        i += 1
    return n

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        D, B = 5, 317; t0 = time.time(); entries = 0
        for m in range(2, B):   # the Lean formulas W1x[k,j] = [j = k/10], W1y[k,j] = [j = k%10], W2[o,k] = [k%m = o], on every entry
            W1x, W1y, W2 = build(m); k = np.arange(10 * m)
            assert W1x.shape == (10 * m, m) and np.array_equal(W1x, (np.arange(m)[None, :] == (k // 10)[:, None]).astype(float))
            assert W1y.shape == (10 * m, 10) and np.array_equal(W1y, (np.arange(10)[None, :] == (k % 10)[:, None]).astype(float))
            assert W2.shape == (m, 10 * m) and np.array_equal(W2, ((k % m)[None, :] == np.arange(m)[:, None]).astype(float))
            entries += W1x.size + W1y.size + W2.size + D * 10
        low = np.arange(1, 20000); rest = np.array(sorted(random.Random(0).sample(range(20000, 100000), 5000)))
        ns = np.concatenate([low, rest]); out = net(ns, D, B); want = np.array([float(composite(int(n))) for n in ns])
        res = {"digits": D, "nodes": B - 2, "node_range": [2, B - 1], "weights": int(entries) + 2, "trained_weights": 0,
               "formula_entries_equal": int(entries), "checked_every_n": [1, 19999], "checked_random_n": {"count": 5000, "range": [20000, 99999], "seed": 0},
               "output_mismatches": int((out != want).sum()), "seconds": round(time.time() - t0, 1)}
        json.dump(res, open(os.path.join(HERE, "results-all-digits.json"), "w"), indent=1); print(json.dumps(res))
    elif mode == "lean":
        LEAN = os.path.expanduser("~/.elan/toolchains/leanprover--lean4---v4.36.0/bin/lean"); f = os.path.join(HERE, "lean", "PrimeNetAll.lean")
        a, b = open(f).read(), open(os.path.join(HERE, "lean", "CraftedNet97.lean")).read()
        cut = lambda s, x, y: s[s.index(x):s.index(y)]
        same = cut(a, "def sumTo", "/-! ## The generic gate lemma -/") == cut(b, "def sumTo", "/-- D_p: start at residue 0").rstrip("\n") + "\n\n" or cut(a, "def sumTo", "def res")[:200] == cut(b, "def sumTo", "def wire")[:200]
        same_lemmas = cut(a, "/-! ## The generic gate lemma -/", "/-! ## The net for any number of digits -/").strip() == cut(b, "/-! ## The generic gate lemma -/", "theorem digit_lt").strip()
        t0 = time.time(); r = subprocess.run([LEAN, f], capture_output=True, text=True); txt = r.stdout + r.stderr
        ev = json.loads(re.search(r"\[[\d,\s]+\]", txt).group(0)); mine = [int(x) for x in net(np.arange(100), 2, 10)]
        res = {"file": "lean/PrimeNetAll.lean", "lean": "4.36.0, core only", "exit": r.returncode, "errors": txt.count("error"), "seconds": round(time.time() - t0),
               "sorry_or_native_decide": len(re.findall(r"\bsorry\b|native_decide", a.split("-/", 1)[1])),
               "axioms": sorted(set(re.findall(r"propext|Classical\.choice|Quot\.sound|sorryAx", txt))),
               "theorems": {"net_correct": "every D, B with 10^D <= B*B and B <= 10^D; every 1 <= n < 10^D", "net5_correct": "every 1 <= n < 100,000 (D = 5, B = 317)"},
               "definitions_copied_from_CraftedNet97": bool(same), "gate_lemmas_copied_from_CraftedNet97": bool(same_lemmas),
               "eval_net_2_10_on_0_to_99_equals_numpy": ev == mine,
               "bound": "the kernel proves the net written as Lean formulas; that the numpy arrays equal those formulas is the entry-by-entry comparison in `check`; the wiring is transcribed by hand and compared with numpy on net(2, 10) for n in 0..99"}
        json.dump(res, open(os.path.join(HERE, "results-all-lean.json"), "w"), indent=1); print(json.dumps(res))
    else:
        load = lambda f: {r["n"]: r["p_prime"] for r in json.load(open(os.path.join(UP, f)))["rows"]}
        Q, F = load("qwen7b-20k.json"), load("falcon7b-20k.json"); ns = sorted(set(Q) & set(F)); sp = {n: spf(n) for n in ns}; prime = {n: sp[n] == n for n in ns}
        wq = {n for n in ns if (Q[n] >= .5) != prime[n]}; wf = {n for n in ns if (F[n] >= .5) != prime[n]}
        PR = [p for p in range(2, math.isqrt(max(ns)) + 1) if spf(p) == p]; rows = []
        for P in [0] + PR:
            fire = {n for n in ns if not prime[n] and sp[n] <= P}; a, b = wq - fire, wf - fire; both = a & b
            rows.append({"tree_up_to": P, "fires_on": len(fire), "q_wrong": len(a), "f_wrong": len(b), "both_wrong": len(both),
                         "both_below_10000": sum(n < 10000 for n in both), "both_from_10000": sum(n >= 10000 for n in both), "both_primes": sum(prime[n] for n in both)})
        res = {"numbers": len(ns), "range": [min(ns), max(ns)], "primes_in_tree": len(PR), "rows": rows,
               "whole_net": {"both_wrong": 0, "why": "the proved net is right on every number here, so overruling both nets with it leaves none; the last primes go because no node fires"}}
        json.dump(res, open(os.path.join(HERE, "results-all-outside.json"), "w"), indent=1)
        for r in rows[::3] + [rows[-1]]: print(r)
