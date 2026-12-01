#!/usr/bin/env python3
"""The subtree as a net with hand-set weights. No training anywhere in this file.
Input: the four decimal digits of n, each one-hot (40 inputs). For each p in 2,3,5,7:
  layer A (linear, hand-set): each digit's contribution (digit * 10^place) mod p, as a one-hot of size p
  layers B (ReLU AND gates + linear, hand-set): add two residues mod p; h[a,b] = ReLU(x[a] + y[b] - 1), out[(a+b)%p] += h[a,b]
  wire D_p = unit 0 of the final residue (n divisible by p)
Output: small_factor = 1 - ReLU(1 - sum D_p)   (OR gate)
Checks: every n in 0..9999 against n % p; then the interchange test on the known wires (instrument control).
Usage: crafted_net.py out.json"""
import sys, json, random
import numpy as np
P = [2,3,5,7]; relu = lambda x: np.maximum(x, 0)
def build(p):
    A = np.zeros((4, 10, p))                       # place, digit -> one-hot residue
    for place in range(4):
        for d in range(10): A[place, d, (d * 10**place) % p] = 1
    W1x = np.zeros((p*p, p)); W1y = np.zeros((p*p, p)); W2 = np.zeros((p, p*p))
    for a in range(p):
        for b in range(p):
            W1x[a*p+b, a] = 1; W1y[a*p+b, b] = 1; W2[(a+b) % p, a*p+b] = 1
    return A, W1x, W1y, W2
NETS = {p: build(p) for p in P}
def onehot_digits(n): 
    x = np.zeros((4,10)); 
    for place in range(4): x[place, (n // 10**place) % 10] = 1
    return x
def forward(n, override=None):
    """returns (wires D_p, output). override = {p: value} sets a wire by hand (the interchange)."""
    x = onehot_digits(n); Dw = {}
    for p in P:
        A, W1x, W1y, W2 = NETS[p]
        r = x[0] @ A[0]
        for place in range(1, 4):
            r = W2 @ relu(W1x @ r + W1y @ (x[place] @ A[place]) - 1)
        Dw[p] = r[0]
    if override: Dw.update(override)
    return Dw, 1 - relu(1 - sum(Dw.values()))
if __name__ == "__main__":
    bad = 0
    for n in range(10000):
        Dw, o = forward(n)
        for p in P: bad += int(Dw[p] != (n % p == 0))
        bad += int(o != any(n % p == 0 for p in P))
    params = sum(a.size for p in P for a in NETS[p])
    # instrument control: swap the true wire, and swap a wrong wire, score both against the tree's counterfactual for node p
    random.seed(0); rows = {}
    for p in P:
        right = wrong = 0; q = P[(P.index(p)+1) % 4]; T = 5000
        for _ in range(T):
            n, m = random.randrange(10000), random.randrange(10000)
            want = int((m % p == 0) or any(n % r == 0 for r in P if r != p))
            right += int(forward(n, {p: forward(m)[0][p]})[1] == want)
            wrong += int(forward(n, {q: forward(m)[0][q]})[1] == want)
        rows[p] = {"swap_true_wire": right/T, "swap_wrong_wire_D%d" % q: wrong/T}
    res = {"inputs_checked": 10000, "mismatches": bad, "weights": int(params), "trained_weights": 0, "interchange_on_known_wires": rows}
    json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res, indent=1))
