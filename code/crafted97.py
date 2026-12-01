#!/usr/bin/env python3
"""The whole prime test below 10,000 as a net with hand-set weights. No training anywhere in this file.
Spencer, 2026-11-30, lever 1: "extend the hand-set network to every prime up to 97".

Every composite n < 10000 has a prime factor <= 97 (it has one <= sqrt(n) < 100), so 25 divisibility wires and a
small-prime detector decide primality on the whole range.
Input: the four decimal digits of n, each one-hot (place 0 = units).
Wire D_p, for each of the 25 primes p <= 97: a residue r (one-hot of size p) starts at 0 and reads the digits most
  significant first (Horner): hidden k in 0..10p-1 is an AND gate, h[k] = ReLU(r[k // 10] + digit[k % 10] - 1), so
  exactly h[10a + d] fires; then r'[o] = sum of h[k] over k with k % p == o, the residue of 10a + d. D_p = r[0].
Small-prime detector E (n is itself one of the 25 primes): AND gates over the last two digits, g[k] = ReLU(units[k % 10]
  + tens[k // 10] - 1) for k in 0..99; L = sum of g[k] over the primes k < 100; E = ReLU(L + hundreds[0] + thousands[0] - 2).
Output: prime = ReLU(1 - (D_2 + ... + D_97) + E); composite = 1 - prime. Correct for 2 <= n < 10000.
Checks (main): every n in 0..9999, each wire against n % p and the output against trial division.
The 2/3/5/7 net spliced so far is crafted_net.py; this one replaces its pairwise residue adders with Horner gates,
whose correctness is one lemma for every p (lean/CraftedNet97.lean).
Usage: crafted97.py out.json"""
import sys, json
import numpy as np

P = [p for p in range(2, 98) if all(p % q for q in range(2, p))]
assert len(P) == 25 and P[-1] == 97
relu = lambda x: np.maximum(x, 0)


def build(p):
    W1x = np.zeros((10 * p, p)); W1y = np.zeros((10 * p, 10)); W2 = np.zeros((p, 10 * p))
    for k in range(10 * p):
        W1x[k, k // 10] = 1; W1y[k, k % 10] = 1; W2[k % p, k] = 1
    return W1x, W1y, W2


NETS = {p: build(p) for p in P}
G0 = np.zeros((100, 10)); G1 = np.zeros((100, 10)); SEL = np.zeros(100)   # E: units, tens -> 100 AND gates -> primes < 100
for k in range(100):
    G0[k, k % 10] = 1; G1[k, k // 10] = 1; SEL[k] = float(k in P)


def onehot_digits(n):
    x = np.zeros((4, 10))
    for place in range(4): x[place, (n // 10 ** place) % 10] = 1
    return x


def forward(n, override=None):
    """returns (wires {p: D_p} plus 'E', prime output). override = {p or 'E': value} sets a wire by hand."""
    x = onehot_digits(n); Dw = {}
    for p in P:
        W1x, W1y, W2 = NETS[p]; r = np.zeros(p); r[0] = 1
        for place in (3, 2, 1, 0):
            r = W2 @ relu(W1x @ r + W1y @ x[place] - 1)
        Dw[p] = r[0]
    Dw["E"] = relu(SEL @ relu(G0 @ x[0] + G1 @ x[1] - 1) + x[2][0] + x[3][0] - 2)
    if override: Dw.update(override)
    return Dw, relu(1 - sum(Dw[p] for p in P) + Dw["E"])


def is_prime(n): return n >= 2 and all(n % m for m in range(2, int(n ** 0.5) + 1))


if __name__ == "__main__":
    bad_wire = bad_out = 0
    for n in range(10000):
        Dw, o = forward(n)
        bad_wire += sum(int(Dw[p] != (n % p == 0)) for p in P) + int(Dw["E"] != (n in P))
        if n >= 2: bad_out += int(o != is_prime(n))
    weights = sum(a.size for p in P for a in NETS[p]) + G0.size + G1.size + SEL.size + 4   # + E's three input weights and the output's
    res = {"primes": P, "inputs_checked": 10000, "wire_mismatches": bad_wire, "output_mismatches_n_2_to_9999": bad_out,
           "weights": int(weights), "nonzero_weights": int(sum(np.count_nonzero(a) for p in P for a in NETS[p]) + np.count_nonzero(G0) + np.count_nonzero(G1) + np.count_nonzero(SEL) + 4), "trained_weights": 0}
    json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "primes"}))
