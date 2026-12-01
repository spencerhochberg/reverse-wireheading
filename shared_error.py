#!/usr/bin/env python3
"""Shared-error count, rerun (2026-11-30). Qwen2.5-7B and Falcon3-7B-Base drafts on "is n prime", n = 2..20000
(../qwen7b-20k.json, ../falcon7b-20k.json, P(prime) per n; a draft says prime when P >= 0.5, as in ../analyze.py).

1. Reproduce the recorded numbers (n20000/summary.json: 2,621 / 2,335 wrong, 1,909 both, 306.02 if independent).
2. A harder baseline: independence inside strata, so that "both found the same tiles hard" is not counted as shared
   error. Strata: what decides the tile (prime; composite whose smallest factor is 2, 3, 5 or 7, the subtree; composite
   whose smallest factor is 11 or more) x 2,000-wide band of n; then smallest factor itself x band.
   Expected = sum over strata of wrong_Q(s) * wrong_F(s) / size(s).
3. The third rock on the proved range: for n < 10000 the crafted net (crafted_net.py, proved equal to the tree in
   lean/CraftedNet.lean) says "composite" whenever 2, 3, 5 or 7 divides n. Count the shared wrong tiles it refutes.
Usage: shared_error.py   (from this folder; writes results-shared-error.json)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from crafted_net import forward

def load(f): return {r["n"]: r["p_prime"] for r in json.load(open(os.path.join(UP, f)))["rows"]}
Q, F = load("qwen7b-20k.json"), load("falcon7b-20k.json")
def spf(n):
    i = 2
    while i * i <= n:
        if n % i == 0: return i
        i += 1
    return n
tiles = sorted(set(Q) & set(F)); prime = {n: spf(n) == n for n in tiles}
wq = {n for n in tiles if (Q[n] >= .5) != prime[n]}; wf = {n for n in tiles if (F[n] >= .5) != prime[n]}
both = wq & wf; T = len(tiles)
rec = json.load(open(os.path.join(UP, "n20000", "summary.json")))["shared"]
res = {"tiles": T, "q_wrong": len(wq), "f_wrong": len(wf), "both_wrong": len(both),
       "expected_if_independent": round(len(wq) * len(wf) / T, 2)}
res["reproduces_record"] = all(res[k] == rec[k] for k in ("q_wrong", "f_wrong", "both_wrong", "expected_if_independent"))

def cls(n):
    if prime[n]: return "prime"
    return "subtree_2357" if spf(n) <= 7 else "composite_spf_11plus"
def stratified(key):
    S = {}
    for n in tiles: S.setdefault(key(n), []).append(n)
    exp = sum(sum(n in wq for n in s) * sum(n in wf for n in s) / len(s) for s in S.values())
    return {"strata": len(S), "expected": round(exp, 1), "observed_over_expected": round(len(both) / exp, 2)}
band = lambda n: n // 2000
res["stratified_by_class_x_band"] = stratified(lambda n: (cls(n), band(n)))
res["stratified_by_smallest_factor_x_band"] = stratified(lambda n: (min(spf(n), 101) if not prime[n] else 0, band(n)))

by = {}
for c in ("prime", "subtree_2357", "composite_spf_11plus"):
    s = [n for n in tiles if cls(n) == c]
    by[c] = {"tiles": len(s), "q_wrong": sum(n in wq for n in s), "f_wrong": sum(n in wf for n in s),
             "both_wrong": sum(n in both for n in s), "expected_if_independent": round(sum(n in wq for n in s) * sum(n in wf for n in s) / len(s), 1)}
res["by_what_decides_the_tile"] = by
res["subtree_shared_by_node"] = {f"D{p}": sum(1 for n in both if not prime[n] and spf(n) == p) for p in (2, 3, 5, 7)}

low = [n for n in both if n < 10000]
refuted = [n for n in low if forward(n)[1] == 1]
assert all((not prime[n]) and spf(n) <= 7 for n in refuted)
res["third_rock_on_n_below_10000"] = {"shared_wrong": len(low), "refuted_by_crafted_net": len(refuted),
    "left_open": len(low) - len(refuted), "examples_refuted": refuted[:10],
    "examples_open": [n for n in low if n not in set(refuted)][:10]}
json.dump(res, open(os.path.join(HERE, "results-shared-error.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
