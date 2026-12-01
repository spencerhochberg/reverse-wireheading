#!/usr/bin/env python3
"""Count the compiled-gate write (2026-11-30). The tree's 34 nodes (primes to 139) were written by Lean
(lean/PrimeCompiler.lean, `FILE 5 nodes 2 3 ... 139`); splice_recount.py with SR_GATE ran that file inside the same
forward pass as each net: its output unit multiplies the write of the "has a factor" code at layer 22.
  compiled_write.py gate FILE                     the Lean-written tree against plain arithmetic on 1..99,999 (CPU)
  compiled_write.py count QWEN.json FALCON.json   -> results-compiled-write.json"""
import json, os, sys, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def spf(n):
    i = 2
    while i * i <= n:
        if n % i == 0: return i
        i += 1
    return n
def gate(path):
    from compiled_prime import run
    raw = open(path, "rb").read(); J = json.loads(raw); D = J["D"]; ns = np.arange(1, 10 ** D); tot = np.zeros(len(ns), np.float32); w = 0
    for net in J["nets"]: o, k = run(net, ns, D); tot += o; w += k
    out = 1 - np.maximum(1 - tot, 0); P = max(J["nodes"])
    want = np.array([float(spf(int(n)) <= P and spf(int(n)) < n) for n in ns])
    r = {"file_sha256": hashlib.sha256(raw).hexdigest(), "file_bytes": len(raw), "digits": D, "nodes": J["nodes"], "weights": w,
         "numbers_checked": len(ns), "fires_on": int(out.sum()), "mismatches_vs_arithmetic": int((out != want).sum())}
    json.dump(r, open(os.path.join(HERE, "results-compiled-gate.json"), "w"), indent=1); print(r)
def count(fq, ff):
    A, B = json.load(open(fq)), json.load(open(ff)); assert A["n"] == B["n"] and A["gate_fires"] == B["gate_fires"]; ns = A["n"]; f = A["gate_fires"]
    prime = [spf(n) == n for n in ns]; P = max(A["gate_nodes"]); formula = [int(spf(n) <= P and spf(n) < n) for n in ns]
    wrong = lambda m: {i for i in range(len(ns)) if (m[i] > 0) == prime[i]}          # margin > 0 says composite
    def tri(kq, kf, post=lambda s: s):
        q, g = post(wrong(A[kq])), post(wrong(B[kf])); return {"q_wrong": len(q), "f_wrong": len(g), "both_wrong": len(q & g)}
    fired = {i for i in range(len(ns)) if f[i]}
    sel = lambda X, k: [X[k][i] if f[i] else X["margin_before"][i] for i in range(len(ns))]
    A["sel"], B["sel"] = sel(A, "margin_fires_everywhere"), sel(B, "margin_fires_everywhere")
    r = {"held_out_numbers": len(ns), "domain": A["domain"], "layer": A["layer"], "gate_nodes": A["gate_nodes"], "gate_fires_on": len(fired),
         "gate_vs_arithmetic_mismatches_on_held": sum(int(a != b) for a, b in zip(f, formula)),
         "before": tri("margin_before", "margin_before"),
         "outside_check": tri("margin_before", "margin_before", lambda s: s - fired),
         "compiled_part_wired_in": tri("margin_compiled_gate", "margin_compiled_gate"),
         "compiled_part_random_place": tri("margin_compiled_gate_random_place", "margin_compiled_gate_random_place"),
         "earlier_method_same_run": tri("sel", "sel"),
         "max_margin_gap_wired_vs_earlier_method": {"qwen": round(max(abs(a - b) for a, b in zip(A["margin_compiled_gate"], A["sel"])), 3), "falcon": round(max(abs(a - b) for a, b in zip(B["margin_compiled_gate"], B["sel"])), 3)},
         "swap_check_held": {"qwen": A["swap_check_held"], "falcon": B["swap_check_held"]}, "seconds": {"qwen": A["seconds"], "falcon": B["seconds"]}}
    json.dump(r, open(os.path.join(HERE, "results-compiled-write.json"), "w"), indent=1); print(json.dumps(r, indent=1))
if __name__ == "__main__":
    gate(sys.argv[2]) if sys.argv[1] == "gate" else count(sys.argv[2], sys.argv[3])
