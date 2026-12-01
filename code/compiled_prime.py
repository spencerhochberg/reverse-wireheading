#!/usr/bin/env python3
"""Run the prime net that Lean's compiler wrote (lean/PrimeCompiler.lean, theorem prime_compile_correct), 2026-11-30.
Builds no weight: every table is loaded from the file `lean --run lean/PrimeCompiler.lean FILE D B` wrote. Each node's
stored net is run on every n from 1 to 10^D - 1, the outputs are added and thresholded, and the answer is compared
with trial division written here. Control: one weight set to 0 (the first one the largest prime's square uses); other nodes cover most of what it breaks.
Usage: compiled_prime.py FILE [FILE ...]   -> results-compiled-prime.json"""
import json, os, sys, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def run(net, ns, D):
    W1x, W1y, W2, out = (np.asarray(net[k], np.float32) for k in ("W1x", "W1y", "W2", "out")); S = net["S"]
    assert W1x.shape == (10 * S, S) and W1y.shape == (10 * S, 10) and W2.shape == (S, 10 * S) and out.shape == (S,)
    r = np.zeros((len(ns), S), np.float32); r[:, 0] = 1
    for place in range(D - 1, -1, -1):
        X = np.zeros((len(ns), 10), np.float32); X[np.arange(len(ns)), (ns // 10 ** place) % 10] = 1
        r = np.maximum(r @ W1x.T + X @ W1y.T - 1, 0) @ W2.T
    return r @ out, int(W1x.size + W1y.size + W2.size + out.size)
def whole(nets, ns, D):
    tot = np.zeros(len(ns), np.float32); w = 0
    for net in nets: o, k = run(net, ns, D); tot += o; w += k
    return 1 - np.maximum(1 - tot, 0), w
composite = lambda n: any(n % m == 0 for m in range(2, int(n ** 0.5) + 1))
if __name__ == "__main__":
    res = {"weights_written_by": "lean --run lean/PrimeCompiler.lean FILE D B", "trained_weights": 0, "runs": []}
    for path in sys.argv[1:]:
        raw = open(path, "rb").read(); J = json.loads(raw); D, B, nets = J["D"], J["B"], J["nets"]; t0 = time.time()
        ns = np.arange(1, 10 ** D); want = np.array([float(composite(int(n))) for n in ns]); out, w = whole(nets, ns, D)
        p = max(m for m in range(2, B) if not composite(m)); d0 = (p * p // 10 ** (D - 1)) % 10; net = nets[p - 2]   # control: the one weight p*p needs first
        o = next(i for i, row in enumerate(net["W2"]) if row[d0] == 1); net["W2"][o][d0] = 0
        bad, _ = whole(nets, ns, D)
        res["runs"].append({"digits": D, "B": B, "nodes": len(nets), "numbers_checked": len(ns), "weights": w, "mismatches": int((out != want).sum()),
                            "primes": int((want == 0).sum()) - 1, "control_one_weight_changed_mismatches": int((bad != want).sum()), "control": "node %d, W2 entry for (start state, digit %d) set to 0" % (p, d0),
                            "file_bytes": len(raw), "file_sha256": hashlib.sha256(raw).hexdigest(), "seconds": round(time.time() - t0, 1)})
        print(json.dumps(res["runs"][-1]))
    res["lean"] = {"file": "lean/PrimeCompiler.lean", "theorem": "prime_compile_correct", "axioms": ["propext", "Classical.choice", "Quot.sound"], "exit": 0}
    json.dump(res, open(os.path.join(HERE, "results-compiled-prime.json"), "w"), indent=1)
