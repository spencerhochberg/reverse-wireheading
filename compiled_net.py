#!/usr/bin/env python3
"""Run the weight tables that Lean's `compile` wrote (lean/Compiler.lean, theorem compile_correct), 2026-11-30.
Nothing here builds a weight: every table is loaded from the file Lean produced. The rules below are written a second
time, independently, in Python; the loaded nets are compared with them on every 5-digit string 00000..99999.
Usage: compiled_net.py [weights.json]   -> results-compiled.json   (make the file: lean --run lean/Compiler.lean weights.json)"""
import json, os, sys, hashlib, time
import numpy as np
from fsm_net import RULES, D
HERE = os.path.dirname(os.path.abspath(__file__))
def run(net, ns):
    W1x, W1y, W2, out = (np.asarray(net[k], np.float32) for k in ("W1x", "W1y", "W2", "out")); S = net["S"]
    assert W1x.shape == (10 * S, S) and W1y.shape == (10 * S, 10) and W2.shape == (S, 10 * S) and out.shape == (S,)
    r = np.zeros((len(ns), S), np.float32); r[:, 0] = 1
    for place in range(D - 1, -1, -1):
        X = np.zeros((len(ns), 10), np.float32); X[np.arange(len(ns)), (ns // 10 ** place) % 10] = 1
        r = np.maximum(r @ W1x.T + X @ W1y.T - 1, 0) @ W2.T
    return r @ out, int(W1x.size + W1y.size + W2.size + out.size)
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "compiled-weights.json"); raw = open(path, "rb").read()
    nets = json.loads(raw); ns = np.arange(10 ** D); t0 = time.time()
    res = {"weights_file_bytes": len(raw), "weights_file_sha256": hashlib.sha256(raw).hexdigest(), "weights_written_by": "lean --run lean/Compiler.lean",
           "digits": D, "strings_checked": 10 ** D, "trained_weights": 0, "rules": {}}
    for net in nets:
        S, delta, acc, rule = RULES[net["name"]]; out, w = run(net, ns); want = np.array([float(rule(int(n))) for n in ns])
        res["rules"][net["name"]] = {"states": net["S"], "weights": w, "mismatches": int((out != want).sum()), "true_on": int(want.sum())}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(HERE, "results-compiled.json"), "w"), indent=1); print(json.dumps(res))
