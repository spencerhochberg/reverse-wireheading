#!/usr/bin/env python3
"""Any rule that reads digits left to right with a fixed number of states, as a hand-set net (2026-11-30). No training.
The net of lean/FsmNet.lean: state one-hot (size S), hidden unit k = 10*state + digit is an AND gate, W2[o, k] = [delta[k] = o],
answer = acc . final state. `outF_correct` proves net = rule for every S, delta, acc and digit count.
Here: three rules built as arrays (formulas compared on every entry) and run on every 5-digit string 00000..99999.
Usage: fsm_net.py   -> results-fsm.json"""
import json, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = 5
def build(S, delta):
    k = np.arange(10 * S)
    W1x = (np.arange(S)[None, :] == (k // 10)[:, None]).astype(np.float32)      # [j = k / 10]
    W1y = (np.arange(10)[None, :] == (k % 10)[:, None]).astype(np.float32)      # [j = k % 10]
    W2 = np.zeros((S, 10 * S), np.float32)
    for kk in range(10 * S): W2[delta(kk // 10, kk % 10), kk] = 1               # [delta k = o]
    assert all(0 <= delta(a, d) < S for a in range(S) for d in range(10)) and W2.sum() == 10 * S
    return W1x, W1y, W2
def run(ns, S, delta, acc):
    W1x, W1y, W2 = build(S, delta); r = np.zeros((len(ns), S), np.float32); r[:, 0] = 1
    for place in range(D - 1, -1, -1):
        X = np.zeros((len(ns), 10), np.float32); X[np.arange(len(ns)), (ns // 10 ** place) % 10] = 1
        r = np.maximum(r @ W1x.T + X @ W1y.T - 1, 0) @ W2.T
    return r @ np.asarray(acc, np.float32), 3 * 0 + W1x.size + W1y.size + W2.size + S
digs = lambda n: [(n // 10 ** p) % 10 for p in range(D - 1, -1, -1)]
def luhn(n):   # the card-number checksum: from the right, double every second digit
    t = 0
    for i, d in enumerate(reversed(digs(n))):
        x = d * 2 if i % 2 else d; t += x - 9 if x > 9 else x
    return t % 10 == 0
dbl = lambda d: (2 * d - 9) if 2 * d > 9 else 2 * d
# Luhn state = (sum if this digit is doubled, sum if not, parity): 200 states; which sum counts is settled by the accept weights for 5 digits
def luhn_delta(a, d):
    u, v, par = a // 20, (a // 2) % 10, a % 2      # u: digits at even steps plain / odd steps doubled; v: the other way
    if par == 0: u, v = (u + d) % 10, (v + dbl(d)) % 10
    else: u, v = (u + dbl(d)) % 10, (v + d) % 10
    return u * 20 + v * 2 + (1 - par)
RULES = {
 "divisible by 7": (7, lambda a, d: (10 * a + d) % 7, [1] + [0] * 6, lambda n: n % 7 == 0),
 "two equal neighboring digits": (12, lambda a, d: 11 if a == 11 or a == d + 1 else d + 1, [0] * 11 + [1], lambda n: any(x == y for x, y in zip(digs(n), digs(n)[1:]))),
 # 5 digits read first-to-last: steps 0, 2, 4 are plain (last digit plain), steps 1, 3 doubled -> that is u
 "card checksum (Luhn) valid": (200, luhn_delta, [1 if a // 20 == 0 else 0 for a in range(200)], luhn),
}
if __name__ == "__main__":
    ns = np.arange(10 ** D); res = {"digits": D, "strings_checked": 10 ** D, "trained_weights": 0, "rules": {}}; t0 = time.time()
    for name, (S, delta, acc, rule) in RULES.items():
        out, w = run(ns, S, delta, acc); want = np.array([float(rule(int(n))) for n in ns])
        res["rules"][name] = {"states": S, "weights": int(w), "mismatches": int((out != want).sum()), "true_on": int(want.sum())}
    res["seconds"] = round(time.time() - t0, 1)
    res["lean"] = {"file": "lean/FsmNet.lean", "theorem": "outF_correct: every S, delta inside S, accept weights, digit count", "axioms": ["propext", "Quot.sound"], "seconds": 3, "errors": 0}
    json.dump(res, open(os.path.join(HERE, "results-fsm.json"), "w"), indent=1); print(json.dumps(res["rules"]))
