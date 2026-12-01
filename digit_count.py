"""Count for the digit readout (2026-11-30): the Lean-compiled tree is fed the digits a fitted linear readout takes
from each net's own residual stream, instead of the digits of the prompt. Reads digit_read.py's two result files, the
gate file Lean wrote, and a write-pass result per net (margin_before, margin_fires_everywhere over the same held list).
Per number the answer is the written margin when the tree fires on the READ digits, else the untouched margin
(a selection from recorded passes; valid if a prompt's result does not depend on the others in its batch).
  python3 digit_count.py GATE.json READ_QWEN.json READ_FALCON.json WRITE_QWEN.json WRITE_FALCON.json"""
import json, os, sys
import numpy as np
from compiled_prime import whole
from compiled_write import spf
HERE = os.path.dirname(os.path.abspath(__file__))
def main(gf, rq, rf, wq, wf):
    G = json.load(open(gf)); D = G["D"]; P = max(G["nodes"]); R = [json.load(open(rq)), json.load(open(rf))]; Wr = [json.load(open(wq)), json.load(open(wf))]
    ns = Wr[0]["n"]; assert all(x["n"] == ns for x in R + Wr); N = len(ns); prime = [spf(n) == n for n in ns]
    fire = lambda nums: [int(v) for v in whole(G["nets"], np.asarray(nums, np.int64), D)[0]]
    given = fire(ns); formula = [int(spf(n) <= P and spf(n) < n) for n in ns]
    wrong = lambda m: {i for i in range(N) if (m[i] > 0) == prime[i]}                  # margin > 0 says composite
    sel = lambda X, f: [X["margin_fires_everywhere"][i] if f[i] else X["margin_before"][i] for i in range(N)]
    res = {"held_out_numbers": N, "domain": Wr[0]["domain"], "write_layer": Wr[0]["layer"], "gate_nodes": len(G["nodes"]), "largest_prime": P,
           "gate_on_given_digits_vs_arithmetic_mismatches": sum(int(a != b) for a, b in zip(given, formula)),
           "readout_layers_tried": R[0]["layers"], "one_token_per_digit_share": [x["one_token_per_digit_share"] for x in R], "variants": {}}
    for var in ("token", "last"):
        row = {}; W = []
        for name, X, M in zip(("qwen", "falcon"), R, Wr):
            ks = [k for k in X["variants"] if k.startswith(var + "@")]; k = max(ks, key=lambda k: X["variants"][k]["val_whole_number"]); v = X["variants"][k]
            read = v["held_read"]; ok = [min(max(r, 1), 10 ** D - 1) for r in read]; f = fire(ok); f = [f[i] if 1 <= read[i] < 10 ** D else 0 for i in range(N)]
            mis = [i for i in range(N) if read[i] != ns[i]]; w = wrong(sel(M, f)); W.append(w)
            row[name] = {"layer_chosen_on_fit_slice": int(k.split("@")[1]), "fit_slice_whole_number": v["val_whole_number"], "held_whole_number": v["held_whole_number"],
                         "held_by_place_ones_first": v["held_by_place"], "numbers_misread": len(mis), "gate_fires_on": sum(f),
                         "gate_differs_from_given_digits": sum(int(a != b) for a, b in zip(f, given)),
                         "primes_wrongly_fired_on": sum(1 for i in range(N) if prime[i] and f[i]),
                         "composites_missed_through_misread": sum(1 for i in range(N) if given[i] and not f[i]), "wrong": len(w)}
            row[name]["held_whole_number_by_layer"] = {q.split("@")[1]: X["variants"][q]["held_whole_number"] for q in ks}
        row["both_wrong"] = len(W[0] & W[1]); res["variants"][var] = row
    fired = {i for i in range(N) if given[i]}; b = [wrong(M["margin_before"]) for M in Wr]; g = [wrong(sel(M, given)) for M in Wr]
    tri = lambda a: {"q_wrong": len(a[0]), "f_wrong": len(a[1]), "both_wrong": len(a[0] & a[1])}
    res["before"] = tri(b); res["outside_check"] = tri([x - fired for x in b]); res["given_digits_written_in"] = tri(g)
    json.dump(res, open(os.path.join(HERE, "results-digit-read.json"), "w"), indent=1); print(json.dumps(res, indent=1))
if __name__ == "__main__": main(*sys.argv[1:6])
