#!/usr/bin/env python3
"""Put the later runs (splice, Falcon, digit position) into page/index.html between the ROWS markers.
Reads results-splice.json, results-falcon.json, results-digit.json, results-joint.json when present. Usage: build_rows.py"""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__)); J = {}
for k in ("splice", "falcon", "digit", "digit_splice"):
    f = os.path.join(here, "results-%s.json" % k.replace("_", "-"))
    if os.path.exists(f):
        r = json.load(open(f))
        J[k] = {"model": r["model"], "accuracy": r["model_accuracy"], "splice": {a: b for a, b in r.get("splice", {}).items() if a != "all_four_examples"},
                "probe": {p: v["real"] for p, v in r.get("probe_pos-2" if k == "digit" else "probe", {}).items()},
                "rows": [{a: x[a] for a in ("node", "layer", "das_8d", "random_8d", "full_patch", "full_patch_takes_source_answer")} for x in r["interchange"]]}
for key, name in (("joint", "results-joint.json"), ("falcon_joint", "results-falcon-joint.json"), ("digit_joint", "results-digit-joint.json")):
    f = os.path.join(here, name)
    if not os.path.exists(f): continue
    r = json.load(open(f))
    J[key] = {"model": r["model"], "single": {p: v for p, v in r["splice"]["counterfactual"].items()},"sequential": r["splice"]["all_four_counterfactual"], "sequential_faithful": r["splice"]["faithful"]["all_four"],
              "unspliced": r["splice"]["accuracy_unspliced"],
              "arms": {a: {k: v for k, v in b.items() if k != "b_examples"} for a, b in r["joint"]["arms"].items()}}
f = os.path.join(here, "results-splice-recount.json")
if os.path.exists(f):
    r = json.load(open(f)); keep = ("q_wrong", "f_wrong", "both_wrong", "expected_if_independent", "both_by_class")
    J["recount"] = {"held": r["held_out_numbers"], "swap_check": r["swap_check_held"], "rows": {k: {a: v[a] for a in keep} for k, v in r.items() if isinstance(v, dict) and "both_wrong" in v}}
f = os.path.join(here, "results-grown-recount.json")
if os.path.exists(f):
    r = json.load(open(f)); t = lambda v: [v["q_wrong"], v["f_wrong"], v["both_wrong"], v["both_by_class"]["prime"]]
    J["grown"] = {"held": r["held_out_numbers"], "rows": [{"p": x["largest_prime"], "nodes": x["nodes"], "fires": x["fires_on"], "out": t(x["outside_check"]),
                            "in": t(x["written_in"]) if "written_in" in x else None, "rnd": t(x["written_in_random_place"]) if "written_in_random_place" in x else None} for x in r["grown"]]}
f = os.path.join(here, "results-all-outside.json")
if os.path.exists(f):
    r = json.load(open(f)); ld = lambda n: json.load(open(os.path.join(here, n))) if os.path.exists(os.path.join(here, n)) else None
    J["all"] = {"numbers": r["numbers"], "rows": [[x["tree_up_to"], x["fires_on"], x["q_wrong"], x["f_wrong"], x["both_wrong"], x["both_below_10000"], x["both_from_10000"]] for x in r["rows"]],
                "net": ld("results-all-digits.json"), "lean": ld("results-all-lean.json")}
    g = ld("results-all-recount.json")
    if g: J["all"]["inside"] = {"held": g["held_out_numbers"], "swap_check": g["swap_check_held"], "agree": g.get("before_agrees_with_20k_record"),
                                "rows": [[x["largest_prime"], x["fires_on"]] + [x[k][a] for k in ("outside_check", "written_in", "written_in_random_place") for a in ("q_wrong", "f_wrong", "both_wrong")] + [x["from_10000"]["written_in"], x["from_10000"]["written_in_random_place"]] for x in g["grown"]]}
p = os.path.join(here, "page", "index.html"); s = open(p).read()
f = ld("results-fsm.json")
if f: J["fsm"] = {"rows": [[k, v["states"], v["weights"], v["mismatches"]] for k, v in f["rules"].items()]}
c = ld("results-compiled.json")
if c: J["compiled"] = {"rows": [[k, v["states"], v["weights"], v["mismatches"], c["control_one_weight_changed_mismatches"][k]] for k, v in c["rules"].items()]}
cp = ld("results-compiled-prime.json")
if cp: J["cprime"] = {"rows": [[x["digits"], x["nodes"], x["weights"], x["numbers_checked"], x["mismatches"], x["control_one_weight_changed_mismatches"]] for x in cp["runs"]]}
cw = ld("results-compiled-write.json")
if cw:
    t3 = lambda x: [x["q_wrong"], x["f_wrong"], x["both_wrong"]]
    J["gate"] = {"rows": [["No rule part (before)"] + t3(cw["before"]), ["Outside check"] + t3(cw["outside_check"]), ["Compiled tree wired inside, one pass"] + t3(cw["compiled_part_wired_in"]),
                          ["Selection from recorded passes (earlier method)"] + t3(cw["earlier_method_same_run"]), ["Wired into a random place (control)"] + t3(cw["compiled_part_random_place"])]}
rd = ld("results-digit-read.json")
if rd:
    t = lambda x: [x["q_wrong"], x["f_wrong"], x["both_wrong"]]; v = rd["variants"]; pc = lambda k: " / ".join(f"{100 * v[k][m]['held_whole_number']:.1f}%" for m in ("qwen", "falcon"))
    J["readout"] = {"rows": [["No rule part (before)", ""] + t(rd["before"]), ["Given digits (the prompt)", ""] + t(rd["given_digits_written_in"])] +
                    [[lab, pc(k), v[k]["qwen"]["wrong"], v[k]["falcon"]["wrong"], v[k]["both_wrong"]] for lab, k in (("Read at each digit's own position (layer 1)", "token"), ("Read at the last position (layer 4)", "last"))]}
s = re.sub(r"/\*ROWS\*/.*?/\*END\*/", lambda m: "/*ROWS*/const N=" + json.dumps(J, separators=(",", ":")) + ";/*END*/", s, flags=re.S)
open(p, "w").write(s); print({k: len(v.get("rows", v.get("arms", []))) for k, v in J.items()})
