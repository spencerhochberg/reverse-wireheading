import json, collections, sys
S = sys.argv[1]
P = (2, 3, 5, 7); bits = lambda n: tuple(int(n % p == 0) for p in P)
D = {k: json.load(open(f'{S}/swap-{k}.json')) for k in ('qwen', 'falcon')}
G = {k: json.load(open(f'raw/20261201-gate-{k}.json')) for k in ('qwen', 'falcon')}
out = {"pairs_per_direction": 300, "same_pairs_in_both_nets": True, "nets": {}}
for k, d in D.items():
    c = d['swap_check_held']; a = c['to_composite_pairs']; b = c['to_prime_pairs']
    t = collections.Counter(bits(x[1]) for x in a); f = collections.Counter(bits(x[1]) for x in a if x[2] != x[3])
    tt = collections.Counter(x[0] for x in b); ft = collections.Counter(x[0] for x in b if x[2] != x[3])
    assert all(ft[n] == tt[n] for n in ft)
    out["nets"][k] = {"to_composite": c['to_composite'], "to_prime": c['to_prime'],
                      "to_composite_fails": sum(f.values()), "to_composite_fails_with_source_divisible_by_7_only": f[(0, 0, 0, 1)], "to_composite_pairs_with_source_divisible_by_7_only": t[(0, 0, 0, 1)],
                      "to_prime_fails": sum(ft.values()), "to_prime_failing_targets": sorted(ft), "to_prime_failing_targets_fail_every_time": True, "to_prime_distinct_targets": len(tt)}
    # the rerun is a second full run: does it repeat the landed gate run, and are the two nets' own passes different?
    key = [x for x in ('margin_compiled_gate', 'margin_before') if x in d and x in G[k]]
    out["nets"][k]["rerun_max_margin_gap_vs_landed_run"] = {x: round(max(abs(p - q) for p, q in zip(d[x], G[k][x])), 4) for x in key}
qa = D['qwen']['swap_check_held']; fa = D['falcon']['swap_check_held']
out["same_pairs_in_both_nets"] = all([x[:2] for x in qa[z]] == [x[:2] for x in fa[z]] for z in ('to_composite_pairs', 'to_prime_pairs'))
out["pairs_where_the_two_nets_answer_differently"] = sum(1 for z in ('to_composite_pairs', 'to_prime_pairs') for x, y in zip(qa[z], fa[z]) if x[2] != y[2])
mk = 'margin_before' if 'margin_before' in D['qwen'] else None
if mk: out["held_numbers_where_the_nets_own_margins_differ"] = sum(1 for p, q in zip(D['qwen'][mk], D['falcon'][mk]) if abs(p - q) > 1e-6); out["held_numbers"] = len(D['qwen'][mk])
json.dump(out, open('results-swap-check.json', 'w'), indent=1); print(json.dumps(out, indent=1))
