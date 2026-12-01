#!/usr/bin/env python3
"""Wire-level test: does Qwen2.5-7B carry the tree's divisibility nodes D2, D3, D5, D7 as wires?
Causal model (the tree): composite(n) = OR over primes q <= 43, q < n, of Dq(n), Dq(n) = (n % q == 0). Exact for n <= 2000.
Interchange intervention: move node Dp's value from a source number m into a base number n inside the network
(a k-dim subspace of the residual stream at the last token, layer L) and score the output against the tree's
counterfactual: composite' = Dp(m) OR any_{q != p} Dq(n).
Usage: wire_test.py out_dir [N]
Environment (defaults reproduce the first run): WT_MODEL, WT_LAYERS "6,10,14,18,22", WT_POS "-1" (token positions to
intervene at; -2 is the number's last digit when digits are single tokens), WT_SPLICE "0" (1 = after the interchange,
write the hand-set net's wire values into the learned subspaces at WT_SPLICE_LAYER, token WT_SPLICE_POS "-1", and see whether the answers follow),
WT_JOINT "0" (1 = with WT_SPLICE, also write all four wires as one joint write; WT_JOINT_K "32,64", WT_JOINT_STEPS "300"),
WT_FULL "0" (1 = stage 6: write the whole 25-prime net of crafted97.py, every wire plus its small-prime detector, into one
joint place at WT_SPLICE_LAYER; WT_FULL_K "32"), WT_ONLY_FULL "0" (1 = skip the four-node stages 2 to 5)."""
import sys, json, math, time, random, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
os.makedirs(out, exist_ok=True)
torch.manual_seed(0); random.seed(0)
MID = os.environ.get("WT_MODEL", "Qwen/Qwen2.5-7B")
SHOTS = [(2,"prime"),(4,"composite"),(9,"composite"),(13,"prime"),(21,"composite"),(29,"prime"),(35,"composite")]
PREFIX = "Is each number prime or composite?\n" + "".join(f"{n}: {a}\n" for n,a in SHOTS)
NODES = [] if os.environ.get("WT_ONLY_FULL", "0") == "1" else [2,3,5,7]; LAYERS = [int(x) for x in os.environ.get("WT_LAYERS", "6,10,14,18,22").split(",")]; K = 8
POS = [int(x) for x in os.environ.get("WT_POS", "-1").split(",")]; SPLICE = os.environ.get("WT_SPLICE", "0") == "1"
SPL = int(os.environ.get("WT_SPLICE_LAYER", "22")); SPOS = int(os.environ.get("WT_SPLICE_POS", "-1")); CACHE = sorted(set(POS + [-1]))
PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43]
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
GPU_GIB = os.environ.get("WT_GPU_GIB")   # set when the GPU is shared: same bf16 weights, the rest streamed from CPU memory
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="auto" if GPU_GIB else {"": 0},
    **({"max_memory": {0: f"{GPU_GIB}GiB", "cpu": "60GiB"}} if GPU_GIB else {})); model.eval()
for p in model.parameters(): p.requires_grad_(False)
dev = torch.device("cuda:0")
tp = tok(" prime", add_special_tokens=False).input_ids[0]; tc = tok(" composite", add_special_tokens=False).input_ids[0]
assert tp != tc
ns = list(range(11, N+1)); idx = {n:i for i,n in enumerate(ns)}
def D(n,q): return int(n % q == 0 and q < n)
def comp(n): return int(any(D(n,q) for q in PRIMES))
def cf(n,m,p): return int(D(m,p) or any(D(n,q) for q in PRIMES if q != p))   # tree's counterfactual: composite?
def enc(batch): return tok([PREFIX + f"{n}:" for n in batch], return_tensors="pt", padding=True).to(dev)
log = open(f"{out}/log.txt","a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s+"\n"); log.flush()

# ---- stage 1: cache last-token residuals at every layer, and the model's own answers
t0 = time.time(); Hc = {q: [] for q in CACHE}; margin = []
if -2 in CACHE:   # position -2 must be the number's last digit
    for n in (11, 407, 1999): assert tok.decode(enc([n]).input_ids[0, -2]).strip() == str(n)[-1], "digits are not single tokens here"
with torch.no_grad():
    for i in range(0, len(ns), 64):
        o = model(**enc(ns[i:i+64]), output_hidden_states=True)
        for q in CACHE: Hc[q].append(torch.stack([h[:, q, :] for h in o.hidden_states], 1).float().cpu())
        lg = o.logits[:, -1, :].float(); margin.append((lg[:, tc] - lg[:, tp]).cpu())
Hs = {q: torch.cat(v) for q, v in Hc.items()}; H = Hs[-1]; margin = torch.cat(margin)   # H[n, layer, d]; margin > 0 means "composite"
truth = torch.tensor([comp(n) for n in ns]); says = (margin > 0).long()
base_acc = (says == truth).float().mean().item()
say("stage1", H.shape, "model accuracy", round(base_acc,4), "s", round(time.time()-t0,1))
perm = list(range(len(ns))); random.shuffle(perm); cut = int(0.6*len(ns))
tr, te = sorted(perm[:cut]), sorted(perm[cut:])
res = {"model": MID, "N": N, "domain": [11, N], "prefix": PREFIX, "layers": LAYERS, "positions": POS, "k": K, "nodes": NODES,
       "model_accuracy": base_acc, "n_train_numbers": len(tr), "n_test_numbers": len(te), "probe": {}, "interchange": []}

# ---- stage 2: linear probes (where is each node readable?). Ridge on train numbers, balanced accuracy on test numbers.
def bal_acc(pred, y):
    return 0.5*((pred[y==1]==1).float().mean() + (pred[y==0]==0).float().mean()).item()
def probe(L, y, lam=1e2, H=None):
    X = (Hs[-1] if H is None else H)[:, L, :].to(dev); mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
    Xtr = (X[tr]-mu)/sd; Xte = (X[te]-mu)/sd; ytr = y[tr].float().to(dev); w8 = torch.where(ytr==1, 0.5/ytr.mean(), 0.5/(1-ytr.mean()))
    Kmat = Xtr @ Xtr.T; a = torch.linalg.solve(Kmat*w8[:,None] + lam*torch.eye(len(tr), device=dev), w8*(2*ytr-1))
    w = Xtr.T @ a
    return bal_acc(((Xte @ w) > 0).long().cpu(), y[te])
for p in NODES:
    y = torch.tensor([D(n,p) for n in ns]); ysh = y[torch.randperm(len(y))]
    res["probe"][p] = {"real": [round(probe(L, y),4) for L in range(H.shape[1])],
                       "shuffled": [round(probe(L, ysh),4) for L in range(H.shape[1])]}
    for q in CACHE:
        if q != -1: res.setdefault("probe_pos%d" % q, {})[p] = {"real": [round(probe(L, y, H=Hs[q]),4) for L in range(H.shape[1])]}
    say("probe D%d" % p, "best layer", max(range(H.shape[1]), key=lambda L: res["probe"][p]["real"][L]), res["probe"][p]["real"])
json.dump(res, open(f"{out}/results.json","w"))

# ---- stage 3: interchange interventions
def pairs_for(p, pool, n_change, n_rand):
    nums = [ns[i] for i in pool]
    primes = [n for n in nums if not comp(n)]
    only_p = [n for n in nums if D(n,p) and not any(D(n,q) for q in PRIMES if q != p)]   # composite only because of p
    has = [n for n in nums if D(n,p)]; hasnt = [n for n in nums if not D(n,p)]
    a = [(random.choice(primes), random.choice(has), "a") for _ in range(n_change//2)]     # expect: prime -> composite
    b = [(random.choice(only_p), random.choice(hasnt), "b") for _ in range(n_change//2)]   # expect: composite -> prime
    r = [(random.choice(nums), random.choice(nums), "r") for _ in range(n_rand)]
    return a + b + r, {"primes": len(primes), "only_p": len(only_p)}
def run_patched(bases, L, newh, pos=-1):
    """forward the base prompts with the residual at token pos after block L-1 replaced by newh; returns margin (composite - prime)"""
    def hook(mod, inp, outp):
        hs = outp[0] if isinstance(outp, tuple) else outp
        hs = hs.clone(); hs[:, pos, :] = newh.to(hs.dtype)
        return (hs,) + tuple(outp[1:]) if isinstance(outp, tuple) else hs
    h = model.model.layers[L-1].register_forward_hook(hook)
    try: lg = model(**enc(bases)).logits[:, -1, :].float()
    finally: h.remove()
    return lg[:, tc] - lg[:, tp]
def hb_hs(batch, L, pos=-1):
    H = Hs[pos]
    b = torch.tensor([idx[x[0]] for x in batch]); s = torch.tensor([idx[x[1]] for x in batch])
    return H[b, L, :].to(dev), H[s, L, :].to(dev)
def swap(hb, hs, Q): return hb + ((hs - hb) @ Q) @ Q.T
def evaluate(p, L, pairs, Q, B=48, pos=-1):
    outm = []
    with torch.no_grad():
        for i in range(0, len(pairs), B):
            bt = pairs[i:i+B]; hb, hs = hb_hs(bt, L, pos)
            newh = hs if Q is None else swap(hb, hs, Q)
            outm.append(run_patched([x[0] for x in bt], L, newh, pos).cpu())
    return (torch.cat(outm) > 0).long()
def score(pred, pairs, p):
    r = {}
    for kind in "abr":
        sel = [i for i,x in enumerate(pairs) if x[2]==kind]
        r[kind] = round(sum(int(pred[i]) == cf(pairs[i][0], pairs[i][1], p) for i in sel)/len(sel), 4)
    return r
subs = {}; teps = {}; das_pred = {}
for pos, p in [(pos, p) for pos in POS for p in NODES]:
    trp, _ = pairs_for(p, tr, 3200, 3200); tep, counts = pairs_for(p, te, 600, 400); teps[(pos, p)] = tep
    y_p = torch.tensor([D(n,p) for n in ns])
    for L in LAYERS:
        t1 = time.time(); X = Hs[pos][:, L, :].to(dev)
        dm = X[tr][y_p[tr]==1].mean(0) - X[tr][y_p[tr]==0].mean(0); Qdm = (dm/dm.norm())[:, None]
        # DAS: learn a k-dim subspace on train-number pairs; the model stays frozen
        R = torch.nn.Parameter(torch.cat([Qdm, torch.randn(X.shape[1], K-1, device=dev)/math.sqrt(X.shape[1])], 1))
        opt = torch.optim.Adam([R], lr=2e-3); random.shuffle(trp); losses = []
        for step in range(200):
            bt = trp[step*32:(step+1)*32]; hb, hs = hb_hs(bt, L, pos)
            Q, _ = torch.linalg.qr(R); m = run_patched([x[0] for x in bt], L, swap(hb, hs, Q), pos)
            y = torch.tensor([cf(x[0], x[1], p) for x in bt], device=dev).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        Qdas = torch.linalg.qr(R.detach())[0]
        Qrand = torch.linalg.qr(torch.randn(X.shape[1], K, device=dev))[0]
        subs[(pos, p, L)] = Qdas.cpu(); das_pred[(pos, p, L)] = None
        row = {"node": p, "layer": L, "pos": pos, "test_pool": counts, "das_loss_first_last": [round(sum(losses[:10])/10,4), round(sum(losses[-10:])/10,4)]}
        preds = {"none": evaluate(p, L, tep, torch.zeros(X.shape[1], 1, device=dev), pos=pos), "full_patch": evaluate(p, L, tep, None, pos=pos),
                 "diff_means_1d": evaluate(p, L, tep, Qdm, pos=pos), "das_%dd" % K: evaluate(p, L, tep, Qdas, pos=pos), "random_%dd" % K: evaluate(p, L, tep, Qrand, pos=pos)}
        for name, pred in preds.items(): row[name] = score(pred, tep, p)
        # specificity: the same DAS-swapped outputs scored against the other nodes' counterfactuals on kind a/b pairs
        row["das_scored_as_other_node"] = {q: score(preds["das_%dd" % K], tep, q) for q in NODES if q != p}
        # full patch scored as "output becomes the source's own answer"
        fp = preds["full_patch"]; row["full_patch_takes_source_answer"] = round(sum(int(fp[i]) == comp(x[1]) for i,x in enumerate(tep))/len(tep), 4)
        row["examples"] = [{"base": x[0], "source": x[1], "kind": x[2], "tree_says_composite": cf(x[0],x[1],p),
                            "net_before": int(says[idx[x[0]]]), "net_after_das": int(preds["das_%dd" % K][i])}
                           for i,x in list(enumerate(tep))[:6] + list(enumerate(tep))[300:306]]
        row["seconds"] = round(time.time()-t1,1); res["interchange"].append(row)
        say(json.dumps({k:v for k,v in row.items() if k != "examples"}))
        json.dump(res, open(f"{out}/results.json","w"))
        torch.save({"%d_%d_%d" % k: v for k, v in subs.items()}, f"{out}/subspaces.pt")

# ---- stage 4: splice. The hand-set net (crafted_net.py) computes each wire; its value is written into the learned
# subspace as that value's average coordinates (from train numbers). No activation from a source number is used.
if SPLICE and all((SPOS, p, SPL) in subs for p in NODES):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from crafted_net import forward as crafted
    CW = {n: {p: int(v) for p, v in crafted(n)[0].items()} for n in ns}
    assert all(CW[n][p] == D(n,p) for n in ns for p in NODES)
    L = SPL; X = Hs[SPOS][:, L, :].to(dev); g = torch.Generator(device="cpu").manual_seed(1)
    def cents_for(Q, p):
        c = X[tr] @ Q; y = torch.tensor([D(ns[i],p) for i in tr], device=dev)
        return torch.stack([c[y==0].mean(0), c[y==1].mean(0)])
    Qs = {p: subs[(SPOS, p, L)].to(dev) for p in NODES}; Cs = {p: cents_for(Qs[p], p) for p in NODES}
    Qr = {p: torch.linalg.qr(torch.randn(X.shape[1], K, generator=g).to(dev))[0] for p in NODES}; Cr = {p: cents_for(Qr[p], p) for p in NODES}
    def spliced(bases, vals, Qd=Qs, Cd=Cs, B=48):
        """vals: {p: list of 0/1, one per base}. Returns the net's answer (1 = composite) with those wire values written in."""
        outm = []
        with torch.no_grad():
            for i in range(0, len(bases), B):
                h = Hs[SPOS][torch.tensor([idx[n] for n in bases[i:i+B]]), L, :].to(dev)
                for p, v in vals.items():
                    tgt = Cd[p][torch.tensor(v[i:i+B], device=dev)]; h = h + (tgt - h @ Qd[p]) @ Qd[p].T
                outm.append(run_patched(bases[i:i+B], L, h, SPOS).cpu())
        return (torch.cat(outm) > 0).long()
    tn = [ns[i] for i in te]; before = says[torch.tensor(te)]; tr_te = truth[torch.tensor(te)]
    S = {"layer": L, "pos": SPOS, "test_numbers": len(tn), "accuracy_unspliced": round((before == tr_te).float().mean().item(), 4), "faithful": {}, "counterfactual": {}}
    # A. faithful: write the crafted net's own value for the same number. The answers should not move.
    for name, nodes in [("D%d" % p, [p]) for p in NODES] + [("all_four", NODES)]:
        for tag, Qd, Cd in (("", Qs, Cs), ("_random_subspace", Qr, Cr)):
            a = spliced(tn, {p: [CW[n][p] for n in tn] for p in nodes}, Qd, Cd)
            S["faithful"][name + tag] = {"same_answer_as_unspliced": round((a == before).float().mean().item(), 4),
                                         "accuracy": round((a == tr_te).float().mean().item(), 4)}
    # B. counterfactual: write the crafted net's value for a different number m; score against the tree, same pairs as the swap test
    for p in NODES:
        tep = teps[(SPOS, p)]; bases = [x[0] for x in tep]
        S["counterfactual"]["D%d" % p] = {"crafted_value": score(spliced(bases, {p: [CW[x[1]][p] for x in tep]}), tep, p),
            "crafted_value_random_subspace": score(spliced(bases, {p: [CW[x[1]][p] for x in tep]}, Qr, Cr), tep, p),
            "swap_from_source_activations": next(r["das_%dd" % K] for r in res["interchange"] if r["node"] == p and r["layer"] == L and r.get("pos", -1) == SPOS)}
    # C. all four wires from a different number at once
    def cf4(n, m): return int(any(D(m,q) for q in NODES) or any(D(n,q) for q in PRIMES if q not in NODES))
    primes = [n for n in tn if not comp(n)]; small_only = [n for n in tn if comp(n) and not any(D(n,q) for q in PRIMES if q not in NODES)]
    has = [n for n in tn if any(D(n,q) for q in NODES)]; hasnt = [n for n in tn if not any(D(n,q) for q in NODES)]
    prs = [(random.choice(primes), random.choice(has), "a") for _ in range(300)] + [(random.choice(small_only), random.choice(hasnt), "b") for _ in range(300)] \
        + [(random.choice(tn), random.choice(tn), "r") for _ in range(400)]
    a = spliced([x[0] for x in prs], {p: [CW[x[1]][p] for x in prs] for p in NODES})
    S["all_four_counterfactual"] = {k: round(sum(int(a[i]) == cf4(x[0], x[1]) for i, x in enumerate(prs) if x[2] == k) / sum(x[2] == k for x in prs), 4) for k in "abr"}
    S["all_four_examples"] = [{"base": x[0], "wires_from": x[1], "kind": x[2], "tree_says_composite": cf4(x[0], x[1]), "net_before": int(says[idx[x[0]]]),
                               "net_after": int(a[i])} for i, x in list(enumerate(prs))[:8] + list(enumerate(prs))[300:308]]
    S["subspace_overlap"] = {"D%d_D%d" % (p, q): round(((Qs[p].T @ Qs[q])**2).sum().item() / K, 4) for p in NODES for q in NODES if p < q}
    res["splice"] = S; say("splice", json.dumps({k: v for k, v in S.items() if k != "all_four_examples"}))
    json.dump(res, open(f"{out}/results.json","w"))

# ---- stage 5 (WT_JOINT=1): write all four wires as one joint write, scored on the same 1,000 pairs as stage 4 C.
# Stage 4 wrote the four 8-d places one after another; they overlap, so each write partly undid the one before.
# Arms: (1) the four learned places stacked, one minimum-norm write that sets all four at once (per-node targets, then
# targets from an additive fit in the stacked coordinates); (2) one joint place of WT_JOINT_K dims learned by DAS on
# all-four swaps (initialised from the four 8-d places), written with additive and per-pattern targets, beside
# Qwen's own joint swap and a random place of the same size.
if SPLICE and os.environ.get("WT_JOINT", "0") == "1" and "splice" in res:
    t5 = time.time(); KJS = [int(x) for x in os.environ.get("WT_JOINT_K", "32,64").split(",")]
    J = {"layer": L, "pos": SPOS, "pairs": "stage 4 C pairs (300 a, 300 b, 400 r)", "arms": {}}
    bits = lambda n: [CW[n][p] for p in NODES]
    def sc4(pred, pp=prs):
        return {k: round(sum(int(pred[i]) == cf4(x[0], x[1]) for i, x in enumerate(pp) if x[2] == k) / sum(x[2] == k for x in pp), 4) for k in "abr"}
    def write_joint(bases, Q, T, B=48):
        """minimum-norm change to h that makes h @ Q equal T (rows: one per base); Q need not be orthonormal"""
        G = torch.linalg.pinv(Q.T @ Q); outm = []
        with torch.no_grad():
            for i in range(0, len(bases), B):
                h = Hs[SPOS][torch.tensor([idx[n] for n in bases[i:i+B]]), L, :].to(dev)
                h = h + ((T[i:i+B] - h @ Q) @ G) @ Q.T
                outm.append(run_patched(bases[i:i+B], L, h, SPOS).cpu())
        return (torch.cat(outm) > 0).long()
    trn = [ns[i] for i in tr]
    Z = lambda nums: torch.tensor([[1.0] + [float(b) for b in bits(n)] for n in nums], device=dev)
    def additive(Q):   # coordinates as a linear function of the four wires, fitted on train numbers
        W = torch.linalg.lstsq(Z(trn), X[tr] @ Q).solution
        return lambda nums: Z(nums) @ W
    def pattern(Q, floor=3):   # mean coordinates of train numbers with the same four-wire pattern; additive where rare
        C = X[tr] @ Q; add = additive(Q); keys = [tuple(bits(n)) for n in trn]; mean = {}
        for kk in set(keys):
            sel = [i for i, x in enumerate(keys) if x == kk]
            if len(sel) >= floor: mean[kk] = C[sel].mean(0)
        def f(nums):
            A = add(nums); return torch.stack([mean.get(tuple(bits(n)), A[j]) for j, n in enumerate(nums)])
        f.patterns = len(mean); return f
    def arm(name, Q, target_fn, extra=None):
        fb = [x[0] for x in prs]; src = [x[1] for x in prs]
        a = write_joint(fb, Q, target_fn(src)); f = write_joint(tn, Q, target_fn(tn))
        row = {"counterfactual": sc4(a), "faithful": {"same_answer_as_unspliced": round((f == before).float().mean().item(), 4),
               "accuracy": round((f == tr_te).float().mean().item(), 4)}}
        if extra: row.update(extra)
        row["b_examples"] = [{"base": x[0], "wires_from": x[1], "net_after": int(a[i])} for i, x in enumerate(prs) if x[2] == "b"][:8]
        J["arms"][name] = row; say("joint", name, json.dumps({k: v for k, v in row.items() if k != "b_examples"}))
        json.dump({**res, "joint": J}, open(f"{out}/results.json", "w"))
    Qcat = torch.cat([Qs[p] for p in NODES], 1)
    node_targets = lambda Ct: (lambda nums: torch.cat([Ct[p][torch.tensor([CW[n][p] for n in nums], device=dev)] for p in NODES], 1))
    arm("stacked_4x8_node_targets", Qcat, node_targets(Cs))
    arm("stacked_4x8_additive", Qcat, additive(Qcat))
    def pairs4(nums, na, nb, nr):
        pr = [n for n in nums if not comp(n)]; so = [n for n in nums if comp(n) and not any(D(n,q) for q in PRIMES if q not in NODES)]
        hs_ = [n for n in nums if any(D(n,q) for q in NODES)]; hn = [n for n in nums if not any(D(n,q) for q in NODES)]
        return [(random.choice(pr), random.choice(hs_), "a") for _ in range(na)] + [(random.choice(so), random.choice(hn), "b") for _ in range(nb)] \
            + [(random.choice(nums), random.choice(nums), "r") for _ in range(nr)]
    trp4 = pairs4(trn, 3200, 3200, 3200); steps = int(os.environ.get("WT_JOINT_STEPS", "300"))
    for KJ in KJS:
        init = Qcat if KJ == Qcat.shape[1] else torch.cat([Qcat, torch.randn(X.shape[1], KJ - Qcat.shape[1], device=dev) / math.sqrt(X.shape[1])], 1)
        R = torch.nn.Parameter(init.clone()); opt = torch.optim.Adam([R], lr=2e-3); random.shuffle(trp4); losses = []
        for step in range(steps):
            bt = trp4[(step*32) % len(trp4):(step*32) % len(trp4) + 32]; hb, hs = hb_hs(bt, L, SPOS)
            Q, _ = torch.linalg.qr(R); m = run_patched([x[0] for x in bt], L, swap(hb, hs, Q), SPOS)
            y = torch.tensor([cf4(x[0], x[1]) for x in bt], device=dev).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        Qj = torch.linalg.qr(R.detach())[0]; Qrj = torch.linalg.qr(torch.randn(X.shape[1], KJ, generator=g).to(dev))[0]
        with torch.no_grad():   # Qwen's own joint swap: the source number's activations in this place
            own = torch.cat([run_patched([x[0] for x in prs[i:i+48]], L, swap(*hb_hs(prs[i:i+48], L, SPOS), Qj), SPOS).cpu() for i in range(0, len(prs), 48)]) > 0
        pat = pattern(Qj)
        info = {"k": KJ, "das_loss_first_last": [round(sum(losses[:10])/10, 4), round(sum(losses[-10:])/10, 4)],
                "own_joint_swap": sc4(own.long()), "overlap_with_four_places": round(((Qj.T @ Qcat)**2).sum().item() / Qcat.shape[1], 4)}
        arm("joint_das_%dd_additive" % KJ, Qj, additive(Qj), info)
        arm("joint_das_%dd_pattern" % KJ, Qj, pat, {"k": KJ, "patterns_with_3_or_more": pat.patterns})
        arm("random_%dd_additive" % KJ, Qrj, additive(Qrj), {"k": KJ})
    J["seconds"] = round(time.time() - t5, 1); res["joint"] = J
    json.dump(res, open(f"{out}/results.json", "w"))
# ---- stage 6 (WT_FULL=1): the whole prime test. crafted97.py (25 divisibility wires for every prime <= 97 and a
# small-prime detector E; hand-set, proved in lean/CraftedNet97.lean) computes all 26 wires; they are written into one
# joint place at layer SPL. Every composite in range has a node, so the tree's counterfactual for any pair is simply the
# source number's own answer: a (prime base, composite source) should turn composite; b (composite base, prime source)
# should turn prime, whatever the base's factor. Arms per place: additive targets (coordinates as a linear function of
# the 26 wires), per-pattern targets, and the output bit alone (two centroids), beside Qwen's own swap and a random place.
if os.environ.get("WT_FULL", "0") == "1":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import crafted97
    t6 = time.time(); L6 = SPL; X6 = Hs[SPOS][:, L6, :].to(dev); g6 = torch.Generator(device="cpu").manual_seed(2)
    FN = crafted97.P + ["E"]; CW97 = {}
    for n in ns:
        w, o = crafted97.forward(n); CW97[n] = [int(w[k]) for k in FN]
        assert int(o) == 1 - comp(n), n
    trn6 = [ns[i] for i in tr]; tn6 = [ns[i] for i in te]
    before6 = says[torch.tensor(te)]; truth6 = truth[torch.tensor(te)]
    def prs_full(nums, na, nb, nr):
        pr = [n for n in nums if not comp(n)]; co = [n for n in nums if comp(n)]
        return [(random.choice(pr), random.choice(co), "a") for _ in range(na)] + [(random.choice(co), random.choice(pr), "b") for _ in range(nb)] \
            + [(random.choice(nums), random.choice(nums), "r") for _ in range(nr)]
    prs6 = prs_full(tn6, 300, 300, 400)
    def sc6(pred):
        return {k: round(sum(int(pred[i]) == comp(x[1]) for i, x in enumerate(prs6) if x[2] == k) / sum(x[2] == k for x in prs6), 4) for k in "abr"}
    def write6(bases, Q, T, B=48):
        G = torch.linalg.pinv(Q.T @ Q); outm = []
        with torch.no_grad():
            for i in range(0, len(bases), B):
                h = Hs[SPOS][torch.tensor([idx[n] for n in bases[i:i+B]]), L6, :].to(dev)
                h = h + ((T[i:i+B] - h @ Q) @ G) @ Q.T
                outm.append(run_patched(bases[i:i+B], L6, h, SPOS).cpu())
        return (torch.cat(outm) > 0).long()
    Z6 = lambda nums: torch.tensor([[1.0] + [float(b) for b in CW97[n]] for n in nums], device=dev)
    def additive6(Q):
        W = torch.linalg.lstsq(Z6(trn6), X6[tr] @ Q).solution
        return lambda nums: Z6(nums) @ W
    def pattern6(Q, floor=3):
        C = X6[tr] @ Q; add = additive6(Q); keys = [tuple(CW97[n]) for n in trn6]; mean = {}
        for kk in set(keys):
            sel = [i for i, x in enumerate(keys) if x == kk]
            if len(sel) >= floor: mean[kk] = C[sel].mean(0)
        def f(nums):
            A = add(nums); return torch.stack([mean.get(tuple(CW97[n]), A[j]) for j, n in enumerate(nums)])
        f.patterns = len(mean); return f
    def output_bit6(Q):
        C = X6[tr] @ Q; y = torch.tensor([comp(n) for n in trn6], device=dev); cen = torch.stack([C[y == 0].mean(0), C[y == 1].mean(0)])
        return lambda nums: cen[torch.tensor([comp(n) for n in nums], device=dev)]
    F = {"layer": L6, "pos": SPOS, "wires": len(FN), "pairs": "test numbers: 300 a (prime base, composite source), 300 b (composite base, prime source), 400 r",
         "primes_in_test": sum(1 - comp(n) for n in tn6), "arms": {}}
    def arm6(name, Q, target_fn, extra=None):
        a = write6([x[0] for x in prs6], Q, target_fn([x[1] for x in prs6])); f = write6(tn6, Q, target_fn(tn6))
        row = {"counterfactual": sc6(a), "faithful": {"same_answer_as_unspliced": round((f == before6).float().mean().item(), 4),
               "accuracy": round((f == truth6).float().mean().item(), 4)}}
        if extra: row.update(extra)
        row["b_examples"] = [{"base": x[0], "source": x[1], "net_after": int(a[i])} for i, x in enumerate(prs6) if x[2] == "b"][:8]
        F["arms"][name] = row; say("full", name, json.dumps({k: v for k, v in row.items() if k != "b_examples"}))
        json.dump({**res, "full": F}, open(f"{out}/results.json", "w"))
    trp6 = prs_full(trn6, 3200, 3200, 3200); steps6 = int(os.environ.get("WT_JOINT_STEPS", "300"))
    yc = torch.tensor([comp(n) for n in trn6], device=dev); dm6 = X6[tr][yc == 1].mean(0) - X6[tr][yc == 0].mean(0)
    for KF in [int(x) for x in os.environ.get("WT_FULL_K", "32").split(",")]:
        R = torch.nn.Parameter(torch.cat([(dm6 / dm6.norm())[:, None], torch.randn(X6.shape[1], KF - 1, device=dev) / math.sqrt(X6.shape[1])], 1))
        opt = torch.optim.Adam([R], lr=2e-3); random.shuffle(trp6); losses = []
        for step in range(steps6):
            bt = trp6[(step*32) % len(trp6):(step*32) % len(trp6) + 32]; hb, hs = hb_hs(bt, L6, SPOS)
            Q, _ = torch.linalg.qr(R); m = run_patched([x[0] for x in bt], L6, swap(hb, hs, Q), SPOS)
            y = torch.tensor([comp(x[1]) for x in bt], device=dev).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        Qf = torch.linalg.qr(R.detach())[0]; Qrf = torch.linalg.qr(torch.randn(X6.shape[1], KF, generator=g6).to(dev))[0]
        with torch.no_grad():
            own = torch.cat([run_patched([x[0] for x in prs6[i:i+48]], L6, swap(*hb_hs(prs6[i:i+48], L6, SPOS), Qf), SPOS).cpu() for i in range(0, len(prs6), 48)]) > 0
        pat = pattern6(Qf)
        info = {"k": KF, "das_loss_first_last": [round(sum(losses[:10])/10, 4), round(sum(losses[-10:])/10, 4)], "own_swap": sc6(own.long())}
        arm6("joint_das_%dd_additive" % KF, Qf, additive6(Qf), info)
        arm6("joint_das_%dd_pattern" % KF, Qf, pat, {"k": KF, "patterns_with_3_or_more": pat.patterns})
        arm6("joint_das_%dd_output_bit" % KF, Qf, output_bit6(Qf), {"k": KF})
        arm6("random_%dd_additive" % KF, Qrf, additive6(Qrf), {"k": KF})
    F["seconds"] = round(time.time() - t6, 1); res["full"] = F
    json.dump(res, open(f"{out}/results.json", "w"))
say("done", round(time.time()-t0,1))
