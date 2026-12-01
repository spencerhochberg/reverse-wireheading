#!/usr/bin/env python3
"""Wire-level test: does Qwen2.5-7B carry the tree's divisibility nodes D2, D3, D5, D7 as wires?
Causal model (the tree): composite(n) = OR over primes q <= 43, q < n, of Dq(n), Dq(n) = (n % q == 0). Exact for n <= 2000.
Interchange intervention: move node Dp's value from a source number m into a base number n inside the network
(a k-dim subspace of the residual stream at the last token, layer L) and score the output against the tree's
counterfactual: composite' = Dp(m) OR any_{q != p} Dq(n).
Usage: wire_test.py out_dir [N]"""
import sys, json, math, time, random, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
os.makedirs(out, exist_ok=True)
torch.manual_seed(0); random.seed(0)
MID = "Qwen/Qwen2.5-7B"
SHOTS = [(2,"prime"),(4,"composite"),(9,"composite"),(13,"prime"),(21,"composite"),(29,"prime"),(35,"composite")]
PREFIX = "Is each number prime or composite?\n" + "".join(f"{n}: {a}\n" for n,a in SHOTS)
NODES = [2,3,5,7]; LAYERS = [6,10,14,18,22]; K = 8
PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43]
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map={"": 0}); model.eval()
for p in model.parameters(): p.requires_grad_(False)
dev = model.device
tp = tok(" prime", add_special_tokens=False).input_ids[0]; tc = tok(" composite", add_special_tokens=False).input_ids[0]
ns = list(range(11, N+1)); idx = {n:i for i,n in enumerate(ns)}
def D(n,q): return int(n % q == 0 and q < n)
def comp(n): return int(any(D(n,q) for q in PRIMES))
def cf(n,m,p): return int(D(m,p) or any(D(n,q) for q in PRIMES if q != p))   # tree's counterfactual: composite?
def enc(batch): return tok([PREFIX + f"{n}:" for n in batch], return_tensors="pt", padding=True).to(dev)
log = open(f"{out}/log.txt","a")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s+"\n"); log.flush()

# ---- stage 1: cache last-token residuals at every layer, and the model's own answers
t0 = time.time(); H = []; margin = []
with torch.no_grad():
    for i in range(0, len(ns), 64):
        o = model(**enc(ns[i:i+64]), output_hidden_states=True)
        H.append(torch.stack([h[:, -1, :] for h in o.hidden_states], 1).float().cpu())
        lg = o.logits[:, -1, :].float(); margin.append((lg[:, tc] - lg[:, tp]).cpu())
H = torch.cat(H); margin = torch.cat(margin)          # H[n, layer, d]; margin > 0 means "composite"
truth = torch.tensor([comp(n) for n in ns]); says = (margin > 0).long()
base_acc = (says == truth).float().mean().item()
say("stage1", H.shape, "model accuracy", round(base_acc,4), "s", round(time.time()-t0,1))
perm = list(range(len(ns))); random.shuffle(perm); cut = int(0.6*len(ns))
tr, te = sorted(perm[:cut]), sorted(perm[cut:])
res = {"model": MID, "N": N, "domain": [11, N], "prefix": PREFIX, "layers": LAYERS, "k": K, "nodes": NODES,
       "model_accuracy": base_acc, "n_train_numbers": len(tr), "n_test_numbers": len(te), "probe": {}, "interchange": []}

# ---- stage 2: linear probes (where is each node readable?). Ridge on train numbers, balanced accuracy on test numbers.
def bal_acc(pred, y):
    return 0.5*((pred[y==1]==1).float().mean() + (pred[y==0]==0).float().mean()).item()
def probe(L, y, lam=1e2):
    X = H[:, L, :].to(dev); mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
    Xtr = (X[tr]-mu)/sd; Xte = (X[te]-mu)/sd; ytr = y[tr].float().to(dev); w8 = torch.where(ytr==1, 0.5/ytr.mean(), 0.5/(1-ytr.mean()))
    Kmat = Xtr @ Xtr.T; a = torch.linalg.solve(Kmat*w8[:,None] + lam*torch.eye(len(tr), device=dev), w8*(2*ytr-1))
    w = Xtr.T @ a
    return bal_acc(((Xte @ w) > 0).long().cpu(), y[te])
for p in NODES:
    y = torch.tensor([D(n,p) for n in ns]); ysh = y[torch.randperm(len(y))]
    res["probe"][p] = {"real": [round(probe(L, y),4) for L in range(H.shape[1])],
                       "shuffled": [round(probe(L, ysh),4) for L in range(H.shape[1])]}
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
def run_patched(bases, L, newh):
    """forward the base prompts with the last-token residual after block L-1 replaced by newh; returns margin (composite - prime)"""
    def hook(mod, inp, outp):
        hs = outp[0] if isinstance(outp, tuple) else outp
        hs = hs.clone(); hs[:, -1, :] = newh.to(hs.dtype)
        return (hs,) + tuple(outp[1:]) if isinstance(outp, tuple) else hs
    h = model.model.layers[L-1].register_forward_hook(hook)
    try: lg = model(**enc(bases)).logits[:, -1, :].float()
    finally: h.remove()
    return lg[:, tc] - lg[:, tp]
def hb_hs(batch, L):
    b = torch.tensor([idx[x[0]] for x in batch]); s = torch.tensor([idx[x[1]] for x in batch])
    return H[b, L, :].to(dev), H[s, L, :].to(dev)
def swap(hb, hs, Q): return hb + ((hs - hb) @ Q) @ Q.T
def evaluate(p, L, pairs, Q, B=48):
    outm = []
    with torch.no_grad():
        for i in range(0, len(pairs), B):
            bt = pairs[i:i+B]; hb, hs = hb_hs(bt, L)
            newh = hs if Q is None else swap(hb, hs, Q)
            outm.append(run_patched([x[0] for x in bt], L, newh).cpu())
    return (torch.cat(outm) > 0).long()
def score(pred, pairs, p):
    r = {}
    for kind in "abr":
        sel = [i for i,x in enumerate(pairs) if x[2]==kind]
        r[kind] = round(sum(int(pred[i]) == cf(pairs[i][0], pairs[i][1], p) for i in sel)/len(sel), 4)
    return r
for p in NODES:
    trp, _ = pairs_for(p, tr, 3200, 3200); tep, counts = pairs_for(p, te, 600, 400)
    y_p = torch.tensor([D(n,p) for n in ns])
    for L in LAYERS:
        t1 = time.time(); X = H[:, L, :].to(dev)
        dm = X[tr][y_p[tr]==1].mean(0) - X[tr][y_p[tr]==0].mean(0); Qdm = (dm/dm.norm())[:, None]
        # DAS: learn a k-dim subspace on train-number pairs; the model stays frozen
        R = torch.nn.Parameter(torch.cat([Qdm, torch.randn(X.shape[1], K-1, device=dev)/math.sqrt(X.shape[1])], 1))
        opt = torch.optim.Adam([R], lr=2e-3); random.shuffle(trp); losses = []
        for step in range(200):
            bt = trp[step*32:(step+1)*32]; hb, hs = hb_hs(bt, L)
            Q, _ = torch.linalg.qr(R); m = run_patched([x[0] for x in bt], L, swap(hb, hs, Q))
            y = torch.tensor([cf(x[0], x[1], p) for x in bt], device=dev).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m, y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        Qdas = torch.linalg.qr(R.detach())[0]
        Qrand = torch.linalg.qr(torch.randn(X.shape[1], K, device=dev))[0]
        row = {"node": p, "layer": L, "test_pool": counts, "das_loss_first_last": [round(sum(losses[:10])/10,4), round(sum(losses[-10:])/10,4)]}
        preds = {"none": evaluate(p, L, tep, torch.zeros(X.shape[1], 1, device=dev)), "full_patch": evaluate(p, L, tep, None),
                 "diff_means_1d": evaluate(p, L, tep, Qdm), "das_%dd" % K: evaluate(p, L, tep, Qdas), "random_%dd" % K: evaluate(p, L, tep, Qrand)}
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
say("done", round(time.time()-t0,1))
