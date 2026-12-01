#!/usr/bin/env python3
"""Read the number's digits out of a net's own internal state (2026-11-30), so the Lean-compiled tree can run on what
the net sees instead of on digits handed to it. One forward pass per number caches the residual at a few layers and
the last 7 token positions. For each digit place (ones .. ten-thousands) a linear 11-way readout (digits 0-9, or
"no digit here") is fitted on the fit numbers only, two ways:
  token: from the position where that digit's token sits (counted back from the colon)
  last:  from the colon position alone (the same position the write goes to)
Held-out readings are saved for every layer; the layer is chosen on a slice of the fit numbers, never on held-out.
  digit_read.py <hf-model-id> <out.json>      on the GPU host; same prompt and split as splice_recount.py (SR_HI=19999)"""
import sys, json, os, random, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from splice_recount import split
LAYERS = [1, 4, 8, 12, 16, 20]; NPOS = 7; PLACES = 5
def main(mid, out):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.manual_seed(0); random.seed(0)
    SHOTS = [(2,"prime"),(4,"composite"),(9,"composite"),(13,"prime"),(21,"composite"),(29,"prime"),(35,"composite")]
    PREFIX = "Is each number prime or composite?\n" + "".join(f"{n}: {a}\n" for n,a in SHOTS)
    tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    # 2026-12-01: DR_TRUNC=1 keeps only the layers the readout uses (the first max(LAYERS)); hidden states up to that
    # layer do not depend on later layers, so they are unchanged. For a card with less room than the whole net needs.
    if os.environ.get("DR_TRUNC"):
        from transformers import AutoConfig
        nl = AutoConfig.from_pretrained(mid).num_hidden_layers; keep = max(LAYERS)
        dm = {"model.embed_tokens": 0, "model.norm": 0, "lm_head": 0, **{f"model.layers.{i}": (0 if i < keep else "cpu") for i in range(nl)}}
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map=dm); model.model.layers = model.model.layers[:keep]
        model.eval(); dev = model.model.embed_tokens.weight.device; print("truncated to", keep, "of", nl, "layers", flush=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={"": 0}); model.eval(); dev = model.device
    if os.environ.get("SR_CAP"): torch.cuda.set_per_process_memory_fraction(float(os.environ["SR_CAP"]))   # 2026-12-01: fail loudly, never spill (Dell WSL2)
    ns, fit, held = split(); idx = {n: i for i, n in enumerate(ns)}
    ntok = lambda n: len(tok(PREFIX + f"{n}:", add_special_tokens=False).input_ids) - len(tok(PREFIX, add_special_tokens=False).input_ids) - 1
    samp = random.Random(1).sample(ns, 400); one_per_digit = sum(int(ntok(n) == len(str(n))) for n in samp) / len(samp)
    t0 = time.time(); H = []
    with torch.no_grad():
        for i in range(0, len(ns), 64):
            e = tok([PREFIX + f"{n}:" for n in ns[i:i+64]], return_tensors="pt", padding=True).to(dev)
            hs = model(**e, output_hidden_states=True).hidden_states
            H.append(torch.stack([hs[L][:, -NPOS:, :] for L in LAYERS], 1).to(torch.float16).cpu())      # b, layer, pos, d
    H = torch.cat(H); print("cached", tuple(H.shape), round(time.time() - t0, 1), flush=True)
    def cls(n, p): s = str(n); return int(s[-1 - p]) if p < len(s) else 10
    Y = torch.tensor([[cls(n, p) for p in range(PLACES)] for n in ns])
    fi = torch.tensor([idx[n] for n in fit]); hi = torch.tensor([idx[n] for n in held]); cut = int(0.8 * len(fi)); fi = fi[torch.randperm(len(fi), generator=torch.Generator().manual_seed(0))]; tr, va = fi[:cut], fi[cut:]   # random slice (first run cut by size)
    def probe(Xtr, ytr, Xs):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - mu) / sd
        W = torch.zeros(Xtr.shape[1], 11, device=dev, requires_grad=True); b = torch.zeros(11, device=dev, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=3e-3, weight_decay=1e-4)
        for _ in range(300):
            loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr); opt.zero_grad(); loss.backward(); opt.step()
        return [(((X - mu) / sd) @ W + b).argmax(1).cpu() for X in Xs]
    res = {"model": mid, "layers": LAYERS, "domain": [ns[0], ns[-1]], "fit": len(fit), "held": len(held), "n": held, "one_token_per_digit_share": one_per_digit, "variants": {}}
    for var in ("token", "last"):
        for li, L in enumerate(LAYERS):
            pv, ph = [], []
            for p in range(PLACES):
                pos = NPOS - 2 - p if var == "token" else NPOS - 1
                X = lambda ix: H[ix, li, pos, :].float().to(dev)
                a, b_ = probe(X(tr), Y[tr, p].to(dev), [X(va), X(hi)]); pv.append(a); ph.append(b_)
            pv, ph = torch.stack(pv, 1), torch.stack(ph, 1)
            r = {"val_whole_number": round(float((pv == Y[va]).all(1).float().mean()), 4), "held_whole_number": round(float((ph == Y[hi]).all(1).float().mean()), 4),
                 "held_by_place": [round(float((ph[:, p] == Y[hi, p]).float().mean()), 4) for p in range(PLACES)],
                 "held_read": [int(sum((0 if int(d) == 10 else int(d)) * 10 ** p for p, d in enumerate(row))) for row in ph]}
            res["variants"][f"{var}@{L}"] = r; print(var, L, r["val_whole_number"], r["held_whole_number"], r["held_by_place"], round(time.time() - t0, 1), flush=True)
    res["seconds"] = round(time.time() - t0, 1); json.dump(res, open(out, "w")); print("done", res["seconds"])
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
