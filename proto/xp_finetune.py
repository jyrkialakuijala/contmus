"""Fine-tuned MiniLM per task (split 0; only the stored rows' labels are used for training and
the validation rows for early stopping), writing new embeddings in the cache layout so that
ideas 2610 (reference) and 2611 (LR) run on them:

  setfit   323/265  contrastive fine-tuning (in-batch, same-label positives), 2 epochs;
                    cache minilm_setfit → 2611 there = SetFit, 2610 there = 265
  full     322/370  full fine-tuning with a linear head (cross-entropy), up to 4 epochs, early
                    stopping on validation bits; its own test bits saved in results/xp/322/;
                    cache minilm_ft → 2610 there = 370 (readings over the fine-tuned states)
  setfit_mt 367     setfit with MiniLM's attention converted to multi-temperature heads:
                    Σ_j c_hj softmax(s_j q·k/√d), s = (2, 1, 0.5), c initialized (0, 1, 0) (exactly the
                    pretrained model), learned with the rest; cache minilm_setfit_mt (compare with
                    minilm_setfit through 2610 / 2611)
  simcse   275      unsupervised SimCSE (dropout positives) on the stored texts of all
                    LegalBench tasks, 1 epoch, one model; cache minilm_simcse for every task

    python3 xp_finetune.py setfit|full|simcse [--device cuda]
"""
import argparse
import json
import pathlib

import numpy as np
import torch

HERE = pathlib.Path(__file__).parent
TEXTS = HERE / "cache" / "mteb_texts"
CACHE = HERE / "cache" / "mteb"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


class Split:
    """Split-0 rows of a task in the texts json order (as ideas_x.split_index)."""

    def __init__(self, name):
        d = np.load(CACHE / f"{name}.npz")
        ytr, yte = d["ytr"], d["yte"]
        perm = np.random.default_rng(31_000).permutation(len(ytr))
        nv = len(perm) // 4
        self.iv, self.it = perm[:nv], perm[nv:]
        self.y = np.concatenate([ytr, yte])
        self.ntr = len(ytr)
        js = json.load(open(TEXTS / f"{name}.json"))
        self.texts = js["tr"] + js["te"]
        self.ref = d


def encoder(device, multi_temp=False):
    from transformers import AutoModel, AutoTokenizer
    if not multi_temp:
        return AutoTokenizer.from_pretrained(MINILM), AutoModel.from_pretrained(MINILM).to(device)
    import transformers.models.bert.modeling_bert as mb
    m = AutoModel.from_pretrained(MINILM, attn_implementation="eager")
    for layer in m.encoder.layer:
        sa = layer.attention.self
        sa.mt_c = torch.nn.Parameter(torch.tensor([0.0, 1.0, 0.0]).repeat(sa.config.num_attention_heads, 1))

    def mt_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        scaling = scaling if scaling is not None else query.size(-1) ** -0.5
        L = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            L = L + attention_mask
        c = getattr(module, "mt_c", None)
        if c is None:
            A = torch.softmax(L, -1)
        else:
            A = sum(c[:, j][None, :, None, None] * torch.softmax(L * s, -1) for j, s in enumerate((2.0, 1.0, 0.5)))
        A = torch.nn.functional.dropout(A, p=dropout, training=module.training)
        return torch.matmul(A, value).transpose(1, 2).contiguous(), A
    mb.eager_attention_forward = mt_attention
    return AutoTokenizer.from_pretrained(MINILM), m.to(device)


def embed(tok, m, texts, device, train=False, bs=64):
    out = []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            h = m(**b).last_hidden_state
            mk = b["attention_mask"][..., None].float()
            out.append(torch.nn.functional.normalize((h * mk).sum(1) / mk.sum(1), dim=-1))
    return torch.cat(out)


def save(key, name, X, sp):
    (CACHE / key).mkdir(parents=True, exist_ok=True)
    X = X.detach().float().cpu().numpy()
    np.savez_compressed(CACHE / key / f"{name}.npz", xtr=X[:sp.ntr], ytr=sp.ref["ytr"], xte=X[sp.ntr:], yte=sp.ref["yte"])


def setfit(name, args, multi_temp=False):
    sp = Split(name)
    tok, m = encoder(args.device, multi_temp)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
    tr = [sp.texts[i] for i in sp.it]
    y = torch.as_tensor(sp.y[sp.it], device=args.device)
    rng = np.random.default_rng(0)
    m.train()
    for ep in range(2):
        for idx in np.array_split(rng.permutation(len(tr)), max(1, len(tr) // 16)):
            e = embed(tok, m, [tr[i] for i in idx], args.device, train=True, bs=len(idx))
            yy = y[torch.as_tensor(idx, device=args.device)]
            s = e @ e.T / 0.05
            s = s - 1e9 * torch.eye(len(idx), device=args.device)
            pos = (yy[:, None] == yy[None, :]).float() - torch.eye(len(idx), device=args.device)
            has = pos.sum(1) > 0
            if not has.any():
                continue
            logp = torch.log_softmax(s, 1)
            loss = -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()        # supervised contrastive
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    save("minilm_setfit_mt" if multi_temp else "minilm_setfit", name, embed(tok, m, sp.texts, args.device), sp)


def setfit_mt(name, args):
    setfit(name, args, multi_temp=True)


def full(name, args):
    sp = Split(name)
    tok, m = encoder(args.device)
    K = int(sp.y.max()) + 1
    head = torch.nn.Linear(384, K).to(args.device)
    opt = torch.optim.AdamW(list(m.parameters()) + list(head.parameters()), lr=3e-5)
    tr = [sp.texts[i] for i in sp.it]
    va = [sp.texts[i] for i in sp.iv]
    y, yv = (torch.as_tensor(sp.y[i], device=args.device) for i in (sp.it, sp.iv))
    seen = np.unique(sp.y[sp.it])
    kt = np.isin(sp.y[sp.ntr:], seen)                     # the harness drops classes unseen in training
    yt = torch.as_tensor(sp.y[sp.ntr:][kt], device=args.device)
    kv = np.isin(sp.y[sp.iv], seen)
    rng = np.random.default_rng(0)
    best = (1e9, None)
    for ep in range(4):
        m.train()
        for idx in np.array_split(rng.permutation(len(tr)), max(1, len(tr) // 16)):
            e = embed(tok, m, [tr[i] for i in idx], args.device, train=True, bs=len(idx))
            loss = torch.nn.functional.cross_entropy(head(e * 10), y[torch.as_tensor(idx, device=args.device)])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            zv = head(embed(tok, m, va, args.device) * 10)
            keep = torch.as_tensor(kv, device=args.device)
            bv = float(torch.nn.functional.cross_entropy(zv[keep], yv[keep]) / np.log(2))
        if bv < best[0]:
            with torch.no_grad():
                X = embed(tok, m, sp.texts, args.device)
                zt = head(X[sp.ntr:][torch.as_tensor(kt, device=args.device)] * 10)
                bt = float(torch.nn.functional.cross_entropy(zt, yt) / np.log(2))
                acc = float((zt.argmax(1) == yt).float().mean())
            best = (bv, (ep, bt, acc, X))
    ep, bt, acc, X = best[1]
    save("minilm_ft", name, X, sp)
    out = HERE / "results" / "xp" / "322"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"task": name, "val_bits": best[0], "test_bits": bt, "acc": acc, "epochs": ep + 1},
              open(out / f"minilm__{name}.json", "w"))
    print(name, "322", round(bt, 4), flush=True)


def simcse(names, args):
    tok, m = encoder(args.device)
    texts = []
    for n in names:
        if "LegalBench" in n:
            sp = Split(n)
            texts += [sp.texts[i] for i in sp.it]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
    rng = np.random.default_rng(0)
    m.train()
    for idx in np.array_split(rng.permutation(len(texts)), max(1, len(texts) // 32)):
        batch = [texts[i] for i in idx]
        e1 = embed(tok, m, batch, args.device, train=True, bs=len(batch))
        e2 = embed(tok, m, batch, args.device, train=True, bs=len(batch))     # dropout differs
        loss = torch.nn.functional.cross_entropy(e1 @ e2.T / 0.05, torch.arange(len(batch), device=args.device))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for n in names:
        sp = Split(n)
        save("minilm_simcse", n, embed(tok, m, sp.texts, args.device), sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["setfit", "setfit_mt", "full", "simcse"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    names = sorted(p.stem for p in TEXTS.glob("*.json") if not p.stem.startswith("_"))
    if args.what == "simcse":
        simcse(names, args)
        return
    key = {"setfit": "minilm_setfit", "setfit_mt": "minilm_setfit_mt", "full": "minilm_ft"}[args.what]
    for n in names:
        if (CACHE / key / f"{n}.npz").exists():
            continue
        try:
            globals()[args.what](n, args)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(n, "OOM", flush=True)


if __name__ == "__main__":
    main()
