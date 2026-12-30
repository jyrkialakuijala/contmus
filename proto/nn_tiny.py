"""Neural-net baselines with 2 to 100 training samples (same training sets as tiny.py)."""
import numpy as np, torch
import data
import models  # noqa: F401  (sets float64)
torch.set_num_threads(2)
LOG2 = np.log(2.0)
sizes = [2, 5, 10, 20, 50, 100]
prob = data.make_problem(0)
xte, yte = prob.sample(np.random.default_rng(10_000), 20000)
bayes = prob.bayes_bits(xte, yte).mean()


def net_bits(xtr, ytr, xte, hidden, seed, wd):
    """hidden=0: linear softmax classifier; else 2×hidden ReLU.
    Early stopping on a 20% hold-out when n >= 5; fixed 100 epochs otherwise."""
    torch.manual_seed(seed)
    n, d = xtr.shape
    layers = ([torch.nn.Linear(d, 5)] if hidden == 0 else
              [torch.nn.Linear(d, hidden), torch.nn.ReLU(),
               torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 5)])
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    perm = np.random.default_rng(seed).permutation(n)
    nv = max(1, round(0.2 * n)) if n >= 5 else 0
    va, tr = perm[:nv], perm[nv:]
    Xt, Yt = torch.tensor(xtr[tr]), torch.tensor(ytr[tr])
    ce = torch.nn.functional.cross_entropy
    best, state, bad = np.inf, None, 0
    for _ in range(400 if nv else 100):
        for b in torch.randperm(len(Yt)).split(32):
            opt.zero_grad(); ce(net(Xt[b]), Yt[b]).backward(); opt.step()
        if nv:
            with torch.no_grad():
                v = ce(net(torch.tensor(xtr[va])), torch.tensor(ytr[va])).item()
            if v < best - 1e-5:
                best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad > 30:
                    break
    if state:
        net.load_state_dict(state)
    with torch.no_grad():
        lp = torch.log_softmax(net(torch.tensor(xte)), 1)
    return (-lp[torch.arange(len(yte)), torch.tensor(yte)].numpy() / LOG2).mean() - bayes


V = [("linear softmax, weight decay 1e-2", 0, 1e-2),
     ("neural net 2×16, weight decay 1e-2", 16, 1e-2),
     ("neural net 2×64, weight decay 1e-4", 64, 1e-4),
     ("neural net 2×64, weight decay 1e-2", 64, 1e-2)]
res = {(v[0], n): [] for v in V for n in sizes}
for n in sizes:
    for s in range(10):
        xtr, ytr = prob.sample(np.random.default_rng(1000 * n + s), n)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
        z, zt = (xtr - mu) / sd, (xte - mu) / sd
        for name, h, wd in V:
            res[(name, n)].append(net_bits(z, ytr, zt, h, s, wd))
fmt = lambda v: f"{np.mean(v):.3f}±{np.std(v) / np.sqrt(len(v)):.3f}"
print(f"{'':<38}" + "".join(f"{'n=' + str(n):>13}" for n in sizes))
for name, _, _ in V:
    print(f"{name:<38}" + "".join(f"{fmt(res[(name, n)]):>13}" for n in sizes))
