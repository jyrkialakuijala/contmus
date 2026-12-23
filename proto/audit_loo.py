"""Ideas 7, 235 and 168: numerical audits of the reading code.

  7 / 235  self-exclusion: change the label of stored row i; the training reading of row i
           must not move (in every helper that builds training readings), while the readings of
           other rows (its neighbours) must.
  168      finite-difference check of the learned-τ gradient (sslr_tau.TauSSLR).

    python3 audit_loo.py
"""
import json
import pathlib

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
import sslr                                                  # noqa: E402
import sslr_tau                                              # noqa: E402
from ideas import LADDER, readings_d, dist                   # noqa: E402

HERE = pathlib.Path(__file__).parent
torch.manual_seed(0)
n, d, K = 60, 16, 3
x = torch.nn.functional.normalize(torch.randn(n, d), dim=1)
x[1] = x[0]                                                  # an exact duplicate of row 0
y = torch.randint(0, K, (n,))
y[1] = y[0]
Y = torch.nn.functional.one_hot(y, K).double()
y2 = y.clone(); y2[0] = (y[0] + 1) % K
Y2 = torch.nn.functional.one_hot(y2, K).double()
a = 0.003


class T:                                                     # a minimal task for the helpers
    pass


def task(Ys):
    t = T()
    t.xs, t.xv, t.xt, t.Ys, t.K = x, x[:5], x[:5], Ys, K
    t.ys = Ys.argmax(1)
    return t


def kernel_readings_s5(Ys):
    from ideas_s5 import kernel_readings
    return kernel_readings(task(Ys), lambda D, tau: torch.exp(-D / tau), a)[0]


def bank_x(Ys):
    from ideas_x import bank
    D = dist(x, x)
    return bank(task(Ys), (D, D[:5], D[:5]), a, LADDER)[0]


def aniso_cl_1b(Ys):
    from ideas_wave1b import _aniso_readings
    D = dist(x, x)
    return _aniso_readings(task(Ys), D, D[:5], D[:5], a, "cl", 1.0)[0]


def neff_1b(Ys):
    from ideas_wave1b import _neff_readings
    D = dist(x, x)
    return _neff_readings(task(Ys), D, D[:5], D[:5], 0.01)[0]


def readings_w_s4(Ys):
    from ideas_s4 import readings_w
    return readings_w(dist(x, x), Ys, torch.ones(len(x)), LADDER, a, loo=True)


HELPERS = {
    "sslr.readings(self_loo=True)": lambda Ys: sslr.readings(x, x, Ys, LADDER, a, False, self_loo=True),
    "ideas_s4.readings_w(loo=True)": readings_w_s4,
    "ideas.readings_d(loo=True)": lambda Ys: readings_d(dist(x, x), Ys, LADDER, a, loo=True),
    "ideas_s5.kernel_readings": kernel_readings_s5,
    "ideas_x.bank": bank_x,
    "ideas_wave1b._aniso_readings(cl)": aniso_cl_1b,
    "ideas_wave1b._neff_readings": neff_1b,
    "sslr_tau.TauSSLR.read(loo=True)": lambda Ys: sslr_tau.TauSSLR(1, d, K, list(LADDER[:4])).read(
        dist(x, x), Ys, Ys.mean(0), a, True)[0].permute(1, 2, 0),
}

out = {}
with torch.no_grad():
    for name, f in HELPERS.items():
        F1, F2 = f(Y), f(Y2)
        own = float((F1[0] - F2[0]).abs().max())
        dup = float((F1[1] - F2[1]).abs().max())           # the duplicate must see the change
        out[name] = {"own_reading_moves": own, "duplicate_reading_moves": dup,
                     "ok": own < 1e-12 and dup > 1e-6}
        print(f"{name:36s} own {own:.1e}  duplicate {dup:.1e}  {'OK' if out[name]['ok'] else 'FAIL'}")

# 168: finite differences on log τ of the learned-τ model's training objective
m = sslr_tau.TauSSLR(1, d, K, [0.05, 0.2, 0.8])
with torch.no_grad():
    m.W.normal_(0, 0.1); m.c.copy_(torch.tensor([[0.8, 0.5, -0.3]]))
D = dist(x, x)
prior = Y.mean(0)


def loss():
    z = m(x, D, Y, prior, a, loo=True)
    return sslr.bits(z, y, False).mean()


L = loss(); L.backward()
g = m.logtau.grad[0].clone()
fd = []
for j in range(3):
    h = 1e-6
    with torch.no_grad():
        m.logtau[0, j] += h; Lp = float(loss())
        m.logtau[0, j] -= 2 * h; Lm = float(loss())
        m.logtau[0, j] += h
    fd.append((Lp - Lm) / (2 * h))
rel = float(np.max(np.abs(np.array(fd) - g.numpy()) / (np.abs(g.numpy()) + 1e-12)))
print("168 learned-τ gradient: autograd", g.numpy().round(6), "finite diff", np.round(fd, 6), f"max rel err {rel:.1e}")
out["168"] = {"autograd": g.tolist(), "finite_difference": fd, "max_rel_err": rel}

# 167: batched-by-C + polish convergence & batched-vs-solo consistency
Fs = sslr.readings(x, x, Y, LADDER, a, False, self_loo=True)
test_grid = [(0.03, 0.1, 1.25), (1.0, 0.1, 1.5), (100.0, 1.0, 1.5)]
mb = sslr.fit(x, y, Fs, test_grid, False, K, coef="shared")
max_gn = float(mb.grad_norms.max())
diffs = []
for idx, setting in enumerate(test_grid):
    ms = sslr.fit(x, y, Fs, [setting], False, K, coef="shared")
    with torch.no_grad():
        zb = mb(x, Fs)[idx:idx + 1]
        zs = ms(x, Fs)
        diffs.append(float((sslr.bits(zb, y, False).mean() - sslr.bits(zs, y, False).mean()).abs()))
max_diff = max(diffs)
print(f"167 batched-vs-solo convergence: max grad_norm {max_gn:.2e}, max bits diff {max_diff:.2e} "
      f"{'OK' if max_gn < 1e-3 and max_diff < 1e-4 else 'WARN'}")
out["167"] = {"max_grad_norm": max_gn, "max_batched_vs_solo_bits_diff": max_diff,
              "ok": max_gn < 1e-3 and max_diff < 1e-4}
(HERE / "results" / "analyses").mkdir(parents=True, exist_ok=True)
json.dump(out, open(HERE / "results" / "analyses" / "audit_loo.json", "w"), indent=1)
