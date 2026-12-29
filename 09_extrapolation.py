"""Extrapolation in temperature and pressure (Fig. 8, Section 3.4): the 20 measurements of Delgado Otalvaro et al. (2022) outside
220-260 C or 50 bar. The nominal feed is used, since the tabulated inlet has less H2 and CO than the outlet at 180 C."""
import csv, json
import numpy as np, ann, models as m, reactor as rx
FIT = json.load(open("results/fits.json")); BOOT = json.load(open("results/bootstrap.json")); G, F = "Graaf + Bercic", "Froment + Bercic"
e = np.loadtxt("data/DelgadoOtalvaro_2022.txt"); O = e[:, [7, 8, 10, 12]]; T, fl, p = e[:, 4], e[:, 5], e[:, 6]; SP = ("H2", "CO", "CO2", "DME")
def bed(T, fl, p): n = len(T); return rx.pack(T+273.15, p, fl, np.tile([.423, .161, .0082, 0, 0, 0, .4078], (n, 1)), 1.007, .9996)
def X(T, fl): n = len(T); return np.c_[T, 1/fl, np.ones(n), np.tile([42.3, 16.1, .82], (n, 1))]
GR = {"180-210 C": (T < 220) & (p == 50), "270-300 C": (T > 260) & (p == 50), "40-60 bar": p != 50}; rms = lambda v, i: np.sqrt(((v[i]-O[i])**2).mean(0))
xg, xs, xf = FIT[G+" | independent"]["x"], FIT[G+" | series effect"]["x"], FIT[F+" | independent"]["x"]
Y = rx.observed; A = np.arange(240); kg = m.predict(xg, G, rx.runs)[:, :4]; rng = np.random.default_rng(5); net = ann.tuned("series", A, Y, rng); cor = ann.tuned("series", A, Y-kg, rng)
def models(T, fl, p): d = bed(T, fl, p); k = m.predict(xg, G, d)[:, :4]; q = X(T, fl); return {"Graaf": k, "Graaf, series effect": m.predict(xs, G, d)[:, :4], "Froment": m.predict(xf, F, d)[:, :4], "ANN": net(q), "Hybrid": k+cor(q)}
P = models(T, fl, p); d = bed(T, fl, p); out = {}
bg = np.array([m.predict(b[G]["x"], G, d)[:, :4] for b in BOOT]); bf = np.array([m.predict(b[F]["x"], F, d)[:, :4] for b in BOOT])
def seed(s, T_):
    r = np.random.default_rng(100+s); sd = T_.std(0)+1e-9; fo = ann.folds("series", A, 4, r)
    best = min(ann.GRID, key=lambda q: sum((((ann.net(ann.X[~g], T_[~g], *q, [s])(ann.X[g])-T_[g])/sd)**2).sum() for g in fo)); return ann.net(ann.X, T_, *best, range(5*s, 5*s+5))
S = [seed(s, Y)(X(T, fl)) for s in range(12)]; H = [P["Graaf"]+seed(s, Y-kg)(X(T, fl)) for s in range(12)]
for g, i in GR.items():
    for k, v in P.items():
        for a, b in zip(SP, rms(v, i)): out[f"{g} (n={i.sum()}) | {k} | RMSE {a}"] = b
    q = np.array([rms(v, i)[3] for v in bg]); r = np.array([rms(v, i)[3] for v in bf]); a = [rms(v, i)[3] for v in S]; h = [rms(v, i)[3] for v in H]; c = [rms(v, i)[1] for v in S]
    out.update({f"{g} | Graaf | RMSE DME 95 % low": np.percentile(q, 2.5), f"{g} | Graaf | RMSE DME 95 % high": np.percentile(q, 97.5), f"{g} | Froment | RMSE DME 95 % low": np.percentile(r, 2.5), f"{g} | Froment | RMSE DME 95 % high": np.percentile(r, 97.5),
                f"{g} | samples (%) with lower DME error for Froment": 100*(r < q).mean(), f"{g} | ANN, 12 sets | RMSE DME low": min(a), f"{g} | ANN, 12 sets | RMSE DME high": max(a), f"{g} | Hybrid, 12 sets | RMSE DME low": min(h), f"{g} | Hybrid, 12 sets | RMSE DME high": max(h), f"{g} | ANN, 12 sets | RMSE CO low": min(c), f"{g} | ANN, 12 sets | RMSE CO high": max(c)})
t = np.linspace(180, 300, 61); u = np.linspace(40, 60, 21); one = np.ones
cur = {"t02": models(t, one(61)*.2, one(61)*50.), "t06": models(t, one(61)*.6, one(61)*50.), "p": models(one(21)*260., one(21)*.4, u)}
band = {k: np.percentile([m.predict(b[G]["x"], G, bed(*a))[:, :4] for b in BOOT], [2.5, 97.5], axis=0) for k, a in {"t02": (t, one(61)*.2, one(61)*50.), "t06": (t, one(61)*.6, one(61)*50.), "p": (one(21)*260., one(21)*.4, u)}.items()}
out.update({f"temperature of highest DME at 0.2 slpm | {k}": t[v[:, 3].argmax()] for k, v in cur["t02"].items()})
np.savez("results/extrapolation.npz", e=e, O=O, t=t, u=u, **{f"{a}|{k}": v for a, c in cur.items() for k, v in c.items()}, **{f"{a}|band": v for a, v in band.items()})
with open("results/extrapolation.csv", "w", newline="") as h: w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(v):.4g}"] for k, v in out.items())
for k, v in out.items():
    if "RMSE DME" in k or "RMSE CO" in k and "CO2" not in k or "highest" in k or "samples" in k: print(f"{k:62s} {float(v):.3f}")
i = (fl == .2) & (T == 300); print("300 C, 0.2 slpm measured H2 CO CO2 DME", O[i], {k: v[i].round(2).tolist() for k, v in P.items()})
