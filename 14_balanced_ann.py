"""ANN with element balances outside the training data: external test, case study with four experiments, extrapolation (Sections 3.3 and 3.4)."""
import csv
import numpy as np, ann, reactor as rx
Y = rx.observed; A = np.arange(240); rms = lambda e: float(np.sqrt((np.asarray(e)**2).mean())); out = {}
P = ann.outlet(ann.EXT, rx.raw[:, 7:10]); d = P[:, :4]-Y; out.update({f"balanced data - measured, RMSE | {s}": rms(d[rx.mixed if s == "DME" else slice(None), j]) for j, s in enumerate(("H2", "CO", "CO2", "DME"))})
T = np.array([261.5, 260.6, 250.1, 259.3]); XM = np.array([40.2, 48.2, 15.1, 22.6]); F = np.array([[46.5, 15.6, 3.4]]*2+[[14., 12.3, 3.2]]*2); Q = np.c_[T, np.full(4, 5.), np.ones(4), F]
conv = lambda o: 100*(1-(o[:, 1]+o[:, 2])/(o[:, 1]+o[:, 2]+2*o[:, 3]+o[:, 4]))
nom = lambda t, f: np.c_[t, 1/f, np.ones(len(t)), np.tile([42.3, 16.1, .82], (len(t), 1))]
e = np.loadtxt("data/DelgadoOtalvaro_2022.txt"); O = e[:, [7, 8, 10, 12]]; t, fl, p = e[:, 4], e[:, 5], e[:, 6]
GR = {"external, 220-260 C": (t >= 220) & (t <= 260) & (p == 50), "180-210 C": (t < 220) & (p == 50), "270-300 C": (t > 260) & (p == 50), "40-60 bar": p != 50}
def run(net): return net(Q), net(nom(t, fl))
def record(tag, R):
    c, x = R; out[f"case study RMSE | {tag}"] = rms(conv(c)-XM); out.update({f"case study conversion {n} | {tag}": v for n, v in zip(("A ref", "A1", "B ref", "B1"), conv(c))}); out[f"case study outlet H2 B ref | {tag}"] = c[2, 0]; out[f"case study lowest mole fraction | {tag}"] = c.min()
    for g, i in GR.items(): out.update({f"{g} RMSE {s} | {tag}": rms(x[i, j]-O[i, j]) for j, s in enumerate(("H2", "CO", "CO2", "DME"))}); out[f"{g} lowest mole fraction | {tag}"] = x[i].min()
record("main", run(ann.balanced("series", A, np.random.default_rng(5))))
def seeds(s):
    r = np.random.default_rng(100+s); X_, sd = ann.EXT, ann.EXT.std(0)+1e-9; fo = ann.folds("series", A, 4, r)
    best = min(ann.GRID, key=lambda q: sum((((ann.net(ann.X[~g], X_[~g], *q, [s])(ann.X[g])-X_[g])/sd)**2).sum() for g in fo)); f = ann.net(ann.X, X_, *best, range(5*s, 5*s+5)); return lambda q: ann.outlet(f(q), q[:, 3:6])
for s in range(12): record(f"set {s}", run(seeds(s)))
for k in [k[:-6] for k in out if k.endswith("| main")]: v = [out[f"{k}| set {s}"] for s in range(12)]; out[f"{k}| 12 sets low"], out[f"{k}| 12 sets high"] = min(v), max(v)
with open("results/balanced_ann.csv", "w", newline="") as h: w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(v):.5g}"] for k, v in out.items())
for k, v in out.items():
    if "| set" not in k and "sets" not in k: print(f"{k:55s} {v:8.3f}   " + (f"12 sets {out[k[:-4]+'12 sets low']:.3f} to {out[k[:-4]+'12 sets high']:.3f}" if k.endswith("main") else ""))
