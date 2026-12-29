"""Hybrid model that estimates the reaction rates: cross-validation (Section 3.3), external test, case study and extrapolation (Section 3.4)."""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv, json, pathlib, time
from multiprocessing import Pool
import numpy as np, ann, models as m, rate_net as q, reactor as rx
FIT = json.loads(pathlib.Path("results/fits.json").read_text())["Graaf + Bercic | independent"]["x"]; Y = rx.observed; ALL = np.arange(240)
FOLDS = {"random": 10, "series": 10, "composition": 6}; rms = lambda e: float(np.sqrt((np.asarray(e)**2).mean()))
def cv(a):
    kind, rep, fold = a; te = ann.folds(kind, ALL, FOLDS[kind], np.random.default_rng(100*rep+7))[fold]; tr = np.where(~te)[0]     # same folds as in 03_validation.py
    D = m.dataset(rx.subset(rx.runs, tr), Y[tr], rx.series[tr], rx.mixed[tr]); x = np.array(m.fit("Graaf + Bercic", D, False, FIT, iters=4)["x"])
    N = q.tuned(kind, tr, x, np.random.default_rng(9000+1000*rep+fold)); i = np.where(te)[0]; return kind, rep, i.tolist(), N(rx.subset(rx.runs, i))[:, :4].tolist(), N.best
# conditions outside the training data
T = np.array([261.5, 260.6, 250.1, 259.3]); XM = np.array([40.2, 48.2, 15.1, 22.6]); yi = np.zeros((4, 7)); yi[:2, :3] = [.465, .156, .034]; yi[2:, :3] = [.14, .123, .032]; yi[:, 6] = 1-yi.sum(1); r = 41/16
BED = rx.pack(T+273.15, np.array([49.9, 50.1, 50.1, 50.]), np.full(4, .2), yi, np.array([1, .5*38/20*r, 1, .5*29/14*r]), np.array([1, .5, 1, .5]))
_e = np.loadtxt("data/DelgadoOtalvaro_2022.txt"); O = _e[:, [7, 8, 10, 12, 11, 9]]; t, p = _e[:, 4], _e[:, 6]
OUT = rx.pack(t+273.15, p, _e[:, 5], np.tile([.423, .161, .0082, 0, 0, 0, .4078], (len(_e), 1)), 1.007, .9996)
GR = {"external, 220-260 C": (t >= 220) & (t <= 260) & (p == 50), "180-210 C": (t < 220) & (p == 50), "270-300 C": (t > 260) & (p == 50), "40-60 bar": p != 50}
X = lambda o: 100*(1-(o[:, 1]+o[:, 2])/(o[:, 1]+o[:, 2]+2*o[:, 3]+o[:, 4]))
def outside(s):
    if s == -2: f = lambda d: m.predict(FIT, "Graaf + Bercic", d); best = None
    else: f = q.tuned("series", ALL, np.array(FIT), np.random.default_rng(5 if s < 0 else 100+s), seeds=range(5) if s < 0 else range(5*s+5, 5*s+10)); best = f.best
    c, o = f(BED), f(OUT); R = {f"case study {n}": v for n, v in zip(("A ref", "A1", "B ref", "B1"), X(c))}; R["case study RMSE"] = rms(X(c)-XM)
    for g, i in GR.items(): R.update({f"{g} RMSE {n}": rms(o[i, j]-O[i, j]) for j, n in enumerate(rx.SPECIES[:5])})
    return s, R, best
if __name__ == "__main__":
    t0 = time.time(); J = [(k, r, f) for r in range(3) for k in FOLDS for f in range(FOLDS[k])]; V = []; out = {}
    with Pool(2) as P:
        res = {s: R for s, R, b in P.imap_unordered(outside, range(-2, 12)) if not print("outside", s, b, f"{time.time()-t0:.0f} s", flush=True)}
        for v in P.imap_unordered(cv, J): V.append(v); print(f"{len(V)}/{len(J)} {v[0]} {v[4]} {time.time()-t0:.0f} s", flush=True)
    pathlib.Path("results/rate_estimation.json").write_text(json.dumps(V))
    for k in res[-1]: v = [res[s][k] for s in range(12)]; out.update({f"{k} | Graaf": res[-2][k], f"{k} | main": res[-1][k], f"{k} | 12 sets low": min(v), f"{k} | 12 sets high": max(v)})
    SQ = {}
    for kind, rep, te, P_, *_ in V: SQ.setdefault((kind, "Rate estimation"), {}).setdefault(rep, np.full((240, 4), np.nan))[te] = P_
    for kind, rep, te, P_ in json.loads(pathlib.Path("results/validation.json").read_text()):
        for n, v in P_.items(): SQ.setdefault((kind, n), {}).setdefault(rep, np.full((240, 4), np.nan))[te] = v
    SQ = {k: np.mean([(v-Y)**2 for v in r.values()], 0) for k, r in SQ.items()}
    def err(k, i=ALL): e = SQ[k][i]; return np.sqrt(np.r_[e[:, :3].mean(0), e[rx.mixed[i], 3].mean()])
    rng = np.random.default_rng(0); MEM = [np.where(rx.series == b)[0] for b in range(40)]; W = [np.concatenate([MEM[b] for b in rng.integers(0, 40, 40)]) for _ in range(800)]
    def ratio(label, a, b):
        c = np.percentile([err(a, i)/err(b, i) for i in W], [2.5, 97.5], axis=0)
        for n, v, l, h in zip(rx.SPECIES, err(a)/err(b), *c): out.update({f"ratio {label} | {n}": v, f"ratio {label} | {n} low": l, f"ratio {label} | {n} high": h})
    for k in FOLDS:
        c = np.percentile([err((k, "Rate estimation"), i) for i in W], [2.5, 97.5], axis=0)
        for j, n in enumerate(rx.SPECIES[:4]): out.update({f"CV RMSE | {k} | Rate estimation | {n}": err((k, "Rate estimation"))[j], f"CV RMSE | {k} | Rate estimation | {n} low": c[0, j], f"CV RMSE | {k} | Rate estimation | {n} high": c[1, j]})
        for o in ("Kinetic", "ANN", "Hybrid"): ratio(f"rate estimation/{o} {k}", (k, "Rate estimation"), (k, o))
    ratio("rate estimation series/random", ("series", "Rate estimation"), ("random", "Rate estimation"))
    with open("results/rate_estimation.csv", "w", newline="") as h: w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(v):.5g}"] for k, v in out.items())
    for k, v in out.items(): print(f"{k:70s} {v:.4g}")
    print("CHECK Table 5:", {k: err(k).round(3).tolist() for k in SQ})
