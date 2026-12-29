"""Hydrogen-rich case (Fig. 7, Section 3.4): 11 experiments of Ng et al. (1999) at 250 C, 50 bar and H2/COx = 4 in a gradientless
reactor. Measured yields were read from the vector graphics of Fig. 1(c) of Bernardi et al. (2019). The kinetic parameters are those
of 01_fit.py; one space time factor per model is fitted, because the catalyst mass and the flow are not given in that paper."""
import csv, json, sys
from multiprocessing import Pool
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, root
import ann, models as m, reactor as rx, verify_independent as v
R = np.arange(11)/10; T, P = 523.15, 50e5; MASS = np.array([1, 1, .5, 1])              # 2 g CZA per g Al2O3
DME = (178.6-np.array([125.9, 132.41, 141.82, 149.18, 156.23, 161.54, 166.25, 168.9, 172.15, 174.81, 175.95]))/2.943
MEOH = (178.6-np.array([107.62, 104.07, 100.87, 103.46, 104.07, 109.07, 114.07, 119.08, 124.69, 132.89, 138.5]))/2.943
OBS = np.c_[MEOH, DME]; T0 = 1/rx.runs["F"][0].sum(); assert rx.raw[0, 2] in (.2, .3, .4, .5, .6, .7); T0 *= rx.raw[0, 2]/.2   # space time of 1 g CZA at 0.2 slpm
rms = lambda e: float(np.sqrt((np.asarray(e)**2).mean()))
def yields(tau, law, x):
    """Well-mixed reactor: extents e = tau r(outlet). Newton from the previous feed, with time marching where it does not converge."""
    N = v.NU[:4 if law == "Graaf" else 3]; k = len(N); out = []; e = None
    for r in R:
        F0 = np.array([.72, .18*(1-r), .18*r, 0, 0, 0, .10])
        def g(e): F = np.maximum(F0+e@N, 1e-12); return (v.rates(v.fugacities(F/F.sum(), T, P), T, law, x)*MASS*tau)[:k]-e
        ok = False
        if e is not None: s = root(g, e, tol=1e-9); ok = s.success and abs(g(s.x)).max() < 1e-6 and (F0+s.x@N).min() > -1e-9; q = s.x
        if not ok: q = solve_ivp(lambda t, e: g(e), (0, 60), np.zeros(k), method="BDF", rtol=1e-7, atol=1e-10).y[:, -1]; assert abs(g(q)).max() < 1e-4
        e = q; F = F0+e@N; out.append([100*F[4]/.18, 100*F[3]/.18])
    return np.array(out)
def fit(a): law, x = a; s = minimize_scalar(lambda q: rms(yields(T0*np.exp(q), law, x)-OBS), bounds=(0, 4), method="bounded", options=dict(xatol=5e-3)); return float(np.exp(s.x)), yields(T0*np.exp(s.x), law, x)
def balance(o, r):
    """H/C ratio of the outlet, with water from the oxygen balance; the inlet has H/C = 8."""
    C = o[:, 1]+o[:, 2]+2*o[:, 3]; W = (1+r)*C-(o[:, 1]+2*o[:, 2]+o[:, 3]); return (2*o[:, 0]+6*o[:, 3]+2*W)/C
if __name__ == "__main__":
    FIT = json.load(open("results/fits.json")); BOOT = json.load(open("results/bootstrap.json")); out = {}
    jobs = {"Graaf": ("Graaf", FIT["Graaf + Bercic | independent"]["x"]), "Graaf, series effect": ("Graaf", FIT["Graaf + Bercic | series effect"]["x"]), "Froment": ("Froment", FIT["Froment + Bercic | independent"]["x"])}
    with Pool() as p: res = dict(zip(jobs, p.map(fit, jobs.values()))); B = p.map(fit, [("Graaf", b["Graaf + Bercic"]["x"]) for b in BOOT], chunksize=4); Bf = p.map(fit, [("Froment", b["Froment + Bercic"]["x"]) for b in BOOT], chunksize=4)
    tot = OBS@[1, 2]
    for k, (f, Y) in res.items():
        out.update({f"hydrogen-rich | {k} | space time factor": f, f"hydrogen-rich | {k} | RMSE MeOH": rms(Y[:, 0]-MEOH), f"hydrogen-rich | {k} | RMSE DME": rms(Y[:, 1]-DME), f"hydrogen-rich | {k} | RMSE total": rms(Y@[1, 2]-tot),
                    f"hydrogen-rich | {k} | DME at CO2/COx 0": Y[0, 1], f"hydrogen-rich | {k} | CO2/COx of highest MeOH": R[Y[:, 0].argmax()]})
    BY = np.array([b[1] for b in B]); FY = np.array([b[1] for b in Bf]); d = np.array([rms(b[1][:, 1]-DME) for b in B])-np.array([rms(b[1][:, 1]-DME) for b in Bf])
    q = np.percentile([rms(b[1][:, 1]-DME) for b in B], [2.5, 97.5]); q2 = np.percentile([rms(b[1][:, 1]-DME) for b in Bf], [2.5, 97.5])
    out.update({"hydrogen-rich | Graaf | RMSE DME low": q[0], "hydrogen-rich | Graaf | RMSE DME high": q[1], "hydrogen-rich | Froment | RMSE DME low": q2[0], "hydrogen-rich | Froment | RMSE DME high": q2[1], "hydrogen-rich | samples (%) with lower DME error for Graaf": 100*(d < 0).mean()})
    # neural network with the hydrogen-rich feed at training conditions: 250 C, 1 g of each catalyst, 0.2 slpm
    x = jobs["Graaf"][1]; Y = rx.observed; ALL = np.arange(240); kg = m.predict(x, "Graaf + Bercic", rx.runs)[:, :4]; r = R[:6]; Q = np.c_[np.full(6, 250.), np.full(6, 5.), np.ones(6), np.full(6, 72.), 18*(1-r), 18*r]
    k0 = m.predict(x, "Graaf + Bercic", rx.pack(np.full(6, T), 50., np.full(6, .2), np.c_[np.full(6, .72), .18*(1-r), .18*r, np.zeros((6, 3)), np.full(6, .1)], np.ones(6), np.ones(6)))[:, :4]
    for s in range(-1, 12):
        rng = np.random.default_rng(5 if s < 0 else 100+s)
        if s < 0: N = ann.tuned("series", ALL, Y, rng)
        else:
            sd = Y.std(0)+1e-9; fo = ann.folds("series", ALL, 4, rng); best = min(ann.GRID, key=lambda q: sum((((ann.net(ann.X[~g], Y[~g], *q, [s])(ann.X[g])-Y[g])/sd)**2).sum() for g in fo)); N = ann.net(ann.X, Y, *best, range(5*s, 5*s+5))
        a = N(Q); H = balance(a, r); print("set", s, "ANN H2", np.round(a[:, 0], 1), "H/C", np.round(H, 2)); 
        if s < 0: out.update({"hydrogen-rich | ANN outlet H2 (mol%) at CO2/COx 0.2": a[2, 0], "hydrogen-rich | Graaf outlet H2 (mol%) at CO2/COx 0.2": k0[2, 0], "hydrogen-rich | ANN H/C at CO2/COx 0.2": H[2], "hydrogen-rich | Graaf H/C at CO2/COx 0.2": balance(k0, r)[2]}); 
        else: out.setdefault("_H", []).append(H[2]); out.setdefault("_h", []).append(a[2, 0])
    Hs, hs = out.pop("_H"), out.pop("_h"); out.update({"hydrogen-rich | ANN H/C, 12 sets low": min(Hs), "hydrogen-rich | ANN H/C, 12 sets high": max(Hs), "hydrogen-rich | ANN outlet H2, 12 sets low": min(hs), "hydrogen-rich | ANN outlet H2, 12 sets high": max(hs)})
    np.savez("results/hydrogen_rich.npz", R=R, OBS=OBS, lo=np.percentile(BY, 2.5, axis=0), hi=np.percentile(BY, 97.5, axis=0), flo=np.percentile(FY, 2.5, axis=0), fhi=np.percentile(FY, 97.5, axis=0), **{k: Y for k, (f, Y) in res.items()})
    with open("results/hydrogen_rich.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(q):.5g}"] for k, q in out.items())
    with open("results/hydrogen_rich_yields.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["CO2/COx", "MeOH measured", "DME measured"]+[f"{s} {k}" for k in res for s in ("MeOH", "DME")]); w.writerows([[f"{a:.4g}" for a in q] for q in np.c_[R, OBS, np.hstack([Y for f, Y in res.values()])]])
    for k, q in out.items(): print(f"{k:70s} {float(q):.4g}")
