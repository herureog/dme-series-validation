"""Synthetic data with a known feed series error: does each validation give the true error for new feed series? (Section 3.5)
The Graaf model with Bercic-Levec dehydration is taken as the truth. Errors with the total variance of the real data (fits.json) are added,
of which a chosen share is common to all experiments of one feed series. The true error is measured with new feed series.
usage: python3 11_synthetic.py [number of repetitions, default 6] [data sets per share for the intervals, default 100]"""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv, json, sys, time
from multiprocessing import Pool
import numpy as np, models as m, reactor as rx, ann
G = "Graaf + Bercic"; F = json.load(open("results/fits.json"))[G+" | independent"]; XT = np.array(F["x"]); SD = np.sqrt([v[0] for v in F["var"]])
SHARES = [0., .25, .5, .75, .9]; ALL = np.arange(240); TRUE = m.predict(XT, G, rx.runs, 1e-5)[:, :4]
FIRST = np.array([np.where(rx.series == b)[0][0] for b in range(40)]); GROUP = rx.feed_bed[FIRST]
rms = lambda e: np.sqrt((e**2).mean(0))
def errors(g, share, rng): n = g.max()+1; return SD*(np.sqrt(share)*rng.standard_normal((n, 4))[g]+np.sqrt(1-share)*rng.standard_normal((len(g), 4)))
def new_series(rng, k=4):
    """k*40 new feed series at five temperatures: inlet gas with the scatter within one group of feed and bed, flow between the lowest and highest of this group."""
    raw = []
    for b in np.tile(np.arange(40), k):
        i = FIRST[GROUP == GROUP[b]]; Z = rx.raw[i, 7:10]; y = Z.mean(0)+rng.standard_normal(len(i))@(Z-Z.mean(0))/np.sqrt(len(i)-1)
        fl = rx.raw[rx.feed_bed == GROUP[b], 2]; q = rng.uniform(fl.min(), fl.max()); raw += [[t, q, *rx.raw[FIRST[b], 3:5], *y] for t in (220, 230, 240, 250, 260)]
    raw = np.array(raw); yi = np.zeros((len(raw), 7)); yi[:, :3] = raw[:, 4:7]/100; yi[:, 6] = 1-yi.sum(1)
    d = rx.pack(raw[:, 0]+273.15, 50., raw[:, 1], yi, raw[:, 2], raw[:, 3]); mix = raw[:, 3] > 0
    return d, np.c_[raw[:, 0], 1/raw[:, 1], mix*1., raw[:, 4:7]], mix, np.repeat(np.arange(40*k), 5)
def fast_fit(Y, i=ALL, steps=4):
    """Same likelihood as models.fit with independent errors, solved by Gauss-Newton steps from the true parameters. Returns x, se, J, weights."""
    d = rx.subset(rx.runs, i); mix = rx.mixed[i]; f8 = lambda x: m.predict(x, G, d)[:, :4]; h = np.tile([1e-2, .5], 4); x = XT.copy(); O = Y[i]
    for k in range(steps+1):
        y = f8(x); e = O-y; w = 1/np.r_[rms(e[:, :3]), rms(e[mix, 3])]*np.c_[np.ones((len(i), 3)), mix]
        J = np.array([(f8(x+v)-f8(x-v))/(2*v.max())*w for v in np.diag(h)]).transpose(1, 2, 0); A = J.reshape(-1, 8); r = (e*w).ravel()
        if k == steps: return x, np.sqrt(np.diag(np.linalg.pinv(A.T@A))), J, r.reshape(-1, 4)
        x = np.clip(x+np.linalg.lstsq(A, r, rcond=None)[0], m.LO+1e-6, m.HI-1e-6)
def kinetic(Y, i, d): return m.predict(fast_fit(Y, i)[0], G, d)[:, :4]
def score(P, Y, mix): e = P-Y; return [*rms(e[:, :3]), rms(e[mix, 3])]
def validate(a):
    s, share = a; rng = np.random.default_rng([31, s]); Y = TRUE+errors(rx.series, share, rng); out = {}
    for kind in ("random", "series"):
        P = {k: np.empty((240, 4)) for k in ("ANN", "Kinetic")}
        for te in ann.folds(kind, ALL, 10, np.random.default_rng([32, s])):
            tr = ALL[~te]; P["ANN"][te] = ann.tuned(kind, tr, Y[tr], np.random.default_rng([33, s]))(ann.X[te]); P["Kinetic"][te] = kinetic(Y, tr, rx.runs)[te]
        for k in P: out[kind, k] = score(P[k], Y, rx.mixed)
    d, Q, mix, g = new_series(np.random.default_rng([34, s])); N = m.predict(XT, G, d, 1e-5)[:, :4]+errors(g, share, np.random.default_rng([35, s]))
    # the size of the final ANN is selected by the same type of inner division as in the validation
    for kind in ("random", "series"): out["new, "+kind, "ANN"] = score(ann.tuned(kind, ALL, Y, np.random.default_rng([33, s]))(Q), N, mix)
    out["new, series", "Kinetic"] = score(kinetic(Y, ALL, d), N, mix)
    return [[share, s, a, b, *v] for (a, b), v in out.items()]
MEM = [np.where(rx.series == b)[0] for b in range(40)]
def interval(a):
    """Does the 95 % interval contain the true parameter? Conventional, and bootstrap of feed series (200 resamples, linearized model)."""
    s, share = a; rng = np.random.default_rng([41, s]); Y = TRUE+errors(rx.series, share, rng); x, se, J, e = fast_fit(Y); c = abs(x-XT) <= 1.96*se
    A = np.array([np.einsum("ijk,ijl->kl", J[i], J[i]) for i in MEM]); b = np.array([np.einsum("ijk,ij->k", J[i], e[i]) for i in MEM]); B = []
    for _ in range(200): r = rng.integers(0, 40, 40); B.append(x+np.linalg.lstsq(A[r].sum(0), b[r].sum(0), rcond=None)[0])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0); return [[share, s, n, int(p), int(l <= t <= h)] for n, p, l, t, h in zip(m.NAMES, c, lo, XT, hi)]
def save(name, head, R):
    with open("results/"+name, "w", newline="") as h: w = csv.writer(h); w.writerow(head); w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in sorted(R, key=str)])
if __name__ == "__main__":
    nr = int(sys.argv[1]) if len(sys.argv) > 1 else 6; ni = int(sys.argv[2]) if len(sys.argv) > 2 else 100; t = time.time(); R = []; C = []
    with Pool(2) as p:
        for q in p.imap_unordered(interval, [(s, r) for s in range(ni) for r in SHARES], chunksize=5): C += q
        save("synthetic_intervals.csv", ["series share", "set", "parameter", "conventional", "bootstrap"], C); print(f"intervals done {time.time()-t:.0f} s", flush=True)
        J = [(s, r) for s in range(nr) for r in SHARES]
        for n, q in enumerate(p.imap_unordered(validate, J), 1): R += q; save("synthetic_validation.csv", ["series share", "set", "division", "model", "H2", "CO", "CO2", "DME"], R); print(f"{n}/{len(J)} {time.time()-t:.0f} s", flush=True)
    for r in SHARES:
        c = np.array([q[3:] for q in C if q[0] == r]); print(f"share {r:.2f}  interval contains the true value (%): conventional {100*c[:, 0].mean():.0f}, bootstrap {100*c[:, 1].mean():.0f}")
        for k, a, b in (("ANN", "random", "new, random"), ("ANN", "series", "new, series"), ("Kinetic", "random", "new, series"), ("Kinetic", "series", "new, series")):
            g = lambda z: np.array([q[4:] for q in sorted(R, key=lambda q: q[1]) if q[0] == r and q[2] == z and q[3] == k]); print(f"   {k:8s}{a:7s} estimated/true error, H2 CO CO2 DME: ", *np.round((g(a)/g(b)).mean(0), 2), "  DME estimated, true:", *np.round([g(a)[:, 3].mean(), g(b)[:, 3].mean()], 3))
