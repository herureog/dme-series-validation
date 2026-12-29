"""Number of experiments needed (Section 3.6): error for feed series that were not used in the regression, against the number of training experiments.
Two ways to choose the same number of experiments: whole feed series, or spread as evenly as possible over all available series."""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv, json, pathlib, sys, time
from multiprocessing import Pool
import numpy as np, ann, models as m, rate_net as q, reactor as rx
Y = rx.observed; ALL = np.arange(240); SIZES = (24, 36, 48, 72, 96, 144, 999)      # 999: all experiments of the training series (about 216)
def choose(design, N, pool, rng):
    """At least three series with and one without Al2O3 are always included."""
    if N >= len(pool): return pool
    while True:
        o = rng.permutation(np.unique(rx.series[pool])); M = [rng.permutation(pool[rx.series[pool] == s]) for s in o]
        i = np.concatenate(M)[:N] if design == "whole series" else np.array([a[k] for k in range(10) for a in M if len(a) > k])[:N]
        if len(set(rx.series[i][rx.mixed[i]])) >= 3 and (~rx.mixed[i]).any(): return np.sort(i)
def regression(D, rng):
    """Best of six starting points, which do not depend on the data (the first one is that of 01_fit.py)."""
    F = []
    for s in range(6):
        x0 = np.array(m.START[8], float)
        if s: x0 = x0+rng.normal(0, 1, 8)*np.tile([.6, 25], 4)
        try: F.append(m.fit("Graaf + Bercic", D, False, x0, iters=4))
        except Exception: pass
    F = [q_ for q_ in F if np.isfinite(q_["aic"])]; b = min(q_["aic"] for q_ in F)
    return np.array(next(q_ for q_ in F if q_["aic"] < b+.5)["x"])       # the first one that reached the optimum
def job(a):
    rep, fold, design, N = a; te = ann.folds("series", ALL, 10, np.random.default_rng(100*rep+7))[fold]; rng = np.random.default_rng([rep, fold, N, design == "spread"])
    tr = choose(design, N, np.where(~te)[0], rng); D = m.dataset(rx.subset(rx.runs, tr), Y[tr], rx.series[tr], rx.mixed[tr]); i = np.where(te)[0]; d = rx.subset(rx.runs, i)
    x = regression(D, np.random.default_rng(77))
    R = {"Kinetic": m.predict(x, "Graaf + Bercic", d)[:, :4], "ANN": ann.tuned("series", tr, Y[tr], rng)(ann.X[i]), "Rate estimation": q.tuned("series", tr, x, rng)(d)[:, :4]}
    return dict(rep=rep, fold=fold, design=design, N=N, n=len(tr), n_series=len(set(rx.series[tr])), te=i.tolist(), x=x.tolist(), P={k: v.tolist() for k, v in R.items()})
def summary(out):
    """Errors averaged over the two repetitions, with 95 % intervals from resampling the 40 feed series 800 times."""
    SQ = {}
    for v in out:
        for k, p in v["P"].items(): SQ.setdefault((k, v["design"], v["N"]), np.full((2, 240, 4), np.nan))[v["rep"], v["te"]] = (np.array(p)-Y[v["te"]])**2
    SQ = {k: v.mean(0) for k, v in SQ.items()}; rng = np.random.default_rng(0); MEM = [np.where(rx.series == b)[0] for b in range(40)]
    W = [np.concatenate([MEM[b] for b in rng.integers(0, 40, 40)]) for _ in range(800)]
    def err(k, i=ALL): e = SQ[k][i]; return np.sqrt(np.r_[e[:, :3].mean(0), e[rx.mixed[i], 3].mean()])
    B = {k: np.array([err(k, i) for i in W]) for k in SQ}; ci = lambda a: np.percentile(a, [2.5, 97.5], axis=0); rows = []
    for k in sorted(SQ):
        n = np.mean([[v["n"], v["n_series"]] for v in out if (v["design"], v["N"]) == k[1:]], 0); full = (k[0], "spread", 999); other = (k[0], "spread", k[2]); a, b, c = ci(B[k]), ci(B[k]/B[full]), ci(B[k]/B[other])
        for j, sp in enumerate(rx.SPECIES[:4]): rows.append([*k[:2], f"{n[0]:.0f}", f"{n[1]:.1f}", sp]+[f"{x:.4g}" for x in (err(k)[j], a[0, j], a[1, j], err(k)[j]/err(full)[j], b[0, j], b[1, j], err(k)[j]/err(other)[j], c[0, j], c[1, j])])
    with open("results/number_of_experiments.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["model", "selection", "experiments", "feed series", "species", "RMSE", "low", "high", "ratio to all", "low", "high", "ratio to spread", "low", "high"]); w.writerows(rows)
    for r in rows:
        if r[4] == "DME": print(*r)
    f = rx.raw[:, 2].mean()*60/1000; print(f"average flow {rx.raw[:, 2].mean():.3f} slpm; feed gas per hour of each experiment: {216*f:.1f} m3 for 216 and {72*f:.1f} m3 for 72 experiments")
if __name__ == "__main__":
    t = time.time(); J = [(r, f, d, N) for r in range(2) for f in range(10) for N in SIZES for d in ("whole series", "spread") if N < 999 or d == "spread"]; out = []
    with Pool(2) as p:
        for v in p.imap_unordered(job, J):
            out.append(v)
            if len(out) % 10 == 0: print(f"{len(out)}/{len(J)} {time.time()-t:.0f} s", flush=True); pathlib.Path("results/experiments.json").write_text(json.dumps(out))
    pathlib.Path("results/experiments.json").write_text(json.dumps(out)); print("done", len(out)); summary(out)
