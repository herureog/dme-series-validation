"""Table 5 and Fig. 5: cross-validation with random and series-wise division (ten folds) and composition-wise division (six folds)."""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, pathlib, time
from multiprocessing import Pool
import numpy as np, models as m, reactor as rx, ann
FIT = json.loads(pathlib.Path("results/fits.json").read_text()); Y = rx.observed
FOLDS = {"random": 10, "series": 10, "composition": 6}
def kinetic(train):
    D = m.dataset(rx.subset(rx.runs, train), Y[train], rx.series[train], rx.mixed[train])
    return m.predict(m.fit("Graaf + Bercic", D, False, FIT["Graaf + Bercic | independent"]["x"], iters=4)["x"], "Graaf + Bercic", rx.runs)[:, :4]
def job(a):
    kind, rep, fold = a; te = ann.folds(kind, np.arange(240), FOLDS[kind], np.random.default_rng(100*rep+7))[fold]; tr = np.where(~te)[0]; rng = np.random.default_rng(1000*rep+fold)
    P = {"ANN": ann.tuned(kind, tr, Y[tr], rng)(ann.X[te])}; kg = kinetic(tr); P["Kinetic"] = kg[te]
    P["Hybrid"] = kg[te]+ann.tuned(kind, tr, Y[tr]-kg[tr], rng)(ann.X[te]); P["Balanced ANN"] = ann.balanced(kind, tr, np.random.default_rng(5000+1000*rep+fold))(ann.X[te])[:, :4]; return kind, rep, np.where(te)[0].tolist(), {k: v.tolist() for k, v in P.items()}
if __name__ == "__main__":
    t = time.time(); J = [(k, r, f) for r in range(3) for k in ("random", "series", "composition") for f in range(FOLDS[k])]; R = []
    with Pool() as p:
        for q in p.imap_unordered(job, J): R.append(q); print(f"{len(R)}/{len(J)}  {time.time()-t:.0f} s", flush=True)
    pathlib.Path("results/validation.json").write_text(json.dumps(R))
