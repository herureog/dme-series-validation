"""Bootstrap intervals of Table 4: complete feed series are resampled 200 times."""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np, models as m, reactor as rx
FIT = json.loads(pathlib.Path("results/fits.json").read_text()); MEMBERS = [np.where(rx.series == b)[0] for b in range(40)]
def job(s):
    r = np.random.default_rng(900+s).integers(0, 40, 40); i = np.concatenate([MEMBERS[b] for b in r])
    D = m.dataset(rx.subset(rx.runs, i), rx.observed[i], np.concatenate([np.full(len(MEMBERS[b]), k) for k, b in enumerate(r)]), rx.mixed[i])
    return {n: (lambda f: dict(x=f["x"], aic=f["aic"]))(m.fit(n, D, False, FIT[n+" | independent"]["x"], iters=4)) for n in ("Graaf + Bercic", "Froment + Bercic")}
if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with Pool() as p: R = p.map(job, range(N), chunksize=2)
    pathlib.Path("results/bootstrap.json").write_text(json.dumps(R)); print(N, "resamples done")
