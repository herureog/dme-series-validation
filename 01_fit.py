"""Table 3 and Table 4 (estimates): five kinetic models, two error models, six starting points each."""
import json, pathlib
from multiprocessing import Pool
import numpy as np, models as m
def job(a):
    name, effect, s = a; n = len(m.MODELS[name][1]); x0 = np.array(m.START[n], float)
    if s: x0 = x0+np.random.default_rng(s).normal(0, 1, n)*np.tile([.6, 25], n//2)
    try: return name, effect, m.fit(name, m.DATA, effect, x0, iters=12)
    except Exception: return name, effect, None
if __name__ == "__main__":
    best, every = {}, {}
    with Pool() as p:
        for name, effect, f in p.imap_unordered(job, [(n, e, s) for n in m.MODELS for e in (False, True) for s in range(6)]):
            if f is None or not np.isfinite(f["aic"]): continue
            k = f"{name} | {'series effect' if effect else 'independent'}"; every.setdefault(k, []).append(f["aic"])
            if k not in best or f["aic"] < best[k]["aic"]: best[k] = f
    for k in sorted(best): print(f"{k:45s} AIC {best[k]['aic']:9.1f}   all starts: {np.round(sorted(every[k]), 1).tolist()}")
    pathlib.Path("results/fits.json").write_text(json.dumps(best, indent=1))
