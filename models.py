"""Kinetic models, error models and maximum likelihood regression (Sections 2.2 and 2.3)."""
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
import reactor as rx
# name: ((methanol rate law, dehydration rate law), indices of the fitted parameters)
# methanol: 1 Vanden Bussche-Froment, 2 Graaf 1990, 3 Graaf 1988; dehydration: 0 second order, 1 Bercic-Levec
MODELS = {"Graaf + Bercic": ((3, 1), range(8)), "Graaf 1990 + Bercic": ((2, 1), range(8)), "Graaf + second order": ((3, 0), range(8)),
          "Froment + Bercic": ((1, 1), range(6)), "Froment + second order": ((1, 0), range(6))}
MODELS = {k: (a, list(b)) for k, (a, b) in MODELS.items()}
NAMES = ["lnk_CO2", "E_CO2", "lnk_WGS", "E_WGS", "lnk_DME", "E_DME", "lnk_CO", "E_CO"]   # ln k at 513.15 K (umol/(g s) basis), E in kJ/mol
LO = np.array([-15, -100]*4, float); HI = np.array([25, 300, 25, 300, 30, 300, 25, 300], float)
START = {8: [-.5, 60, .5, 100, 5.5, 150, -.9, 80], 6: [15, 30, 5.9, 70, 5.5, 160]}

def full(x, free):
    p = np.array([0, 60, 0, 80, 3, 100, -99, 80, 1, 1], float); p[free] = x; return p
def predict(x, name, d, tol=2e-4):
    m, free = MODELS[name]; return rx.simulate(full(x, free), d, m, tol)[:, :6]

def dataset(d, obs, series, mixed):
    """Species used in the likelihood: H2, CO, CO2 for all runs, DME only for runs with Al2O3."""
    G = []
    for j in range(4):
        i = np.where(mixed)[0] if j == 3 else np.arange(d["n"]); _, g = np.unique(series[i], return_inverse=True); G.append((j, i, g, np.bincount(g)))
    return dict(d=d, o=obs, b=series, G=G)
DATA = dataset(rx.runs, rx.observed, rx.series, rx.mixed)

def _ll(e, g, n, s2, t2):
    S = np.bincount(g, e); return -.5*(len(e)*np.log(2*np.pi*s2)+np.log1p(n*t2/s2).sum()+((e*e).sum()-(t2/(s2+n*t2)*S*S).sum())/s2)
def _variances(e, g, n, effect):
    if not effect: return (e*e).mean(), 0.
    N = len(e); S = np.bincount(g, e); Q = (e*e).sum()
    def f(lr, out=False):
        r = np.exp(lr); s2 = (Q-(r/(1+n*r)*S*S).sum())/N; return (s2, r*s2) if out else N*np.log(s2)+np.log1p(n*r).sum()
    return f(minimize_scalar(f, bounds=(-12, 8), method="bounded").x, True)

def fit(name, D, series_effect, x0, iters=8):
    """Iterated generalized least squares; series_effect adds a random effect of the feed series for every species."""
    free = MODELS[name][1]; lo, hi = LO[free], HI[free]; x = np.clip(np.array(x0, float), lo+1e-6, hi-1e-6); vc = None
    def white(x, vc):
        y = predict(x, name, D["d"]); out = []
        for (j, i, g, n), (s2, t2) in zip(D["G"], vc):
            e = D["o"][i, j]-y[i, j]; ph = 1-1/np.sqrt(1+n*t2/s2); out.append((e-ph[g]*(np.bincount(g, e)/n)[g])/np.sqrt(s2))
        return np.concatenate(out)
    for _ in range(iters):
        y = predict(x, name, D["d"]); new = [_variances(D["o"][i, j]-y[i, j], g, n, series_effect) for j, i, g, n in D["G"]]
        if vc is not None and max(abs(a[0]/b[0]-1)+abs((a[1]+1e-9)/(b[1]+1e-9)-1)*series_effect for a, b in zip(new, vc)) < 2e-3: vc = new; break
        vc = new
        x = least_squares(lambda q: white(q, vc), x, bounds=(lo, hi), x_scale=np.where(np.array(free) % 2 == 1, 50., 1.), diff_step=1e-3, max_nfev=40).x
    st = [np.eye(len(x))[a]*(1e-2 if a % 2 == 0 else .5) for a in range(len(x))]
    J = np.array([(white(x+s, vc)-white(x-s, vc))/(2*s.max()) for s in st]).T; y = predict(x, name, D["d"])
    L = sum(_ll(D["o"][i, j]-y[i, j], g, n, *c) for (j, i, g, n), c in zip(D["G"], vc)); k = len(x)+len(vc)*(2 if series_effect else 1)
    return dict(x=x.tolist(), se=np.sqrt(np.diag(np.linalg.pinv(J.T@J))).tolist(), var=[[float(a), float(b)] for a, b in vc], aic=float(2*k-2*L))
