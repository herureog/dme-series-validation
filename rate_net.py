"""Hybrid model of the estimation type (Section 2.4): the rates of the Graaf model are multiplied by a factor that a neural network
estimates from the local temperature and partial pressures. The network is trained through the reactor balance with the outlet compositions."""
import ctypes, os, shutil, subprocess, sys
import numpy as np, models as m, reactor as rx, ann
_l = rx.HERE/("libreactornet.dylib" if sys.platform == "darwin" else "libreactornet.so"); _s = [rx.HERE/"reactor.c", rx.HERE/"reactor_net.c"]
if not _l.exists() or _l.stat().st_mtime < max(s.stat().st_mtime for s in _s):
    _t = _l.with_suffix(".tmp%d" % os.getpid()); subprocess.run([shutil.which("gcc") or shutil.which("clang") or shutil.which("cc"), "-O3", "-shared", "-fPIC", "-o", str(_t), str(_s[1]), "-lm"], check=True); os.replace(_t, _l)
_L = ctypes.CDLL(str(_l)); _p = rx._p; MODEL = (3, 1); GRID = [(n, a) for n in (4, 8) for a in (.03, .3, 3., 30.)]
def size(n): return n*7+4*(n+1)
def simulate(k, w, n, ms, d, grad=False, tol=2e-4):
    """Outlet H2 CO CO2 DME MeOH H2O (mol%); with grad also the derivatives of the first four to the weights."""
    y = np.empty((d["n"], 7)); D = np.empty((4*d["n"], size(n))) if grad else None; k = np.ascontiguousarray(k, float); w = np.ascontiguousarray(w, float); ms = np.ascontiguousarray(ms, float)
    d["failed"] = _L.simnet(d["n"], *MODEL, ctypes.c_double(tol), _p(k), _p(d["T"]), _p(d["P"]), _p(d["F"]), _p(d["mc"]), _p(d["ma"]), _p(d["K"]), n, _p(w), _p(ms), _p(y), _p(D) if grad else None)
    return (y[:, :6], D) if grad else y[:, :6]
def scaling(d, y): 
    """Mean and standard deviation of the network inputs at the inlet and at the calculated outlet of the training experiments."""
    P = d["P"][:, None]/1e5; a = np.r_[np.c_[d["T"], (P*d["F"]/d["F"].sum(1)[:, None])[:, [0, 1, 2, 4, 5]]], np.c_[d["T"], P*y[:, [0, 1, 2, 4, 5]]/100]]; return np.r_[a.mean(0), a.std(0)+1e-9]
def train(k, d, Y, mixed, sd, ms, n, alpha, seed, iters=25):
    """Levenberg-Marquardt on the standardized residuals with the penalty alpha |w|^2, which draws the rate factors to 1."""
    r = np.random.default_rng(seed); w = np.r_[r.uniform(-1, 1, n*7)*.7, np.zeros(4*(n+1))]; pen = np.full(size(n), alpha); pen[:n*7][6::7] *= .1; W = np.ones((d["n"], 4)); W[~mixed, 3] = 0; W = (W/sd).ravel()
    def f(w): y, J = simulate(k, w, n, ms, d, True); e = (y[:, :4]-Y).ravel()*W; return e, J*W[:, None], e@e+(pen*w*w).sum()
    e, J, L = f(w); lam = 1e-1*len(Y)/10; small = 0
    for _ in range(iters):
        s = np.linalg.solve(J.T@J+np.diag(pen+lam), -(J.T@e+pen*w)); q = f(w+s)
        if np.isfinite(q[2]) and q[2] < L: small = small+1 if L-q[2] < 1e-3*L else 0; w = w+s; e, J, L = q; lam = max(lam*.3, 1e-6)
        else: lam *= 4
        if small >= 2 or lam > 1e9: break
    return w
class Net:
    def __init__(s, k, ms, n, W): s.k, s.ms, s.n, s.W = k, ms, n, W
    def __call__(s, d): return np.mean([simulate(s.k, w, s.n, s.ms, d) for w in s.W], 0)
def tuned(kind, idx, x, rng, Y=rx.observed, seeds=range(5)):
    """x: the 8 kinetic parameters fitted to the experiments idx. The size and alpha are selected with the division used for the validation."""
    k = m.full(x, list(range(8))); y = m.predict(x, "Graaf + Bercic", rx.runs); E = (Y-y[:, :4])[idx]; mx = rx.mixed[idx]; sd = np.r_[E[:, :3].std(0), E[mx, 3].std()]
    ms = scaling(rx.subset(rx.runs, idx), y[idx]); fo = ann.folds(kind, idx, 4, rng); W = np.ones((len(idx), 4)); W[~mx, 3] = 0
    def loss(q):
        s = 0
        for f in fo: tr, te = idx[~f], idx[f]; w = train(k, rx.subset(rx.runs, tr), Y[tr], rx.mixed[tr], sd, ms, *q, 0, 15); s += ((W[f]*(simulate(k, w, q[0], ms, rx.subset(rx.runs, te))[:, :4]-Y[te])/sd)**2).sum()
        return s
    best = min(GRID, key=loss); d = rx.subset(rx.runs, idx); N = Net(k, ms, best[0], [train(k, d, Y[idx], mx, sd, ms, *best, s) for s in seeds]); N.best = best; return N
