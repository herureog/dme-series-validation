"""Neural networks with nested selection of size and regularization (Section 2.4): plain ANN and ANN with element balances."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, reactor as rx
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits; threadpool_limits(1)    # one thread, otherwise the training is not repeatable
X = np.c_[rx.raw[:, 1], 1/rx.raw[:, 2], rx.mixed*1., rx.raw[:, 7:10]]    # T, 1/flow, Al2O3 present, inlet H2 CO CO2
GRID = [(n, a) for n in (4, 8, 16) for a in (1e-3, 1e-2, 1e-1, 1.)]
def net(X, T, n, a, seeds):
    mx, sx, mt, st = X.mean(0), X.std(0)+1e-9, T.mean(0), T.std(0)+1e-9
    M = [MLPRegressor(hidden_layer_sizes=(n,), activation="tanh", solver="lbfgs", alpha=a, max_iter=600, random_state=s).fit((X-mx)/sx, (T-mt)/st) for s in seeds]
    return lambda Q: np.mean([q.predict((Q-mx)/sx) for q in M], 0)*st+mt
def folds(kind, idx, k, rng):
    if kind == "random": g = rng.permutation(len(idx)) % k
    else:
        lab = (rx.series if kind == "series" else rx.composition)[idx]; u = rng.permutation(np.unique(lab)); f = dict(zip(u, np.arange(len(u)) % k)); g = np.array([f[l] for l in lab])
    return [g == i for i in range(k)]
def tuned(kind, idx, T, rng):
    sd = T.std(0)+1e-9; fo = folds(kind, idx, 4, rng)
    best = min(GRID, key=lambda q: sum((((net(X[idx[~f]], T[~f], *q, [0])(X[idx[f]])-T[f])/sd)**2).sum() for f in fo)); return net(X[idx], T, *best, range(5))
# ANN with element balances: the outputs are the extents of three independent reactions per mole of COx in the feed, from which the outlet
# is calculated, so that C, H and O are conserved for every input. CO + 2 H2 = MeOH; CO2 + 3 H2 = MeOH + H2O; 2 MeOH = DME + H2O
NU = np.array([[-2, -1, 0, 0, 1, 0], [-3, 0, -1, 0, 1, 1], [0, 0, 0, 1, -2, 1]], float)     # H2 CO CO2 DME MeOH H2O
SCALE = np.array([.17, .13, .05, .06])                                                       # mol%, standard deviation within a series
def outlet(x, feed):
    """x: extents per mole of COx, feed: inlet H2 CO CO2 (mol%). Returns the outlet H2 CO CO2 DME MeOH H2O (mol%)."""
    e = x*(feed[:, 1]+feed[:, 2])[:, None]; y = np.c_[feed, np.zeros((len(feed), 3))]+e@NU; return y/(1+(e@NU.sum(1))[:, None]/100)
def extents(Y, feed, mixed):
    """Weighted least squares fit of the extents to the measured H2, CO, CO2 and DME of each experiment."""
    from scipy.optimize import least_squares
    R = np.zeros((len(Y), 3))
    for i in range(len(Y)):
        k = 3 if mixed[i] else 2; f = lambda x: ((outlet(np.r_[x, 0][None, :3], feed[i:i+1])[0, :4]-Y[i])/SCALE)[:3 if k == 2 else 4]
        R[i, :k] = least_squares(f, [.1, .01, .03][:k], x_scale=.1).x
    return R
EXT = extents(rx.observed, rx.raw[:, 7:10], rx.mixed)
def balanced(kind, idx, rng): f = tuned(kind, idx, EXT[idx], rng); return lambda Q: outlet(f(Q), Q[:, 3:6])
