"""Structure of the errors of the kinetic models (Sections 2.3 and 3.1): correlation between the species, AIC with a full covariance matrix
of the species (without and with a random effect of the feed series), and the part of the series error which follows the feed and the bed."""
import csv, json
import numpy as np, models as m, reactor as rx
from scipy.optimize import least_squares
FIT = json.load(open("results/fits.json")); G, V = "Graaf + Bercic", "Froment + Bercic"; Y = rx.observed; out = {}
BLOCKS = [(rx.mixed, [0, 1, 2, 3]), (~rx.mixed, [0, 1, 2])]          # DME is used for the runs with Al2O3 only
def cov(e, g, effect):
    """Maximum likelihood covariance S within and T between the series (EM algorithm for the random effect)."""
    if not effect: return e.T@e/len(e), None
    n = np.bincount(g); M = np.array([np.bincount(g, c) for c in e.T]).T/n[:, None]; T = np.cov(M.T); S = np.cov((e-M[g]).T)
    for _ in range(3000):
        A = [T@np.linalg.inv(T+S/k) for k in n]; b = np.array([a@q for a, q in zip(A, M)]); C = [T-a@T for a in A]; r = e-b[g]
        T1 = (b.T@b+sum(C))/len(n); S1 = (r.T@r+sum(k*c for k, c in zip(n, C)))/len(e); d = abs(T1-T).max()/abs(T).max(); T, S = T1, S1
        if d < 1e-7: break
    return S, T
def white(e, g, S, T):
    """Uncorrelated residuals and the sum of the log determinants."""
    n = np.bincount(g); L = lambda C: np.linalg.cholesky(np.linalg.inv(C)); ld = lambda C: np.linalg.slogdet(C)[1]
    if T is None: return e@L(S), len(e)*ld(S)
    M = np.array([np.bincount(g, c) for c in e.T]).T/n[:, None]
    return np.r_[(e-M[g])@L(S), np.array([np.sqrt(k)*q@L(S+k*T) for k, q in zip(n, M)])], sum((k-1)*ld(S)+ld(S+k*T) for k in n)
def fit(name, effect):
    free = m.MODELS[name][1]; lo, hi = m.LO[free], m.HI[free]; x = np.array(FIT[f"{name} | {'series effect' if effect else 'independent'}"]["x"]); x = np.clip(x, lo+1e-6, hi-1e-6)
    B = [(i, c, np.unique(rx.series[i], return_inverse=True)[1]) for i, c in BLOCKS]; res = lambda z: m.predict(z, name, rx.runs)[:, :4]-Y
    for _ in range(25):
        R = res(x); C = [cov(R[i][:, c], g, effect) for i, c, g in B]
        z = least_squares(lambda q: (lambda r: np.concatenate([white(r[i][:, c], g, *k)[0].ravel() for (i, c, g), k in zip(B, C)]))(res(q)), x, bounds=(lo, hi), x_scale=np.where(np.array(free) % 2 == 1, 50., 1.), diff_step=1e-3, max_nfev=30).x
        d = abs(z-x).max(); x = z
        if d < 2e-3: break
    R = res(x); L = 0
    for i, c, g in B: w, ld = white(R[i][:, c], g, *cov(R[i][:, c], g, effect)); L += -.5*(i.sum()*len(c)*np.log(2*np.pi)+ld+(w**2).sum())
    return x, 2*(len(x)+16*(2 if effect else 1))-2*L
E = m.predict(FIT[G+" | independent"]["x"], G, rx.runs)[:, :4]-Y; C = np.corrcoef(E[rx.mixed].T)
for a in range(4):
    for b in range(a): out[f"correlation of residuals | {rx.SPECIES[b]} and {rx.SPECIES[a]}"] = C[a, b]
for eff in (False, True):
    r = {}
    for n in (G, V):
        x, r[n] = fit(n, eff); k = f"full covariance, {'series effect' if eff else 'independent'} | {n}"; out["AIC | "+k] = r[n]; out.update({f"{q} | {k}": v for q, v in zip(m.NAMES, x)})
    out[f"AIC difference Froment-Graaf | full covariance, {'series effect' if eff else 'independent'}"] = r[V]-r[G]
S = np.arange(40); first = np.array([np.where(rx.series == s)[0][0] for s in S])
for j in range(4):
    k = S if j < 3 else S[rx.mixed[first]]; e = np.array([E[rx.series == s, j].mean() for s in k]); c = rx.feed_bed[first[k]]; mu = np.bincount(c, e, minlength=10)/np.maximum(np.bincount(c, minlength=10), 1); g = len(set(c))
    out[f"part of the variance between series due to feed and bed | {rx.SPECIES[j]}"] = 1-((e-mu[c])**2).sum()/(len(e)-g)/e.var(ddof=1)
    q = [s for s in k if len(set(rx.raw[rx.series == s, 2])) == 2]; a = np.array([[E[(rx.series == s) & (rx.raw[:, 2] == f), j].mean() for f in sorted(set(rx.raw[rx.series == s, 2]))] for s in q]); out[f"correlation of mean residuals at two flows of one series (n = {len(q)}) | {rx.SPECIES[j]}"] = np.corrcoef(a.T)[0, 1]
with open("results/error_structure.csv", "w", newline="") as h: w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(v):.5g}"] for k, v in out.items())
for k, v in out.items(): print(f"{k:95s} {float(v):.3f}")
