"""Effect of the random choices (inner division and initial weights) on the ANN and the hybrid model in the case study and the external test."""
import csv, json
import numpy as np, models as m, reactor as rx, ann
G = "Graaf + Bercic"; Y = rx.observed; ALL = np.arange(240); x = json.load(open("results/fits.json"))[G+" | independent"]["x"]; rms = lambda e: float(np.sqrt((np.asarray(e)**2).mean()))
# the four experiments of the case study, as in 04_summary.py
T = np.array([261.5, 260.6, 250.1, 259.3]); XM = np.array([40.2, 48.2, 15.1, 22.6]); r = 41/16
yi = np.zeros((4, 7)); yi[:2, :3] = [.465, .156, .034]; yi[2:, :3] = [.14, .123, .032]; yi[:, 6] = 1-yi.sum(1)
bed = rx.pack(T+273.15, np.array([49.9, 50.1, 50.1, 50.]), np.full(4, .2), yi, np.array([1, .5*38/20*r, 1, .5*29/14*r]), np.array([1, .5, 1, .5]))
def X(o): c = o[:, 1]+o[:, 2]+2*o[:, 3]; return 100*(1-(o[:, 1]+o[:, 2])/c)
Q = np.c_[T, np.full(4, 5.), np.ones(4), yi[:, :3]*100]; k0 = m.predict(x, G, bed)[:, :4]; kg = m.predict(x, G, rx.runs)[:, :4]
n = len(rx.ext_raw); QE = np.c_[rx.ext_raw[:, 4], 1/rx.ext_raw[:, 5], np.ones(n), np.tile([42.3, 16.1, .82], (n, 1))]; ke = m.predict(x, G, rx.ext_runs)[:, :4]; OE = rx.ext_obs[:, :4]
def tuned(T_, rng, s):
    sd = T_.std(0)+1e-9; fo = ann.folds("series", ALL, 4, rng)
    best = min(ann.GRID, key=lambda q: sum((((ann.net(ann.X[~g], T_[~g], *q, [s])(ann.X[g])-T_[g])/sd)**2).sum() for g in fo)); return best, ann.net(ann.X, T_, *best, range(5*s, 5*s+5))
H = ["set", "ANN size", "ANN regularization", "case RMSE ANN", "case RMSE hybrid", "ANN conversion A ref", "ANN conversion A1", "ANN conversion B ref", "ANN conversion B1", "ANN outlet H2 B ref", "ANN outlet H2 B1",
     "hybrid outlet H2 B ref", "largest hybrid correction (mol%)", "external DME ANN", "external DME hybrid", "external H2 ANN", "external H2 hybrid"]; R = []
for s in range(12):
    rng = np.random.default_rng(100+s); b, N = tuned(Y, rng, s); _, C = tuned(Y-kg, rng, s); a = N(Q); h = k0+C(Q); ea = N(QE)-OE; eh = ke+C(QE)-OE
    R.append([s, *b, rms(X(a)-XM), rms(X(h)-XM), *X(a), a[2, 0], a[3, 0], h[2, 0], abs(C(Q)).max(), rms(ea[:, 3]), rms(eh[:, 3]), rms(ea[:, 0]), rms(eh[:, 0])])
with open("results/seed_test.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(H); w.writerows([[f"{v:.5g}" for v in q] for q in R])
A = np.array(R); print("Inlet H2 of feed B: 14.0 mol%")
for j in range(3, len(H)): print(f"{H[j]:34s} median {np.median(A[:, j]):7.3f}   lowest {A[:, j].min():7.3f}   highest {A[:, j].max():7.3f}")
