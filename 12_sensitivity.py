"""Sensitivity of the outlet DME and the COx conversion to the four rate constants (Section 3.2 and Fig. 4).
Each rate constant is changed by 10 % in both directions; half of the difference is given relative to the base value.
Graaf model with Bercic-Levec dehydration, 180 experiments with Al2O3; intervals from the bootstrap by feed series."""
import csv, json
import numpy as np, models as m, reactor as rx
G = "Graaf + Bercic"; x = np.array(json.load(open("results/fits.json"))[G+" | independent"]["x"]); B = np.array([b[G]["x"] for b in json.load(open("results/bootstrap.json"))])
i = np.where(rx.mixed)[0]; d = rx.subset(rx.runs, i); T = rx.raw[i, 1]; TS = np.unique(T); K = {"CO hydrogenation": 6, "CO2 hydrogenation": 0, "water-gas shift": 2, "dehydration": 4}
def out(p): y = m.predict(p, G, d, 1e-6); c = y[:, 1]+y[:, 2]+2*y[:, 3]+y[:, 4]; return np.array([y[:, 3], 1-(y[:, 1]+y[:, 2])/c])
def sens(p):
    b = out(p); S = []
    for j in K.values(): h = np.zeros(8); h[j] = np.log(1.1); r = 50*(out(p+h)-out(p-h))/b; S.append([[v[T == t].mean() for t in TS]+[v.mean()] for v in r])
    return np.array(S)          # rate constant, (DME, conversion), temperature and all
S = sens(x); Q = np.percentile([sens(b) for b in B], [2.5, 97.5], axis=0)
with open("results/sensitivity.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["rate constant", "result", "temperature (C)", "change (%) for +10 %", "low", "high"])
    for a, n in enumerate(K):
        for q, s in enumerate(("DME", "COx conversion")):
            for k, t in enumerate([*TS, "all"]): r = [n, s, t if t == "all" else int(t), *(f"{v:.3f}" for v in (S[a, q, k], Q[0, a, q, k], Q[1, a, q, k]))]; w.writerow(r); print(*r)

# Conditions of Abu-Dahrieh et al., Chem. Eng. J. 203 (2012) 201-211, Table 3a: 260 C, 20 bar, 250 mg of catalyst, 2400 ml/(g h), 62 % H2, 31 % CO, 4 % CO2, 3 % Ar (taken as N2)
ratio = np.array([3., 2., 1.]); meoh = [6.17, 3.32, 2.88]; dme = [2.3, 4.8, 5.6]; yi = np.zeros((3, 7)); yi[:, :3] = [.62, .31, .04]; yi[:, 6] = .03
e = rx.pack(np.full(3, 533.15), 20., np.full(3, .01), yi, .25*ratio/(1+ratio), .25/(1+ratio)); y = m.predict(x, G, e, 1e-7); R = {}
for n, j in K.items(): h = np.zeros(8); h[j] = np.log(1.1); R[n] = 50*(m.predict(x+h, G, e, 1e-7)[:, 3]-m.predict(x-h, G, e, 1e-7)[:, 3])/y[:, 3]
with open("results/sensitivity_abu_dahrieh.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["CZA/Al2O3 mass ratio", "MeOH measured (mol%)", "MeOH calculated", "DME measured (mol%)", "DME calculated", *(f"change of DME (%) for +10 %, {n}" for n in K)])
    for k in range(3): r = [f"{v:.4g}" for v in (ratio[k], meoh[k], y[k, 4], dme[k], y[k, 3], *(R[n][k] for n in K))]; w.writerow(r); print(*r)
