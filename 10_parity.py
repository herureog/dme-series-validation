"""Parity of the Graaf model with Bercic-Levec dehydration, independent errors (Fig. 2, Section 3.1)."""
import json, csv
import numpy as np, models as m, reactor as rx
G = "Graaf + Bercic"; x = json.load(open("results/fits.json"))[G+" | independent"]["x"]; mix = rx.mixed
P = m.predict(x, G, rx.runs)[:, :4]; O = rx.observed; PE = m.predict(x, G, rx.ext_runs)[:, :4]; E = rx.ext_obs[:, :4]
np.savez("results/parity.npz", P=P, O=O, PE=PE, E=E, mix=mix)
with open("results/parity.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["species", "data", "n", "RMSE (mol%)", "mean residual (mol%)", "R2", "share within 20 % (%)", "lowest", "highest"])
    for j, s in ((3, "DME"), (1, "CO")):
        for t, o, p in (("regression", O[mix, j] if j == 3 else O[:, j], P[mix, j] if j == 3 else P[:, j]), ("external", E[:, j], PE[:, j])):
            r = p-o; q = [s, t, len(o), *(f"{v:.3f}" for v in (np.sqrt((r**2).mean()), r.mean(), 1-(r**2).sum()/((o-o.mean())**2).sum(), 100*(abs(r) <= .2*o).mean(), o.min(), o.max()))]; w.writerow(q); print(*q)
