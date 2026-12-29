"""Collects every number of Tables 3-6 and Sections 3.1-3.4 and compares it with expected_values.csv."""
import csv, json, pathlib
import numpy as np, models as m, reactor as rx, ann
R = pathlib.Path("results"); FIT = json.loads((R/"fits.json").read_text()); BOOT = json.loads((R/"bootstrap.json").read_text()); VAL = json.loads((R/"validation.json").read_text())
G, F = "Graaf + Bercic", "Froment + Bercic"; Y = rx.observed; ALL = np.arange(240); out = {}
rms = lambda e, ax=None: np.sqrt((np.asarray(e)**2).mean(ax))
# Table 3, error model
for k, f in FIT.items(): out[f"AIC | {k}"] = f["aic"]
for (s2, t2), sp in zip(FIT[G+" | series effect"]["var"], rx.SPECIES):
    out[f"series share of error variance (%) | {sp}"] = 100*t2/(s2+t2)
out["AIC difference Froment-Graaf | independent"] = FIT[F+" | independent"]["aic"]-FIT[G+" | independent"]["aic"]
out["AIC difference Froment-Graaf | series effect"] = FIT[F+" | series effect"]["aic"]-FIT[G+" | series effect"]["aic"]
out["bootstrap samples (%) with lower AIC for Graaf"] = 100*np.mean([b[G]["aic"] < b[F]["aic"] for b in BOOT])
# Table 4
f = FIT[G+" | independent"]; B = np.array([b[G]["x"] for b in BOOT])
for j, n in enumerate(m.NAMES):
    w = 1.96*f["se"][j]; lo, hi = np.percentile(B[:, j], [2.5, 97.5]); x = f["x"][j]
    out.update({f"{n} | estimate": x, f"{n} | conventional low": x-w, f"{n} | conventional high": x+w, f"{n} | bootstrap low": lo, f"{n} | bootstrap high": hi,
                f"{n} | width ratio": (hi-lo)/2/w, f"{n} | estimate, series effect": FIT[G+" | series effect"]["x"][j]})
# residual signs (Fig. 3)
E = m.predict(f["x"], G, rx.runs)[:, :4]-Y
for j, i in ((3, np.where(rx.mixed)[0]), (1, ALL)):
    out[f"series with residuals of one sign | {rx.SPECIES[j]}"] = sum(len(set(np.sign(E[i, j][rx.series[i] == q]))) == 1 for q in np.unique(rx.series[i]))
# Table 5
SQ = {}
for kind, rep, te, P in VAL:
    for n, v in P.items(): SQ.setdefault((kind, n), {}).setdefault(rep, np.full((240, 4), np.nan))[te] = v
SQ = {k: np.mean([(v-Y)**2 for v in r.values()], 0) for k, r in SQ.items()}
def cv(kind, n, i=ALL): e = SQ[kind, n][i]; return np.sqrt(np.r_[e[:, :3].mean(0), e[rx.mixed[i], 3].mean()])
rng = np.random.default_rng(0); MEM = [np.where(rx.series == b)[0] for b in range(40)]; W = [np.concatenate([MEM[b] for b in rng.integers(0, 40, 40)]) for _ in range(800)]
for (k, n) in SQ:
    for sp, v in zip(rx.SPECIES, cv(k, n)): out[f"CV RMSE | {k} | {n} | {sp}"] = v
def ratio(label, a, b):
    q = np.percentile([cv(*a, i)/cv(*b, i) for i in W], [2.5, 97.5], axis=0)
    for sp, v, l, h in zip(rx.SPECIES, cv(*a)/cv(*b), *q): out.update({f"ratio {label} | {sp}": v, f"ratio {label} | {sp} low": l, f"ratio {label} | {sp} high": h})
ratio("ANN series/random", ("series", "ANN"), ("random", "ANN"))
for k in ("random", "series", "composition"): ratio(f"ANN/kinetic {k}", (k, "ANN"), (k, "Kinetic")); ratio(f"hybrid/kinetic {k}", (k, "Hybrid"), (k, "Kinetic")); ratio(f"balanced ANN/kinetic {k}", (k, "Balanced ANN"), (k, "Kinetic")); ratio(f"balanced ANN/ANN {k}", (k, "Balanced ANN"), (k, "ANN"))
ratio("balanced ANN series/random", ("series", "Balanced ANN"), ("random", "Balanced ANN"))
# external test (11 runs)
for eff in ("independent", "series effect"):
    e = rms(m.predict(FIT[f"{G} | {eff}"]["x"], G, rx.ext_runs)-rx.ext_obs, 0); out[f"external RMSE | kinetic, {eff} | DME"] = e[3]; out[f"external RMSE | kinetic, {eff} | MeOH"] = e[4]; out[f"external RMSE | kinetic, {eff} | H2"] = e[0]
rng = np.random.default_rng(5); kg = m.predict(f["x"], G, rx.runs)[:, :4]; net = ann.tuned("series", ALL, Y, rng); corr = ann.tuned("series", ALL, Y-kg, rng)
n = len(rx.ext_raw); Q = np.c_[rx.ext_raw[:, 4], 1/rx.ext_raw[:, 5], np.ones(n), np.tile([42.3, 16.1, .82], (n, 1))]; ke = m.predict(f["x"], G, rx.ext_runs)[:, :4]
for lab, p in (("ANN", net(Q)), ("hybrid", ke+corr(Q))): e = rms(p-rx.ext_obs[:, :4], 0); out[f"external RMSE | {lab} | DME"] = e[3]; out[f"external RMSE | {lab} | H2"] = e[0]
# case study (Table 6): Delgado Otalvaro 2020, Table 8 and Figs. 9-10
CASE = ["A ref", "A1", "B ref", "B1"]; T = np.array([261.5, 260.6, 250.1, 259.3]); Pb = np.array([49.9, 50.1, 50.1, 50.]); XM = np.array([40.2, 48.2, 15.1, 22.6]); XL = np.array([40.3, 56.2, 9.3, 18.4])
yi = np.zeros((4, 7)); yi[:2, :3] = [.465, .156, .034]; yi[2:, :3] = [.14, .123, .032]; yi[:, 6] = 1-yi.sum(1); r = 41/16
bed = rx.pack(T+273.15, Pb, np.full(4, .2), yi, np.array([1, .5*38/20*r, 1, .5*29/14*r]), np.array([1, .5, 1, .5]))
def X(o, methanol=True): c = o[:, 1]+o[:, 2]+2*o[:, 3]+(o[:, 4] if methanol else 0); return 100*(1-(o[:, 1]+o[:, 2])/c)
Q = np.c_[T, np.full(4, 5.), np.ones(4), yi[:, :3]*100]; k0 = m.predict(f["x"], G, bed); a0 = net(Q)
res = {"Lumped model": XL, "Graaf": X(k0), "Graaf, series effect": X(m.predict(FIT[G+" | series effect"]["x"], G, bed)), "Froment": X(m.predict(FIT[F+" | independent"]["x"], F, bed)), "ANN": X(a0, False), "Balanced ANN": X(ann.balanced("series", ALL, np.random.default_rng(5))(Q)), "Hybrid": X(k0[:, :4]+corr(Q), False)}
for k, v in res.items():
    for c, q in zip(CASE, v): out[f"case study | {k} | {c}"] = q
    out[f"case study | {k} | RMSE"] = rms(v-XM)
out["case study | ANN outlet H2 (mol%) | B ref"] = a0[2, 0]
CB = np.array([X(m.predict(b, G, bed)) for b in B]); out["case study | Graaf | B ref low"], out["case study | Graaf | B ref high"] = np.percentile(CB[:, 2], [2.5, 97.5])
g = np.linspace(.05, .54, 99); n = len(g); dA = rx.pack(np.full(n, 534.15), 50., np.full(n, .2), np.tile(yi[0], (n, 1)), g/.16, (.58-g)/.42)
curve = {k: X(m.predict(FIT[q]["x"], q.split(" | ")[0], dA)) for k, q in (("Graaf", G+" | independent"), ("Graaf, series effect", G+" | series effect"), ("Froment", F+" | independent"))}
CC = np.array([X(m.predict(b, G, dA)) for b in B]); opt = np.percentile(g[CC.argmax(1)], [2.5, 97.5]); v = curve["Graaf"]; ok = g[v > v.max()-1]
out.update({"optimum CZA fraction | Graaf": g[v.argmax()], "optimum CZA fraction | low": opt[0], "optimum CZA fraction | high": opt[1], "optimum CZA fraction | series effect": g[curve["Graaf, series effect"].argmax()], "within 1 point | low": ok[0], "within 1 point | high": ok[-1]})
with open(R/"computed_values.csv", "w", newline="") as h: w = csv.writer(h); w.writerow(["quantity", "value"]); w.writerows([k, f"{float(v):.6g}"] for k, v in out.items())
np.savez(R/"for_figures.npz", E=E, g=g, band=np.percentile(CC, [2.5, 97.5], axis=0), lo=np.percentile(CB, 2.5, axis=0), hi=np.percentile(CB, 97.5, axis=0), XM=XM, **{"case_"+k: v for k, v in res.items()}, **{"curve_"+k: v for k, v in curve.items()},
         **{f"cv_{n}": np.array([cv(k, n) for k in ("random", "series", "composition")]) for n in ("Kinetic", "ANN", "Hybrid", "Balanced ANN")}, **{f"cvb_{n}": np.array([np.percentile([cv(k, n, i) for i in W], [2.5, 97.5], axis=0) for k in ("random", "series", "composition")]) for n in ("Kinetic", "ANN", "Hybrid", "Balanced ANN")})
# comparison with the manuscript
# OK: equal after rounding. CLOSE: within 5 % for quantities that involve a neural network (training is sensitive to the last digits
# of its input) and within one unit of the last digit, or 1 %, for all others.
rows = list(csv.DictReader(open("expected_values.csv"))); rep = [["place", "quantity", "manuscript", "computed", "result"]]
for q in rows:
    c = float(out[q["quantity"]]); e = float(q["manuscript"]); d = len(q["manuscript"].partition(".")[2]); u = 10.**-d; network = any(t in q["quantity"].lower() for t in ("ann", "hybrid"))
    verdict = "OK" if abs(c-e) <= .5000001*u else "CLOSE" if abs(c-e) <= max(1.5*u, (.05 if network else .01)*abs(e)) else "DIFFERENT"
    rep.append([q["place"], q["quantity"], q["manuscript"], f"{c:.{d+2}f}", verdict])
with open(R/"comparison.csv", "w", newline="") as h: csv.writer(h).writerows(rep)
for q in rep[1:]:
    if q[-1] != "OK": print(q[-1]+":", *q[:-1], sep="  ")
n = {v: sum(q[-1] == v for q in rep[1:]) for v in ("OK", "CLOSE", "DIFFERENT")}
print(f"{len(rows)} manuscript values: {n['OK']} OK, {n['CLOSE']} CLOSE, {n['DIFFERENT']} DIFFERENT; see results/comparison.csv")
