"""Figs. 3, 5 and 6 in plain matplotlib (same data as the manuscript, simpler styling)."""
import csv
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, reactor as rx
D = dict(np.load("results/for_figures.npz")); BL, OR, GR, PU, BK = "#1F5FA8", "#C8641E", "#3B7A57", "#7B4FA3", "#444444"
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), layout="constrained")
for a, j, i in ((ax[0], 3, np.where(rx.mixed)[0]), (ax[1], 1, np.arange(240))):
    e, s = D["E"][i, j], rx.series[i]; u = sorted(np.unique(s), key=lambda q: e[s == q].mean())
    for x, q in enumerate(u): a.scatter(np.full((s == q).sum(), x), e[s == q], s=10, color=BL, alpha=.6); a.plot([x-.35, x+.35], [e[s == q].mean()]*2, color=OR, lw=2)
    a.axhline(0, color="k", ls=":", lw=.8); a.set(ylabel=f"{rx.SPECIES[j]}, predicted - measured (mol%)", xlabel="Feed series, ordered by mean residual", xticks=[])
fig.savefig("results/fig3_residuals.png", dpi=300)
_r = dict((k, float(v)) for k, v in list(csv.reader(open("results/rate_estimation.csv")))[1:])        # written by 15_rate_estimation.py
_g = lambda s: np.array([[_r[f"CV RMSE | {k} | Rate estimation | {q}{s}"] for q in rx.SPECIES[:4]] for k in ("random", "series", "composition")])
D["cv_Rate estimation"], D["cvb_Rate estimation"] = _g(""), np.stack([_g(" low"), _g(" high")], 1)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
for a, j in ((ax[0], 3), (ax[1], 1)):
    for q, (n, c, mk) in enumerate((("Kinetic", BL, "s"), ("ANN", OR, "o"), ("Hybrid", GR, "^"), ("Balanced ANN", BK, "D"), ("Rate estimation", PU, "P"))):
        v = D["cv_"+n][:, j]; b = D["cvb_"+n][:, :, j]; a.errorbar(np.arange(3)+(q-2)*.13, v, yerr=[v-b[:, 0], b[:, 1]-v], fmt=mk+"-", color=c, capsize=3, label=n)
    a.set(xticks=range(3), xticklabels=["Random", "Series", "Composition"], ylabel=f"RMSE of {rx.SPECIES[j]} (mol%)"); a.set_ylim(0)
ax[0].legend(); fig.savefig("results/fig5_validation.png", dpi=300)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
for q, (n, v, c, mk) in enumerate((("Measured", D["XM"], "k", "D"), ("Graaf", D["case_Graaf"], BL, "s"), ("Vanden Bussche-Froment", D["case_Froment"], PU, "P"), ("ANN", D["case_ANN"], OR, "o"), ("Hybrid", D["case_Hybrid"], GR, "^"))): a.scatter(np.arange(4)+(q-2)*.13, v, color=c, marker=mk, label=n)
a.set(xticks=range(4), xticklabels=["A ref", "A1", "B ref", "B1"], ylabel="COx conversion (%)", ylim=(0, 85)); a.legend(fontsize=7, ncol=2)
b.fill_between(D["g"], *D["band"], color=BL, alpha=.2, lw=0)
for n, c, l in (("Graaf", BL, "-"), ("Graaf, series effect", BL, "--"), ("Froment", PU, ":")): b.plot(D["g"], D["curve_"+n], color=c, ls=l, label=n)
b.scatter([.16, .38], [40.2, 48.2], color="k", marker="D"); b.set(xlabel="CZA volume fraction", ylabel="COx conversion (%)", ylim=(0, 60)); b.legend(fontsize=7); fig.savefig("results/fig6_case_study.png", dpi=300)
