"""Independent check of reactor.c: the same model written separately in Python (molar flows of 7 species along the
catalyst mass, Peng-Robinson from its textbook form, SciPy's BDF solver). Shares no equations or constants with reactor.c;
constants are typed here from the original papers, so this file is also the place to check them by eye."""
import json, pathlib, sys
import numpy as np
from scipy.integrate import solve_ivp
import reactor as rx, models as m                          # only for the data and for the C results to compare with
R = 8.314462618
Tc = np.array([33.18, 132.92, 304.19, 400.10, 512.64, 647.13, 126.2]); Pc = np.array([13.13, 34.99, 73.82, 53.70, 80.97, 220.55, 34.60])*1e5
w = np.array([-.05, .066, .228, .2, .564, .3449, .0377]); KIJ = np.zeros((7, 7))
for i, j, v in ((0, 2, -.151), (0, 6, .037), (1, 2, -.045), (1, 6, .002), (2, 4, -.087), (2, 5, .167), (4, 6, .043), (5, 6, .276)): KIJ[i, j] = KIJ[j, i] = v
#              H2 CO CO2 DME MeOH H2O N2
NU = np.array([[-3, 0, -1, 0, 1, 1, 0],    # CO2 + 3 H2 = MeOH + H2O
               [1, -1, 1, 0, 0, -1, 0],    # CO + H2O = CO2 + H2
               [0, 0, 0, 1, -2, 1, 0],     # 2 MeOH = DME + H2O
               [-2, -1, 0, 0, 1, 0, 0]])   # CO + 2 H2 = MeOH
def fugacities(y, T, P):
    a = .45724*R**2*Tc**2/Pc*(1+(.37464+1.54226*w-.26992*w**2)*(1-np.sqrt(T/Tc)))**2; b = .0778*R*Tc/Pc
    aij = np.sqrt(np.outer(a, a))*(1-KIJ); am = y@aij@y; bm = y@b; A = am*P/(R*T)**2; B = bm*P/(R*T)
    z = np.roots([1, -(1-B), A-3*B**2-2*B, -(A*B-B**2-B**3)]); Z = max(z[abs(z.imag) < 1e-9].real); s = np.sqrt(2)
    return y*P/1e5*np.exp(b/bm*(Z-1)-np.log(Z-B)-A/(2*s*B)*(2*(aij@y)/am-b/bm)*np.log((Z+(1+s)*B)/(Z+(1-s)*B)))
def rates(f, T, law, x):
    h, co, co2, dme, me, wa = np.maximum(f[:6], 0); h = max(h, 1e-9); RT = R*T; K = lambda A, E: A*np.exp(E/RT)
    k = [np.exp(x[2*i]-x[2*i+1]*1e3/R*(1/T-1/513.15)) for i in range(len(x)//2)]
    K1 = 10**(3014.4029/T-10.385667); K2 = 10**(1143.9494/T-.9925); K3 = 10**(2076.2131/T-2.0101)      # Delgado Otalvaro 2020, Table 2
    if law == "Graaf":                                                                               # Graaf 1988, Eqs. 43-45 and 49-51
        Kco, Kco2, Kw = K(7.99e-7, 58100), K(1.02e-7, 67400), K(4.13e-11, 104500); den = (1+Kco*co+Kco2*co2)*(h**.5+Kw*wa)
        r1 = k[0]*Kco2*(co2*h**1.5-me*wa/(h**1.5*K1))/den; rwgs = -k[1]*Kco2*(co2*h-wa*co*K3)/den; r4 = k[3]*Kco*(co*h**1.5-me/(h**.5*K1*K3))/den
    else:                                                                                            # Vanden Bussche-Froment 1996, Eq. 3 and Table 2
        den = 1+3453.38*wa/h+K(.499, 17197)*h**.5+K(6.62e-11, 124119)*wa
        r1 = k[0]*co2*h*(1-wa*me/(K1*h**3*max(co2, 1e-9)))/den**3; rwgs = -k[1]*(co2-K3*wa*co/h)/den; r4 = 0.
    c = 1e5/(RT)/1e3; cm, cw, cd = me*c, wa*c, dme*c; KM, KW = K(5.397e-4, 70560), K(.08428, 42150)      # Bercic-Levec 1992, Eq. 10 and Table III
    return np.array([r1, rwgs, k[2]*KM**2*(cm**2-cw*cd/K2)/(1+2*np.sqrt(KM*cm)+KW*cw)**4, r4])
def outlet(i, law, x):
    d = rx.runs; T, P, F0 = d["T"][i], d["P"][i], d["F"][i]; mass = np.array([d["mc"][i], d["mc"][i], d["ma"][i], d["mc"][i]])
    def rhs(z, F): y = np.maximum(F, 0); y = y/y.sum(); return (rates(fugacities(y, T, P), T, law, x)*mass)@NU
    s = solve_ivp(rhs, (0, 1), F0, method="BDF", rtol=1e-8, atol=1e-10*F0.sum()); F = s.y[:, -1]; return 100*F/F.sum()
if __name__ == "__main__":
    step = 1 if "--all" in sys.argv else 6; FIT = json.loads(pathlib.Path("results/fits.json").read_text()); idx = np.arange(0, 240, step); worst = 0
    # adsorption constants of Bercic-Levec: regression of Table III, Eq. 10, NLR columns
    T3 = np.array([320, 340, 360])+273.15
    for n, v in (("K_methanol", [884.6, 551.3, 358.3]), ("K_water", [418.4, 355.4, 243.2])): b, a = np.polyfit(1/T3, np.log(v), 1); print(f"{n}: A = {np.exp(a):.4g} m3/kmol, heat of adsorption = {b*R/1e3:.2f} kJ/mol")
    for name, law in (("Graaf + Bercic", "Graaf"), ("Froment + Bercic", "Froment")):
        x = FIT[name+" | independent"]["x"]; c = m.predict(x, name, rx.runs, 1e-5)[idx]; p = np.array([outlet(i, law, x) for i in idx])[:, :6]; e = abs(c-p).max(0); worst = max(worst, e.max())
        print(f"{name}: {len(idx)} runs, largest difference (mol%) " + ", ".join(f"{s} {v:.4f}" for s, v in zip(rx.SPECIES, e)))
    print("PASSED" if worst < .01 else "FAILED", "(limit 0.01 mol%)")
