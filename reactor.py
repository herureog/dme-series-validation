"""Data loading and Python interface to reactor.c (compiled on first import; needs gcc or clang)."""
import ctypes, os, pathlib, shutil, subprocess, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
LIB = HERE / ("libreactor.dylib" if sys.platform == "darwin" else "libreactor.so")
if not LIB.exists() or LIB.stat().st_mtime < (HERE / "reactor.c").stat().st_mtime:
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None: sys.exit("A C compiler (gcc or clang) is needed. On Windows, use WSL.")
    tmp = LIB.with_suffix(".tmp%d" % os.getpid())
    subprocess.run([cc, "-O3", "-shared", "-fPIC", "-o", str(tmp), str(HERE / "reactor.c"), "-lm"], check=True); os.replace(tmp, LIB)
_L = ctypes.CDLL(str(LIB)); _D = ctypes.POINTER(ctypes.c_double); _p = lambda a: a.ctypes.data_as(_D)
R = 8.314462
SPECIES = ["H2", "CO", "CO2", "DME", "MeOH", "H2O", "N2"]

def keq(T):
    """Equilibrium constants (fugacity, bar): CO2 hydrogenation, dehydration, water-gas shift. Delgado Otalvaro 2020, Table 2."""
    return np.c_[10**(3014.4029/T-10.385667), 10**(1143.9494/T-0.9925), 10**(2076.2131/T-2.0101)]

def pack(T, P_bar, flow_slpm, y_in, m_cza, m_al):
    """T in K, flow at 0 C and 1.01325 bar, y_in mole fractions (n,7) in SPECIES order, masses in g."""
    n = len(T); F = flow_slpm[:, None]*1e-3/60*101325/(R*273.15)*1e6*y_in
    return dict(n=n, T=np.ascontiguousarray(T, float), P=np.full(n, 1.)*P_bar*1e5, F=np.ascontiguousarray(F),
                mc=np.full(n, 1.)*m_cza, ma=np.full(n, 1.)*m_al, K=np.ascontiguousarray(keq(T)))

def subset(d, i): return dict(n=int(len(i)), **{k: np.ascontiguousarray(d[k][i]) for k in ("T", "P", "F", "mc", "ma", "K")})
def concat(a, b): return dict(n=a["n"]+b["n"], **{k: np.concatenate([a[k], b[k]]) for k in ("T", "P", "F", "mc", "ma", "K")})

def simulate(p, d, model, tol=2e-4):
    """Outlet composition (mol%). p: 10 values, see models.full; model = (methanol rate law, dehydration rate law)."""
    y = np.empty((d["n"], 7)); p = np.asarray(p, float)
    d["failed"] = _L.sim(d["n"], model[0], model[1], 0, ctypes.c_double(tol), _p(p), _p(d["T"]), _p(d["P"]), _p(d["F"]), _p(d["mc"]), _p(d["ma"]), _p(d["K"]), _p(y))
    return y

# columns: id, T (C), flow (slpm), CZA (g), Al2O3 (g), SiC (g), bed length (m), inlet H2 CO CO2 (mol%), outlet H2 CO CO2 DME (mol%)
raw = np.loadtxt(HERE/"data"/"DelgadoOtalvaro_2020.txt")
y_in = np.zeros((240, 7)); y_in[:, :3] = raw[:, 7:10]/100; y_in[:, 6] = 1-y_in.sum(1)
runs = pack(raw[:, 1]+273.15, 50., raw[:, 2], y_in, raw[:, 3], raw[:, 4]); observed = raw[:, 10:14]; mixed = raw[:, 4] > 0
series = np.unique(np.round(raw[:, 7:10], 4), axis=0, return_inverse=True)[1].ravel()      # 40 feed series: identical recorded inlet
feed_bed = np.unique(np.c_[mixed, raw[:, 6]*1000, np.round(raw[:, 8]/4), np.round(raw[:, 9]), np.round(raw[:, 7]/6)], axis=0, return_inverse=True)[1].ravel()     # 10 groups of feed composition and catalyst bed
composition = np.unique(np.c_[np.round(raw[:, 8]/4), np.round(raw[:, 9]/2)], axis=0, return_inverse=True)[1].ravel()                       # 6 nominal feed compositions, whatever the bed
# external data, 50 bar, 220-260 C (outlet reordered to SPECIES[:6])
_e = np.loadtxt(HERE/"data"/"DelgadoOtalvaro_2022.txt"); _e = _e[(_e[:, 4] >= 220) & (_e[:, 4] <= 260) & (_e[:, 6] == 50)]
ext_raw = _e; ext_obs = _e[:, [7, 8, 10, 12, 11, 9]]
ext_runs = pack(_e[:, 4]+273.15, 50., _e[:, 5], np.tile([.423, .161, .0082, 0, 0, 0, .4078], (len(_e), 1)), 1.007, .9996)
