"""
compare_stats.py
================
Compare lib_stat_customAL (C++) vs statsmodels (Python).
Reproduit exactement les parametres de stats_server.py.

Prerequis:
    pip install statsmodels numpy nolds

Usage:
    python compare_stats.py --exe test_stat.exe
    python compare_stats.py --exe test_stat.exe --detail        # tableaux detailles
    python compare_stats.py --exe test_stat.exe --seeds 30      # plus de seeds MC
    python compare_stats.py --exe test_stat.exe --csv data.csv --col spread
"""

import argparse
import json
import math
import subprocess
import sys
import os
import warnings
import numpy as np
try:
    import fbm as _fbm_lib
    HAS_FBM = True
except ImportError:
    HAS_FBM = False

# statsmodels
try:
    from statsmodels.tsa.stattools import adfuller, kpss as sm_kpss
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("WARN: statsmodels manquant -- pip install statsmodels")

# nolds
try:
    import nolds
    HAS_NOLDS = True
except ImportError:
    HAS_NOLDS = False
    print("WARN: nolds manquant -- pip install nolds  (fallback manuel)")


# ── Generateurs de series ──────────────────────────────────────────────────────

def gen_rw(n, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal(n))

def gen_rw_drift(n, drift, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal(n) + drift)

def gen_ar1(n, rho, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = rho * x[i-1] + rng.standard_normal()
    return x

def gen_iid(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n)


def gen_fbm(n, hurst, seed):
    """fBm niveaux avec H connu."""
    if not HAS_FBM:
        return None
    np.random.seed(seed)
    return _fbm_lib.FBM(n=n, hurst=hurst, length=1).fbm()


# ── Python Hurst R/S (replica stats_server.py) ────────────────────────────────

def hurst_rs_py(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 20:
        return float("nan")
    if HAS_NOLDS:
        try:
            return float(nolds.hurst_rs(x))
        except Exception:
            pass
    scales = [k for k in [10,16,20,25,32,40,50,64,80,100,128,160,200,256]
              if 10 <= k <= n//2]
    if len(scales) < 2:
        return float("nan")
    rv = []
    for k in scales:
        blocks = [x[i*k:(i+1)*k] for i in range(n//k)]
        rs = []
        for b in blocks:
            y = np.cumsum(b - b.mean())
            R, S = y.max()-y.min(), b.std(ddof=1)
            if S > 0 and R > 0:
                rs.append(R/S)
        if rs:
            rv.append((k, np.mean(rs)))
    if len(rv) < 2:
        return float("nan")
    H, _ = np.polyfit(np.log([v[0] for v in rv]), np.log([v[1] for v in rv]), 1)
    return float(H)


# ── Python Hurst DFA (replica stats_server.py) ────────────────────────────────

def hurst_dfa_py(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 16:
        return float("nan")
    if HAS_NOLDS:
        try:
            return float(nolds.dfa(x))
        except Exception:
            pass
    y = np.cumsum(x - x.mean())
    min_s, max_s = 4, max(5, n//4)
    scales = np.unique(np.logspace(np.log10(min_s), np.log10(max_s),
                                   min(10, max_s-min_s)).astype(int)).tolist()
    F = []
    for s in scales:
        if s >= n:
            continue
        rms = []
        for i in range(0, n-s, s):
            seg = y[i:i+s]
            t   = np.arange(s)
            c   = np.polyfit(t, seg, 1)
            rms.append(float(np.sqrt(np.mean((seg-np.polyval(c,t))**2))))
        if rms:
            F.append(float(np.mean(rms)))
    if len(F) < 2:
        return float("nan")
    h, _ = np.polyfit(np.log(scales[:len(F)]), np.log(F), 1)
    return float(h)


def hurst_ghe_py(x, q=2.0):
    """GHE -- replica exacte stats_server.py, Di Matteo (2003)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 100 or np.nanstd(x) < 1e-8:
        return float("nan")
    Tmax_min, Tmax_max = 5, min(20, n // 10)
    if Tmax_max <= Tmax_min:
        return float("nan")
    H_values = []
    for Tmax in range(Tmax_min, Tmax_max + 1):
        log_tau, log_Kq = [], []
        for tt in range(1, Tmax + 1):
            idx = np.arange(tt, n, tt)
            if len(idx) < 2:
                continue
            Kq = np.mean(np.abs(x[idx] - x[idx - tt]) ** q)
            if Kq > 0 and np.isfinite(Kq):
                log_tau.append(np.log(tt))
                log_Kq.append(np.log(Kq))
        if len(log_tau) < 3:
            continue
        slope, _ = np.polyfit(log_tau, log_Kq, 1)
        H_t = slope / q
        if np.isfinite(H_t) and -0.5 < H_t < 1.5:
            H_values.append(H_t)
    if len(H_values) < 3:
        return float("nan")
    return float(np.clip(np.nanmean(H_values), 0.0, 1.0))


# ── Python ADF / KPSS (replica exacte stats_server.py) ───────────────────────

def py_stats(eps):
    n   = len(eps)
    res = {}
    if HAS_SM:
        maxlag = min(int(12*(n/100)**0.25), n//4)
        try:
            r = adfuller(eps, autolag='AIC', maxlag=maxlag, regression='c')
            res["adf_stat"]   = float(r[0])
            res["adf_pvalue"] = float(r[1])
            res["adf_lags"]   = int(r[2])
            res["adf_cv"]     = {k: float(v) for k, v in r[4].items()}
        except Exception as e:
            res["adf_stat"] = res["adf_pvalue"] = float("nan")
            res["adf_err"]  = str(e)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ks, kp, _, _ = sm_kpss(eps, regression='c', nlags='auto')
            res["kpss_stat"]   = float(ks)
            res["kpss_pvalue"] = float(kp)
        except Exception as e:
            res["kpss_stat"] = res["kpss_pvalue"] = float("nan")
            res["kpss_err"]  = str(e)
    else:
        res["adf_stat"] = res["adf_pvalue"] = float("nan")
        res["kpss_stat"] = res["kpss_pvalue"] = float("nan")

    res["hurst_rs"]  = hurst_rs_py(eps)
    res["hurst_dfa"] = hurst_dfa_py(eps)
    res["hurst_ghe"] = hurst_ghe_py(eps)
    return res


# ── Appel du binaire C++ ──────────────────────────────────────────────────────

def cpp_stats(exe, data):
    data_str = "\n".join(f"{v:.12f}" for v in data)
    try:
        proc = subprocess.run([exe], input=data_str, capture_output=True,
                              text=True, timeout=30)
        if proc.returncode != 0:
            return {"error": proc.stderr.strip()}
        return json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except Exception as e:
        return {"error": str(e)}


# ── Affichage tableau detaille ────────────────────────────────────────────────

def fmt(v, w=10, p=5):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "    N/A   "[:w]
    return f"{v:{w}.{p}f}"

def print_table(name, py, cpp):
    W = 76
    print("\n" + "="*W)
    print(f"  SERIE: {name}    n={py.get('_n','?')}")
    print("="*W)

    adf_mk = cpp.get("adf_mackinnon", {})
    adf_cl = cpp.get("adf_cheung_lai", {})
    kpss_c = cpp.get("kpss", {})
    hrs_c  = cpp.get("hurst_rs", {})
    dfa_c  = cpp.get("hurst_dfa", {})
    ghe_c  = cpp.get("hurst_ghe", {})

    print(f"\n{'':32s} {'Python':>12}  {'C++ MK':>10}  {'C++ CL':>10}")
    print("-"*W)

    # ADF pvalue
    py_adf     = py.get("adf_pvalue", float("nan"))
    cpp_adf_mk = adf_mk.get("pvalue", float("nan")) if adf_mk.get("pvalue") is not None else float("nan")
    cpp_adf_cl = adf_cl.get("pvalue", float("nan")) if adf_cl.get("pvalue") is not None else float("nan")
    d_adf = abs(py_adf - cpp_adf_mk) if all(math.isfinite(v) for v in [py_adf, cpp_adf_mk]) else float("nan")
    flag  = " ⚠" if math.isfinite(d_adf) and d_adf > 0.05 else ""
    print(f"{'ADF p-value':32s} {fmt(py_adf,12,6)}  {fmt(cpp_adf_mk,10,6)}  {fmt(cpp_adf_cl,10,6)}  Δ={fmt(d_adf,8,5)}{flag}")

    cpp_stat = adf_mk.get("stat") if adf_mk.get("stat") is not None else float("nan")
    py_stat  = py.get("adf_stat", float("nan"))
    print(f"{'ADF stat':32s} {fmt(py_stat,12,4)}  {fmt(cpp_stat,10,4)}")

    py_lags  = py.get("adf_lags", "?")
    cpp_lags = adf_mk.get("lags", "?")
    lag_flag = "  ← lags differents" if py_lags != cpp_lags else ""
    print(f"{'ADF lags (AIC)':32s} {str(py_lags):>12}  {str(cpp_lags):>10}{lag_flag}")

    cv = py.get("adf_cv", {})
    print(f"{'ADF cv 1%':32s} {fmt(cv.get('1%'),12,4)}  {fmt(adf_mk.get('cv_1pct'),10,4)}")
    print(f"{'ADF cv 5%':32s} {fmt(cv.get('5%'),12,4)}  {fmt(adf_mk.get('cv_5pct'),10,4)}")
    print(f"{'ADF cv 10%':32s} {fmt(cv.get('10%'),12,4)}  {fmt(adf_mk.get('cv_10pct'),10,4)}")

    print("-"*W)

    # KPSS
    py_kpss_s  = py.get("kpss_stat",   float("nan"))
    cpp_kpss_s = kpss_c.get("stat") if kpss_c.get("stat") is not None else float("nan")
    py_kpss_p  = py.get("kpss_pvalue", float("nan"))
    cpp_kpss_p = kpss_c.get("pvalue") if kpss_c.get("pvalue") is not None else float("nan")
    d_kpss = abs(py_kpss_s - cpp_kpss_s) if all(math.isfinite(v) for v in [py_kpss_s, cpp_kpss_s]) else float("nan")
    flag   = " ⚠" if math.isfinite(d_kpss) and d_kpss > 0.001 else ""
    print(f"{'KPSS stat':32s} {fmt(py_kpss_s,12,6)}  {fmt(cpp_kpss_s,10,6)}              Δ={fmt(d_kpss,8,6)}{flag}")
    print(f"{'KPSS p-value':32s} {fmt(py_kpss_p,12,4)}  {fmt(cpp_kpss_p,10,4)}")
    print(f"{'KPSS bandwidth':32s} {'auto(Hobijn)':>12}  {str(kpss_c.get('bw','?')):>10}")

    print("-"*W)

    # Hurst R/S
    py_hrs  = py.get("hurst_rs",  float("nan"))
    cpp_hrs = hrs_c.get("H") if hrs_c.get("H") is not None else float("nan")
    d_h = abs(py_hrs - cpp_hrs) if all(math.isfinite(v) for v in [py_hrs, cpp_hrs]) else float("nan")
    flag = " ⚠" if math.isfinite(d_h) and d_h > 0.10 else ""
    print(f"{'Hurst R/S (niveaux)':32s} {fmt(py_hrs,12,6)}  {fmt(cpp_hrs,10,6)}              Δ={fmt(d_h,8,5)}{flag}")
    print(f"{'Hurst R/S R²  (C++)':32s} {'N/A':>12}  {fmt(hrs_c.get('r2'),10,4)}")

    # Hurst DFA
    py_dfa  = py.get("hurst_dfa", float("nan"))
    cpp_dfa = dfa_c.get("H") if dfa_c.get("H") is not None else float("nan")
    d_d = abs(py_dfa - cpp_dfa) if all(math.isfinite(v) for v in [py_dfa, cpp_dfa]) else float("nan")
    flag = " ⚠" if math.isfinite(d_d) and d_d > 0.10 else ""
    print(f"{'Hurst DFA (niveaux)':32s} {fmt(py_dfa,12,6)}  {fmt(cpp_dfa,10,6)}              Δ={fmt(d_d,8,5)}{flag}")
    print(f"{'Hurst DFA R²  (C++)':32s} {'N/A':>12}  {fmt(dfa_c.get('r2'),10,4)}")

    # Hurst GHE
    py_ghe  = py.get("hurst_ghe", float("nan"))
    cpp_ghe = ghe_c.get("H") if ghe_c.get("H") is not None else float("nan")
    d_ghe = abs(py_ghe - cpp_ghe) if all(math.isfinite(v) for v in [py_ghe, cpp_ghe]) else float("nan")
    flag = " ⚠" if math.isfinite(d_ghe) and d_ghe > 0.10 else ""
    print(f"{'Hurst GHE (niveaux)':32s} {fmt(py_ghe,12,6)}  {fmt(cpp_ghe,10,6)}              Δ={fmt(d_ghe,8,5)}{flag}")

    print("="*W)


# ── Monte Carlo ───────────────────────────────────────────────────────────────

def monte_carlo(exe, label, gen_fn, n_seeds):
    d_adf_list  = []
    d_kpss_list = []
    lags_match  = 0

    print(f"  MC  {label:<35s}", end="", flush=True)
    for seed in range(n_seeds):
        data = gen_fn(seed)
        py   = py_stats(data)
        cpp  = cpp_stats(exe, data)
        if "error" in cpp:
            print("E", end="", flush=True)
            continue

        adf_mk = cpp.get("adf_mackinnon", {})
        kpss_c = cpp.get("kpss", {})

        py_adf   = py.get("adf_pvalue", float("nan"))
        cpp_adf  = adf_mk.get("pvalue", float("nan")) if adf_mk.get("pvalue") is not None else float("nan")
        py_kpss  = py.get("kpss_stat",  float("nan"))
        cpp_kpss = kpss_c.get("stat")   or float("nan")

        if math.isfinite(py_adf)  and math.isfinite(cpp_adf):
            d_adf_list.append(abs(py_adf - cpp_adf))
        if math.isfinite(py_kpss) and math.isfinite(cpp_kpss):
            d_kpss_list.append(abs(py_kpss - cpp_kpss))

        if py.get("adf_lags", -1) == adf_mk.get("lags", -2):
            lags_match += 1

        print(".", end="", flush=True)

    print()
    return {
        "adf_mean":  float(np.mean(d_adf_list))  if d_adf_list  else float("nan"),
        "adf_max":   float(np.max(d_adf_list))   if d_adf_list  else float("nan"),
        "kpss_mean": float(np.mean(d_kpss_list)) if d_kpss_list else float("nan"),
        "kpss_max":  float(np.max(d_kpss_list))  if d_kpss_list else float("nan"),
        "lags_pct":  100.0 * lags_match / n_seeds,
    }


def print_mc_summary(label, mc):
    ok_adf  = "✅" if mc["adf_max"]  < 0.05   else "⚠️ "
    ok_kpss = "✅" if mc["kpss_max"] < 0.0001 else "⚠️ "
    print(f"      {label:<35s} "
          f"ADF  Δmoy={mc['adf_mean']:.5f} Δmax={mc['adf_max']:.5f} {ok_adf}  "
          f"KPSS Δmoy={mc['kpss_mean']:.6f} Δmax={mc['kpss_max']:.6f} {ok_kpss}  "
          f"lags={mc['lags_pct']:.0f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe",    required=True, help="Chemin vers test_stat.exe")
    ap.add_argument("--seed",   type=int, default=42, help="Seed pour les tableaux detailles")
    ap.add_argument("--seeds",  type=int, default=15, help="Nb seeds Monte Carlo (defaut 15)")
    ap.add_argument("--detail", action="store_true",  help="Afficher tableaux detailles")
    ap.add_argument("--csv",    default=None, help="CSV donnees reelles")
    ap.add_argument("--col",    default=None, help="Colonne CSV")
    args = ap.parse_args()

    if not os.path.isfile(args.exe):
        print(f"ERREUR: exe introuvable: {args.exe}")
        sys.exit(1)

    S = args.seed

    # ── Tableaux detailles ──────────────────────────────────────
    detail_cases = [
        ("RW n=300",             gen_rw(300,  S)),
        ("RW n=50  (court)",     gen_rw(50,   S)),
        ("RW n=100",             gen_rw(100,  S)),
        ("RW + drift 0.1",       gen_rw_drift(300, 0.1, S)),
        ("iid N(0,1)",           gen_iid(300, S)),
        ("AR1 rho=0.50",         gen_ar1(300, 0.50, S)),
        ("AR1 rho=0.85",         gen_ar1(300, 0.85, S)),
        ("AR1 rho=0.95",         gen_ar1(300, 0.95, S)),
        ("AR1 rho=0.99",         gen_ar1(300, 0.99, S)),
        ("AR1 rho=0.85 n=50",    gen_ar1(50,  0.85, S)),
    ]
    if HAS_FBM:
        detail_cases.extend([
            ("fBm H=0.2 n=300", gen_fbm(300, 0.2, S)),
            ("fBm H=0.3 n=300", gen_fbm(300, 0.3, S)),
            ("fBm H=0.5 n=300", gen_fbm(300, 0.5, S)),
            ("fBm H=0.7 n=300", gen_fbm(300, 0.7, S)),
            ("fBm H=0.8 n=300", gen_fbm(300, 0.8, S)),
        ])

    if args.detail:
        for name, data in detail_cases:
            py = py_stats(data)
            py["_n"] = len(data)
            cpp = cpp_stats(args.exe, data)
            if "error" not in cpp:
                print_table(name, py, cpp)
            else:
                print(f"\n  ERREUR C++ [{name}]: {cpp['error']}")
    else:
        # Mode rapide: tableau compact
        W = 76
        print("\n" + "="*W)
        print(f"  TABLEAUX COMPACTS  (seed={S})  -- utilisez --detail pour le detail complet")
        print(f"  {'Cas':<28s} {'ADF_py':>8} {'ADF_cpp':>8} {'Δadf':>7}  {'KPSS_py':>8} {'KPSS_cpp':>8} {'Δkpss':>8}")
        print("-"*W)
        for name, data in detail_cases:
            py  = py_stats(data)
            cpp = cpp_stats(args.exe, data)
            if "error" in cpp:
                print(f"  {name:<28s} ERREUR C++")
                continue
            adf_mk = cpp.get("adf_mackinnon", {})
            kpss_c = cpp.get("kpss", {})
            p_adf  = py.get("adf_pvalue", float("nan"))
            c_adf  = adf_mk.get("pvalue", float("nan")) if adf_mk.get("pvalue") is not None else float("nan")
            p_kpss = py.get("kpss_stat",  float("nan"))
            c_kpss = kpss_c.get("stat")   or float("nan")
            d_adf  = abs(p_adf  - c_adf)  if all(math.isfinite(v) for v in [p_adf,  c_adf])  else float("nan")
            d_kpss = abs(p_kpss - c_kpss) if all(math.isfinite(v) for v in [p_kpss, c_kpss]) else float("nan")
            fa = " ⚠" if math.isfinite(d_adf)  and d_adf  > 0.05   else ""
            fk = " ⚠" if math.isfinite(d_kpss) and d_kpss > 0.0001 else ""
            def f6(v): return f"{v:8.5f}" if math.isfinite(v) else "     N/A"
            print(f"  {name:<28s} {f6(p_adf)} {f6(c_adf)} {f6(d_adf)}{fa}  {f6(p_kpss)} {f6(c_kpss)} {f6(d_kpss)}{fk}")
        print("="*W)

    # ── Monte Carlo ─────────────────────────────────────────────
    N = args.seeds
    W = 110
    print("\n" + "="*W)
    print(f"  MONTE CARLO — {N} seeds par cas")
    print(f"  Seuils: ADF Δmax < 0.05  |  KPSS Δmax < 0.0001 (identique bit-a-bit attendu)")
    print("="*W)

    mc_cases = [
        ("RW n=300",             lambda s: gen_rw(300,  s)),
        ("RW n=50",              lambda s: gen_rw(50,   s)),
        ("RW n=100",             lambda s: gen_rw(100,  s)),
        ("RW + drift 0.1 n=300", lambda s: gen_rw_drift(300, 0.1, s)),
        ("iid N(0,1) n=300",     lambda s: gen_iid(300, s)),
        ("AR1 rho=0.50 n=300",   lambda s: gen_ar1(300, 0.50, s)),
        ("AR1 rho=0.85 n=300",   lambda s: gen_ar1(300, 0.85, s)),
        ("AR1 rho=0.85 n=100",   lambda s: gen_ar1(100, 0.85, s)),
        ("AR1 rho=0.85 n=50",    lambda s: gen_ar1(50,  0.85, s)),
        ("AR1 rho=0.95 n=300",   lambda s: gen_ar1(300, 0.95, s)),
        ("AR1 rho=0.99 n=300",   lambda s: gen_ar1(300, 0.99, s)),
    ]

    all_ok = True
    results = []
    for label, gen_fn in mc_cases:
        mc = monte_carlo(args.exe, label, gen_fn, N)
        results.append((label, mc))
        if mc["adf_max"] >= 0.05 or mc["kpss_max"] >= 0.0001:
            all_ok = False

    print()
    for label, mc in results:
        print_mc_summary(label, mc)

    # MC Hurst GHE -- biais sur fBm H theorique
    if HAS_FBM:
        print()
        print("="*W)
        print(f"  MC HURST GHE -- biais sur fBm H theorique | {N} seeds")
        print("  Seuils: |biais| < 0.05  |  Delta Py/Cpp max < 0.001")
        print("="*W)
        for h_target in [0.2, 0.3, 0.5, 0.7, 0.8]:
            py_vals, cpp_vals, d_vals = [], [], []
            sys.stdout.write(f"  MC  fBm H={h_target:.1f} n=300              ")
            for seed in range(N):
                sys.stdout.write(".")
                sys.stdout.flush()
                x = gen_fbm(300, h_target, seed)
                if x is None:
                    continue
                py_h = hurst_ghe_py(x)
                cr = cpp_stats(args.exe, x)
                cpp_h = float(cr["hurst_ghe"]["H"]) if (cr and "hurst_ghe" in cr and cr["hurst_ghe"].get("H") is not None) else float("nan")
                if py_h == py_h:
                    py_vals.append(py_h)
                if cpp_h == cpp_h:
                    cpp_vals.append(cpp_h)
                if py_h == py_h and cpp_h == cpp_h:
                    d_vals.append(abs(py_h - cpp_h))
            print()
            pa = np.array(py_vals)
            ca = np.array(cpp_vals)
            da = np.array(d_vals)
            py_bias = float(np.mean(pa)) - h_target if len(pa) else float("nan")
            cpp_bias = float(np.mean(ca)) - h_target if len(ca) else float("nan")
            d_max = float(np.max(da)) if len(da) else float("nan")
            d_mean = float(np.mean(da)) if len(da) else float("nan")
            ok_b = abs(py_bias) < 0.05
            ok_d = d_max < 0.001
            if not ok_b or not ok_d:
                all_ok = False
            bs = "OK" if ok_b else "FAIL"
            ds = "OK" if ok_d else "FAIL"
            print(f"      fBm H={h_target:.1f}  Py_moy={np.mean(pa):.4f} biais={py_bias:+.4f} [{bs}]  "
                  f"Cpp_moy={np.mean(ca):.4f} biais={cpp_bias:+.4f}  "
                  f"Delta moy={d_mean:.6f} max={d_max:.6f} [{ds}]")
        print("="*W)

    print("="*W)
    print(f"  BILAN: {'✅ Tous les tests dans les tolerances' if all_ok else '⚠️  Certains cas depassent les tolerances'}")
    print("="*W)

    # ── CSV reel ────────────────────────────────────────────────
    if args.csv:
        try:
            import pandas as pd
            df  = pd.read_csv(args.csv)
            col = args.col or df.columns[-1]
            data_real = df[col].dropna().to_numpy(float)
            print(f"\nCSV: {len(data_real)} points, colonne '{col}'")
            py = py_stats(data_real)
            py["_n"] = len(data_real)
            cpp = cpp_stats(args.exe, data_real)
            if "error" not in cpp:
                print_table(f"Donnees reelles [{col}]", py, cpp)
            else:
                print(f"  ERREUR C++: {cpp['error']}")
        except Exception as e:
            print(f"WARN: CSV non charge: {e}")


if __name__ == "__main__":
    main()
