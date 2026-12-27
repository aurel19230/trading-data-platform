# robust-stats-cpp

C++20 statistics library used by the trading platform to qualify time series before a model is allowed to trade them (mean-reversion, trend, stationarity).

## What it computes

| Function | Method |
|---|---|
| `computeHurst` | Hurst exponent by Rescaled Range (R/S), Detrended Fluctuation Analysis (DFA) or Generalised Hurst Exponent (Di Matteo, 2003) |
| `computeADF` | Augmented Dickey-Fuller test, four trend specifications, MacKinnon (1994/2010) or Cheung-Lai (1995) p-values, fixed / AIC / BIC lag selection |
| `computeKPSS` | KPSS test, level or trend stationarity, Newey-West long-run variance |

Every function returns a result struct with the statistic, p-value, critical values and an `ok` / `error` field instead of throwing on bad input.

## Files

- `lib_stat_customAL.h`, `lib_stat_customAL.cpp`: the library (namespace `StatCustomAL`, depends on Eigen 3).
- `test_stat_main.cpp`: command-line harness; reads a series on stdin, prints all statistics as JSON.
- `compare_stats.py`: validation script; generates random walks, AR(1) processes and fractional Brownian motions, and checks the C++ results against statsmodels and nolds over Monte Carlo seeds, with explicit tolerances.

## Build

Built on Windows with Visual Studio 2022 and Eigen from vcpkg (the header includes `<Eigen3/Eigen/Dense>`, the vcpkg layout):

```bat
cl /std:c++20 /O2 /EHsc /I"C:\vcpkg\installed\x64-windows\include" test_stat_main.cpp lib_stat_customAL.cpp /Fe:test_stat.exe
```

## Validate

```bash
pip install numpy statsmodels nolds fbm
python compare_stats.py --exe test_stat.exe --detail
```

Comments in the source are partly in French.
