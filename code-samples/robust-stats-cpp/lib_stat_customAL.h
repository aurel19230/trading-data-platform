#pragma once
// ============================================================
//  lib_stat_customAL.h
//  Statistical library: Hurst (R/S + DFA), ADF, KPSS
//  C++20 | Eigen 3.x required
//  ADF p-values: MacKinnon (1994/2010) or Cheung-Lai (1995)
//  ADF lag selection: fixed | AIC | BIC
// ============================================================

#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <limits>
#include <span>

#include <Eigen3/Eigen/Dense>

namespace StatCustomAL {

// ============================================================
//  ENUMS
// ============================================================

enum class HurstMethod {
    RS,   // Rescaled Range (R/S) analysis
    DFA,  // Detrended Fluctuation Analysis
    GHE   // Generalized Hurst Exponent (Di Matteo 2003, q=2)
};

enum class ADFTrend {
    NC,   // no constant, no trend
    C,    // constant only (default)
    CT,   // constant + linear trend
    CTT   // constant + linear + quadratic trend
};

enum class KPSSTrend {
    MU,   // level stationarity (constant only)
    TAU   // trend stationarity (constant + trend)
};

enum class PValueMethod {
    MACKINNON,   // MacKinnon (1994/2010) polynomial surface
    CHEUNG_LAI   // Cheung & Lai (1995) lag-adjusted
};

enum class LagSelection {
    FIXED,  // user-supplied lag count
    AIC,    // minimize Akaike Information Criterion
    BIC     // minimize Bayesian Information Criterion
};

// ============================================================
//  RESULT STRUCTS
// ============================================================

struct HurstResultCustomAL {
    double   H        = std::numeric_limits<double>::quiet_NaN();
    double   c        = std::numeric_limits<double>::quiet_NaN(); // intercept
    double   t_stat   = std::numeric_limits<double>::quiet_NaN(); // t-stat on H
    double   std_err  = std::numeric_limits<double>::quiet_NaN(); // SE of H
    double   r2       = std::numeric_limits<double>::quiet_NaN(); // R² of log-log regression
    int      n_scales = 0;
    HurstMethod method = HurstMethod::RS;
    bool     ok       = false;
    std::string error;
};

struct ADFResultCustomAL {
    double   stat     = std::numeric_limits<double>::quiet_NaN();
    double   pvalue   = std::numeric_limits<double>::quiet_NaN();
    double   cv_1pct  = std::numeric_limits<double>::quiet_NaN();
    double   cv_5pct  = std::numeric_limits<double>::quiet_NaN();
    double   cv_10pct = std::numeric_limits<double>::quiet_NaN();
    int      lags     = 0;
    ADFTrend     trend       = ADFTrend::C;
    PValueMethod pv_method   = PValueMethod::MACKINNON;
    LagSelection lag_sel     = LagSelection::FIXED;
    bool     ok       = false;
    std::string error;
};

struct KPSSResultCustomAL {
    double   stat      = std::numeric_limits<double>::quiet_NaN();
    double   pvalue    = std::numeric_limits<double>::quiet_NaN();
    double   cv_1pct   = std::numeric_limits<double>::quiet_NaN();
    double   cv_2_5pct = std::numeric_limits<double>::quiet_NaN();  // ajout 2026-05-06 (utilise en interne pour interp p-value)
    double   cv_5pct   = std::numeric_limits<double>::quiet_NaN();
    double   cv_10pct  = std::numeric_limits<double>::quiet_NaN();
    int      lags      = 0;
    KPSSTrend trend    = KPSSTrend::MU;
    bool     ok        = false;
    std::string error;
};

// ============================================================
//  PUBLIC API
// ============================================================

/// Hurst exponent via R/S, DFA, or GHE
/// @param data  input time series (price levels recommended for RS, can use diffs for DFA)
/// @param method  HurstMethod::RS | HurstMethod::DFA | HurstMethod::GHE
/// @param min_window  minimum sub-period size (default: 8)
/// @param max_window  maximum sub-period size (default: n/2, 0 = auto)
HurstResultCustomAL computeHurst(
    const std::vector<double>& data,
    HurstMethod method       = HurstMethod::RS,
    int         min_window   = 8,
    int         max_window   = 0
);

/// ADF test (Augmented Dickey-Fuller)
/// @param data       input series (residuals / spread)
/// @param lag_sel    FIXED | AIC | BIC
/// @param lags       used only when lag_sel == FIXED  (default 0)
/// @param trend      NC | C | CT | CTT
/// @param pv_method  MACKINNON | CHEUNG_LAI
/// @param max_lags   upper bound for AIC/BIC search (0 = Schwert rule)
ADFResultCustomAL computeADF(
    const std::vector<double>& data,
    LagSelection lag_sel     = LagSelection::FIXED,
    int          lags        = 0,
    ADFTrend     trend       = ADFTrend::C,
    PValueMethod pv_method   = PValueMethod::MACKINNON,
    int          max_lags    = 0
);

/// KPSS test (Kwiatkowski-Phillips-Schmidt-Shin)
/// @param data   input series
/// @param lags   bandwidth for Newey-West LRV estimator (-1 = auto sqrt rule)
/// @param trend  MU (level) | TAU (trend)
KPSSResultCustomAL computeKPSS(
    const std::vector<double>& data,
    int       lags  = -1,
    KPSSTrend trend = KPSSTrend::MU
);

} // namespace StatCustomAL
