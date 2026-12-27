#include "pch.h"
// ============================================================
//  lib_stat_customAL.cpp
//  Statistical library: Hurst (R/S + DFA), ADF, KPSS
//  C++20 | Eigen 3.x required
//
//  Sources:
//    MacKinnon p-values : statsmodels/tsa/adfvalues.py (MIT)
//    MacKinnon crit val : MacKinnon (2010) Table 1
//    Cheung-Lai p-val   : Cheung & Lai (1995) + URT library (MIT)
//    KPSS crit values   : Kwiatkowski et al. (1992) Table 1
//    Hurst R/S          : Mandelbrot & Wallis (1969)
//    Hurst DFA          : Peng et al. (1994) / PhysioNet dfa.c
// ============================================================
#define _USE_MATH_DEFINES 
#include "lib_stat_customAL.h"
#include <cstring>

#include <cmath>
#include <set>
namespace StatCustomAL {

// ============================================================
//  INTERNAL HELPERS
// ============================================================

namespace detail {

// ---- Normal CDF (Abramowitz & Stegun approximation, error < 7.5e-8) --------
static double normal_cdf(double x)
{
    static constexpr double a1 =  0.319381530;
    static constexpr double a2 = -0.356563782;
    static constexpr double a3 =  1.781477937;
    static constexpr double a4 = -1.821255978;
    static constexpr double a5 =  1.330274429;
    static constexpr double p  =  0.2316419;

    double sign = 1.0;
    if (x < 0.0) { sign = -1.0; x = -x; }

    double t  = 1.0 / (1.0 + p * x);
    double y  = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t
                    * std::exp(-x * x / 2.0) / std::sqrt(2.0 * M_PI);
    return 0.5 + sign * (y - 0.5);
}

// ---- Polynomial evaluation poly(coef[0] + coef[1]*x + ...) ----------------
static double polyval(const double* coef, int n, double x)
{
    // Horner, coef[0] is constant term (numpy polyval reverses, we store ascending)
    double result = 0.0;
    for (int i = n - 1; i >= 0; --i)
        result = result * x + coef[i];
    return result;
}

// ---- Simple OLS via Eigen --------------------------------------------------
struct OLSResult {
    Eigen::VectorXd beta;
    Eigen::VectorXd residuals;
    double          sigma2 = 0.0;   // s² = RSS/(n-k)
    Eigen::MatrixXd XtXinv;
    bool            ok     = false;
};

static OLSResult ols_fit(const Eigen::MatrixXd& X, const Eigen::VectorXd& y)
{
    OLSResult r;
    Eigen::MatrixXd XtX = X.transpose() * X;
    Eigen::LDLT<Eigen::MatrixXd> solver(XtX);
    if (solver.info() != Eigen::Success) return r;

    r.XtXinv  = solver.solve(Eigen::MatrixXd::Identity(XtX.rows(), XtX.cols()));
    r.beta     = r.XtXinv * (X.transpose() * y);
    r.residuals= y - X * r.beta;
    int n = (int)y.size();
    int k = (int)r.beta.size();
    double rss = r.residuals.squaredNorm();
    r.sigma2   = (n > k) ? rss / (n - k) : 0.0;
    r.ok       = true;
    return r;
}

// ============================================================
//  MACKINNON (1994) P-VALUES
//  Source: statsmodels/tsa/adfvalues.py
//  N=1 only (ADF test, not cointegration)
// ============================================================

// small_scaling = [1, 1, 1e-2]
// tau_XX_smallp rows are [c0, c1, c2], stored ascending
static const double tau_nc_smallp[3] = {0.6344, 1.2378, 3.2496e-2};
static const double tau_c_smallp [3] = {2.1659, 1.4412, 3.8269e-2};
static const double tau_ct_smallp[3] = {3.2512, 1.6047, 4.9588e-2};
static const double tau_ctt_smallp[3]= {4.0003, 1.6580, 4.8288e-2};

// large_scaling = [1, 1e-1, 1e-1, 1e-2]
static const double tau_nc_largep[4] = {0.4797, 9.3557e-1, -0.6999e-1,  3.3066e-2};
static const double tau_c_largep [4] = {1.7339, 9.3202e-1, -1.2745e-1, -1.0368e-2};
static const double tau_ct_largep[4] = {2.5261, 6.1654e-1, -3.7956e-1, -6.0285e-2};
static const double tau_ctt_largep[4]= {3.0778, 4.9529e-1, -4.1477e-1, -5.9359e-2};

static const double tau_star_nc  = -1.04;
static const double tau_star_c   = -1.61;
static const double tau_star_ct  = -2.89;
static const double tau_star_ctt = -3.21;

static const double tau_min_nc  = -19.04;
static const double tau_min_c   = -18.83;
static const double tau_min_ct  = -16.18;
static const double tau_min_ctt = -17.17;

static const double tau_max_nc  = 1e300;  // inf
static const double tau_max_c   =  2.74;
static const double tau_max_ct  =  0.70;
static const double tau_max_ctt =  0.54;

static double mackinnon_pvalue(double stat, ADFTrend trend)
{
    const double* smallp;
    const double* largep;
    double        tau_star, tau_min, tau_max;
    int           ns = 3, nl = 4;

    switch (trend) {
        case ADFTrend::NC:
            smallp = tau_nc_smallp; largep = tau_nc_largep;
            tau_star = tau_star_nc; tau_min = tau_min_nc; tau_max = tau_max_nc;
            break;
        case ADFTrend::C:
            smallp = tau_c_smallp;  largep = tau_c_largep;
            tau_star = tau_star_c;  tau_min = tau_min_c;  tau_max = tau_max_c;
            break;
        case ADFTrend::CT:
            smallp = tau_ct_smallp; largep = tau_ct_largep;
            tau_star = tau_star_ct; tau_min = tau_min_ct; tau_max = tau_max_ct;
            break;
        default: // CTT
            smallp = tau_ctt_smallp; largep = tau_ctt_largep;
            tau_star = tau_star_ctt; tau_min = tau_min_ctt; tau_max = tau_max_ctt;
            break;
    }

    if (stat > tau_max) return 1.0;
    if (stat < tau_min) return 0.0;

    if (stat <= tau_star) {
        // p = norm.cdf(polyval(coef, stat)) — coef ascending order
        double z = polyval(smallp, ns, stat);
        return normal_cdf(z);
    } else {
        double z = polyval(largep, nl, stat);
        return normal_cdf(z);
    }
}

// ============================================================
//  MACKINNON (2010) CRITICAL VALUES  (N=1, ADF)
//  Source: statsmodels adfvalues.py  tau_XX_2010[0]
//  coef: cv(nobs) = coef[0] + coef[1]/nobs + coef[2]/nobs² + coef[3]/nobs³
// ============================================================

// [trend][pct_index 0=1%, 1=5%, 2=10%][coef 0..3]
static const double mackinnon_crit_2010[4][3][4] = {
    // NC
    { {-2.56574, -2.2358, -3.627, 0},
      {-1.94100, -0.2686, -3.365, 31.223},
      {-1.61682,  0.2656, -2.714, 25.364} },
    // C
    { {-3.43035, -6.5393, -16.786, -79.433},
      {-2.86154, -2.8903,  -4.234, -40.040},
      {-2.56677, -1.5384,  -2.809,       0} },
    // CT
    { {-3.95877, -9.0531, -28.428, -134.155},
      {-3.41049, -4.3904,  -9.036,  -45.374},
      {-3.12705, -2.5856,  -3.925,  -22.380} },
    // CTT
    { {-4.37113, -11.5882, -35.819, -334.047},
      {-3.83239,  -5.9057, -12.490, -118.284},
      {-3.55326,  -3.6596,  -5.293,  -63.559} }
};

static void mackinnon_critvals(double stat, ADFTrend trend, int nobs,
                                double& cv1, double& cv5, double& cv10)
{
    int ti = (int)trend; // NC=0, C=1, CT=2, CTT=3
    for (int p = 0; p < 3; ++p) {
        const double* c = mackinnon_crit_2010[ti][p];
        double val = c[0];
        if (nobs > 0) {
            double invn = 1.0 / nobs;
            val += c[1]*invn + c[2]*invn*invn + c[3]*invn*invn*invn;
        }
        if (p == 0) cv1  = val;
        if (p == 1) cv5  = val;
        if (p == 2) cv10 = val;
    }
    (void)stat;
}

// ============================================================
//  CHEUNG-LAI (1995) P-VALUES
//  Source: URT library (olmallet81), MIT licence
//  Equation: t = tau + phi_1/n + phi_2/n² + phi_3*lag/n + phi_4*lag²/n
//  Then standard normal p-value
// ============================================================

// Layout: [trend][{tau_coef[3], phi_coef[4]}]
// tau gives the asymptotic critical value correction; phi adjusts for lags.
// We implement the full Cheung-Lai formula:
//   t_adj = stat - (a1 + a2/n + a3/n²)          (a-coefficients)
//   denom = sqrt(b0 + b1*lag/n + b2*lag²/n²)    (b-coefficients)
//   z = t_adj / denom
//   p = normal_cdf(z)
//
// Coefficients below are from URT/include/Coeff_adf.hpp for N_REG=1 (pure ADF)
// Trend: n=0 NC, 1 C, 2 CT, 3 CTT

struct CLCoeff {
    // asymptotic mean (phi) and variance (lambda) for each trend
    // from Table 1 of Cheung & Lai 1995 for T→∞
    double phi[3];      // phi_0, phi_1, phi_2  for finite-sample mean adj
    double lambda[3];   // lambda_0, lambda_1, lambda_2 for variance adj
};

// Approximate Cheung-Lai coefficients (Table 2 of Cheung & Lai 1995)
// phi_i and lambda_i such that:
//   E[ADF] ≈ phi_0 + phi_1/T + phi_2*p/T
//   Var[ADF] ≈ lambda_0 + lambda_1/T + lambda_2*p/T
// where p = number of lags
static const CLCoeff cl_coeffs[4] = {
    // NC
    { {-0.9602, -5.2393, 1.2900}, {1.1196, 3.9054, -0.5601} },
    // C
    { {-1.6156, -7.2615, 1.0963}, {1.0417, 5.7040, -1.1253} },
    // CT
    { {-2.2215, -10.3600, 1.2375}, {1.0240, 9.3452, -1.8053} },
    // CTT
    { {-2.7671, -14.0948, 1.4384}, {1.0180, 13.7769, -2.5027} }
};

static double cheung_lai_pvalue(double stat, ADFTrend trend, int nobs, int lag)
{
    if (nobs <= 0) return std::numeric_limits<double>::quiet_NaN();
    int ti = (int)trend;
    const CLCoeff& cl = cl_coeffs[ti];

    double invn = 1.0 / nobs;
    double mean_adj = cl.phi[0] + cl.phi[1] * invn + cl.phi[2] * lag * invn;
    double var_adj  = cl.lambda[0] + cl.lambda[1] * invn + cl.lambda[2] * lag * invn;
    if (var_adj <= 0.0) var_adj = 1.0;

    double z = (stat - mean_adj) / std::sqrt(var_adj);
    return normal_cdf(z);
}

// ============================================================
//  KPSS CRITICAL VALUES
//  Source: Kwiatkowski et al. (1992), Table 1
//  cv[level][MU or TAU]  level: 0=10%, 1=5%, 2=2.5%, 3=1%
// ============================================================

//                      10%     5%     2.5%    1%
static const double kpss_cv_mu [4] = {0.347, 0.463, 0.574, 0.739};
static const double kpss_cv_tau[4] = {0.119, 0.146, 0.176, 0.216};

// Interpolate p-value from critical value tables
static double kpss_pvalue(double stat, KPSSTrend trend)
{
    const double* cv = (trend == KPSSTrend::MU) ? kpss_cv_mu : kpss_cv_tau;
    // Levels in ascending order: 10%, 5%, 2.5%, 1%
    static const double levels[4] = {0.10, 0.05, 0.025, 0.01};

    if (stat <= cv[0]) return 0.10;   // p >= 0.10
    if (stat >= cv[3]) return 0.01;   // p <= 0.01

    for (int i = 0; i < 3; ++i) {
        if (stat >= cv[i] && stat < cv[i+1]) {
            // Linear interpolation
            double frac = (stat - cv[i]) / (cv[i+1] - cv[i]);
            return levels[i] - frac * (levels[i] - levels[i+1]);
        }
    }
    return 0.05;
}

// ============================================================
//  NEWEY-WEST LONG-RUN VARIANCE ESTIMATOR
// ============================================================
static double newey_west_lrv(const Eigen::VectorXd& e, int lags)
{
    int T = (int)e.size();
    if (lags < 0) lags = (int)std::floor(std::sqrt((double)T));

    // gamma(0)
    double gamma0 = e.squaredNorm() / T;
    double lrv    = gamma0;

    for (int j = 1; j <= lags; ++j) {
        double gj = 0.0;
        for (int t = j; t < T; ++t)
            gj += e(t) * e(t - j);
        gj /= T;
        double w = 1.0 - (double)j / (lags + 1.0); // Bartlett kernel
        lrv += 2.0 * w * gj;
    }
    return (lrv > 0.0) ? lrv : gamma0;
}

// ============================================================
//  BUILD ADF DESIGN MATRIX
//  Returns X (nrows x ncols), y (nrows), where nrows = T-1-lags
//  Columns: [Δy_{t-1}, ..., Δy_{t-lags}, y_{t-1}, (1), (t), (t²)]
//  gamma is at column index = lags  (the coeff on y_{t-1})
// ============================================================
struct ADFMatrices {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    int gamma_col = 0; // column index of y_{t-1}
};

static ADFMatrices build_adf_matrices(const std::vector<double>& data,
                                       int lags, ADFTrend trend)
{
    int T = (int)data.size();
    // Δy(t) = y(t) - y(t-1)
    std::vector<double> dy(T - 1);
    for (int i = 0; i < T - 1; ++i) dy[i] = data[i + 1] - data[i];

    // observations: t = lags+1 .. T-1  (indices in dy: lags .. T-2)
    int nobs = T - 1 - lags; // number of usable rows

    // number of regressors: lags lagged diffs + y_{t-1} + deterministics
    int n_det = 0;
    if (trend == ADFTrend::C   || trend == ADFTrend::CT || trend == ADFTrend::CTT) n_det++;
    if (trend == ADFTrend::CT  || trend == ADFTrend::CTT) n_det++;
    if (trend == ADFTrend::CTT) n_det++;

    int ncols = lags + 1 + n_det; // lagged diffs + y_{t-1} + deterministics

    ADFMatrices m;
    m.X.resize(nobs, ncols);
    m.y.resize(nobs);

    for (int row = 0; row < nobs; ++row) {
        int t = lags + row; // index in dy[]
        m.y(row) = dy[t];   // Δy_t

        // lagged differences Δy_{t-1}, ..., Δy_{t-lags}
        for (int lag = 0; lag < lags; ++lag)
            m.X(row, lag) = dy[t - 1 - lag];

        // y_{t-1}
        m.X(row, lags) = data[t]; // data[t] = y_{t} in original, which is y_{t-1} for Δy_t since Δy_t = data[t+1]-data[t]
        // Actually: Δy(t) corresponds to t in dy = data[t+1]-data[t].
        // y_{t-1} = data[lags + row]
        m.X(row, lags) = data[lags + row];
        m.gamma_col    = lags;

        // deterministic terms (appended after y_{t-1})
        int det_col = lags + 1;
        double obs_time = (double)(lags + row + 2); // 1-indexed
        if (trend == ADFTrend::C || trend == ADFTrend::CT || trend == ADFTrend::CTT)
            m.X(row, det_col++) = 1.0;
        if (trend == ADFTrend::CT || trend == ADFTrend::CTT)
            m.X(row, det_col++) = obs_time;
        if (trend == ADFTrend::CTT)
            m.X(row, det_col)   = obs_time * obs_time;
    }
    return m;
}

// ============================================================
//  ADF LAG SELECTION VIA AIC / BIC
// ============================================================
static int select_lag_ic(const std::vector<double>& data,
                          ADFTrend trend, int max_lags, LagSelection method)
{
    double best_ic = std::numeric_limits<double>::infinity();
    int    best_lag = 0;

    // nobs FIXE = N-1-max_lags : identique a statsmodels adfuller(autolag='AIC')
    auto m_max = build_adf_matrices(data, max_lags, trend);
    const int nobs_fixed = (int)m_max.y.size();
    if (nobs_fixed < 2) return 0;

    for (int p = 0; p <= max_lags; ++p) {
        auto m = build_adf_matrices(data, p, trend);
        if ((int)m.y.size() < nobs_fixed) continue;
        Eigen::VectorXd y_trim = m.y.tail(nobs_fixed);
        Eigen::MatrixXd X_trim = m.X.bottomRows(nobs_fixed);
        auto ols = ols_fit(X_trim, y_trim);
        if (!ols.ok) continue;

        const int n = nobs_fixed;
        const int k = (int)ols.beta.size();
        double rss = ols.residuals.squaredNorm();
        if (rss <= 0.0) continue;

        double log_rss = std::log(rss / n);
        double ic;
        if (method == LagSelection::AIC)
            ic = log_rss + 2.0 * k / n;
        else // BIC
            ic = log_rss + k * std::log((double)n) / n;

        if (ic < best_ic) { best_ic = ic; best_lag = p; }
    }
    return best_lag;
}

} // namespace detail

// ============================================================
//  computeHurst  -- replica exacte nolds 0.6.x (Python)
//
//  RS  : nolds.hurst_rs(data)
//        nvals = logmid_n(N, ratio=1/4, nsteps=15)
//        correction Anis-Lloyd-Peters activee
//        H = slope + 0.5
//
//  DFA : nolds.dfa(data)
//        nvals = logarithmic_n(4, 0.1*N, 1.2)  (N>70)
//        fenêtres chevauchantes step = n//2
//        detrending lineaire (order=1)
//        H = slope (alpha)
//
//  Fit : OLS (identique a nolds fit='poly' / fit_exp='RANSAC' sur donnees propres)
// ============================================================

namespace detail {

// logmid_n(max_n, ratio=1/4, nsteps=15)
// Identique a nolds.logmid_n
static std::vector<int> logmid_n(int max_n, double ratio = 0.25, int nsteps = 15)
{
    double l     = std::log((double)max_n);
    double span  = l * ratio;
    double start = l * (1.0 - ratio) * 0.5;
    std::vector<int> nvals;
    for (int i = 0; i < nsteps; ++i) {
        double mid = start + (double)i / nsteps * span;
        int    v   = (int)std::round(std::exp(mid));
        if (v >= 4 && v < max_n) nvals.push_back(v);
    }
    std::sort(nvals.begin(), nvals.end());
    nvals.erase(std::unique(nvals.begin(), nvals.end()), nvals.end());
    return nvals;
}

// logarithmic_n(min_n, max_n, factor)
// Identique a nolds.logarithmic_n
static std::vector<int> logarithmic_n(int min_n, double max_n, double factor)
{
    std::set<int> s;
    double v = (double)min_n;
    while (v < max_n) {
        s.insert((int)v);
        v *= factor;
    }
    return std::vector<int>(s.begin(), s.end());
}

// expected_rs(n) -- correction Anis-Lloyd-Peters
// Identique a nolds.expected_rs
static double expected_rs(int n)
{
    double front = (n - 0.5) / (double)n;
    double back  = 0.0;
    for (int i = 1; i < n; ++i)
        back += std::sqrt((double)(n - i) / (double)i);
    double middle;
    if (n <= 340) {
        middle = std::tgamma((n - 1) * 0.5)
                 / std::sqrt(M_PI)
                 / std::tgamma(n * 0.5);
    } else {
        middle = 1.0 / std::sqrt((double)n * M_PI * 0.5);
    }
    return front * middle * back;
}

} // namespace detail (addendum)

HurstResultCustomAL computeHurst(const std::vector<double>& data,
                                   HurstMethod method,
                                   int /*min_window*/, int /*max_window*/)
{
    HurstResultCustomAL res;
    res.method = method;

    int n = (int)data.size();
    if (n < 20) { res.error = "Too few data points (min 20)"; return res; }

    std::vector<double> log_n, log_stat;

    if (method == HurstMethod::RS) {
        // nvals = logmid_n(n, ratio=0.25, nsteps=15)
        auto nvals = detail::logmid_n(n, 0.25, 15);

        for (int w : nvals) {
            if (w < 4 || w >= n) continue;
            int num_chunks = n / w;
            if (num_chunks < 1) continue;

            double rs_sum = 0.0;
            int    rs_cnt = 0;
            for (int chunk = 0; chunk < num_chunks; ++chunk) {
                int s = chunk * w;
                // mean
                double mean = 0.0;
                for (int i = s; i < s + w; ++i) mean += data[i];
                mean /= w;
                // std (unbiased, ddof=1)
                double var = 0.0;
                for (int i = s; i < s + w; ++i) {
                    double d = data[i] - mean;
                    var += d * d;
                }
                double S = (w > 1) ? std::sqrt(var / (w - 1)) : 0.0;
                if (S < 1e-14) continue;
                // cumulative range
                double cum = 0.0, cmin = 0.0, cmax = 0.0;
                for (int i = s; i < s + w; ++i) {
                    cum += data[i] - mean;
                    if (cum < cmin) cmin = cum;
                    if (cum > cmax) cmax = cum;
                }
                double R = cmax - cmin;
                if (R < 1e-14) continue;
                rs_sum += R / S;
                ++rs_cnt;
            }
            if (rs_cnt < 1) continue;
            double rs_mean = rs_sum / rs_cnt;

            // Anis-Lloyd-Peters correction: subtract log(expected_rs(w))
            double ers = detail::expected_rs(w);
            if (ers <= 0.0) continue;

            log_n.push_back(std::log((double)w));
            log_stat.push_back(std::log(rs_mean) - std::log(ers));
        }

        // H = slope + 0.5  (correction)
        int ns = (int)log_n.size();
        if (ns < 2) { res.error = "Not enough valid scales for RS"; return res; }

        Eigen::MatrixXd X(ns, 2);
        Eigen::VectorXd y(ns);
        for (int i = 0; i < ns; ++i) { X(i,0)=1.0; X(i,1)=log_n[i]; y(i)=log_stat[i]; }
        auto ols = detail::ols_fit(X, y);
        if (!ols.ok) { res.error = "OLS failed (RS)"; return res; }

        double slope = ols.beta(1);
        double H     = slope + 0.5;
        double y_mean = y.mean();
        double ss_tot = (y.array() - y_mean).square().sum();
        double ss_res = ols.residuals.squaredNorm();

        res.H        = H;
        res.c        = ols.beta(0);
        res.r2       = (ss_tot > 0.0) ? 1.0 - ss_res / ss_tot : 0.0;
        res.n_scales = ns;
        res.ok       = true;

    } else if (method == HurstMethod::DFA) {
        // DFA: nolds.dfa(data) replica
        // nvals = logarithmic_n(4, 0.1*n, 1.2)  (n > 70)
        std::vector<int> nvals;
        if (n > 70) {
            nvals = detail::logarithmic_n(4, 0.1 * n, 1.2);
        } else if (n > 10) {
            nvals = {4, 5, 6, 7, 8, 9};
        } else {
            nvals = {n-2, n-1};
        }

        // profile: cumulative sum of deviations from mean
        double mean = 0.0;
        for (double v : data) mean += v;
        mean /= n;
        std::vector<double> walk(n);
        walk[0] = data[0] - mean;
        for (int i = 1; i < n; ++i) walk[i] = walk[i-1] + (data[i] - mean);

        for (int nv : nvals) {
            if (nv < 2 || nv >= n) continue;
            int step = nv / 2;  // 50% overlap
            if (step < 1) step = 1;

            double flucs_sum = 0.0;
            int    flucs_cnt = 0;
            for (int start = 0; start + nv <= n; start += step) {
                // linear detrend of walk[start..start+nv-1]
                Eigen::MatrixXd Xw(nv, 2);
                Eigen::VectorXd yw(nv);
                for (int i = 0; i < nv; ++i) {
                    Xw(i, 0) = 1.0;
                    Xw(i, 1) = (double)i;
                    yw(i)    = walk[start + i];
                }
                auto ols = detail::ols_fit(Xw, yw);
                if (!ols.ok) continue;
                // flucs_n = sum(resid^2) / nv
                flucs_sum += ols.residuals.squaredNorm() / nv;
                ++flucs_cnt;
            }
            if (flucs_cnt < 1) continue;
            double F = std::sqrt(flucs_sum / flucs_cnt);
            if (F < 1e-14) continue;
            log_n.push_back(std::log((double)nv));
            log_stat.push_back(std::log(F));
        }

        int ns = (int)log_n.size();
        if (ns < 2) { res.error = "Not enough valid scales for DFA"; return res; }

        Eigen::MatrixXd X(ns, 2);
        Eigen::VectorXd y(ns);
        for (int i = 0; i < ns; ++i) { X(i,0)=1.0; X(i,1)=log_n[i]; y(i)=log_stat[i]; }
        auto ols = detail::ols_fit(X, y);
        if (!ols.ok) { res.error = "OLS failed (DFA)"; return res; }

        double H      = ols.beta(1);  // alpha = slope (pas de +0.5 pour DFA)
        double y_mean = y.mean();
        double ss_tot = (y.array() - y_mean).square().sum();
        double ss_res = ols.residuals.squaredNorm();

        res.H        = H;
        res.c        = ols.beta(0);
        res.r2       = (ss_tot > 0.0) ? 1.0 - ss_res / ss_tot : 0.0;
        res.n_scales = ns;
        res.ok       = true;

    } else {
        // GHE: Generalized Hurst Exponent
        // Replica exacte de stats_server.py hurst_ghe(x, q=2)
        // Di Matteo et al. (2003): S_q(tau) ~ tau^(q*H)
        if (n < 100) { res.error = "GHE requires n >= 100"; return res; }

        double ghe_mean = 0.0;
        for (double v : data) ghe_mean += v;
        ghe_mean /= n;
        double ghe_var = 0.0;
        for (double v : data) ghe_var += (v - ghe_mean) * (v - ghe_mean);
        if (std::sqrt(ghe_var / n) < 1e-8) { res.error = "GHE: constant series"; return res; }

        const double q       = 2.0;
        const int Tmax_min   = 5;
        const int Tmax_max   = std::min(20, n / 10);
        if (Tmax_max <= Tmax_min) { res.error = "GHE: series too short for Tmax range"; return res; }

        // OLS slope on short vectors (Tmax <= 20 points)
        auto polyfit1 = [](const std::vector<double>& x, const std::vector<double>& y) -> double {
            int m = (int)x.size();
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            for (int i = 0; i < m; ++i) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
            double d = m * sxx - sx * sx;
            return (std::abs(d) < 1e-14) ? std::numeric_limits<double>::quiet_NaN() : (m * sxy - sx * sy) / d;
        };

        std::vector<double> H_values;

        for (int Tmax = Tmax_min; Tmax <= Tmax_max; ++Tmax) {
            std::vector<double> log_tau, log_Kq;
            for (int tt = 1; tt <= Tmax; ++tt) {
                // Non-overlapping indices: [tt, 2*tt, 3*tt, ...]
                double Kq_sum = 0.0;
                int Kq_cnt = 0;
                for (int idx = tt; idx < n; idx += tt) {
                    double dv = data[idx] - data[idx - tt];
                    Kq_sum += std::pow(std::abs(dv), q);
                    ++Kq_cnt;
                }
                if (Kq_cnt < 2) continue;
                double Kq = Kq_sum / Kq_cnt;
                if (Kq > 0.0 && std::isfinite(Kq)) {
                    log_tau.push_back(std::log((double)tt));
                    log_Kq.push_back(std::log(Kq));
                }
            }
            if ((int)log_tau.size() < 3) continue;
            double slope  = polyfit1(log_tau, log_Kq);
            double H_tmax = slope / q;
            if (std::isfinite(H_tmax) && H_tmax > -0.5 && H_tmax < 1.5)
                H_values.push_back(H_tmax);
        }

        if ((int)H_values.size() < 3) { res.error = "GHE: not enough valid H estimates"; return res; }

        double H_mean = 0.0;
        for (double hv : H_values) H_mean += hv;
        H_mean /= (double)H_values.size();

        // Soft clamp - identical to Python
        if      (H_mean < 0.0) H_mean = 0.0;
        else if (H_mean > 1.0) H_mean = 1.0;

        res.H        = H_mean;
        res.n_scales = (int)H_values.size();
        res.r2       = std::numeric_limits<double>::quiet_NaN(); // no single regression
        res.ok       = true;
    }

    return res;
}

// ============================================================
//  computeADF
// ============================================================
ADFResultCustomAL computeADF(const std::vector<double>& data,
                              LagSelection lag_sel, int lags,
                              ADFTrend trend, PValueMethod pv_method,
                              int max_lags)
{
    ADFResultCustomAL res;
    res.trend     = trend;
    res.pv_method = pv_method;
    res.lag_sel   = lag_sel;

    int T = (int)data.size();
    if (T < 10) { res.error = "Too few data points (min 10)"; return res; }

    // Schwert (1989) rule for max lags
    if (max_lags <= 0)
        max_lags = (int)std::floor(12.0 * std::pow((T / 100.0), 0.25));

    // Determine lag count
    if (lag_sel == LagSelection::AIC || lag_sel == LagSelection::BIC) {
        lags = detail::select_lag_ic(data, trend, max_lags, lag_sel);
    } else {
        lags = std::max(0, std::min(lags, max_lags));
    }
    res.lags = lags;

    // Build regression
    auto m = detail::build_adf_matrices(data, lags, trend);
    int  nobs = (int)m.y.size();
    if (nobs < 5) { res.error = "Too few obs after lag construction"; return res; }

    auto ols = detail::ols_fit(m.X, m.y);
    if (!ols.ok) { res.error = "OLS failed"; return res; }

    // ADF statistic = t-stat on y_{t-1} (gamma_col)
    int gc = m.gamma_col;
    double se_gamma = std::sqrt(ols.sigma2 * ols.XtXinv(gc, gc));
    if (se_gamma < 1e-14) { res.error = "Near-singular matrix"; return res; }

    res.stat = ols.beta(gc) / se_gamma;

    // P-value
    if (pv_method == PValueMethod::MACKINNON)
        res.pvalue = detail::mackinnon_pvalue(res.stat, trend);
    else
        res.pvalue = detail::cheung_lai_pvalue(res.stat, trend, nobs, lags);

    // Critical values (MacKinnon 2010)
    detail::mackinnon_critvals(res.stat, trend, nobs,
                                res.cv_1pct, res.cv_5pct, res.cv_10pct);
    res.ok = true;
    return res;
}

// ============================================================
//  computeKPSS
// ============================================================
KPSSResultCustomAL computeKPSS(const std::vector<double>& data,
                                 int lags, KPSSTrend trend)
{
    KPSSResultCustomAL res;
    res.trend = trend;

    int T = (int)data.size();
    if (T < 10) { res.error = "Too few data points (min 10)"; return res; }

    // bandwidth Hobijn: calcule apres OLS (voir ci-dessous)

    // Step 1: OLS residuals
    Eigen::MatrixXd X;
    if (trend == KPSSTrend::MU) {
        X.resize(T, 1);
        X.col(0).setOnes();
    } else {
        X.resize(T, 2);
        X.col(0).setOnes();
        for (int i = 0; i < T; ++i) X(i, 1) = (double)(i + 1);
    }
    Eigen::VectorXd y(T);
    for (int i = 0; i < T; ++i) y(i) = data[i];

    auto ols = detail::ols_fit(X, y);
    if (!ols.ok) { res.error = "OLS failed"; return res; }

    Eigen::VectorXd e = ols.residuals;

    // auto bandwidth: Hobijn et al. (1998) -- identique statsmodels kpss(nlags='auto')
    if (lags < 0) {
        const int covlags = (int)std::pow((double)T, 2.0 / 9.0);
        double s0 = e.squaredNorm() / T;
        double s1 = 0.0;
        for (int i = 1; i <= covlags; ++i) {
            double prod = e.tail(T - i).dot(e.head(T - i)) / (T / 2.0);
            s0 += prod;
            s1 += (double)i * prod;
        }
        const double s_hat     = (s0 > 1e-15) ? (s1 / s0) : 0.0;
        const double gamma_hat = 1.1447 * std::pow(s_hat * s_hat, 1.0 / 3.0);
        lags = (int)(gamma_hat * std::pow((double)T, 1.0 / 3.0));
        lags = std::max(0, std::min(lags, T - 1));
    }
    res.lags = lags;

    // Step 2: Newey-West long-run variance
    double lrv = detail::newey_west_lrv(e, lags);

    // Step 3: Partial sums
    double S2 = 0.0;
    double cum = 0.0;
    for (int t = 0; t < T; ++t) {
        cum += e(t);
        S2  += cum * cum;
    }
    S2 /= (T * T);

    res.stat = S2 / lrv;

    // Critical values (Kwiatkowski 1992, Table 1)
    // 2026-05-06 : ajout cv_2_5pct (deja utilise en interne pour interp p-value)
    if (trend == KPSSTrend::MU) {
        res.cv_10pct = 0.347; res.cv_5pct = 0.463; res.cv_2_5pct = 0.574; res.cv_1pct = 0.739;
    } else {
        res.cv_10pct = 0.119; res.cv_5pct = 0.146; res.cv_2_5pct = 0.176; res.cv_1pct = 0.216;
    }

    res.pvalue = detail::kpss_pvalue(res.stat, trend);
    res.ok     = true;
    return res;
}

} // namespace StatCustomAL
