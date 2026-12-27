// ============================================================
//  test_stat_main.cpp
//  Lit une serie de doubles depuis stdin (un par ligne),
//  calcule ADF/KPSS/Hurst via lib_stat_customAL, sort JSON.
//
//  Compile (Developer PowerShell VS 2022):
//    cl /std:c++20 /O2 /EHsc
//       /I"C:\vcpkg\installed\x64-windows\include"
//       test_stat_main.cpp lib_stat_customAL.cpp
//       /Fe:test_stat.exe
// ============================================================

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdio>
#include "lib_stat_customAL.h"

using namespace StatCustomAL;

static std::string jd(double v) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    std::snprintf(b, sizeof(b), "%.8g", v);
    return b;
}

int main()
{
    std::vector<double> data;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        try { data.push_back(std::stod(line)); } catch (...) {}
    }

    const int n = (int)data.size();
    if (n < 20) {
        std::printf("{\"error\":\"not enough data\",\"n\":%d}\n", n);
        return 1;
    }

    // ADF MacKinnon -- AIC, constant (= Python: autolag='AIC', regression='c')
    auto mk = computeADF(data, LagSelection::AIC, 0, ADFTrend::C, PValueMethod::MACKINNON, 0);

    // ADF Cheung-Lai -- meme stat, memes lags
    auto cl = computeADF(data, LagSelection::FIXED, mk.lags, ADFTrend::C, PValueMethod::CHEUNG_LAI, 0);

    // KPSS MU -- bandwidth auto (= Python: regression='c', nlags='auto')
    auto kp = computeKPSS(data, -1, KPSSTrend::MU);

    // Hurst R/S sur niveaux (= h_pts Python method=1)
    auto hrs = computeHurst(data, HurstMethod::RS,  8, 0);

    // Hurst DFA sur niveaux (= h_pts Python method=0)
    auto dfa = computeHurst(data, HurstMethod::DFA, 8, 0);

    // Hurst GHE (= h_pts Python method=2, defaut stats_server)
    auto ghe = computeHurst(data, HurstMethod::GHE, 0, 0);

    std::printf("{\n");
    std::printf("  \"n\": %d,\n", n);

    std::printf("  \"adf_mackinnon\": {\n");
    std::printf("    \"stat\":     %s,\n",  jd(mk.stat).c_str());
    std::printf("    \"pvalue\":   %s,\n",  jd(mk.pvalue).c_str());
    std::printf("    \"cv_1pct\":  %s,\n",  jd(mk.cv_1pct).c_str());
    std::printf("    \"cv_5pct\":  %s,\n",  jd(mk.cv_5pct).c_str());
    std::printf("    \"cv_10pct\": %s,\n",  jd(mk.cv_10pct).c_str());
    std::printf("    \"lags\":     %d,\n",  mk.lags);
    std::printf("    \"ok\":       %s\n",   mk.ok ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"adf_cheung_lai\": {\n");
    std::printf("    \"stat\":     %s,\n",  jd(cl.stat).c_str());
    std::printf("    \"pvalue\":   %s,\n",  jd(cl.pvalue).c_str());
    std::printf("    \"lags\":     %d,\n",  cl.lags);
    std::printf("    \"ok\":       %s\n",   cl.ok ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"kpss\": {\n");
    std::printf("    \"stat\":     %s,\n",  jd(kp.stat).c_str());
    std::printf("    \"pvalue\":   %s,\n",  jd(kp.pvalue).c_str());
    std::printf("    \"cv_1pct\":  %s,\n",  jd(kp.cv_1pct).c_str());
    std::printf("    \"cv_5pct\":  %s,\n",  jd(kp.cv_5pct).c_str());
    std::printf("    \"cv_10pct\": %s,\n",  jd(kp.cv_10pct).c_str());
    std::printf("    \"bw\":       %d,\n",  kp.lags);
    std::printf("    \"ok\":       %s\n",   kp.ok ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"hurst_rs\": {\n");
    std::printf("    \"H\":        %s,\n",  jd(hrs.H).c_str());
    std::printf("    \"r2\":       %s,\n",  jd(hrs.r2).c_str());
    std::printf("    \"n_scales\": %d,\n",  hrs.n_scales);
    std::printf("    \"ok\":       %s\n",   hrs.ok ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"hurst_dfa\": {\n");
    std::printf("    \"H\":        %s,\n",  jd(dfa.H).c_str());
    std::printf("    \"r2\":       %s,\n",  jd(dfa.r2).c_str());
    std::printf("    \"n_scales\": %d,\n",  dfa.n_scales);
    std::printf("    \"ok\":       %s\n",   dfa.ok ? "true" : "false");
    std::printf("  },\n");

    std::printf("  \"hurst_ghe\": {\n");
    std::printf("    \"H\":        %s,\n",  jd(ghe.H).c_str());
    std::printf("    \"n_scales\": %d,\n",  ghe.n_scales);
    std::printf("    \"ok\":       %s\n",   ghe.ok ? "true" : "false");
    std::printf("  }\n");
    std::printf("}\n");

    return 0;
}
