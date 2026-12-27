# Trading & market-data platform

Real-time decision-support and execution platform for intraday systematic trading on CME index futures (ES, NQ and micro contracts) and SPX options. Designed, built and run solo since 2022.

> This repository is a showcase. It describes the architecture, the engineering choices and the way the platform is operated. The source code, strategy logic and parameters stay private.

## What it does

- **Collects market data in real time** from several providers: futures and options chains from a broker API (Interactive Brokers), tick-by-tick order flow with bid/ask and aggressor side (CME), options flow and positioning data from specialised vendors.
- **Turns it into indicators a trader can act on**: options greeks, dealer gamma exposure by strike, implied volatility surfaces and term structure, volume profiles and order-flow imbalance.
- **Generates trading signals** from statistical models and machine-learning filters, and routes orders to a futures broker API, with risk controls in front of every order.
- **Publishes session reports** four times a day (Asia, Asia update, Paris open, New York open), built automatically from snapshots of the platform.

## Architecture

```
 Market data providers            Processing (Linux VPS)                 Front ends
 ─────────────────────            ──────────────────────                 ──────────
 Broker API (futures, options) ─┐                                    ┌─> Web dashboards (React)
 CME tick data (bid/ask, side) ─┼─> collectors ─> time-series store ─┼─> Trading charts (C++ studies)
 Options flow vendors ──────────┘        │                │          └─> Automated session reports
                                         ▼                ▼
                                  analytics engine   signal & risk engine ─> broker order API
                                  (greeks, GEX, IV)  (models, fail-closed rules)
```

- **Collectors**: one process per source, supervised, with freshness checks so stale data is flagged instead of silently displayed.
- **Analytics engine**: greeks and dealer exposure computed per strike and per expiry; implied volatility surfaces; volume and order-flow profiles.
- **Signal and risk engine**: model outputs pass through hard risk rules (position limits, market-session calendar, data-freshness gates). Any missing or inconsistent input blocks trading rather than guessing ("fail-closed").
- **Front ends**: web dashboards for options positioning and volatility, native C++ studies inside the charting platform, and written session reports.

## Machine learning and statistics

- **Models**: gradient-boosted trees (LightGBM, XGBoost) for market-regime detection and signal filtering; Kalman filters and rolling regressions for spread and mean-reversion modelling.
- **Robust statistics**: robust z-scores (MAD and Qn estimators), stationarity and structural-break tests (ADF, KPSS), volatility estimation with exponential weighting.
- **Hyper-parameter search**: Bayesian optimisation (Optuna, TPE sampler).
- **Validation before anything goes live**: walk-forward and out-of-sample testing, permutation tests, explicit checks against over-fitting. A model that only works in-sample is rejected.
- **Hand-coded before AI**: I wrote the first components myself, without AI assistance, including the whole machine-learning layer: feature engineering, model training and validation pipelines in Python, and native C++ code for the trading-platform studies and a custom statistics library.

## Code sample

[`code-samples/robust-stats-cpp`](code-samples/robust-stats-cpp) is the C++ statistics library used by the platform for regime and stationarity filters: Hurst exponent (R/S, DFA, generalised Hurst), Augmented Dickey-Fuller test (MacKinnon and Cheung-Lai p-values, AIC/BIC lag selection) and KPSS test. It comes with a command-line test harness and a Python script that cross-checks every result against statsmodels on Monte Carlo series.

## How it is built and run

- **Product ownership first**: every change starts with a written problem statement, acceptance criteria and a test that would fail without it.
- **From hand-written code to AI coding agents**: the platform, and in particular its machine-learning part, started as code I wrote by hand. Once the foundations were in place, I scaled delivery with AI coding agents (Claude Code). I keep the architecture decisions, review every change and require measurements, not claims, before merging.
- **Operated like a regulated system**: decision log, runbooks, monitoring of every service, mutation testing on critical calculations, and a rule that any metric shown on screen must be traceable to its source.

## Stack

Python · C++ · JavaScript / React · SQLite · Linux (Ubuntu VPS) · Docker · Git · REST, WebSocket and FIX-based broker APIs · LightGBM · XGBoost · Optuna · pandas · NumPy

## About me

Fifteen years in payments and fintech: former CEO of a regulated payment and e-money institution (La Banque Postale group), payment product launches with Visa, Mastercard, Apple and Samsung. Engineer (ENSEEIHT), ESSEC, HEC Executive MBA, Wharton certificate in blockchain and digital assets.

[LinkedIn](https://www.linkedin.com/in/aurelienlachaud)
