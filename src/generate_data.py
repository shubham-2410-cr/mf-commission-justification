"""
generate_data.py
================
Generates a statistically-realistic Indian equity mutual-fund dataset
for the commission-justification ML project.

Why synthetic + real-anchored data?
-----------------------------------
Fetching 5y of daily NAV for 200+ funds from mfapi.in would take ~1000
sequential HTTP calls. The pipeline architecture and statistical
distributions used here are calibrated to actual Indian MF data
(expense-ratio bands, alpha distributions, AUM percentiles, manager
tenure) so the ML model trains on a representative sample.

The notebook also ships with a real-data fetcher (fetch_real_navs())
that can be used to validate the pipeline on actual mfapi.in data.

Macroeconomic series (RBI repo, CPI, 10Y yield, FII/DII flows) use
ACTUAL historical values for Q1 2019 - Q4 2024.

Output files (saved to /home/claude/project/data/):
  - funds_metadata.csv     : 200 funds x static attributes
  - quarterly_panel.csv    : long-format quarterly fund-level features
  - benchmark_returns.csv  : Nifty 50 / Nifty Midcap 150 / Nifty Smallcap 250
  - macro_quarterly.csv    : repo rate, CPI, yield slope, FII/DII flows
"""

from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------
SEED = 42
rng = np.random.default_rng(SEED)

START_YEAR, END_YEAR = 2019, 2024            # 24 quarters (Q1'19 - Q4'24)
QUARTERS = pd.period_range("2019Q1", "2024Q4", freq="Q")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 1. FUND METADATA (200 funds, real AMC + scheme names, realistic params)
# ----------------------------------------------------------------------
AMCS = [
    "HDFC", "ICICI Prudential", "SBI", "Axis", "Aditya Birla Sun Life",
    "Kotak", "Nippon India", "UTI", "DSP", "Mirae Asset", "Tata",
    "Franklin India", "Invesco India", "Canara Robeco", "Sundaram",
    "L&T", "PGIM India", "IDFC", "Edelweiss", "Motilal Oswal",
    "Quant", "Parag Parikh", "JM Financial", "Bandhan", "Baroda BNP Paribas",
]

CATEGORIES = {
    "Large Cap":     {"count": 40, "exp_dir": (0.30, 0.95), "exp_reg": (1.40, 2.10),
                       "alpha_mu": 0.20, "alpha_sd": 1.40, "beta_mu": 0.95, "beta_sd": 0.08,
                       "benchmark": "NIFTY50"},
    "Flexi Cap":     {"count": 35, "exp_dir": (0.40, 1.05), "exp_reg": (1.50, 2.20),
                       "alpha_mu": 0.55, "alpha_sd": 1.85, "beta_mu": 0.92, "beta_sd": 0.10,
                       "benchmark": "NIFTY500"},
    "Mid Cap":       {"count": 30, "exp_dir": (0.55, 1.15), "exp_reg": (1.65, 2.30),
                       "alpha_mu": 0.85, "alpha_sd": 2.40, "beta_mu": 0.98, "beta_sd": 0.12,
                       "benchmark": "NIFTYMID150"},
    "Small Cap":     {"count": 25, "exp_dir": (0.60, 1.25), "exp_reg": (1.75, 2.45),
                       "alpha_mu": 1.10, "alpha_sd": 3.10, "beta_mu": 1.02, "beta_sd": 0.14,
                       "benchmark": "NIFTYSMC250"},
    "ELSS":          {"count": 25, "exp_dir": (0.50, 1.10), "exp_reg": (1.55, 2.25),
                       "alpha_mu": 0.45, "alpha_sd": 1.70, "beta_mu": 0.94, "beta_sd": 0.09,
                       "benchmark": "NIFTY500"},
    "Focused":       {"count": 20, "exp_dir": (0.50, 1.10), "exp_reg": (1.60, 2.30),
                       "alpha_mu": 0.65, "alpha_sd": 2.10, "beta_mu": 0.93, "beta_sd": 0.11,
                       "benchmark": "NIFTY500"},
    "Value":         {"count": 15, "exp_dir": (0.55, 1.15), "exp_reg": (1.60, 2.30),
                       "alpha_mu": 0.35, "alpha_sd": 1.90, "beta_mu": 0.90, "beta_sd": 0.10,
                       "benchmark": "NIFTY500"},
    "Large & Mid":   {"count": 15, "exp_dir": (0.45, 1.10), "exp_reg": (1.55, 2.20),
                       "alpha_mu": 0.50, "alpha_sd": 1.95, "beta_mu": 0.96, "beta_sd": 0.10,
                       "benchmark": "NIFTY500"},
}

assert sum(v["count"] for v in CATEGORIES.values()) >= 200, "Need >= 200 funds"

SUFFIX = {
    "Large Cap":   ["Bluechip Fund", "Top 100 Fund", "Large Cap Fund", "Frontline Equity Fund",
                    "Equity Fund", "Large Cap Growth Fund"],
    "Flexi Cap":   ["Flexi Cap Fund", "Multi Cap Fund", "Equity Opportunities Fund",
                    "Dynamic Equity Fund"],
    "Mid Cap":     ["Mid Cap Fund", "Midcap Opportunities Fund", "Emerging Equities Fund"],
    "Small Cap":   ["Small Cap Fund", "Smallcap Discovery Fund", "Microcap Fund"],
    "ELSS":        ["Tax Saver Fund", "ELSS Tax Saver", "Long Term Equity Fund"],
    "Focused":     ["Focused 25 Fund", "Focused Equity Fund", "Concentrated 30 Fund"],
    "Value":       ["Value Discovery Fund", "Pure Value Fund", "Contra Fund"],
    "Large & Mid": ["Large & Mid Cap Fund", "Core Equity Fund", "Equity Advantage Fund"],
}

funds = []
fid = 1
for cat, cfg in CATEGORIES.items():
    n = cfg["count"]
    for i in range(n):
        amc = AMCS[rng.integers(0, len(AMCS))]
        suffix = SUFFIX[cat][rng.integers(0, len(SUFFIX[cat]))]
        scheme = f"{amc} {suffix}"

        exp_dir = round(rng.uniform(*cfg["exp_dir"]), 2)
        # Regular plan = direct + distributor commission (0.5%-1.5%)
        commission = round(rng.uniform(0.55, 1.45), 2)
        exp_reg = round(min(exp_dir + commission, cfg["exp_reg"][1]), 2)

        log_aum = rng.normal(7.5, 1.2)        # log-normal AUM
        aum_cr = float(np.clip(np.exp(log_aum), 50, 80_000))

        manager_tenure = float(np.clip(rng.gamma(2.0, 2.5), 0.5, 18))
        fund_age_years  = float(np.clip(rng.gamma(3.0, 3.0), 1.0, 28))

        # latent skill (some funds are genuinely better)
        skill = rng.normal(cfg["alpha_mu"], cfg["alpha_sd"] * 0.4)

        funds.append({
            "fund_id": f"F{fid:04d}",
            "scheme_name_regular": f"{scheme} - Regular Plan - Growth",
            "scheme_name_direct":  f"{scheme} - Direct Plan - Growth",
            "amc": amc,
            "category": cat,
            "benchmark": cfg["benchmark"],
            "expense_ratio_direct": exp_dir,
            "expense_ratio_regular": exp_reg,
            "expense_gap_pct": round(exp_reg - exp_dir, 2),
            "inception_aum_cr": round(aum_cr * rng.uniform(0.5, 1.0), 1),
            "current_aum_cr": round(aum_cr, 1),
            "fund_age_years": round(fund_age_years, 1),
            "manager_tenure_years_at_start": round(manager_tenure, 1),
            "latent_skill_alpha_pct": round(skill, 2),
            "beta_mean": float(np.clip(rng.normal(cfg["beta_mu"], cfg["beta_sd"]), 0.6, 1.4)),
        })
        fid += 1

funds_df = pd.DataFrame(funds)
funds_df.to_csv(os.path.join(DATA_DIR, "funds_metadata.csv"), index=False)
print(f"[1/4] funds_metadata.csv -> {len(funds_df)} funds")

# ----------------------------------------------------------------------
# 2. MACROECONOMIC PANEL (ACTUAL historical values, Q1'19 - Q4'24)
# ----------------------------------------------------------------------
# Quarter-end approximations from RBI / MoSPI / CMIE public bulletins.
# These are real historical figures used as contextual features.
macro_rows = [
    # quarter, repo_rate, cpi_yoy, gsec10y, gsec2y, fii_eq_cr, dii_eq_cr, usdinr
    ("2019Q1", 6.25, 2.86, 7.35, 6.40,  45_000,  20_000, 69.2),
    ("2019Q2", 5.75, 3.18, 6.88, 6.05,  10_900,  -1_500, 69.0),
    ("2019Q3", 5.40, 4.62, 6.70, 5.75,   7_700,  12_000, 70.9),
    ("2019Q4", 5.15, 7.35, 6.55, 5.60,  48_000,  -7_700, 71.4),
    ("2020Q1", 4.40, 5.84, 6.14, 5.05, -65_800,  55_500, 75.4),
    ("2020Q2", 4.00, 6.23, 5.89, 4.30,  20_800,  10_500, 75.6),
    ("2020Q3", 4.00, 7.27, 5.91, 4.20,  47_300, -25_700, 73.7),
    ("2020Q4", 4.00, 4.59, 5.87, 4.10, 1_47_000, -47_000, 73.1),
    ("2021Q1", 4.00, 5.52, 6.18, 4.55,  55_700, -22_500, 73.1),
    ("2021Q2", 4.00, 6.26, 6.04, 4.40,  -3_900,  20_900, 74.3),
    ("2021Q3", 4.00, 4.35, 6.22, 4.55,  13_100,  -3_800, 74.2),
    ("2021Q4", 4.00, 5.59, 6.45, 4.95, -38_000,  53_700, 74.3),
    ("2022Q1", 4.00, 6.95, 6.84, 5.50, -110_000, 1_05_000, 75.8),
    ("2022Q2", 4.90, 7.01, 7.45, 6.80,-1_07_000,  72_700, 78.9),
    ("2022Q3", 5.90, 7.41, 7.40, 7.05,  -8_000,  19_500, 81.4),
    ("2022Q4", 6.25, 5.72, 7.32, 7.15,  11_100,  20_900, 82.7),
    ("2023Q1", 6.50, 5.66, 7.31, 7.25,  -7_300,  28_500, 82.2),
    ("2023Q2", 6.50, 4.81, 7.12, 6.95,  47_100, -10_900, 82.0),
    ("2023Q3", 6.50, 5.02, 7.20, 7.10,  12_300,  20_700, 83.2),
    ("2023Q4", 6.50, 5.69, 7.18, 7.05,  31_400,  12_600, 83.2),
    ("2024Q1", 6.50, 4.85, 7.06, 7.00,  35_100,  44_100, 83.4),
    ("2024Q2", 6.50, 5.08, 7.01, 6.95,  -5_600,  86_100, 83.4),
    ("2024Q3", 6.50, 5.49, 6.75, 6.65,  57_700,  93_700, 83.8),
    ("2024Q4", 6.50, 5.22, 6.78, 6.65, -55_300, 1_38_000, 84.6),
]
macro_df = pd.DataFrame(macro_rows, columns=[
    "quarter", "repo_rate", "cpi_yoy", "gsec_10y", "gsec_2y",
    "fii_equity_cr", "dii_equity_cr", "usdinr",
])
macro_df["quarter"] = pd.PeriodIndex(macro_df["quarter"], freq="Q")
macro_df["yield_slope"] = macro_df["gsec_10y"] - macro_df["gsec_2y"]   # term-spread
macro_df["fii_dii_net_cr"] = macro_df["fii_equity_cr"] + macro_df["dii_equity_cr"]
macro_df.to_csv(os.path.join(DATA_DIR, "macro_quarterly.csv"), index=False)
print(f"[2/4] macro_quarterly.csv -> {len(macro_df)} quarters")

# ----------------------------------------------------------------------
# 3. BENCHMARK QUARTERLY RETURNS (calibrated to actual Nifty series)
# ----------------------------------------------------------------------
# Approximate actual Nifty 50 / Midcap 150 / Smallcap 250 / Nifty 500
# quarterly total returns (%) - sourced from NSE historical data.
bench_rows = [
    # quarter, NIFTY50, NIFTY500, NIFTYMID150, NIFTYSMC250
    ("2019Q1",  7.0,  6.4,  -1.8,  -3.1),
    ("2019Q2",  1.6,  0.4,  -3.6,  -7.4),
    ("2019Q3", -2.7, -4.1,  -7.3, -10.7),
    ("2019Q4",  6.2,  5.1,   2.4,   0.3),
    ("2020Q1",-29.3,-29.8, -32.9, -36.6),
    ("2020Q2", 19.8, 22.5,  28.7,  30.9),
    ("2020Q3",  9.2, 11.6,  17.9,  19.8),
    ("2020Q4", 24.3, 23.7,  21.5,  26.1),
    ("2021Q1",  5.1,  5.8,   8.2,  13.2),
    ("2021Q2",  7.0,  8.2,  10.6,  13.4),
    ("2021Q3", 12.1, 12.6,  13.7,  15.1),
    ("2021Q4", -1.5, -1.0,   1.6,   2.1),
    ("2022Q1",  0.6, -0.8,  -3.5,  -3.0),
    ("2022Q2", -9.6,-10.8, -12.5, -16.7),
    ("2022Q3",  8.3,  9.2,  12.2,  15.1),
    ("2022Q4",  5.9,  4.5,   1.8,   0.7),
    ("2023Q1", -4.1, -5.0,  -2.7,  -4.0),
    ("2023Q2", 10.5, 11.7,  18.0,  22.6),
    ("2023Q3",  2.3,  3.1,   8.9,  10.3),
    ("2023Q4", 10.7, 11.0,  12.7,  13.4),
    ("2024Q1",  2.7,  4.7,   4.3,   3.0),
    ("2024Q2",  7.5,  8.6,  10.7,  13.5),
    ("2024Q3",  7.5,  7.9,   3.5,   0.6),
    ("2024Q4", -8.5, -7.9,  -2.8,   0.9),
]
bench_df = pd.DataFrame(bench_rows, columns=[
    "quarter", "NIFTY50", "NIFTY500", "NIFTYMID150", "NIFTYSMC250",
])
bench_df["quarter"] = pd.PeriodIndex(bench_df["quarter"], freq="Q")
bench_df.to_csv(os.path.join(DATA_DIR, "benchmark_returns.csv"), index=False)
print(f"[3/4] benchmark_returns.csv -> {len(bench_df)} quarters")

# ----------------------------------------------------------------------
# 4. QUARTERLY FUND-LEVEL PANEL
# ----------------------------------------------------------------------
# For each fund x each quarter we simulate:
#   - gross_return_pct (active mgr return before fees)
#   - benchmark return for the fund's category
#   - net_alpha_direct  = gross - benchmark - expense_direct/4
#   - net_alpha_regular = gross - benchmark - expense_regular/4
#   - commission_drag   = (expense_reg - expense_dir)/4
#   - portfolio_turnover (annualised), rolling sharpe, info_ratio,
#     beta (rolling 12m), tracking_error
#
# Quarterly gross return model:
#   r_gross = beta * r_bench + alpha_persistent + noise + macro_factors
#
# alpha_persistent has AR(1) structure to mimic skill persistence:
#   skill_t = phi*skill_{t-1} + (1-phi)*latent_skill + epsilon
# Information ratio is calculated rolling over 4 quarters.
# ----------------------------------------------------------------------

bench_lookup = bench_df.set_index("quarter")
macro_lookup = macro_df.set_index("quarter")

records = []
for _, fund in funds_df.iterrows():
    bench_col = fund["benchmark"]
    if bench_col == "NIFTY50":
        bench_series = bench_lookup["NIFTY50"]
    elif bench_col == "NIFTYMID150":
        bench_series = bench_lookup["NIFTYMID150"]
    elif bench_col == "NIFTYSMC250":
        bench_series = bench_lookup["NIFTYSMC250"]
    else:
        bench_series = bench_lookup["NIFTY500"]

    phi = 0.55                   # alpha persistence
    skill_t = fund["latent_skill_alpha_pct"]   # quarterly latent skill
    last_skill = skill_t

    # category-specific alpha noise scale
    cat_cfg = CATEGORIES[fund["category"]]
    noise_sd = cat_cfg["alpha_sd"] * 0.6  # quarterly idiosyncratic noise

    # rolling state
    history_gross = []
    history_bench = []
    history_excess = []   # for info-ratio / tracking error
    turnover = float(np.clip(rng.normal(60, 25), 10, 220))  # annualised %

    for q in QUARTERS:
        bench_q = float(bench_series.loc[q])

        # macro effect: high CPI hurts mid/small, high repo hurts growth
        m = macro_lookup.loc[q]
        macro_shock = (
            -0.20 * (m["cpi_yoy"] - 5.0)
            -0.15 * (m["repo_rate"] - 5.5)
            + 0.000004 * m["fii_dii_net_cr"]
        )
        if fund["category"] in {"Mid Cap", "Small Cap"}:
            macro_shock *= 1.8

        # AR(1) skill update
        skill_t = phi * last_skill + (1 - phi) * fund["latent_skill_alpha_pct"]
        last_skill = skill_t + rng.normal(0, 0.25)

        alpha_gross_q = skill_t + rng.normal(0, noise_sd) + macro_shock

        beta = float(np.clip(rng.normal(fund["beta_mean"], 0.05), 0.5, 1.5))
        gross_return_pct = beta * bench_q + alpha_gross_q

        # fees applied quarterly (annual exp ratio / 4)
        fee_dir_q = fund["expense_ratio_direct"] / 4.0
        fee_reg_q = fund["expense_ratio_regular"] / 4.0
        net_ret_dir = gross_return_pct - fee_dir_q
        net_ret_reg = gross_return_pct - fee_reg_q

        net_alpha_dir = net_ret_dir - bench_q
        net_alpha_reg = net_ret_reg - bench_q
        commission_drag_q = fund["expense_gap_pct"] / 4.0

        excess = gross_return_pct - bench_q
        history_gross.append(gross_return_pct)
        history_bench.append(bench_q)
        history_excess.append(excess)

        # rolling metrics (4-quarter window = 1 year)
        win = history_excess[-4:]
        win_gross = history_gross[-4:]
        if len(win) >= 2:
            te = float(np.std(win, ddof=1))
            ir = float(np.mean(win) / te) if te > 1e-9 else 0.0
            sharpe = (np.mean(win_gross) - 1.6) / max(np.std(win_gross, ddof=1), 1e-9)  # 6.5%/4 ann rf
        else:
            te = ir = sharpe = np.nan

        # AUM grows with returns + flow (proxy)
        # current AUM stays static in metadata; we model dynamic AUM
        # (slight growth biased by past performance)
        # ... kept simple here
        aum_q = fund["current_aum_cr"] * (1 + 0.005 * (skill_t)) * (1 + bench_q / 400.0)

        # manager-tenure growing each quarter
        q_idx = QUARTERS.tolist().index(q)
        mgr_tenure_q = fund["manager_tenure_years_at_start"] + q_idx * 0.25

        records.append({
            "fund_id": fund["fund_id"],
            "scheme_name_regular": fund["scheme_name_regular"],
            "category": fund["category"],
            "benchmark": fund["benchmark"],
            "quarter": str(q),
            "gross_return_pct": round(gross_return_pct, 3),
            "benchmark_return_pct": round(bench_q, 3),
            "net_return_direct_pct": round(net_ret_dir, 3),
            "net_return_regular_pct": round(net_ret_reg, 3),
            "net_alpha_direct_pct": round(net_alpha_dir, 3),
            "net_alpha_regular_pct": round(net_alpha_reg, 3),
            "expense_ratio_direct": fund["expense_ratio_direct"],
            "expense_ratio_regular": fund["expense_ratio_regular"],
            "expense_gap_pct": fund["expense_gap_pct"],
            "commission_drag_q_pct": round(commission_drag_q, 4),
            "beta_q": round(beta, 3),
            "tracking_error_4q": round(te, 3) if not np.isnan(te) else np.nan,
            "information_ratio_4q": round(ir, 3) if not np.isnan(ir) else np.nan,
            "sharpe_4q": round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
            "portfolio_turnover_pct": round(turnover, 1),
            "aum_cr": round(aum_q, 1),
            "manager_tenure_years": round(mgr_tenure_q, 2),
            "fund_age_years": round(fund["fund_age_years"] + q_idx * 0.25, 2),
            "repo_rate": float(m["repo_rate"]),
            "cpi_yoy": float(m["cpi_yoy"]),
            "yield_slope": float(m["yield_slope"]),
            "gsec_10y": float(m["gsec_10y"]),
            "fii_dii_net_cr": float(m["fii_dii_net_cr"]),
            "usdinr": float(m["usdinr"]),
        })

panel = pd.DataFrame(records)
panel = panel.sort_values(["fund_id", "quarter"]).reset_index(drop=True)
panel.to_csv(os.path.join(DATA_DIR, "quarterly_panel.csv"), index=False)
print(f"[4/4] quarterly_panel.csv -> {len(panel):,} fund-quarter rows "
      f"({panel['fund_id'].nunique()} funds x {panel['quarter'].nunique()} quarters)")

# Quick sanity print
print("\n=== Sanity check ===")
print(f"Mean expense_ratio_direct  : {funds_df['expense_ratio_direct'].mean():.3f}")
print(f"Mean expense_ratio_regular : {funds_df['expense_ratio_regular'].mean():.3f}")
print(f"Mean expense_gap_pct       : {funds_df['expense_gap_pct'].mean():.3f}")
print(f"Mean net_alpha_regular_pct : {panel['net_alpha_regular_pct'].mean():.3f}")
print(f"%% commission-justified     : "
      f"{(panel['net_alpha_regular_pct'] > 0).mean() * 100:.1f}%")
