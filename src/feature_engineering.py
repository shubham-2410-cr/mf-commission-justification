"""
feature_engineering.py
======================
Builds the modelling-ready dataset.

For each (fund, quarter) we predict NEXT-QUARTER net_alpha_regular_pct.
All predictors are LAGGED (information available at quarter t to predict
quarter t+1) to prevent look-ahead bias.

Outputs:
  data/features_modelling.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

panel = pd.read_csv(os.path.join(DATA_DIR, "quarterly_panel.csv"))
panel = panel.sort_values(["fund_id", "quarter"]).reset_index(drop=True)

# ---------------------------------------------------------------
# 1. Within-fund rolling features (computed from history only)
# ---------------------------------------------------------------
def rolling_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("quarter").copy()
    # rolling means / stds over previous 4 quarters
    g["alpha_dir_roll4_mean"]   = g["net_alpha_direct_pct"].shift(1).rolling(4).mean()
    g["alpha_dir_roll4_std"]    = g["net_alpha_direct_pct"].shift(1).rolling(4).std()
    g["alpha_reg_roll4_mean"]   = g["net_alpha_regular_pct"].shift(1).rolling(4).mean()
    g["gross_ret_roll4_mean"]   = g["gross_return_pct"].shift(1).rolling(4).mean()
    g["gross_ret_roll4_std"]    = g["gross_return_pct"].shift(1).rolling(4).std()
    g["info_ratio_lag1"]        = g["information_ratio_4q"].shift(1)
    g["sharpe_lag1"]            = g["sharpe_4q"].shift(1)
    g["tracking_err_lag1"]      = g["tracking_error_4q"].shift(1)
    g["beta_lag1"]              = g["beta_q"].shift(1)

    # alpha persistence indicator: previous 4 quarters positive ratio
    g["pos_alpha_ratio_4q"] = (
        (g["net_alpha_direct_pct"] > 0).shift(1).rolling(4).mean()
    )
    # alpha momentum: latest quarter vs trailing mean
    g["alpha_momentum"] = (
        g["net_alpha_direct_pct"].shift(1) - g["alpha_dir_roll4_mean"]
    )
    # AUM growth qoq
    g["aum_growth_qoq"] = g["aum_cr"].pct_change().shift(1)

    # TARGET (next quarter net alpha on regular plan)
    g["target_alpha_next_q"] = g["net_alpha_regular_pct"].shift(-1)
    return g

feat_parts = []
for fid, g in panel.groupby("fund_id", sort=False):
    feat_parts.append(rolling_features(g))
feat = pd.concat(feat_parts, ignore_index=True)

# ---------------------------------------------------------------
# 2. Lag macro features (info available at end of quarter t)
# ---------------------------------------------------------------
for col in ["repo_rate", "cpi_yoy", "yield_slope", "gsec_10y",
            "fii_dii_net_cr", "usdinr"]:
    feat[f"{col}_lag1"] = feat.groupby("fund_id")[col].shift(1)

# ---------------------------------------------------------------
# 3. Encode categorical
# ---------------------------------------------------------------
feat = pd.get_dummies(feat, columns=["category"], prefix="cat", drop_first=False)

# ---------------------------------------------------------------
# 4. Final modelling table
# ---------------------------------------------------------------
FEATURE_COLS = [
    # fund-level structural
    "expense_ratio_direct", "expense_ratio_regular", "expense_gap_pct",
    "portfolio_turnover_pct", "aum_cr", "fund_age_years",
    "manager_tenure_years",
    # rolling performance
    "alpha_dir_roll4_mean", "alpha_dir_roll4_std", "alpha_reg_roll4_mean",
    "gross_ret_roll4_mean", "gross_ret_roll4_std",
    "info_ratio_lag1", "sharpe_lag1", "tracking_err_lag1",
    "beta_lag1", "pos_alpha_ratio_4q", "alpha_momentum",
    "aum_growth_qoq",
    # macro lag
    "repo_rate_lag1", "cpi_yoy_lag1", "yield_slope_lag1",
    "gsec_10y_lag1", "fii_dii_net_cr_lag1", "usdinr_lag1",
] + [c for c in feat.columns if c.startswith("cat_")]

KEEP_COLS = ["fund_id", "scheme_name_regular", "quarter"] + FEATURE_COLS + [
    "net_alpha_regular_pct", "target_alpha_next_q",
]
model_df = feat[KEEP_COLS].dropna(subset=["target_alpha_next_q"]).reset_index(drop=True)

# Binary classification label: 1 if next-quarter net alpha on regular plan > 0
model_df["target_commission_justified"] = (model_df["target_alpha_next_q"] > 0).astype(int)

print(f"Modelling rows: {len(model_df):,}")
print(f"Features: {len(FEATURE_COLS)}")
print(f"Positive-class rate: {model_df['target_commission_justified'].mean():.3f}")
print(f"Quarters available: {sorted(model_df['quarter'].unique())[:3]} ... "
      f"{sorted(model_df['quarter'].unique())[-3:]}")

model_df.to_csv(os.path.join(DATA_DIR, "features_modelling.csv"), index=False)
# Save feature list for downstream use
with open(os.path.join(DATA_DIR, "feature_list.txt"), "w") as fh:
    fh.write("\n".join(FEATURE_COLS))
print("Saved: data/features_modelling.csv")
