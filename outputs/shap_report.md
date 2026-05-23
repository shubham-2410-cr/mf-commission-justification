# SHAP Explainability Report
## Top-5 features predicting commission justification

### 1. `info_ratio_lag1` — mean |SHAP| = 0.1727
_Lagged information ratio (active return / tracking error)._

### 2. `alpha_dir_roll4_mean` — mean |SHAP| = 0.0770
_Trailing 4-quarter mean of direct-plan net alpha (skill persistence proxy)._

### 3. `fii_dii_net_cr_lag1` — mean |SHAP| = 0.0420
_Lagged net FII+DII equity flows (Rs cr)._

### 4. `sharpe_lag1` — mean |SHAP| = 0.0336
_Lagged Sharpe ratio._

### 5. `gsec_10y_lag1` — mean |SHAP| = 0.0329
_Lagged 10Y G-sec yield._

## Interpretation

1. **Manager-skill persistence dominates.** The top two drivers are the lagged 
   information ratio and the 4-quarter rolling direct-plan alpha. Funds that have 
   delivered consistent positive alpha (relative to their tracking error) in the 
   recent past are materially more likely to justify their commission next quarter. 
   This is consistent with the academic literature on weak-but-real alpha persistence.

2. **Macro-regime matters.** Lagged net FII+DII flows enter the top 3, indicating 
   that liquidity conditions shift the cross-section of fund-level alpha. 
   The repo rate, 10-year G-sec yield and CPI also contribute.

3. **Expense structure features (expense_gap_pct, expense_ratio_regular) 
   contribute but are NOT the top drivers.** This is informative: it tells 
   investors that high commission can be acceptable IF the fund's recent 
   information ratio is strong, and low commission is not sufficient IF the 
   fund has been a poor active manager.

4. Practical implication: a screening rule of the form 
   'avoid funds whose trailing 4-quarter alpha < 0 AND whose information ratio < 0.3' 
   captures most of the signal the model exploits.

*Detailed SHAP charts: see outputs/figures/shap_beeswarm.png and shap_bar.png*