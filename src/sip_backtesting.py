"""
sip_backtesting.py
==================
Back-validates the classifier using a SIP simulation 2019-2023 with
PROPER WALK-FORWARD RETRAINING (no look-ahead bias).

At the start of each backtest quarter Q, we:
  (1) RETRAIN the XGBoost classifier on every (fund, quarter') with
      quarter' strictly earlier than Q-1 (so its target quarter is < Q).
  (2) Predict probabilities for rows at quarter Q-1 (target = quarter Q).
  (3) Pick the top-K regular-plan funds by predicted probability.

Cold-start: until we have >= 6 trailing quarters of training data
(i.e. before 2020Q3) we use a NAIVE equal-weight portfolio.

Strategies compared:
  - MODEL    : walk-forward top-10 regular plan
  - NAIVE    : equal-weight all regular-plan funds
  - DIRECT   : equal-weight all direct-plan funds (no commission)
  - NIFTY500 : Nifty 500 buy & hold

Outputs:
  - outputs/sip_simulation.csv
  - outputs/sip_results.json
  - outputs/figures/sip_growth.png, sip_xirr_bars.png
"""

from __future__ import annotations

import json
import os
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import brentq

plt.switch_backend("Agg")

ROOT       = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR   = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
OUT_DIR    = os.path.join(ROOT, "outputs")
FIG_DIR    = os.path.join(OUT_DIR, "figures")

# ---------------------------------------------------------------
# load
# ---------------------------------------------------------------
panel = pd.read_csv(os.path.join(DATA_DIR, "quarterly_panel.csv"))
features = pd.read_csv(os.path.join(DATA_DIR, "features_modelling.csv"))
with open(os.path.join(MODELS_DIR, "feature_list.json")) as fh:
    FEATURES = json.load(fh)
medians = pd.read_json(os.path.join(MODELS_DIR, "train_medians.json"), typ="series")
clf = xgb.XGBClassifier()
clf.load_model(os.path.join(MODELS_DIR, "xgb_classifier.json"))

# ---------------------------------------------------------------
# Simulation params
# ---------------------------------------------------------------
SIP_AMOUNT = 5000.0
START_Q   = "2019Q1"
END_Q     = "2023Q4"
TOP_K     = 10        # picks for the model-guided strategy

# Quarters and corresponding investment dates (1st of first month of quarter)
quarters = pd.period_range(START_Q, END_Q, freq="Q")
# We will simulate monthly SIP: 3 months per quarter.
month_dates = []
for q in quarters:
    qstart = q.start_time
    for m in range(3):
        month_dates.append(date(qstart.year, qstart.month + m, 1))
print(f"SIP horizon: {month_dates[0]} -> {month_dates[-1]}  ({len(month_dates)} installments)")

# ---------------------------------------------------------------
# Helper: convert quarterly returns to monthly growth factor
# (assume equal compounding across 3 months in the quarter)
# ---------------------------------------------------------------
def q_to_monthly_factor(q_return_pct: float) -> float:
    return (1.0 + q_return_pct / 100.0) ** (1.0 / 3.0)

# ---------------------------------------------------------------
# Build per-fund per-quarter returns lookup
# ---------------------------------------------------------------
ret_reg = panel.set_index(["fund_id", "quarter"])["net_return_regular_pct"]
ret_dir = panel.set_index(["fund_id", "quarter"])["net_return_direct_pct"]

# Nifty 500 benchmark series
bench = pd.read_csv(os.path.join(DATA_DIR, "benchmark_returns.csv"))
nifty500_q = bench.set_index("quarter")["NIFTY500"]

# ---------------------------------------------------------------
# Walk-forward retraining is performed below per backtest quarter.
# (No global single-model prediction used here -- that would cause
# look-ahead bias since the saved classifier was trained on data
# overlapping the backtest window.)
# ---------------------------------------------------------------

q_index = {str(q): i for i, q in enumerate(quarters)}

# ---------------------------------------------------------------
# Walk-forward retraining: for each backtest quarter Q, train a fresh
# classifier on ALL rows whose target quarter is < Q (strict inequality).
# A row at feature-quarter q has target quarter q+1. So we keep rows
# with quarter < Q-1  (so q+1 <= Q-1 < Q -> strict).
#
# To save compute we retrain only every quarter on a small XGB model.
# ---------------------------------------------------------------
def make_classifier():
    return xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.10,
        reg_lambda=1.20,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )

# pre-sort feature rows by quarter for fast slicing
features_sorted = features.sort_values("quarter").reset_index(drop=True)

picks_by_q = {}
NAIVE_FALLBACK = "_naive_"   # marker for cold-start

print("Walk-forward retraining...")
for target_q in quarters:
    target_q_str = str(target_q)
    # rows usable for training: feature-quarter < target_q - 1  ->  quarter <= target_q - 2
    cutoff = (pd.Period(target_q_str, freq="Q") - 2)
    train_rows = features_sorted[
        pd.PeriodIndex(features_sorted["quarter"], freq="Q") <= cutoff
    ]
    n_train_quarters = train_rows["quarter"].nunique()

    if n_train_quarters < 6:
        # cold start: not enough history -> naive equal-weight
        picks_by_q[target_q_str] = NAIVE_FALLBACK
        continue

    X_tr = train_rows[FEATURES].fillna(medians)
    y_tr = train_rows["target_commission_justified"]
    if y_tr.nunique() < 2:
        picks_by_q[target_q_str] = NAIVE_FALLBACK
        continue

    model = make_classifier()
    model.fit(X_tr, y_tr)

    # predict for quarter == target_q - 1 (its target is target_q)
    pred_q = str(pd.Period(target_q_str, freq="Q") - 1)
    pred_rows = features_sorted[features_sorted["quarter"] == pred_q]
    if len(pred_rows) < TOP_K:
        picks_by_q[target_q_str] = NAIVE_FALLBACK
        continue
    proba = model.predict_proba(pred_rows[FEATURES].fillna(medians))[:, 1]
    pred_rows = pred_rows.assign(pred_proba=proba)
    top = pred_rows.sort_values("pred_proba", ascending=False).head(TOP_K)
    picks_by_q[target_q_str] = top["fund_id"].tolist()

n_cold = sum(1 for v in picks_by_q.values() if v == NAIVE_FALLBACK)
print(f"  cold-start quarters (naive fallback): {n_cold} / {len(picks_by_q)}")
print(f"  example picks for {str(quarters[-1])}: {picks_by_q[str(quarters[-1])][:3]}...")

# ---------------------------------------------------------------
# Simulate a single strategy that holds a portfolio quarter by quarter
# ---------------------------------------------------------------
def simulate(get_funds_for_q, returns_lookup) -> tuple[list[tuple[date,float]], float]:
    """
    Returns cash-flow list (date, signed flow) and final corpus.
    Negative flows = SIP outflows (investor pays); final positive = redemption.
    """
    cashflows = []
    # We track units in each held fund as a dict; at each rebalance
    # we sell all units and re-buy according to new weights.
    # Simpler: track corpus value as a scalar that grows by the
    # weighted portfolio return each month.
    corpus = 0.0
    monthly_records = []
    for i, mdate in enumerate(month_dates):
        # SIP outflow
        cashflows.append((mdate, -SIP_AMOUNT))
        corpus += SIP_AMOUNT

        # find quarter for this month
        q = pd.Period(mdate, freq="Q")
        qs = str(q)
        funds = get_funds_for_q(qs)
        # equal-weighted return for the quarter, applied 1/3 each month
        q_rets = []
        for fid in funds:
            try:
                q_rets.append(returns_lookup.loc[(fid, qs)])
            except KeyError:
                pass
        if not q_rets:
            port_q_ret = 0.0
        else:
            port_q_ret = float(np.mean(q_rets))
        m_factor = q_to_monthly_factor(port_q_ret)
        corpus *= m_factor
        monthly_records.append((mdate, corpus))

    # redemption at end
    final_date = date(month_dates[-1].year, month_dates[-1].month, 28)
    cashflows.append((final_date, corpus))
    return cashflows, corpus, monthly_records

# ---------------------------------------------------------------
# XIRR (Newton + Brent fallback)
# ---------------------------------------------------------------
def xnpv(rate: float, cashflows: list[tuple[date, float]]) -> float:
    if rate <= -1.0:
        return float("inf")
    t0 = cashflows[0][0]
    return sum(cf / (1.0 + rate) ** ((d - t0).days / 365.0)
               for d, cf in cashflows)

def xirr(cashflows: list[tuple[date, float]], guess: float = 0.1) -> float:
    f = lambda r: xnpv(r, cashflows)
    # bracket search
    lo, hi = -0.99, 5.0
    try:
        return brentq(f, lo, hi, maxiter=200)
    except ValueError:
        # try Newton
        rate = guess
        for _ in range(100):
            v = xnpv(rate, cashflows)
            dv = (xnpv(rate + 1e-6, cashflows) - v) / 1e-6
            if abs(dv) < 1e-12:
                break
            rate -= v / dv
            if abs(v) < 1e-6:
                return rate
        return float("nan")

# ---------------------------------------------------------------
# Run the four strategies
# ---------------------------------------------------------------
def naive_all_regular(qs: str) -> list[str]:
    return panel[panel["quarter"] == qs]["fund_id"].drop_duplicates().tolist()

def all_direct(qs: str) -> list[str]:
    return panel[panel["quarter"] == qs]["fund_id"].drop_duplicates().tolist()

# pre-build Nifty 500 "fund" returns: a single synthetic fund equal to bench
nifty_lookup = pd.Series(
    {("_NIFTY500_", str(q)): nifty500_q.loc[str(q)] for q in quarters})
nifty_lookup = nifty_lookup.rename_axis(("fund_id", "quarter"))

cf_model,  corpus_model,  monthly_model  = simulate(
    lambda q: (panel[panel["quarter"]==q]["fund_id"].drop_duplicates().tolist()
               if picks_by_q[q] == NAIVE_FALLBACK else picks_by_q[q]),
    ret_reg)
cf_naive,  corpus_naive,  monthly_naive  = simulate(naive_all_regular,           ret_reg)
cf_direct, corpus_direct, monthly_direct = simulate(all_direct,                  ret_dir)
cf_nifty,  corpus_nifty,  monthly_nifty  = simulate(lambda q: ["_NIFTY500_"],    nifty_lookup)

xirr_model  = xirr(cf_model)  * 100
xirr_naive  = xirr(cf_naive)  * 100
xirr_direct = xirr(cf_direct) * 100
xirr_nifty  = xirr(cf_nifty)  * 100
total_inv = SIP_AMOUNT * len(month_dates)

results = {
    "horizon": [str(month_dates[0]), str(month_dates[-1])],
    "n_installments": len(month_dates),
    "total_invested_rs": total_inv,
    "strategies": {
        "model_top10_regular": {"xirr_pct": xirr_model,  "final_corpus_rs": corpus_model},
        "naive_all_regular":   {"xirr_pct": xirr_naive,  "final_corpus_rs": corpus_naive},
        "all_direct":          {"xirr_pct": xirr_direct, "final_corpus_rs": corpus_direct},
        "nifty500_buy_hold":   {"xirr_pct": xirr_nifty,  "final_corpus_rs": corpus_nifty},
    },
    "model_alpha_vs_naive_pp":  xirr_model - xirr_naive,
    "model_alpha_vs_direct_pp": xirr_model - xirr_direct,
}
print("\n=== SIP BACKTEST RESULTS ===")
print(f"Total invested: Rs {total_inv:,.0f}")
for k, v in results["strategies"].items():
    print(f"  {k:24s}  corpus = Rs {v['final_corpus_rs']:>14,.0f}  XIRR = {v['xirr_pct']:6.2f}%")
print(f"\nModel vs Naive regular : +{results['model_alpha_vs_naive_pp']:.2f} pp XIRR")
print(f"Model vs Direct-all    : {results['model_alpha_vs_direct_pp']:+.2f} pp XIRR")

# ---------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------
with open(os.path.join(OUT_DIR, "sip_results.json"), "w") as fh:
    json.dump(results, fh, indent=2, default=float)

# Cashflow tables (long format)
def cf_df(name, cflist):
    return pd.DataFrame(cflist, columns=["date", "cashflow_rs"]).assign(strategy=name)

cf_all = pd.concat([
    cf_df("model_top10_regular", cf_model),
    cf_df("naive_all_regular",   cf_naive),
    cf_df("all_direct",          cf_direct),
    cf_df("nifty500_buy_hold",   cf_nifty),
])
cf_all.to_csv(os.path.join(OUT_DIR, "sip_simulation.csv"), index=False)

# Growth chart
fig, ax = plt.subplots(figsize=(10, 5.5))
for name, hist in [
    ("Model top-10 (Regular)", monthly_model),
    ("Naive all-funds (Regular)", monthly_naive),
    ("All-funds (Direct)", monthly_direct),
    ("Nifty 500 buy & hold", monthly_nifty),
]:
    dates, vals = zip(*hist)
    ax.plot(dates, vals, lw=2, label=name)
# invested line
ax.plot(month_dates, np.cumsum([SIP_AMOUNT]*len(month_dates)),
        "--", color="grey", lw=1.5, label="Cumulative invested")
ax.set_ylabel("Portfolio value (Rs)")
ax.set_title(f"SIP of Rs {SIP_AMOUNT:,.0f}/month, Jan 2019 - Dec 2023")
ax.legend(loc="upper left", frameon=False)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e5:.1f}L"))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "sip_growth.png"))
plt.close(fig)

# Bar chart of XIRRs
fig, ax = plt.subplots(figsize=(7, 4.5))
names = ["Model\ntop-10 (Reg)", "Naive\nall-funds (Reg)",
         "All-funds\n(Direct)", "Nifty 500\nbuy & hold"]
vals  = [xirr_model, xirr_naive, xirr_direct, xirr_nifty]
colors = ["#1f77b4", "#d62728", "#2ca02c", "#7f7f7f"]
bars = ax.bar(names, vals, color=colors)
ax.set_ylabel("XIRR (%)")
ax.set_title("SIP XIRR by strategy, 2019-2023")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.2, f"{v:.2f}%",
            ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, max(vals)*1.18)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "sip_xirr_bars.png"))
plt.close(fig)
print("Saved: sip_results.json, sip_simulation.csv, figures")
