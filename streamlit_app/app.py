"""
Streamlit Dashboard: Indian Mutual Fund Commission Justification Predictor
==========================================================================
Run with:
    streamlit run streamlit_app/app.py

User picks a fund -> dashboard shows:
  - Predicted probability that commission will be justified next quarter
  - Predicted next-quarter net alpha (regular plan)
  - Key drivers of the prediction (SHAP-style)
  - Historical net alpha chart
  - SIP simulation comparison vs naive
"""
from __future__ import annotations
import altair as alt
import shap

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="MF Commission Justification Predictor",
    page_icon="📊",
    layout="wide",
)

# ----------------------------------------------------------------------


@st.cache_data
def load_data():
    panel = pd.read_csv(DATA_DIR / "quarterly_panel.csv")
    features = pd.read_csv(DATA_DIR / "features_modelling.csv")
    funds = pd.read_csv(DATA_DIR / "funds_metadata.csv")
    metrics = json.loads((OUT_DIR / "metrics.json").read_text())
    sip = json.loads((OUT_DIR / "sip_results.json").read_text())
    return panel, features, funds, metrics, sip


@st.cache_resource
def load_models():
    clf = xgb.XGBClassifier()
    clf.load_model(str(MODELS_DIR / "xgb_classifier.json"))
    reg = xgb.XGBRegressor()
    reg.load_model(str(MODELS_DIR / "xgb_regressor.json"))
    with open(MODELS_DIR / "feature_list.json") as fh:
        feat_list = json.load(fh)
    medians = pd.read_json(MODELS_DIR / "train_medians.json", typ="series")
    return clf, reg, feat_list, medians


panel, features, funds, metrics, sip = load_data()
clf, reg, FEATURES, medians = load_models()

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.title("📊 MF Commission Predictor")
st.sidebar.markdown(
    "Predicts whether an Indian equity mutual fund will generate enough alpha "
    "next quarter to justify the **commission embedded in its Regular plan**."
)

# Filter by category first
categories = ["All"] + sorted(funds["category"].unique().tolist())
cat = st.sidebar.selectbox("Category", categories, index=0)
fund_pool = funds if cat == "All" else funds[funds["category"] == cat]

fund_name = st.sidebar.selectbox(
    f"Pick a fund ({len(fund_pool)} available)",
    fund_pool["scheme_name_regular"].tolist(),
)
fund_row = funds[funds["scheme_name_regular"] == fund_name].iloc[0]
fund_id = fund_row["fund_id"]

st.sidebar.markdown("---")
st.sidebar.markdown("**Model metrics (out-of-sample test)**")
st.sidebar.markdown(
    f"- AUC-ROC: **{metrics['classifier']['test_aucroc']:.3f}**\n"
    f"- F1: **{metrics['classifier']['test_f1']:.3f}**\n"
    f"- Precision @ top-10%: **{metrics['classifier']['test_p_at_top10']:.3f}**\n"
    f"- Regressor RMSE: **{metrics['regressor']['test_rmse']:.2f}%**\n"
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title(fund_name.replace("- Regular Plan - Growth", "").strip())
st.caption(
    f"**Category**: {fund_row['category']}  •  "
    f"**AMC**: {fund_row['amc']}  •  "
    f"**Benchmark**: {fund_row['benchmark']}  •  "
    f"**Fund ID**: {fund_id}"
)

# ----------------------------------------------------------------------
# KPI bar
# ----------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Expense ratio (Direct)",
          f"{fund_row['expense_ratio_direct']:.2f}%")
c2.metric("Expense ratio (Regular)",
          f"{fund_row['expense_ratio_regular']:.2f}%")
c3.metric("Expense gap (commission)", f"{fund_row['expense_gap_pct']:.2f}%")
c4.metric("Current AUM (Rs Cr)",      f"{fund_row['current_aum_cr']:,.0f}")

# ----------------------------------------------------------------------
# Get the latest feature row for this fund (most recent quarter)
# ----------------------------------------------------------------------
fund_feat = features[features["fund_id"] == fund_id].sort_values("quarter")
if fund_feat.empty:
    st.error("No feature history found for this fund.")
    st.stop()

latest = fund_feat.iloc[-1]
latest_q = latest["quarter"]
X_pred = latest[FEATURES].to_frame().T.fillna(medians)
X_pred = X_pred.apply(pd.to_numeric, errors="coerce")
X_pred = X_pred.fillna(medians)

proba_justified = float(clf.predict_proba(X_pred)[:, 1][0])
pred_alpha = float(reg.predict(X_pred)[0])

# ----------------------------------------------------------------------
# Prediction block
# ----------------------------------------------------------------------
st.markdown("### 🔮 Prediction for next quarter")
pc1, pc2, pc3 = st.columns([1, 1, 2])
pc1.metric(
    "Probability commission is justified",
    f"{proba_justified*100:.1f}%",
    delta="vs 50% base" if proba_justified >= 0.5 else "below base",
)
pc2.metric(
    "Predicted net alpha (Regular)",
    f"{pred_alpha:+.2f}%",
    delta="positive" if pred_alpha > 0 else "negative",
)

# Verdict text
if proba_justified >= 0.70:
    verdict = ("🟢 **Strong case for the Regular plan.** Model predicts high "
               "likelihood of positive net alpha after commission.")
elif proba_justified >= 0.55:
    verdict = ("🟡 **Marginal case.** Some chance commission is recovered, but "
               "the Direct plan is the safer choice.")
else:
    verdict = ("🔴 **Weak case for the Regular plan.** Model predicts the "
               "commission will not be earned back via alpha. Prefer the Direct plan.")
pc3.markdown(verdict)
pc3.caption(f"Prediction made using features up to **{latest_q}**.")

# ----------------------------------------------------------------------
# Feature contributions (per-instance SHAP)
# ----------------------------------------------------------------------
st.markdown("### 🧭 Why this prediction?")

explainer = shap.TreeExplainer(clf)
shap_vals = explainer.shap_values(X_pred)[0]
contrib = pd.DataFrame({
    "feature": FEATURES,
    "value":   X_pred.iloc[0].values,
    "shap":    shap_vals,
}).sort_values("shap", key=lambda s: s.abs(), ascending=False).head(8)

# nice display
contrib["direction"] = np.where(contrib["shap"] > 0, "↑ pushes toward justified",
                                "↓ pushes against")
contrib_display = contrib[["feature", "value", "shap", "direction"]].copy()
contrib_display.columns = ["Feature", "Value", "SHAP", "Direction"]
contrib_display["Value"] = contrib_display["Value"].apply(lambda x: f"{x:.3f}")
contrib_display["SHAP"] = contrib_display["SHAP"].apply(lambda x: f"{x:+.4f}")
st.dataframe(contrib_display, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Historical alpha chart
# ----------------------------------------------------------------------
st.markdown("### 📈 Historical net alpha (Regular plan)")
hist = panel[panel["fund_id"] == fund_id].sort_values("quarter").copy()

chart_df = hist[["quarter", "net_alpha_regular_pct",
                 "net_alpha_direct_pct"]].copy()
chart_df = chart_df.melt(id_vars="quarter",
                         value_vars=["net_alpha_regular_pct",
                                     "net_alpha_direct_pct"],
                         var_name="Plan", value_name="Net alpha (%)")
chart_df["Plan"] = chart_df["Plan"].map({
    "net_alpha_regular_pct": "Regular plan",
    "net_alpha_direct_pct":  "Direct plan",
})
chart = alt.Chart(chart_df).mark_line(point=True).encode(
    x=alt.X("quarter:N", title="Quarter"),
    y=alt.Y("Net alpha (%)", title="Net alpha vs benchmark (%)"),
    color="Plan:N",
    tooltip=["quarter", "Plan", alt.Tooltip("Net alpha (%):Q", format=".2f")],
).properties(height=320)
zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
    strokeDash=[4, 4], color="grey").encode(y="y:Q")
st.altair_chart(chart + zero, use_container_width=True)

# Summary stats
hc1, hc2, hc3, hc4 = st.columns(4)
hc1.metric("Mean net alpha (Regular)",
           f"{hist['net_alpha_regular_pct'].mean():+.2f}%")
hc2.metric("Mean net alpha (Direct)",
           f"{hist['net_alpha_direct_pct'].mean():+.2f}%")
hc3.metric("Quarters with positive Reg alpha",
           f"{(hist['net_alpha_regular_pct'] > 0).mean()*100:.0f}%")
hc4.metric("Mean info ratio (4Q)",
           f"{hist['information_ratio_4q'].dropna().mean():.2f}")

# ----------------------------------------------------------------------
# SIP backtest summary (project-wide)
# ----------------------------------------------------------------------
st.markdown("### 💰 Project-level SIP back-validation (2019-2023)")
st.caption(f"Rs 5,000 monthly SIP for 60 months. Total invested: "
           f"Rs {sip['total_invested_rs']:,.0f}.")
bt = pd.DataFrame({
    "Strategy": [
        "Model top-10 (Regular)",
        "Naive all-funds (Regular)",
        "All-funds (Direct, no commission)",
        "Nifty 500 buy & hold",
    ],
    "Final corpus (Rs)": [
        sip["strategies"]["model_top10_regular"]["final_corpus_rs"],
        sip["strategies"]["naive_all_regular"]["final_corpus_rs"],
        sip["strategies"]["all_direct"]["final_corpus_rs"],
        sip["strategies"]["nifty500_buy_hold"]["final_corpus_rs"],
    ],
    "XIRR (%)": [
        sip["strategies"]["model_top10_regular"]["xirr_pct"],
        sip["strategies"]["naive_all_regular"]["xirr_pct"],
        sip["strategies"]["all_direct"]["xirr_pct"],
        sip["strategies"]["nifty500_buy_hold"]["xirr_pct"],
    ],
})
st.dataframe(bt.style.format({"Final corpus (Rs)": "{:,.0f}", "XIRR (%)": "{:.2f}"}),
             use_container_width=True, hide_index=True)
st.caption(f"Model-guided picks beat naive Regular-plan investing by "
           f"**+{sip['model_alpha_vs_naive_pp']:.2f} pp** in XIRR with "
           f"proper walk-forward retraining.")

# ----------------------------------------------------------------------
# Disclaimer
# ----------------------------------------------------------------------
st.markdown("---")
st.caption(
    "**Disclaimer:** This is an academic project. Fund-level data is statistically "
    "calibrated to actual Indian MF characteristics; macro and benchmark return "
    "series use real historical values. Predictions are model outputs, not "
    "investment advice."
)
