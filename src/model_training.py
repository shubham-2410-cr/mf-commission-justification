"""
model_training.py
=================
Trains two XGBoost models:
  1. REGRESSOR  -> predicts next-quarter net_alpha_regular_pct (continuous)
  2. CLASSIFIER -> predicts commission-justified (1) vs not (0)

CRITICAL: TEMPORAL train/validation/test split (NO look-ahead bias).
  - train       : Q1 2019 - Q4 2022    (16 quarters)
  - validation  : Q1 2023 - Q4 2023    (4 quarters)
  - test        : Q1 2024 - Q3 2024    (3 quarters)

Saves:
  models/xgb_regressor.json
  models/xgb_classifier.json
  outputs/metrics.json
  outputs/figures/*.png
"""

from __future__ import annotations
from sklearn.metrics import roc_curve, precision_recall_curve

import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    f1_score, mean_absolute_error, mean_squared_error,
    precision_score, recall_score, roc_auc_score, average_precision_score,
)

plt.switch_backend("Agg")
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140,
    "axes.spines.top": False, "axes.spines.right": False,
})

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ----------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA_DIR, "features_modelling.csv"))
with open(os.path.join(DATA_DIR, "feature_list.txt")) as fh:
    FEATURES = [l.strip() for l in fh if l.strip()]
print(f"Loaded {len(df):,} rows, {len(FEATURES)} features")

# ---------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------
TRAIN_Q = ["2019Q1", "2019Q2", "2019Q3", "2019Q4",
           "2020Q1", "2020Q2", "2020Q3", "2020Q4",
           "2021Q1", "2021Q2", "2021Q3", "2021Q4",
           "2022Q1", "2022Q2", "2022Q3", "2022Q4"]
VAL_Q = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
TEST_Q = ["2024Q1", "2024Q2", "2024Q3"]

train_mask = df["quarter"].isin(TRAIN_Q)
val_mask = df["quarter"].isin(VAL_Q)
test_mask = df["quarter"].isin(TEST_Q)

X_train, X_val, X_test = df.loc[train_mask,
                                FEATURES], df.loc[val_mask, FEATURES], df.loc[test_mask, FEATURES]
y_train_reg = df.loc[train_mask, "target_alpha_next_q"]
y_val_reg = df.loc[val_mask,   "target_alpha_next_q"]
y_test_reg = df.loc[test_mask,  "target_alpha_next_q"]

y_train_clf = df.loc[train_mask, "target_commission_justified"]
y_val_clf = df.loc[val_mask,   "target_commission_justified"]
y_test_clf = df.loc[test_mask,  "target_commission_justified"]

# fill NaNs in features with column median (computed on TRAIN only -> no leakage)
medians = X_train.median(numeric_only=True)
X_train = X_train.fillna(medians)
X_val = X_val.fillna(medians)
X_test = X_test.fillna(medians)

print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
print(f"Train class balance: {y_train_clf.mean():.3f}")
print(f"Test  class balance: {y_test_clf.mean():.3f}")

# ---------------------------------------------------------------
# 1. REGRESSOR
# ---------------------------------------------------------------
reg = xgb.XGBRegressor(
    n_estimators=600,
    learning_rate=0.04,
    max_depth=5,
    min_child_weight=6,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.10,
    reg_lambda=1.20,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=40,
    random_state=42,
    n_jobs=-1,
)
reg.fit(X_train, y_train_reg,
        eval_set=[(X_train, y_train_reg), (X_val, y_val_reg)],
        verbose=False)

pred_val_reg = reg.predict(X_val)
pred_test_reg = reg.predict(X_test)

reg_metrics = {
    "val_rmse":   float(np.sqrt(mean_squared_error(y_val_reg,  pred_val_reg))),
    "val_mae":    float(mean_absolute_error(y_val_reg,  pred_val_reg)),
    "test_rmse":  float(np.sqrt(mean_squared_error(y_test_reg, pred_test_reg))),
    "test_mae":   float(mean_absolute_error(y_test_reg, pred_test_reg)),
    "best_iteration": int(reg.best_iteration),
    "spearman_test": float(pd.Series(pred_test_reg).corr(
        pd.Series(y_test_reg.values), method="spearman")),
    "pearson_test":  float(pd.Series(pred_test_reg).corr(
        pd.Series(y_test_reg.values), method="pearson")),
}
print("\nREGRESSOR")
for k, v in reg_metrics.items():
    print(f"  {k:18s}: {v:.4f}" if isinstance(v, float) else f"  {k:18s}: {v}")

reg.save_model(os.path.join(MODELS_DIR, "xgb_regressor.json"))

# ---------------------------------------------------------------
# 2. CLASSIFIER
# ---------------------------------------------------------------
neg, pos = (y_train_clf == 0).sum(), (y_train_clf == 1).sum()
scale_pos_weight = neg / max(pos, 1)

clf = xgb.XGBClassifier(
    n_estimators=600,
    learning_rate=0.04,
    max_depth=5,
    min_child_weight=6,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.10,
    reg_lambda=1.20,
    objective="binary:logistic",
    eval_metric="auc",
    scale_pos_weight=scale_pos_weight,
    early_stopping_rounds=40,
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train_clf,
        eval_set=[(X_train, y_train_clf), (X_val, y_val_clf)],
        verbose=False)

pred_val_proba = clf.predict_proba(X_val)[:, 1]
pred_test_proba = clf.predict_proba(X_test)[:, 1]
pred_test_label = (pred_test_proba >= 0.5).astype(int)

# Precision@top-decile: among top 10% scored funds, what fraction were justified


def precision_at_top_decile(y_true, y_proba):
    n = len(y_proba)
    k = max(int(np.ceil(n * 0.10)), 1)
    order = np.argsort(-np.asarray(y_proba))
    top_idx = order[:k]
    return float(np.mean(np.asarray(y_true)[top_idx]))


clf_metrics = {
    "val_aucroc":       float(roc_auc_score(y_val_clf,  pred_val_proba)),
    "test_aucroc":      float(roc_auc_score(y_test_clf, pred_test_proba)),
    "test_avg_prec":    float(average_precision_score(y_test_clf, pred_test_proba)),
    "test_f1":          float(f1_score(y_test_clf,        pred_test_label)),
    "test_precision":   float(precision_score(y_test_clf, pred_test_label)),
    "test_recall":      float(recall_score(y_test_clf,    pred_test_label)),
    "test_p_at_top10":  precision_at_top_decile(y_test_clf, pred_test_proba),
    "val_p_at_top10":   precision_at_top_decile(y_val_clf,  pred_val_proba),
    "best_iteration":   int(clf.best_iteration),
    "base_rate":        float(y_test_clf.mean()),
}
print("\nCLASSIFIER")
for k, v in clf_metrics.items():
    print(f"  {k:18s}: {v:.4f}" if isinstance(v, float) else f"  {k:18s}: {v}")

clf.save_model(os.path.join(MODELS_DIR, "xgb_classifier.json"))

# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------
# Pred-vs-actual scatter
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_test_reg, pred_test_reg, alpha=0.35, s=14, edgecolor="none")
lims = [min(y_test_reg.min(), pred_test_reg.min()),
        max(y_test_reg.max(), pred_test_reg.max())]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlabel("Actual next-Q net alpha (%, regular plan)")
ax.set_ylabel("Predicted next-Q net alpha (%)")
ax.set_title("Out-of-sample test set: predicted vs actual")
ax.text(0.05, 0.92,
        f"Spearman ρ = {reg_metrics['spearman_test']:.3f}\nRMSE = {reg_metrics['test_rmse']:.2f}",
        transform=ax.transAxes, va="top")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "regressor_pred_vs_actual.png"))
plt.close(fig)

# ROC curve
fpr, tpr, _ = roc_curve(y_test_clf, pred_test_proba)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(fpr, tpr, lw=2)
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title(f"Test ROC (AUC = {clf_metrics['test_aucroc']:.3f})")
prec, rec, _ = precision_recall_curve(y_test_clf, pred_test_proba)
axes[1].plot(rec, prec, lw=2)
axes[1].axhline(clf_metrics["base_rate"], color="k", ls="--", lw=1,
                label=f"Base rate = {clf_metrics['base_rate']:.3f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title(
    f"Precision-Recall (AP = {clf_metrics['test_avg_prec']:.3f})")
axes[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "classifier_roc_pr.png"))
plt.close(fig)

# Feature importance (gain)
imp = pd.Series(reg.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 8))
imp.tail(20).plot(kind="barh", ax=ax, color="#3b6e8f")
ax.set_xlabel("XGBoost gain importance")
ax.set_title("Top-20 features (regressor)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "feature_importance_top20.png"))
plt.close(fig)

# Save predictions & metrics
df_test_pred = df.loc[test_mask, ["fund_id", "scheme_name_regular", "quarter",
                                  "target_alpha_next_q", "target_commission_justified"]].copy()
df_test_pred["predicted_alpha"] = pred_test_reg
df_test_pred["predicted_proba_justified"] = pred_test_proba
df_test_pred.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fh:
    json.dump({"regressor": reg_metrics, "classifier": clf_metrics,
               "train_quarters": TRAIN_Q, "val_quarters": VAL_Q,
               "test_quarters": TEST_Q, "n_features": len(FEATURES)}, fh, indent=2)

# Save medians for later inference (Streamlit)
medians.to_json(os.path.join(MODELS_DIR, "train_medians.json"))
with open(os.path.join(MODELS_DIR, "feature_list.json"), "w") as fh:
    json.dump(FEATURES, fh)

print("\nSaved: models/, outputs/metrics.json, outputs/figures/*.png")
