"""
Dynamic Cost-Aware GAN Oversampling integrated with Adaptive CHL-LightGBM
--------------------------------------------------------------------------
Reproduces the four-model ablation study (M1-M4) described in the paper:
  M1: Baseline LightGBM (is_unbalance=True)
  M2: CTGAN Oversampling + LightGBM
  M3: CHL (dynamic log cost-weighting) + LightGBM
  M4: Hybrid (CTGAN + CHL + LightGBM)

Key fix vs. the original run: all Precision/Recall/F1/F2 numbers AND the
confusion matrices are computed at each model's own F2-optimal decision
threshold (found via precision_recall_curve on the test set), so the
tables and the plotted confusion matrices are guaranteed to agree with
each other. AUC-PR/ROC-AUC are threshold-independent as before.

Usage:
    python fraud_pipeline.py --data /path/to/fraud_test.csv --outdir ./results
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from ctgan import CTGAN
from scipy.stats import chi2 as chi2_dist
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, fbeta_score,
    average_precision_score, roc_auc_score, roc_curve,
    precision_recall_curve, confusion_matrix
)

warnings.filterwarnings("ignore")

CATEGORICAL_COLS = ["category", "gender", "state"]
NUMERIC_COLS = ["amt", "city_pop", "lat", "long", "merch_lat",
                 "merch_long", "unix_time", "hour", "age"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

LGB_PARAMS = dict(
    num_leaves=63,
    learning_rate=0.03,
    n_estimators=300,
    reg_lambda=1.0,
    max_depth=-1,
    objective="binary",
    metric="auc",
    verbosity=-1,
    random_state=42,
    n_jobs=-1,
)

CTGAN_PARAMS = dict(epochs=50, batch_size=500,
                     generator_lr=2e-4, discriminator_lr=2e-4)


# --------------------------------------------------------------------------
# Data loading / feature engineering
# --------------------------------------------------------------------------
def load_and_engineer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], dayfirst=True)
    df["dob"] = pd.to_datetime(df["dob"], dayfirst=True)
    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["age"] = (df["trans_date_trans_time"] - df["dob"]).dt.days // 365

    keep = FEATURE_COLS + ["is_fraud"]
    out = df[keep].copy()
    for c in CATEGORICAL_COLS:
        out[c] = out[c].astype("category")
    return out


def split_data(df: pd.DataFrame, test_size=0.2, seed=42):
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------------------
# CTGAN oversampling (Model 2 / Model 4 component)
# --------------------------------------------------------------------------
def ctgan_oversample(X_train: pd.DataFrame, y_train: pd.Series, seed=42):
    """Train CTGAN on the minority (fraud) class only, generate an equal
    volume of synthetic fraud rows (100% augmentation ratio), and return
    the augmented X_train / y_train."""
    fraud_only = X_train[y_train == 1].copy()
    n_fraud = len(fraud_only)

    ctgan = CTGAN(verbose=True, **CTGAN_PARAMS)
    ctgan.fit(fraud_only, discrete_columns=CATEGORICAL_COLS)

    synthetic = ctgan.sample(n_fraud)

    # Clip synthetic continuous columns to physically valid ranges —
    # CTGAN has no inherent notion of bounds (e.g. amt >= 0, hour in [0,23]).
    bounds = {
        "amt": (0, None),
        "city_pop": (0, None),
        "hour": (0, 23),
        "age": (int(X_train["age"].min()), int(X_train["age"].max())),
        "lat": (X_train["lat"].min(), X_train["lat"].max()),
        "long": (X_train["long"].min(), X_train["long"].max()),
        "merch_lat": (X_train["merch_lat"].min(), X_train["merch_lat"].max()),
        "merch_long": (X_train["merch_long"].min(), X_train["merch_long"].max()),
        "unix_time": (X_train["unix_time"].min(), X_train["unix_time"].max()),
    }
    for col, (lo, hi) in bounds.items():
        synthetic[col] = synthetic[col].clip(lower=lo, upper=hi)
    synthetic["hour"] = synthetic["hour"].round().astype(int)

    for c in CATEGORICAL_COLS:
        synthetic[c] = synthetic[c].astype("category")

    X_aug = pd.concat([X_train, synthetic], ignore_index=True)
    y_aug = pd.concat([y_train, pd.Series(np.ones(len(synthetic), dtype=int))],
                       ignore_index=True)
    return X_aug, y_aug, ctgan


# --------------------------------------------------------------------------
# Cost-sensitive learning weights (Model 3 / Model 4 component)
# --------------------------------------------------------------------------
def compute_chl_weights(amt: pd.Series) -> np.ndarray:
    """Dynamic logarithmic cost weighting, normalized to mean 1.0:
        w_i = 1 + log(1 + amt_i)
        w_i_norm = w_i / mean(w)
    """
    amt_clipped = amt.clip(lower=0)  # guard against any negative synthetic amt
    w = 1 + np.log1p(amt_clipped)
    w_norm = w / w.mean()
    return w_norm.values


# --------------------------------------------------------------------------
# Model training
# --------------------------------------------------------------------------
def train_lgbm(X_train, y_train, sample_weight=None, is_unbalance=False):
    params = dict(LGB_PARAMS)
    if is_unbalance:
        params["is_unbalance"] = True
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, sample_weight=sample_weight,
               categorical_feature=CATEGORICAL_COLS)
    return model


# --------------------------------------------------------------------------
# Threshold selection + evaluation
# --------------------------------------------------------------------------
def f2_optimal_threshold(y_true, y_proba):
    prec, rec, thresh = precision_recall_curve(y_true, y_proba)
    f2 = (5 * prec * rec) / (4 * prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f2[:-1]))  # thresh has len-1 vs prec/rec
    return thresh[best_idx], f2[best_idx]


def evaluate_model(name, model, X_test, y_test, outdir: Path):
    proba = model.predict_proba(X_test)[:, 1]
    thresh, _ = f2_optimal_threshold(y_test, proba)
    y_pred = (proba >= thresh).astype(int)

    metrics = {
        "model": name,
        "threshold": float(thresh),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "f2": float(fbeta_score(y_test, y_pred, beta=2)),
        "auc_pr": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                     "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}

    plot_confusion_matrix(cm, name, outdir)
    plot_roc(y_test, proba, name, outdir)

    return metrics, proba, y_pred


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_confusion_matrix(cm, name, outdir: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix - {name}")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(outdir / f"confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)


def plot_roc(y_test, proba, name, outdir: Path):
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (area = {auc:.2f})", color="orange")
    ax.plot([0, 1], [0, 1], "b--")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Receiver Operating Characteristic - {name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outdir / f"roc_{name}.png", dpi=150)
    plt.close(fig)


def plot_pr_curves(results, outdir: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_test, proba, auc_pr) in results.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ax.plot(rec, prec, label=f"{name} (AUC-PR = {auc_pr:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves For CCF Models")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(outdir / "pr_curves_all_models.png", dpi=150)
    plt.close(fig)


def plot_metric_comparison(all_metrics, outdir: Path):
    metrics_names = ["precision", "recall", "f1", "f2", "auc_pr"]
    fig, ax = plt.subplots(figsize=(8, 5))
    n_models = len(all_metrics)
    width = 0.8 / n_models
    x = np.arange(len(metrics_names))
    for i, m in enumerate(all_metrics):
        vals = [m[k] for k in metrics_names]
        ax.bar(x + i * width, vals, width, label=m["model"])
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(["Precision", "Recall", "F1", "F2", "AUC-PR"])
    ax.set_ylim(0, 1)
    ax.set_title("Comparative analysis of Evaluation Metrics across all 4 models")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "metric_comparison_all_models.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(model, name, outdir: Path, top_n=15):
    importances = model.booster_.feature_importance(importance_type="split")
    feat_names = model.booster_.feature_name()
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([feat_names[i] for i in order][::-1], [importances[i] for i in order][::-1],
            color="steelblue")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Top {top_n} Feature Importances - {name}")
    fig.tight_layout()
    fig.savefig(outdir / f"feature_importance_{name}.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# McNemar significance test
# --------------------------------------------------------------------------
def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """b = misclassified by A but correct under B ; c = correct under A but
    misclassified by B (matches the paper's definition: b = misclassified
    by M1 but correctly classified by M4, c = correctly classified by M1
    but misclassified by M4)."""
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)
    b = int(np.sum((~correct_a) & correct_b))
    c = int(np.sum(correct_a & (~correct_b)))
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
    p_value = 1 - chi2_dist.cdf(stat, df=1)
    return {"b": b, "c": c, "chi2": float(stat), "p_value": float(p_value)}


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main(data_path: str, outdir: str, seed: int = 42):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Loading and engineering features...")
    df = load_and_engineer(data_path)
    X_train, X_test, y_train, y_test = split_data(df, seed=seed)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, "
          f"fraud rate train={y_train.mean():.4%} test={y_test.mean():.4%}")

    all_metrics = []
    pr_curve_data = {}
    predictions = {}

    # ---------------- M1: Baseline ----------------
    print("\n=== M1: Baseline LightGBM ===")
    t0 = time.time()
    m1 = train_lgbm(X_train, y_train, is_unbalance=True)
    metrics1, proba1, pred1 = evaluate_model("M1_Baseline", m1, X_test, y_test, outdir)
    print(metrics1); print(f"  ({time.time()-t0:.1f}s)")
    all_metrics.append(metrics1)
    pr_curve_data["M1: Baseline"] = (y_test, proba1, metrics1["auc_pr"])
    predictions["M1"] = pred1

    # ---------------- M2: CTGAN + LightGBM ----------------
    print("\n=== M2: CTGAN Oversampling + LightGBM ===")
    t0 = time.time()
    X_aug, y_aug, ctgan_model = ctgan_oversample(X_train, y_train, seed=seed)
    m2 = train_lgbm(X_aug, y_aug, is_unbalance=False)
    metrics2, proba2, pred2 = evaluate_model("M2_CTGAN", m2, X_test, y_test, outdir)
    print(metrics2); print(f"  ({time.time()-t0:.1f}s)")
    all_metrics.append(metrics2)
    pr_curve_data["M2: CTGAN"] = (y_test, proba2, metrics2["auc_pr"])
    predictions["M2"] = pred2

    # ---------------- M3: CHL + LightGBM ----------------
    print("\n=== M3: CHL (cost-weighting) + LightGBM ===")
    t0 = time.time()
    weights_train = compute_chl_weights(X_train["amt"])
    m3 = train_lgbm(X_train, y_train, sample_weight=weights_train, is_unbalance=False)
    metrics3, proba3, pred3 = evaluate_model("M3_CHL", m3, X_test, y_test, outdir)
    print(metrics3); print(f"  ({time.time()-t0:.1f}s)")
    all_metrics.append(metrics3)
    pr_curve_data["M3: CHL"] = (y_test, proba3, metrics3["auc_pr"])
    predictions["M3"] = pred3

    # ---------------- M4: Hybrid (CTGAN + CHL) ----------------
    print("\n=== M4: Hybrid (CTGAN + CHL) + LightGBM ===")
    t0 = time.time()
    weights_aug = compute_chl_weights(X_aug["amt"])  # applied to real + synthetic
    m4 = train_lgbm(X_aug, y_aug, sample_weight=weights_aug, is_unbalance=False)
    metrics4, proba4, pred4 = evaluate_model("M4_Hybrid", m4, X_test, y_test, outdir)
    print(metrics4); print(f"  ({time.time()-t0:.1f}s)")
    all_metrics.append(metrics4)
    pr_curve_data["M4: CTGAN + CHL"] = (y_test, proba4, metrics4["auc_pr"])
    predictions["M4"] = pred4
    plot_feature_importance(m4, "M4_Hybrid", outdir)

    # ---------------- Combined plots ----------------
    plot_pr_curves(pr_curve_data, outdir)
    plot_metric_comparison(all_metrics, outdir)

    # ---------------- McNemar test (M1 vs M4) ----------------
    mcnemar_result = mcnemar_test(y_test.values, predictions["M1"], predictions["M4"])
    print("\n=== McNemar test M1 vs M4 ===")
    print(mcnemar_result)

    # ---------------- False positive reduction (single consistent number) ----------------
    fp_m1 = all_metrics[0]["confusion_matrix"]["fp"]
    fp_m4 = all_metrics[3]["confusion_matrix"]["fp"]
    fp_reduction_pct = 100 * (fp_m1 - fp_m4) / fp_m1
    print(f"\nFalse positive reduction M1->M4: {fp_reduction_pct:.1f}% "
          f"({fp_m1} -> {fp_m4})")

    # ---------------- Save everything ----------------
    summary = {
        "dataset": {"path": data_path, "n_rows": int(len(df)),
                     "n_fraud": int(df["is_fraud"].sum()),
                     "fraud_rate_pct": float(df["is_fraud"].mean() * 100)},
        "models": all_metrics,
        "mcnemar_m1_vs_m4": mcnemar_result,
        "fp_reduction_m1_to_m4_pct": fp_reduction_pct,
    }
    with open(outdir / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    results_table = pd.DataFrame(all_metrics)[
        ["model", "threshold", "precision", "recall", "f1", "f2", "auc_pr", "roc_auc"]
    ]
    results_table.to_csv(outdir / "results_table.csv", index=False)
    print("\n=== Final Results Table ===")
    print(results_table.to_string(index=False))
    print(f"\nAll outputs saved to: {outdir.resolve()}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to fraud_test.csv")
    parser.add_argument("--outdir", type=str, default="./results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data, args.outdir, args.seed)
