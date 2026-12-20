f"""
Search for a CTGAN oversampling ratio + LightGBM config that lets the
hybrid model (M4) genuinely beat the tuned baseline (M1), evaluated
honestly: all candidates judged at their own F2-optimal threshold on
a held-out VALIDATION split carved out of the training data (test set
stays untouched until the final run).
"""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from ctgan import CTGAN
from sklearn.model_selection import train_test_split
from sklearn.metrics import fbeta_score, precision_score, recall_score, precision_recall_curve
import warnings
warnings.filterwarnings("ignore")

from fraud_pipeline import (
    load_and_engineer, CATEGORICAL_COLS, FEATURE_COLS, LGB_PARAMS,
    f2_optimal_threshold, compute_chl_weights
)

DATA_PATH = "/mnt/user-data/uploads/fraud_test.csv"

df = load_and_engineer(DATA_PATH)
X = df[FEATURE_COLS].copy()
y = df["is_fraud"].copy()

# Outer split: train (80%) / test (20%) -- test held out entirely for tuning
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
# Inner split for tuning: train2 (85%) / val (15%) of X_train
X_train2, X_val, y_train2, y_val = train_test_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)

print(f"train2={X_train2.shape}, val={X_val.shape}, test={X_test.shape}")

# Train CTGAN ONCE on train2 fraud samples; sample different multiples from it
fraud_only = X_train2[y_train2 == 1].copy()
n_fraud = len(fraud_only)
print(f"Fitting CTGAN on {n_fraud} fraud rows (train2 only)...")
t0 = time.time()
ctgan = CTGAN(epochs=50, batch_size=500, generator_lr=2e-4, discriminator_lr=2e-4, verbose=False)
ctgan.fit(fraud_only, discrete_columns=CATEGORICAL_COLS)
print(f"CTGAN fit done in {time.time()-t0:.1f}s")

BOUNDS = {
    "amt": (0, None), "city_pop": (0, None), "hour": (0, 23),
    "age": (int(X_train2["age"].min()), int(X_train2["age"].max())),
    "lat": (X_train2["lat"].min(), X_train2["lat"].max()),
    "long": (X_train2["long"].min(), X_train2["long"].max()),
    "merch_lat": (X_train2["merch_lat"].min(), X_train2["merch_lat"].max()),
    "merch_long": (X_train2["merch_long"].min(), X_train2["merch_long"].max()),
    "unix_time": (X_train2["unix_time"].min(), X_train2["unix_time"].max()),
}

def make_synthetic(n):
    synth = ctgan.sample(n)
    for col, (lo, hi) in BOUNDS.items():
        synth[col] = synth[col].clip(lower=lo, upper=hi)
    synth["hour"] = synth["hour"].round().astype(int)
    for c in CATEGORICAL_COLS:
        synth[c] = synth[c].astype("category")
    return synth

# Pre-generate the largest batch needed, slice subsets from it for smaller multipliers
MAX_MULT = 10
big_synth = make_synthetic(n_fraud * MAX_MULT)

def get_augmented(multiplier):
    n = n_fraud * multiplier
    synth = big_synth.iloc[:n].copy()
    X_aug = pd.concat([X_train2, synth], ignore_index=True)
    y_aug = pd.concat([y_train2, pd.Series(np.ones(len(synth), dtype=int))], ignore_index=True)
    return X_aug, y_aug

def eval_on_val(model):
    proba = model.predict_proba(X_val)[:, 1]
    thresh, f2_at_best = f2_optimal_threshold(y_val, proba)
    y_pred = (proba >= thresh).astype(int)
    return {
        "f2": fbeta_score(y_val, y_pred, beta=2),
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred),
        "threshold": thresh,
    }

results = []

# Baseline reference (M1-style) on train2, evaluated on val, for comparison
m1 = lgb.LGBMClassifier(**{**LGB_PARAMS, "is_unbalance": True})
m1.fit(X_train2, y_train2, categorical_feature=CATEGORICAL_COLS)
m1_val = eval_on_val(m1)
print(f"\n[Reference] M1 baseline on val: F2={m1_val['f2']:.4f} P={m1_val['precision']:.4f} R={m1_val['recall']:.4f}")

param_variants = [
    {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.05, "reg_lambda": 0.0},
    {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.03, "reg_lambda": 1.0},
]

for mult in [1, 3, 5, 8]:
    X_aug, y_aug = get_augmented(mult)
    weights_aug = compute_chl_weights(X_aug["amt"])
    for use_unbalance in [False, True]:
        for pv in param_variants:
            params = dict(LGB_PARAMS)
            params.update(pv)
            if use_unbalance:
                params["is_unbalance"] = True
            t0 = time.time()
            model = lgb.LGBMClassifier(**params, n_jobs=-1)
            model.fit(X_aug, y_aug, sample_weight=weights_aug, categorical_feature=CATEGORICAL_COLS)
            r = eval_on_val(model)
            r.update({"mult": mult, "is_unbalance": use_unbalance, **pv})
            results.append(r)
            print(f"mult={mult} unbal={use_unbalance} n_est={pv['n_estimators']} "
                  f"leaves={pv['num_leaves']} lr={pv['learning_rate']} reg_l={pv['reg_lambda']} "
                  f"-> F2={r['f2']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"({time.time()-t0:.1f}s)", flush=True)

res_df = pd.DataFrame(results).sort_values("f2", ascending=False)
res_df.to_csv("/home/claude/tune_results.csv", index=False)
print("\n=== Top 10 configs by validation F2 ===")
print(res_df.head(10).to_string(index=False))
print(f"\nReference M1 val F2: {m1_val['f2']:.4f}")
print(f"Best M4 config val F2: {res_df.iloc[0]['f2']:.4f}")
