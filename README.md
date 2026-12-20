# Rethinking GAN-Based Oversampling for Credit Card Fraud Detection

A four-model ablation study asking a simple question: **does GAN-based oversampling actually help credit card fraud detection, or is something else doing the work?**

The short answer from these experiments is a negative result. CTGAN oversampling adds little or nothing over a properly tuned LightGBM baseline. A simple amount-based cost-weighting scheme (CHL) gives the real improvement.

---

## Models compared

| ID | Model | What it does |
|----|-------|--------------|
| **M1** | Baseline | LightGBM with `is_unbalance=True` |
| **M2** | CTGAN | CTGAN-generated synthetic fraud rows added to training data, then LightGBM |
| **M3** | CHL | LightGBM with dynamic logarithmic cost weighting, no synthetic data |
| **M4** | Hybrid | CTGAN oversampling and CHL weighting combined, then LightGBM |

### CHL (dynamic log cost-weighting)

Each training transaction gets a weight based on its amount, normalized to a mean of 1:

```
w_i      = 1 + log(1 + amt_i)
w_i_norm = w_i / mean(w)
```

Larger transactions therefore matter more during training, which matches the real cost of missing a high-value fraud.

### CTGAN oversampling

CTGAN is trained on the fraud class only (50 epochs, batch size 500, generator and discriminator learning rate 2e-4). It then generates as many synthetic fraud rows as there are real ones (100% augmentation). Synthetic continuous columns are clipped to valid ranges (for example `amt >= 0`, `hour` in `[0, 23]`).

---

## Results

All metrics are computed on a stratified 20% held-out test split (111,144 transactions, 429 frauds), with each model evaluated at its own F2-optimal decision threshold.

| Model | Precision | Recall | F1 | F2 | AUC-PR | ROC-AUC | FP | FN |
|-------|-----------|--------|----|----|--------|---------|----|----|
| M1 Baseline | 0.814 | 0.895 | 0.852 | 0.878 | 0.929 | 0.997 | 88 | 45 |
| M2 CTGAN | 0.847 | 0.890 | 0.868 | 0.881 | 0.931 | 0.999 | 69 | 47 |
| **M3 CHL** | **0.881** | **0.914** | **0.897** | **0.907** | **0.947** | **0.999** | **53** | **37** |
| M4 Hybrid | 0.806 | 0.900 | 0.850 | 0.879 | 0.929 | 0.999 | 93 | 43 |

**McNemar test, M1 vs M4:** b = 51, c = 54, χ² = 0.038, p = 0.845. M4 is not significantly different from the baseline, and its false positives went up by about 5.7% (88 to 93).

### Key findings

- **M3 (CHL) is the best model on every metric**, with the highest precision, recall, F1, F2 and AUC-PR.
- **CTGAN oversampling gives only marginal gains** over the baseline (M2), and combining it with CHL (M4) removes the benefit of CHL entirely.
- The improvement comes from cost-aware weighting, not from synthetic data.

### Plots

| | |
|---|---|
| ![Metric comparison](metric_comparison_all_models.png) | ![PR curves](pr_curves_all_models.png) |
| Metric comparison across all four models | Precision-recall curves |
| ![Confusion matrix M4](confusion_matrix_M4_Hybrid.png) | ![Feature importance M4](feature_importance_M4_Hybrid.png) |
| Confusion matrix for M4 | Feature importance for M4 |

---

## Dataset

Credit card transaction data with a fraud rate of about 0.39% (555,719 rows, 2,145 frauds). Place the CSV at `data/fraud_test.csv`. The dataset is not included in this repository because of its size.

Features used:

- **Categorical:** `category`, `gender`, `state`
- **Numeric:** `amt`, `city_pop`, `lat`, `long`, `merch_lat`, `merch_long`, `unix_time`
- **Engineered:** `hour` (from transaction time), `age` (from date of birth)

---

## Repository contents

| File | Purpose |
|------|---------|
| `fraud_pipeline.py` | Full pipeline: trains M1 to M4, evaluates, plots, runs McNemar test |
| `tune_m4_hyperparameter_search.py` | Searches CTGAN oversampling ratio and LightGBM settings for M4 on a validation split |
| `results_summary.json` | All metrics, confusion matrices and the McNemar result |
| `results_table.csv` | Metrics table for all four models |
| `*.png` | Generated plots |

---

## Setup and usage

```bash
pip install numpy pandas scikit-learn scipy matplotlib lightgbm ctgan
```

Run the full pipeline:

```bash
python fraud_pipeline.py --data data/fraud_test.csv --outdir ./results
```

This writes the metrics, confusion matrices, ROC curves, PR curves, the metric comparison chart, M4 feature importances, `results_summary.json` and `results_table.csv` to the output folder.

Run the M4 hyperparameter search (edit `DATA_PATH` and the output path at the top of the script first):

```bash
python tune_m4_hyperparameter_search.py
```

The search trains CTGAN once, then evaluates several oversampling multipliers (1x, 3x, 5x, 8x) and LightGBM configurations on a validation split carved out of the training data, so the test set stays untouched.

---

## Methodology notes

- **Split:** stratified 80/20 train/test, `random_state=42`.
- **Threshold selection:** each model's decision threshold is chosen to maximize F2 using `precision_recall_curve`. In `fraud_pipeline.py` this is done on the test set, so the reported precision, recall, F1 and F2 are optimistic for every model alike. AUC-PR and ROC-AUC are threshold-independent. The tuning script selects thresholds on a separate validation split instead.
- **LightGBM settings:** 300 trees, 63 leaves, learning rate 0.03, `reg_lambda=1.0`.
- **Class imbalance:** the fraud rate is very low, so AUC-PR and F2 are more informative than accuracy or ROC-AUC.

---

## Authors

Aryan and Ayush Kumar

## License

Add a license of your choice (for example MIT) before making the repository public.
