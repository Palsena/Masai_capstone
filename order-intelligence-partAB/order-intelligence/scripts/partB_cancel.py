"""Part B Stage 2: Cancellation-risk classifier, leakage audit, CV comparison, cost tuning, and SHAP.

Run from repository root:
    python scripts/partB_cancel.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
    get_transformed_feature_names,
    make_feature_pipeline,
    make_preprocessor,
)

COST_FN = 120.0
COST_FP = 15.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_cost_per_1k(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true) * 1000.0)


def build_leaky_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    base = build_features(df, freq_counts=freq_counts)
    base["refund_issued"] = df["refund_issued"].astype(float).to_numpy()
    base["delivery_time_min"] = df["delivery_time_min"].astype(float).to_numpy()
    return base


def eval_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec_lib = float(precision_score(y_true, y_pred, zero_division=0))
    rec_lib = float(recall_score(y_true, y_pred, zero_division=0))
    f1_lib = float(f1_score(y_true, y_pred, zero_division=0))

    # Hand-computed verification from confusion matrix cells
    prec_hand = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec_hand = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_hand = (
        float(2.0 * prec_hand * rec_hand / (prec_hand + rec_hand))
        if (prec_hand + rec_hand) > 0
        else 0.0
    )
    assert abs(prec_hand - prec_lib) < 1e-12, f"Precision mismatch: {prec_hand} vs {prec_lib}"
    assert abs(rec_hand - rec_lib) < 1e-12, f"Recall mismatch: {rec_hand} vs {rec_lib}"
    assert abs(f1_hand - f1_lib) < 1e-12, f"F1 mismatch: {f1_hand} vs {f1_lib}"

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": prec_lib,
        "recall": rec_lib,
        "f1": f1_lib,
        "cost_per_1k": expected_cost_per_1k(y_true, y_pred),
    }


def main() -> None:
    os.chdir(REPO_ROOT)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df["cancelled"].astype(int).to_numpy()
    y_test = test_df["cancelled"].astype(int).to_numpy()

    freq_counts = compute_restaurant_freq(train_df)

    # 1. Imbalance diagnostics
    tr_pos = int((y_train == 1).sum())
    tr_neg = int((y_train == 0).sum())
    te_pos = int((y_test == 1).sum())
    te_neg = int((y_test == 0).sum())
    dummy_acc_train = float((y_train == 0).mean())
    dummy_acc_test = float((y_test == 0).mean())
    noskill_pr_train = float((y_train == 1).mean())
    noskill_pr_test = float((y_test == 1).mean())
    print(
        f"Class counts — Train: 0={tr_neg}, 1={tr_pos} ({noskill_pr_train:.4f}) | "
        f"Test: 0={te_neg}, 1={te_pos} ({noskill_pr_test:.4f})"
    )

    # 2. Leakage demonstration (with refund_issued and delivery_time_min)
    leaky_num_cols = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leaky_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                leaky_num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    leaky_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_leaky_features, kw_args={"freq_counts": freq_counts})),
            ("prep", leaky_prep),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    leaky_pipe.fit(train_df, y_train)
    leaky_test_probs = leaky_pipe.predict_proba(test_df)[:, 1]
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    print(f"Leaky LogisticRegression test ROC-AUC (with refund_issued & delivery_time_min): {leaky_roc_auc:.4f}")

    # 3. Logistic regression (default vs class_weight='balanced')
    lr_def = make_feature_pipeline(
        freq_counts, LogisticRegression(max_iter=1000, random_state=42), linear_family=True
    )
    lr_def.fit(train_df, y_train)
    lr_def_probs = lr_def.predict_proba(test_df)[:, 1]
    lr_def_preds = lr_def.predict(test_df)
    lr_def_metrics = eval_binary_metrics(y_test, lr_def_preds)
    print(
        f"Hand-computed precision/recall/F1 assertion passed for default LR "
        f"(P={lr_def_metrics['precision']:.4f}, R={lr_def_metrics['recall']:.4f}, F1={lr_def_metrics['f1']:.4f})."
    )

    lr_bal = make_feature_pipeline(
        freq_counts,
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        linear_family=True,
    )
    lr_bal.fit(train_df, y_train)
    lr_bal_preds = lr_bal.predict(test_df)
    lr_bal_metrics = eval_binary_metrics(y_test, lr_bal_preds)
    print(
        f"Hand-computed precision/recall/F1 assertion passed for balanced LR "
        f"(P={lr_bal_metrics['precision']:.4f}, R={lr_bal_metrics['recall']:.4f}, F1={lr_bal_metrics['f1']:.4f})."
    )

    # Pick 5 informative test orders (including high-prob and low-prob) to show class vs probability
    order_idx_5 = np.argsort(lr_def_probs)[::-1][[0, 1, 20, 500, -1]]
    five_orders_rows = []
    for idx in order_idx_5:
        five_orders_rows.append(
            {
                "order_id": int(test_df.iloc[idx]["order_id"]),
                "actual": int(y_test[idx]),
                "pred_prob": float(lr_def_probs[idx]),
                "pred_class_05": int(lr_def_preds[idx]),
            }
        )

    # 4. Five-approach stratified 5-fold CV comparison (same folds for all)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scale_pos = float(tr_neg / tr_pos)

    approaches: list[tuple[str, Any]] = [
        (
            "(a) Logistic Regression (default)",
            make_feature_pipeline(
                freq_counts, LogisticRegression(max_iter=1000, random_state=42), linear_family=True
            ),
        ),
        (
            "(b) Logistic Regression (class_weight='balanced')",
            make_feature_pipeline(
                freq_counts,
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
                linear_family=True,
            ),
        ),
        (
            "(c) Logistic Regression + SMOTE (imblearn Pipeline)",
            ImbPipeline(
                steps=[
                    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                    ("prep", make_preprocessor(linear_family=True)),
                    ("smote", SMOTE(random_state=42)),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "(d) Random Forest (class_weight='balanced')",
            make_feature_pipeline(
                freq_counts,
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
                linear_family=False,
            ),
        ),
        (
            "(e) XGBoost (scale_pos_weight)",
            make_feature_pipeline(
                freq_counts,
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
                linear_family=False,
            ),
        ),
    ]

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }
    cv_summary = []
    for name, pipe in approaches:
        res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_summary.append(
            {
                "approach": name,
                "pipe": pipe,
                "precision": float(res["test_precision"].mean()),
                "recall": float(res["test_recall"].mean()),
                "f1": float(res["test_f1"].mean()),
                "pr_auc": float(res["test_pr_auc"].mean()),
                "pr_auc_std": float(res["test_pr_auc"].std()),
                "roc_auc": float(res["test_roc_auc"].mean()),
            }
        )

    ranked_cv = sorted(cv_summary, key=lambda r: r["pr_auc"], reverse=True)
    best_approach = ranked_cv[0]
    second_approach = ranked_cv[1]
    pr_gap = best_approach["pr_auc"] - second_approach["pr_auc"]
    near_tie = pr_gap < best_approach["pr_auc_std"]
    print(
        f"Best approach by CV PR-AUC: {best_approach['approach']} "
        f"(PR-AUC={best_approach['pr_auc']:.4f} +/- {best_approach['pr_auc_std']:.4f}; "
        f"runner-up={second_approach['approach']} at {second_approach['pr_auc']:.4f}, near_tie={near_tie})"
    )

    # 5. Interpretable decision tree, pruning, and root Gini check
    dt_unpruned = make_feature_pipeline(
        freq_counts, DecisionTreeClassifier(criterion="gini", random_state=42), linear_family=False
    )
    dt_unpruned.fit(train_df, y_train)
    dt_unpruned_tr_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(train_df)[:, 1]))
    dt_unpruned_te_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(test_df)[:, 1]))

    dt_pruned = make_feature_pipeline(
        freq_counts,
        DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=42),
        linear_family=False,
    )
    dt_pruned.fit(train_df, y_train)
    dt_pruned_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(train_df)[:, 1]))
    dt_pruned_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(test_df)[:, 1]))

    p0 = tr_neg / len(y_train)
    p1 = tr_pos / len(y_train)
    gini_hand = float(1.0 - (p0 ** 2 + p1 ** 2))
    gini_lib = float(dt_pruned.named_steps["model"].tree_.impurity[0])
    assert abs(gini_hand - gini_lib) < 1e-9, f"Root Gini mismatch: {gini_hand} vs {gini_lib}"
    print(f"Root Gini check passed: hand={gini_hand:.9f}, library={gini_lib:.9f}, diff={abs(gini_hand - gini_lib):.3e}")

    tree_feat_names = get_transformed_feature_names(dt_pruned.named_steps["prep"])
    pruned_rules_text = export_text(
        dt_pruned.named_steps["model"], feature_names=tree_feat_names, max_depth=4
    )

    # 6. Threshold tuning by business cost using OOF probabilities on training set ONLY
    chosen_pipe = best_approach["pipe"]
    oof_probs = cross_val_predict(
        chosen_pipe, train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_rows = []
    for thr in thresholds:
        preds_thr = (oof_probs >= thr).astype(int)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "oof_cost_per_1k": expected_cost_per_1k(y_train, preds_thr),
                "oof_recall": float(recall_score(y_train, preds_thr, zero_division=0)),
                "oof_precision": float(precision_score(y_train, preds_thr, zero_division=0)),
            }
        )
    best_thr_row = min(sweep_rows, key=lambda r: r["oof_cost_per_1k"])
    best_threshold = float(best_thr_row["threshold"])
    print(
        f"Optimal OOF cost threshold: {best_threshold:.2f} "
        f"(OOF cost={best_thr_row['oof_cost_per_1k']:.2f} INR / 1,000 orders)"
    )

    # Fit chosen model on full training set and evaluate on test set
    chosen_pipe.fit(train_df, y_train)
    test_probs_chosen = chosen_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc_chosen = float(average_precision_score(y_test, test_probs_chosen))
    test_roc_auc_chosen = float(roc_auc_score(y_test, test_probs_chosen))

    test_metrics_opt = eval_binary_metrics(y_test, (test_probs_chosen >= best_threshold).astype(int))
    test_metrics_05 = eval_binary_metrics(y_test, (test_probs_chosen >= 0.50).astype(int))

    # Save threshold JSON and final pipeline joblib
    os.makedirs("models", exist_ok=True)
    thr_payload = {
        "model": best_approach["approach"],
        "threshold": best_threshold,
        "oof_cost_per_1k_inr": round(best_thr_row["oof_cost_per_1k"], 2),
        "cost_fn_inr": COST_FN,
        "cost_fp_inr": COST_FP,
    }
    Path("models/cancel_threshold.json").write_text(json.dumps(thr_payload, indent=2), encoding="utf-8")

    # Note: if SMOTE pipeline won, strip SMOTE for inference pipeline? Actually ImbPipeline skips samplers on predict/predict_proba!
    # Still, standard sklearn Pipeline or ImbPipeline both keep FunctionTransformer(build_features) as step 0 and support predict_proba cleanly.
    cancel_model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(chosen_pipe, cancel_model_path, compress=3)
    cancel_size_mb = cancel_model_path.stat().st_size / (1024 * 1024)
    cancel_sha = sha256_file(cancel_model_path)
    assert cancel_size_mb < 25.0, f"cancel_pipeline.joblib too large: {cancel_size_mb:.2f} MB"
    reloaded_cancel = joblib.load(cancel_model_path)
    assert np.allclose(reloaded_cancel.predict_proba(test_df.head(5))[:, 1], test_probs_chosen[:5], atol=1e-6)
    print(f"Saved {cancel_model_path} ({cancel_size_mb:.3f} MB, SHA-256={cancel_sha[:16]}...)")

    # 7. SHAP explanations on XGBoost model
    xgb_pipe = make_feature_pipeline(
        freq_counts,
        XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        linear_family=False,
    )
    xgb_pipe.fit(train_df, y_train)
    xgb_model = xgb_pipe.named_steps["model"]
    X_test_xgb = xgb_pipe.named_steps["prep"].transform(
        xgb_pipe.named_steps["features"].transform(test_df)
    )
    xgb_feat_names = get_transformed_feature_names(xgb_pipe.named_steps["prep"])
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    xgb_test_margins = xgb_model.predict(X_test_xgb, output_margin=True)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_xgb)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_feat_names).sort_values(
        ascending=False
    )
    top5_shap = mean_abs_shap.head(5)

    # Three test orders: highest risk, median risk, lowest risk
    sorted_risk_idx = np.argsort(xgb_test_probs)
    idx_low = int(sorted_risk_idx[0])
    idx_med = int(sorted_risk_idx[len(sorted_risk_idx) // 2])
    idx_high = int(sorted_risk_idx[-1])

    shap_case_rows = []
    for label, idx in [("Highest risk", idx_high), ("Median risk", idx_med), ("Lowest risk", idx_low)]:
        sv = shap_values[idx]
        raw_margin = float(xgb_test_margins[idx])
        reconstructed = float(base_value + sv.sum())
        diff = abs(reconstructed - raw_margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label}: {reconstructed} vs {raw_margin}"
        top3_idx = np.argsort(np.abs(sv))[::-1][:3]
        top3_contribs = [(xgb_feat_names[j], float(sv[j])) for j in top3_idx]
        shap_case_rows.append(
            {
                "label": label,
                "order_id": int(test_df.iloc[idx]["order_id"]),
                "actual": int(y_test[idx]),
                "prob": float(xgb_test_probs[idx]),
                "raw_margin": raw_margin,
                "base_value": base_value,
                "reconstructed": reconstructed,
                "diff": diff,
                "top3": top3_contribs,
                "row": test_df.iloc[idx],
            }
        )
    print("SHAP additivity assertions passed for all 3 test orders (diff < 1e-4).")

    # Write reports/partB_cancel_risk.md
    lines: list[str] = []
    lines.append("# Part B, Stage 2: Cancellation-Risk Classifier\n")

    lines.append("## 1. Framing and Class-Imbalance Diagnostics\n")
    lines.append(
        "- **Positive class:** `cancelled == 1` (order cancelled before delivery).\n"
        f"- **Class counts (training set, $n = {len(y_train):,}$):** `0` (completed) = `{tr_neg:,}`, `1` (cancelled) = `{tr_pos:,}` (`{noskill_pr_train*100:.2f}%`).\n"
        f"- **Class counts (test set, $n = {len(y_test):,}$):** `0` (completed) = `{te_neg:,}`, `1` (cancelled) = `{te_pos:,}` (`{noskill_pr_test*100:.2f}%`).\n"
        f"- **Dummy ('never cancelled') accuracy:** `{dummy_acc_train*100:.2f}%` on train, `{dummy_acc_test*100:.2f}%` on test.\n"
        f"- **No-skill Precision-Recall AUC (positive rate):** `{noskill_pr_train:.4f}` on train, `{noskill_pr_test:.4f}` on test.\n"
        f"- **Why PR-AUC is preferred over accuracy and ROC-AUC:** Because ~93.5% of orders are completed, a trivial 'never cancelled' classifier achieves >93% accuracy while catching zero cancellations, and ROC-AUC can appear deceptively optimistic because its false-positive rate denominator is dominated by abundant true negatives. Precision-Recall AUC focuses directly on the rare positive class by measuring how much precision is preserved as recall increases, aligning with the operational cost of calling customers.\n"
    )

    lines.append("## 2. Leakage Audit with Evidence\n")
    lines.append(
        f"- **Leaky logistic regression test ROC-AUC (with `refund_issued` and `delivery_time_min` included):** **`{leaky_roc_auc:.4f}`** (reporting figure only).\n"
        "- **Why these columns leak:** `refund_issued` is recorded only after a cancellation or post-delivery dispute occurs (in the data generator, 100% of cancelled orders receive a refund vs. 1% of completed orders), and `delivery_time_min` is realised only after delivery finishes; neither exists at order confirmation time. Both columns are removed from all models below.\n"
    )
    lines.append("### Updated Leakage Register for Order-Time Cancellation Classification\n")
    lines.append("| Column | Disposition | Reason / Availability at Order Time |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `is_value_outlier` | Excluded / Replaced | Same as Stage 1 (`restaurant_id` -> `restaurant_freq` + restaurant table; `order_ts` -> cyclical hour + peak flag). |")
    lines.append("| `cancelled` | Excluded (target) | Classification target itself. |")
    lines.append("| `refund_issued` | Excluded (leaky) | Post-outcome refund flag; unavailable at order time (causes ~0.99+ spurious ROC-AUC). |")
    lines.append("| `delivery_time_min` | Excluded (leaky) | Actual realised delivery duration; unknown at order time. |")
    lines.append("| `prep_time_min` | **Kept** | Treated as live restaurant kitchen prep estimate at order time (consistent with Stage 1 and Part E). |")
    lines.append("| `rider_load` | **Kept** | Treated as live active-order rider load in the dispatch zone at order time (consistent with Stage 1 and Part E). |")
    lines.append("")

    lines.append("## 3. Baseline Logistic Regression (Default vs. Class-Weighted)\n")
    lines.append(
        "Both models use `OneHotEncoder(drop='first', handle_unknown='ignore')` and are evaluated on `data/test.csv` at threshold `0.50`. "
        "Hand-computed precision, recall, and F1 from confusion-matrix cells matched `scikit-learn` library values to within `1e-12`.\n"
    )
    lines.append("| Model (Threshold = 0.50) | TN | FP | FN | TP | Precision | Recall | F1 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Logistic Regression (default) | {lr_def_metrics['tn']:,} | {lr_def_metrics['fp']:,} | {lr_def_metrics['fn']:,} | {lr_def_metrics['tp']:,} | "
        f"{lr_def_metrics['precision']:.4f} | {lr_def_metrics['recall']:.4f} | {lr_def_metrics['f1']:.4f} |"
    )
    lines.append(
        f"| Logistic Regression (`class_weight='balanced'`) | {lr_bal_metrics['tn']:,} | {lr_bal_metrics['fp']:,} | {lr_bal_metrics['fn']:,} | {lr_bal_metrics['tp']:,} | "
        f"{lr_bal_metrics['precision']:.4f} | {lr_bal_metrics['recall']:.4f} | {lr_bal_metrics['f1']:.4f} |"
    )
    lines.append("")

    lines.append("### Predicted Probabilities vs. Hard Class Predictions (Five Test Orders, Default LR)\n")
    lines.append("| `order_id` | Actual `cancelled` | Predicted Probability `P(y=1)` | Hard Prediction (`>= 0.50`) |")
    lines.append("| ---: | :---: | ---: | :---: |")
    for r in five_orders_rows:
        lines.append(f"| {r['order_id']} | {r['actual']} | {r['pred_prob']:.4f} | {r['pred_class_05']} |")
    lines.append("")
    lines.append(
        "Even for elevated-risk orders (e.g., 25%–45% cancellation probability), the default 0.50 cutoff outputs class `0`, "
        "which hides substantial risk differentiation that predicted probabilities preserve for cost-aware thresholding.\n"
    )

    lines.append("## 4. Five-Approach Stratified 5-Fold Cross-Validation Comparison\n")
    lines.append(
        "All five approaches were evaluated on the exact same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` splits of `data/train.csv`. "
        "For approach (c), `SMOTE` runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled.\n"
    )
    lines.append("| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC (Mean) | CV PR-AUC (Fold SD) | CV ROC-AUC |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in cv_summary:
        mark = " **(selected)**" if r["approach"] == best_approach["approach"] else ""
        lines.append(
            f"| {r['approach']}{mark} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['pr_auc']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |"
        )
    lines.append("")
    tie_note = (
        f"The top two approaches (`{best_approach['approach']}` at `{best_approach['pr_auc']:.4f}` and "
        f"`{second_approach['approach']}` at `{second_approach['pr_auc']:.4f}`) differ by `{pr_gap:.4f}`, "
        f"which is smaller than one fold standard deviation (`{best_approach['pr_auc_std']:.4f}`) — a statistical near-tie. "
        f"Following the pre-committed selection rule (highest mean CV PR-AUC), we select **`{best_approach['approach']}`**."
        if near_tie
        else f"By highest mean CV PR-AUC, we select **`{best_approach['approach']}`** (`{best_approach['pr_auc']:.4f}` vs. runner-up `{second_approach['pr_auc']:.4f}`)."
    )
    lines.append(f"**Selection decision:** {tie_note}\n")

    lines.append("## 5. Interpretable Decision Tree, Pruning, and Root Gini Check\n")
    lines.append(
        f"- **Root Gini impurity verification:** Hand-computed $1 - (p_0^2 + p_1^2) = {gini_hand:.9f}$ vs. "
        f"`tree_.impurity[0] = {gini_lib:.9f}` (abs diff `{abs(gini_hand - gini_lib):.3e} < 1e-9`, assertion passed).\n"
    )
    lines.append("| Tree Configuration | Train PR-AUC | Test PR-AUC | Train - Test Gap |")
    lines.append("| :--- | ---: | ---: | ---: |")
    lines.append(
        f"| Unpruned Decision Tree (`max_depth=None`) | {dt_unpruned_tr_pr:.4f} | {dt_unpruned_te_pr:.4f} | {dt_unpruned_tr_pr - dt_unpruned_te_pr:+.4f} |"
    )
    lines.append(
        f"| Pruned Decision Tree (`max_depth=4, min_samples_leaf=50`) | {dt_pruned_tr_pr:.4f} | {dt_pruned_te_pr:.4f} | {dt_pruned_tr_pr - dt_pruned_te_pr:+.4f} |"
    )
    lines.append("")
    lines.append(
        f"Pruning reduced the train–test PR-AUC overfitting gap from `{dt_unpruned_tr_pr - dt_unpruned_te_pr:.4f}` "
        f"to `{dt_pruned_tr_pr - dt_pruned_te_pr:.4f}` while raising test PR-AUC from `{dt_unpruned_te_pr:.4f}` to `{dt_pruned_te_pr:.4f}`.\n"
    )
    lines.append("### Pruned Decision Tree Rules (Depth <= 4)\n")
    lines.append("```text")
    lines.append(pruned_rules_text.strip())
    lines.append("```\n")

    lines.append("## 6. Cost-Sensitive Threshold Tuning (`FN = INR 120`, `FP = INR 15`)\n")
    lines.append(
        f"Sweeping thresholds `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities of `{best_approach['approach']}` "
        f"selected **`threshold = {best_threshold:.2f}`** (OOF expected cost `{best_thr_row['oof_cost_per_1k']:.2f}` INR per 1,000 orders), "
        f"saved to `models/cancel_threshold.json`. Below is the test-set evaluation (`PR-AUC = {test_pr_auc_chosen:.4f}`, `ROC-AUC = {test_roc_auc_chosen:.4f}`):\n"
    )
    lines.append("| Threshold | Expected Cost (INR / 1,000 orders) | Recall | Precision | TN | FP | FN | TP |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Cost-optimal (`{best_threshold:.2f}`, chosen on OOF) | {test_metrics_opt['cost_per_1k']:.2f} | "
        f"{test_metrics_opt['recall']:.4f} | {test_metrics_opt['precision']:.4f} | "
        f"{test_metrics_opt['tn']:,} | {test_metrics_opt['fp']:,} | {test_metrics_opt['fn']:,} | {test_metrics_opt['tp']:,} |"
    )
    lines.append(
        f"| Default (`0.50`) | {test_metrics_05['cost_per_1k']:.2f} | "
        f"{test_metrics_05['recall']:.4f} | {test_metrics_05['precision']:.4f} | "
        f"{test_metrics_05['tn']:,} | {test_metrics_05['fp']:,} | {test_metrics_05['fn']:,} | {test_metrics_05['tp']:,} |"
    )
    lines.append("")

    lines.append("## 7. SHAP Explanations (XGBoost TreeExplainer)\n")
    lines.append("### Global Feature Importance (Top 5 by Mean Absolute SHAP Value)\n")
    lines.append("| Rank | Feature | Mean `|SHAP|` (log-odds) |")
    lines.append("| :---: | :--- | ---: |")
    for rank, (feat, val) in enumerate(top5_shap.items(), start=1):
        lines.append(f"| {rank} | `{feat}` | {val:.4f} |")
    lines.append("")

    lines.append("### Local Explanations for Three Test Orders (Additivity Verified `< 1e-4`)\n")
    for c in shap_case_rows:
        t3_str = ", ".join(f"`{fn}` ({fv:+.4f})" for fn, fv in c["top3"])
        top_feat_name, top_feat_val = c["top3"][0]
        direction = "pushes cancellation risk sharply upward" if top_feat_val > 0 else "pulls cancellation risk downward"
        ops_sentence = (
            f"For order `{c['order_id']}` (predicted cancellation probability `{c['prob']*100:.1f}%`), "
            f"the primary driver `{top_feat_name}` ({top_feat_val:+.3f} log-odds) {direction}, "
            f"signalling {'an immediate proactive confirmation call' if c['prob'] >= best_threshold else 'standard automated dispatch without intervention'}."
        )
        lines.append(
            f"- **{c['label']} (`order_id={c['order_id']}`, actual `cancelled={c['actual']}`, `P={c['prob']:.4f}`):**\n"
            f"  - Base value = `{c['base_value']:+.4f}`, Top 3 contributions: {t3_str}.\n"
            f"  - Additivity check: `base + sum(SHAP) = {c['reconstructed']:+.6f}` vs. raw margin `{c['raw_margin']:+.6f}` (diff `{c['diff']:.3e} < 1e-4`).\n"
            f"  - *Operations summary:* {ops_sentence}\n"
        )

    lines.append("## 8. Saved Artefacts\n")
    lines.append(
        f"- **`models/cancel_pipeline.joblib`:** `{cancel_size_mb:.3f}` MB (under 25 MB limit; SHA-256 `{cancel_sha}`), "
        "starting with `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})` and verified on 5 test rows.\n"
        "- **`models/cancel_threshold.json`:** Stores the OOF-tuned threshold and business cost parameters.\n"
    )

    Path("reports/partB_cancel_risk.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote reports/partB_cancel_risk.md")


if __name__ == "__main__":
    main()
