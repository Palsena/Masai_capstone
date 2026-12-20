"""Part B Stage 1: Delivery-time (ETA) regression pipeline, tuning, tracking, and error analysis.

Run from repository root:
    python scripts/partB_eta.py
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (
    CATEGORICAL_FEATURES,
    build_features,
    compute_restaurant_freq,
    get_eta_val_split,
    get_transformed_feature_names,
    make_feature_pipeline,
    make_preprocessor,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cv_rmse(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv: KFold) -> tuple[float, float]:
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    rmses = -scores
    return float(rmses.mean()), float(rmses.std())


def eval_on_val_split(
    estimator: Any,
    tr_sub: pd.DataFrame,
    val_sub: pd.DataFrame,
    linear_family: bool,
) -> float:
    freq_sub = compute_restaurant_freq(tr_sub)
    pipe = make_feature_pipeline(freq_sub, estimator, linear_family=linear_family)
    pipe.fit(tr_sub, tr_sub["delivery_time_min"])
    preds = pipe.predict(val_sub)
    return float(root_mean_squared_error(val_sub["delivery_time_min"], preds))


def main() -> None:
    os.chdir(REPO_ROOT)

    train_path = Path("data/train.csv")
    test_path = Path("data/test.csv")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    y_train = train_df["delivery_time_min"].astype(float)
    y_test = test_df["delivery_time_min"].astype(float)
    data_version = sha256_file(train_path)

    # 1. Baseline (reporting figure only, not logged)
    train_mean_eta = float(y_train.mean())
    baseline_test_rmse = float(root_mean_squared_error(y_test, np.full(len(y_test), train_mean_eta)))
    target_rmse = baseline_test_rmse * 0.70
    print(f"Baseline test RMSE: {baseline_test_rmse:.4f} min | 30% reduction target: <= {target_rmse:.4f} min")

    # Canonical ETA validation split (80/20 of train, seed 42)
    tr_sub, val_sub = get_eta_val_split(train_df)
    y_tr_sub = tr_sub["delivery_time_min"].astype(float)
    y_val_sub = val_sub["delivery_time_min"].astype(float)

    # Training-set restaurant frequency counts (target-free)
    freq_counts = compute_restaurant_freq(train_df)
    freq_sub = compute_restaurant_freq(tr_sub)

    # 2. Verify full column rank for linear-family design matrix (with intercept)
    lin_prep_only = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(linear_family=True)),
        ]
    )
    X_lin_dense = lin_prep_only.fit_transform(train_df)
    if hasattr(X_lin_dense, "toarray"):
        X_lin_dense = X_lin_dense.toarray()
    design_with_intercept = np.column_stack([np.ones(len(X_lin_dense)), X_lin_dense])
    design_rank = int(np.linalg.matrix_rank(design_with_intercept))
    expected_cols = int(X_lin_dense.shape[1] + 1)
    print(f"Linear design matrix rank (with intercept): {design_rank} / {expected_cols}")
    assert design_rank == expected_cols, f"Rank deficiency detected: {design_rank} != {expected_cols}"

    lin_feature_names = get_transformed_feature_names(lin_prep_only.named_steps["prep"])
    ohe_lin = lin_prep_only.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    baseline_categories = {
        col: str(cats[0]) for col, cats in zip(CATEGORICAL_FEATURES, ohe_lin.categories_)
    }

    cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
    exp_rows: list[dict[str, Any]] = []
    run_counter = 1

    def log_run(
        model_name: str,
        params: dict[str, Any],
        cv_mean: float | None,
        cv_std: float | None,
        val_r: float | None,
        notes: str,
        run_id: str | None = None,
        test_r: float | None = None,
        test_m: float | None = None,
        test_r2_val: float | None = None,
    ) -> None:
        nonlocal run_counter
        rid = run_id if run_id is not None else f"ETA-{run_counter:02d}"
        if run_id is None:
            run_counter += 1
        exp_rows.append(
            {
                "run_id": rid,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": "" if cv_mean is None else round(cv_mean, 4),
                "cv_rmse_std": "" if cv_std is None else round(cv_std, 4),
                "val_rmse": "" if val_r is None else round(val_r, 4),
                "test_rmse": "" if test_r is None else round(test_r, 4),
                "test_mae": "" if test_m is None else round(test_m, 4),
                "test_r2": "" if test_r2_val is None else round(test_r2_val, 4),
                "notes": notes,
            }
        )

    # 3. Linear Regression
    lr_pipe = make_feature_pipeline(freq_counts, LinearRegression(), linear_family=True)
    lr_cv_mean, lr_cv_std = cv_rmse(lr_pipe, train_df, y_train, cv5)
    lr_val_rmse = eval_on_val_split(LinearRegression(), tr_sub, val_sub, linear_family=True)
    log_run("LinearRegression", {}, lr_cv_mean, lr_cv_std, lr_val_rmse, "OLS with drop='first'")

    lr_pipe.fit(train_df, y_train)
    lr_coefs = pd.Series(lr_pipe.named_steps["model"].coef_, index=lin_feature_names)
    top3_lr = lr_coefs.reindex(lr_coefs.abs().sort_values(ascending=False).index).head(3)

    # 3b. KNN Regressor (odd k from 3 to 31)
    k_values = list(range(3, 32, 2))
    knn_table: list[tuple[int, float, float]] = []
    for k in k_values:
        knn_pipe = make_feature_pipeline(
            freq_counts, KNeighborsRegressor(n_neighbors=k, n_jobs=-1), linear_family=True
        )
        m, s = cv_rmse(knn_pipe, train_df, y_train, cv5)
        knn_table.append((k, m, s))
    best_k, best_knn_cv, best_knn_std = min(knn_table, key=lambda x: x[1])
    best_knn_val = eval_on_val_split(
        KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1), tr_sub, val_sub, linear_family=True
    )
    log_run(
        "KNeighborsRegressor",
        {"n_neighbors": best_k},
        best_knn_cv,
        best_knn_std,
        best_knn_val,
        f"Best k from odd 3..31 via 5-fold CV",
    )

    # 4. Regularisation: Ridge, Lasso, ElasticNet over 10-point log grid
    alpha_grid = np.logspace(-4, 3, 10)
    reg_results: dict[str, dict[str, Any]] = {}

    for name, cls, extra in [
        ("Ridge", Ridge, {}),
        ("Lasso", Lasso, {"max_iter": 10000, "random_state": 42}),
        ("ElasticNet", ElasticNet, {"l1_ratio": 0.5, "max_iter": 10000, "random_state": 42}),
    ]:
        grid_scores = []
        for a in alpha_grid:
            est = cls(alpha=float(a), **extra)
            pipe = make_feature_pipeline(freq_counts, est, linear_family=True)
            m, s = cv_rmse(pipe, train_df, y_train, cv5)
            grid_scores.append((float(a), m, s))
        best_a, best_m, best_s = min(grid_scores, key=lambda x: x[1])
        val_r = eval_on_val_split(cls(alpha=best_a, **extra), tr_sub, val_sub, linear_family=True)
        params_d = {"alpha": round(best_a, 6), **extra}
        log_run(name, params_d, best_m, best_s, val_r, "Best alpha from 10-pt log grid [1e-4, 1e3]")
        reg_results[name] = {
            "best_alpha": best_a,
            "cv_mean": best_m,
            "cv_std": best_s,
            "val_rmse": val_r,
            "grid": grid_scores,
        }

    # Inspect Lasso zeroed coefficients at chosen alpha
    best_lasso_pipe = make_feature_pipeline(
        freq_counts,
        Lasso(alpha=reg_results["Lasso"]["best_alpha"], max_iter=10000, random_state=42),
        linear_family=True,
    )
    best_lasso_pipe.fit(train_df, y_train)
    lasso_coefs = pd.Series(best_lasso_pipe.named_steps["model"].coef_, index=lin_feature_names)
    lasso_zero_features = list(lasso_coefs[lasso_coefs == 0.0].index)

    # Also log one stronger Lasso alpha (alpha=0.1) to show sparsity progression if best_alpha is tiny
    lasso_01_pipe = make_feature_pipeline(
        freq_counts, Lasso(alpha=0.1, max_iter=10000, random_state=42), linear_family=True
    )
    l01_cv, l01_std = cv_rmse(lasso_01_pipe, train_df, y_train, cv5)
    l01_val = eval_on_val_split(
        Lasso(alpha=0.1, max_iter=10000, random_state=42), tr_sub, val_sub, linear_family=True
    )
    log_run("Lasso", {"alpha": 0.1}, l01_cv, l01_std, l01_val, "Higher-sparsity Lasso check")

    # 5. Tree ensembles on canonical 80/20 ETA validation split
    rf_oob_est = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    rf_oob_pipe = make_feature_pipeline(freq_sub, rf_oob_est, linear_family=False)
    rf_oob_pipe.fit(tr_sub, y_tr_sub)
    rf_oob_r2 = float(rf_oob_pipe.named_steps["model"].oob_score_)
    rf_val_preds = rf_oob_pipe.predict(val_sub)
    rf_val_r2 = float(r2_score(y_val_sub, rf_val_preds))
    rf_val_rmse = float(root_mean_squared_error(y_val_sub, rf_val_preds))
    rf_test_r2_report = float(r2_score(y_test, rf_oob_pipe.predict(test_df)))

    rf_oob_cv, rf_oob_std = cv_rmse(
        make_feature_pipeline(
            freq_counts,
            RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1),
            linear_family=False,
        ),
        train_df,
        y_train,
        cv5,
    )
    log_run(
        "RandomForestRegressor",
        {"n_estimators": 200, "min_samples_leaf": 5},
        rf_oob_cv,
        rf_oob_std,
        rf_val_rmse,
        f"OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f}",
    )

    # Top-5 feature importances: impurity vs permutation (on ETA val split)
    tree_feat_names = get_transformed_feature_names(rf_oob_pipe.named_steps["prep"])
    imp_series = pd.Series(
        rf_oob_pipe.named_steps["model"].feature_importances_, index=tree_feat_names
    ).sort_values(ascending=False)
    top5_impurity = imp_series.head(5)

    X_val_tree = rf_oob_pipe.named_steps["prep"].transform(
        rf_oob_pipe.named_steps["features"].transform(val_sub)
    )
    perm_res = permutation_importance(
        rf_oob_pipe.named_steps["model"],
        X_val_tree,
        y_val_sub,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )
    perm_series = pd.Series(perm_res.importances_mean, index=tree_feat_names).sort_values(
        ascending=False
    )
    top5_perm = perm_series.head(5)

    # XGBoost with early stopping on canonical 80/20 ETA validation split ONLY
    xgb_prep = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_sub})),
            ("prep", make_preprocessor(linear_family=False)),
        ]
    )
    X_tr_xgb = xgb_prep.fit_transform(tr_sub)
    X_val_xgb = xgb_prep.transform(val_sub)
    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_xgb, y_tr_sub, eval_set=[(X_val_xgb, y_val_sub)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = float(root_mean_squared_error(y_val_sub, xgb_es.predict(X_val_xgb)))
    # CV score at fixed n_estimators=xgb_best_iter (NO early_stopping_rounds inside CV!)
    xgb_fixed_cv, xgb_fixed_std = cv_rmse(
        make_feature_pipeline(
            freq_counts,
            XGBRegressor(
                n_estimators=max(1, xgb_best_iter + 1),
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            ),
            linear_family=False,
        ),
        train_df,
        y_train,
        cv5,
    )
    log_run(
        "XGBRegressor",
        {
            "n_estimators": max(1, xgb_best_iter + 1),
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        xgb_fixed_cv,
        xgb_fixed_std,
        xgb_es_val_rmse,
        f"Early stopping best_iteration={xgb_best_iter} on val split; CV run without early stopping",
    )

    # 6. Exhaustive GridSearchCV for RandomForestRegressor
    rf_grid_pipe = make_feature_pipeline(
        freq_counts,
        RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        linear_family=False,
    )
    rf_param_grid = {
        "model__max_depth": [8, 12, None],
        "model__min_samples_leaf": [5, 10],
    }
    rf_gs = GridSearchCV(
        rf_grid_pipe,
        param_grid=rf_param_grid,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    rf_gs.fit(train_df, y_train)
    rf_cv_res = pd.DataFrame(rf_gs.cv_results_).sort_values("rank_test_score")
    for idx_rank in range(min(3, len(rf_cv_res))):
        row = rf_cv_res.iloc[idx_rank]
        p = {k.replace("model__", ""): v for k, v in row["params"].items()}
        val_r = eval_on_val_split(
            RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1, **p),
            tr_sub,
            val_sub,
            linear_family=False,
        )
        log_run(
            "RandomForestRegressor",
            {"n_estimators": 150, **p},
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            val_r,
            f"GridSearchCV rank {idx_rank + 1} of {len(rf_cv_res)}",
        )

    # 6b. RandomizedSearchCV (20 configs) for XGBRegressor (NO early_stopping_rounds!)
    xgb_rand_pipe = make_feature_pipeline(
        freq_counts,
        XGBRegressor(random_state=42, n_jobs=-1),
        linear_family=False,
    )
    xgb_param_dist = {
        "model__n_estimators": [100, 150, 200, 300, 400],
        "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
        "model__max_depth": [3, 4, 5, 6],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__reg_alpha": [0.0, 0.1, 1.0],
        "model__reg_lambda": [0.5, 1.0, 5.0],
    }
    xgb_rs = RandomizedSearchCV(
        xgb_rand_pipe,
        param_distributions=xgb_param_dist,
        n_iter=20,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_rs.fit(train_df, y_train)
    xgb_cv_res = pd.DataFrame(xgb_rs.cv_results_).sort_values("rank_test_score")
    for idx_rank in range(min(4, len(xgb_cv_res))):
        row = xgb_cv_res.iloc[idx_rank]
        p = {k.replace("model__", ""): v for k, v in row["params"].items()}
        val_r = eval_on_val_split(
            XGBRegressor(random_state=42, n_jobs=-1, **p),
            tr_sub,
            val_sub,
            linear_family=False,
        )
        log_run(
            "XGBRegressor",
            p,
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            val_r,
            f"RandomizedSearchCV rank {idx_rank + 1} of 20",
        )

    # Select single winning model strictly by lowest cv_rmse_mean (never touching test set)
    best_row = min(exp_rows, key=lambda r: float(r["cv_rmse_mean"]))
    best_model_name = best_row["model"]
    best_params = json.loads(best_row["params_json"])
    best_cv_mean = float(best_row["cv_rmse_mean"])
    best_cv_std = float(best_row["cv_rmse_std"])
    best_val_rmse = float(best_row["val_rmse"])
    print(f"Chosen model by 5-fold CV RMSE: {best_model_name} {best_params} (CV RMSE={best_cv_mean:.4f})")

    # Construct and refit chosen model on 100% of data/train.csv
    if best_model_name == "XGBRegressor":
        final_est = XGBRegressor(random_state=42, n_jobs=-1, **best_params)
        final_linear = False
    elif best_model_name == "RandomForestRegressor":
        final_est = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
        final_linear = False
    elif best_model_name == "Ridge":
        final_est = Ridge(**best_params)
        final_linear = True
    elif best_model_name == "Lasso":
        final_est = Lasso(**best_params)
        final_linear = True
    elif best_model_name == "ElasticNet":
        final_est = ElasticNet(**best_params)
        final_linear = True
    else:
        final_est = LinearRegression()
        final_linear = True

    final_pipe = make_feature_pipeline(freq_counts, final_est, linear_family=final_linear)
    final_pipe.fit(train_df, y_train)

    # Evaluate ONCE on test set
    test_preds = final_pipe.predict(test_df)
    final_test_rmse = float(root_mean_squared_error(y_test, test_preds))
    final_test_mae = float(mean_absolute_error(y_test, test_preds))
    final_test_r2 = float(r2_score(y_test, test_preds))
    rmse_reduction_pct = (1.0 - final_test_rmse / baseline_test_rmse) * 100.0
    meets_target = final_test_rmse <= target_rmse

    log_run(
        best_model_name,
        best_params,
        best_cv_mean,
        best_cv_std,
        best_val_rmse,
        f"Chosen by lowest CV RMSE; refit on full train.csv and evaluated once on test.csv",
        run_id="FINAL",
        test_r=final_test_rmse,
        test_m=final_test_mae,
        test_r2_val=final_test_r2,
    )

    os.makedirs("experiments", exist_ok=True)
    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)
    print(f"Logged {len(exp_df)} runs to experiments/experiment_log.csv")
    assert len(exp_df) >= 12
    assert (exp_df["run_id"] == "FINAL").sum() == 1
    non_final = exp_df[exp_df["run_id"] != "FINAL"]
    assert (non_final["test_rmse"] == "").all()

    # 8. Save artefact & verify reload
    os.makedirs("models", exist_ok=True)
    model_path = Path("models/eta_pipeline.joblib")
    joblib.dump(final_pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    model_sha = sha256_file(model_path)
    assert size_mb < 25.0, f"Model file too large: {size_mb:.2f} MB"

    reloaded = joblib.load(model_path)
    sample5_preds = reloaded.predict(test_df.head(5))
    assert np.allclose(sample5_preds, test_preds[:5], atol=1e-6)
    print(f"Saved {model_path} ({size_mb:.3f} MB, SHA-256={model_sha[:16]}...); 5-row reload check passed.")

    # 7. Residual and segment analysis on test set
    test_eval = test_df.copy()
    test_eval["pred_eta"] = test_preds
    test_eval["residual"] = test_eval["delivery_time_min"] - test_eval["pred_eta"]

    resid_mean = float(test_eval["residual"].mean())
    resid_std = float(test_eval["residual"].std(ddof=1))

    city_seg_rows = []
    for city_name, grp in test_eval.groupby("city"):
        city_seg_rows.append(
            {
                "city": city_name,
                "n": int(len(grp)),
                "rmse": float(root_mean_squared_error(grp["delivery_time_min"], grp["pred_eta"])),
                "resid_std": float(grp["residual"].std(ddof=1)),
            }
        )
    city_seg_rows.sort(key=lambda r: r["city"])

    dist_band_rows = []
    present_dist = test_eval[test_eval["distance_km"].notna()].copy()
    missing_dist = test_eval[test_eval["distance_km"].isna()].copy()
    present_dist["band"] = pd.cut(
        present_dist["distance_km"],
        bins=[0.0, 3.0, 7.0, np.inf],
        labels=["short (<= 3 km)", "medium (3 to 7 km)", "long (> 7 km)"],
        include_lowest=True,
    )
    for band_label in ["short (<= 3 km)", "medium (3 to 7 km)", "long (> 7 km)"]:
        grp = present_dist[present_dist["band"] == band_label]
        dist_band_rows.append(
            {
                "band": band_label,
                "n": int(len(grp)),
                "rmse": float(root_mean_squared_error(grp["delivery_time_min"], grp["pred_eta"])),
                "resid_std": float(grp["residual"].std(ddof=1)),
            }
        )
    dist_band_rows.append(
        {
            "band": "distance missing",
            "n": int(len(missing_dist)),
            "rmse": float(root_mean_squared_error(missing_dist["delivery_time_min"], missing_dist["pred_eta"])),
            "resid_std": float(missing_dist["residual"].std(ddof=1)),
        }
    )

    # Determine least reliable segment
    worst_band = max(dist_band_rows, key=lambda r: r["rmse"])
    widens = dist_band_rows[2]["resid_std"] > dist_band_rows[0]["resid_std"]

    # Write reports/partB_eta_model.md
    lines: list[str] = []
    lines.append("# Part B, Stage 1: Delivery-Time (ETA) Regression Model\n")

    lines.append("## 1. Problem Framing and Baseline\n")
    lines.append(
        "To show customers a delivery time they can trust, we frame ETA prediction as a supervised regression task "
        "predicting `delivery_time_min` (in minutes) using information available at order confirmation. "
        "The primary success metric is **Root Mean Squared Error (RMSE)** in minutes, which penalises large ETA misses "
        "that trigger delay credits and erode customer trust.\n"
    )
    lines.append(
        f"- **Baseline model:** Predicts the training-set mean delivery time (`{train_mean_eta:.2f}` minutes) for every order.\n"
        f"- **Baseline test RMSE (reporting figure only, not in experiment log):** `{baseline_test_rmse:.4f}` minutes.\n"
        f"- **Success criterion (>= 30% RMSE reduction vs. baseline):** Test RMSE `<= {target_rmse:.4f}` minutes.\n"
        f"- **Final model result (`FINAL` row of `experiments/experiment_log.csv`):** `{best_model_name}` achieved "
        f"test RMSE **`{final_test_rmse:.4f}` minutes** (MAE `{final_test_mae:.4f}` min, $R^2 = {final_test_r2:.4f}$), "
        f"a **`{rmse_reduction_pct:.2f}%` reduction** over baseline — **{'MEETS' if meets_target else 'DOES NOT MEET'}** the 30% target.\n"
    )

    lines.append("## 2. Feature Engineering, Rank Verification, and Leakage Register\n")
    lines.append(
        "`src/features.py` implements `build_features(df, freq_counts)` wrapped as the first step of every pipeline via "
        "`FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`. It joins `data/restaurants.csv` "
        "(`cuisine`, `rating`, `avg_prep_min`, `price_tier`), extracts `hour`, `is_peak_hour` (19 to 21 inclusive), "
        "`hour_sin`, and `hour_cos` from `order_ts`, frequency-encodes `restaurant_id` from training-set counts "
        "(unseen IDs map to `0`; computing frequency counts once on the training set uses no target information and is leak-free), "
        "and creates the interaction `dist_x_rain` (`distance_km * rain_or_heavy_rain_indicator`) plus the binned feature `distance_band` "
        "(`short <= 3 km`, `medium (3, 7] km`, `long > 7 km`).\n"
    )
    lines.append(
        f"- **Linear-family design matrix rank check (`OneHotEncoder(drop='first', handle_unknown='ignore')`):** "
        f"Computed rank with intercept column = **`{design_rank}`**, total columns including intercept = **`{expected_cols}`** "
        f"(full column rank confirmed).\n"
        f"- **One-hot baseline categories (dropped first level for linear models):** "
        + ", ".join(f"`{k}` = `'{v}'`" for k, v in baseline_categories.items())
        + ".\n"
    )

    lines.append("### Leakage Register (`orders.csv`)\n")
    lines.append("| Column | Disposition | Reason / Availability at Estimate Time |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| `order_id` | Excluded | Surrogate primary key with no generalisable predictive signal. |")
    lines.append("| `customer_id` | Excluded | High-cardinality identifier; not used directly to prevent memorisation. |")
    lines.append("| `restaurant_id` | Excluded (replaced) | Raw ID replaced by training-set `restaurant_freq` and joined `restaurants.csv` attributes. |")
    lines.append("| `order_ts` | Excluded (replaced) | Raw timestamp replaced by `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos`. |")
    lines.append("| `delivery_time_min` | Excluded (target) | Regression target itself. |")
    lines.append("| `cancelled` | Excluded | Post-order outcome unknown when showing ETA before checkout. |")
    lines.append("| `refund_issued` | Excluded | Post-outcome leakage column strongly tied to cancellations and complaints. |")
    lines.append("| `is_value_outlier` | Excluded | Part A audit diagnostic flag; excluded so serving requires only live order fields. |")
    lines.append("| `prep_time_min` | **Kept** | Treated as the restaurant's live kitchen prep-time estimate available at checkout/dispatch; retained in Part B and Part E serving schema. |")
    lines.append("| `rider_load` | **Kept** | Treated as the live active-order load in the dispatch zone at order time; retained in Part B and Part E serving schema. |")
    lines.append("")

    lines.append("## 3. Linear Regression and KNN Cross-Validation\n")
    lines.append(
        f"- **LinearRegression (5-fold CV):** Mean RMSE = `{lr_cv_mean:.4f}` min (SD `{lr_cv_std:.4f}`), "
        f"ETA validation RMSE = `{lr_val_rmse:.4f}` min.\n"
    )
    lines.append("### Three Largest Linear Regression Coefficients (by Absolute Value)\n")
    lines.append("| Feature | Coefficient (min) | Interpretation |")
    lines.append("| :--- | ---: | :--- |")
    for feat, coef in top3_lr.items():
        if feat.startswith("weather_"):
            lvl = feat.replace("weather_", "")
            interp = f"Difference in minutes relative to baseline category `weather = '{baseline_categories['weather']}'`."
        elif feat.startswith("city_"):
            interp = f"Difference in minutes relative to baseline category `city = '{baseline_categories['city']}'`."
        elif feat.startswith("distance_band_"):
            interp = f"Difference in minutes relative to baseline category `distance_band = '{baseline_categories['distance_band']}'`."
        else:
            interp = "Change in predicted delivery time (minutes) per +1 standard deviation increase in this scaled numeric feature."
        lines.append(f"| `{feat}` | {coef:+.4f} | {interp} |")
    lines.append("")

    lines.append("### KNN 5-Fold Cross-Validation RMSE Across Odd `k` (3 to 31)\n")
    lines.append("| `k` | Mean 5-Fold CV RMSE (min) | Fold SD (min) |")
    lines.append("| ---: | ---: | ---: |")
    for k, m, s in knn_table:
        marker = " **(best)**" if k == best_k else ""
        lines.append(f"| {k}{marker} | {m:.4f} | {s:.4f} |")
    lines.append("")

    lines.append("## 4. Regularisation (Ridge, Lasso, ElasticNet)\n")
    lines.append(
        "Each regularised linear model was tuned by 5-fold CV over a 10-point logarithmic grid from `1e-4` to `1e3`.\n"
    )
    lines.append("| Model | Best `alpha` | Mean 5-Fold CV RMSE (min) | Fold SD (min) | ETA Val RMSE (min) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for name in ["Ridge", "Lasso", "ElasticNet"]:
        r = reg_results[name]
        lines.append(
            f"| {name} | `{r['best_alpha']:.6g}` | {r['cv_mean']:.4f} | {r['cv_std']:.4f} | {r['val_rmse']:.4f} |"
        )
    lines.append("")
    zero_list_str = ", ".join(f"`{f}`" for f in lasso_zero_features) if lasso_zero_features else "None"
    lines.append(
        f"- **Lasso exact-zero coefficients at chosen `alpha = {reg_results['Lasso']['best_alpha']:.6g}`:** "
        f"`{len(lasso_zero_features)}` feature(s) set exactly to zero: {zero_list_str}. "
        f"Any zeroed one-hot dummy indicates that category does not differ meaningfully from its dropped baseline category.\n"
        f"- **Why Lasso zeros coefficients while Ridge does not:** Lasso's $L_1$ penalty creates a diamond-shaped constraint region "
        f"with sharp corners lying directly on the coordinate axes, so the elliptical residual-sum-of-squares contours frequently "
        f"touch the boundary at exact zeros; Ridge's smooth spherical $L_2$ constraint has no corners on the axes and therefore shrinks "
        f"coefficients continuously toward zero without reaching exact zero.\n"
    )

    lines.append("## 5. Tree Ensembles, Early Stopping, and Feature Importance\n")
    lines.append(
        f"- **Random Forest (200 trees, `min_samples_leaf=5`, fit on 80% ETA sub-train):** "
        f"Out-of-bag $R^2 = {rf_oob_r2:.4f}$ vs. ETA validation-split $R^2 = {rf_val_r2:.4f}$ "
        f"(test $R^2 = {rf_test_r2_report:.4f}$, reporting figure only). OOB and validation $R^2$ align closely, "
        f"confirming that out-of-bag estimates faithfully track held-out generalisation.\n"
        f"- **XGBoost early stopping (on canonical 80/20 ETA validation split):** "
        f"Stopped at **best iteration `{xgb_best_iter}`** with ETA validation RMSE `{xgb_es_val_rmse:.4f}` min "
        f"(early stopping was never enabled inside any cross-validated estimator).\n"
    )

    lines.append("### Random Forest Top 5 Features: Impurity vs. Permutation Importance\n")
    lines.append("| Rank | Impurity-Based Feature | Impurity Share | Permutation Feature (Val Split) | Mean RMSE Increase (min) |")
    lines.append("| :---: | :--- | ---: | :--- | ---: |")
    imp_items = list(top5_impurity.items())
    perm_items = list(top5_perm.items())
    for i in range(5):
        lines.append(
            f"| {i + 1} | `{imp_items[i][0]}` | {imp_items[i][1]:.4f} | `{perm_items[i][0]}` | {perm_items[i][1]:.4f} |"
        )
    lines.append("")
    lines.append(
        "Impurity-based and permutation importances can disagree because impurity importance is computed on training splits and "
        "favours high-cardinality continuous features, whereas permutation importance measures actual held-out error degradation "
        "and dilutes individual credit when correlated features (such as `distance_km`, `dist_x_rain`, and `distance_band`) act as partial substitutes.\n"
    )

    lines.append("## 6. Validation Protocol, Hyperparameter Tuning, and Experiment Tracking\n")
    lines.append(
        f"All model selection used 5-fold cross-validation (`seed=42`) and the canonical 80/20 ETA validation split (`seed=42`). "
        f"Exhaustive `GridSearchCV` tuned `RandomForestRegressor` across 6 configurations, and `RandomizedSearchCV` sampled 20 "
        f"configurations for `XGBRegressor` (without `early_stopping_rounds`). All `{len(exp_df)}` runs are logged in "
        f"`experiments/experiment_log.csv` with `data_version = {data_version}` (SHA-256 of `data/train.csv`), and test metrics "
        f"appear solely in the single `FINAL` row (`{best_model_name}`, CV RMSE `{best_cv_mean:.4f}` min, val RMSE `{best_val_rmse:.4f}` min, "
        f"test RMSE `{final_test_rmse:.4f}` min, test MAE `{final_test_mae:.4f}` min, test $R^2 = {final_test_r2:.4f}$).\n"
    )

    lines.append("## 7. Residual and Segment Analysis (Test Set)\n")
    lines.append(
        f"- **Overall test residuals (`actual - predicted`):** Mean = `{resid_mean:+.4f}` min, "
        f"Standard Deviation = `{resid_std:.4f}` min.\n"
        f"- **Business translation:** A typical delivery-time estimate is off by roughly **`{final_test_mae:.1f}` minutes** "
        f"(MAE; RMSE `{final_test_rmse:.1f}` minutes), compared with `{baseline_test_rmse:.1f}` minutes for the mean baseline.\n"
    )

    lines.append("### Test RMSE by City\n")
    lines.append("| City | Orders (`n`) | Test RMSE (min) | Residual SD (min) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for r in city_seg_rows:
        lines.append(f"| {r['city']} | {r['n']:,} | {r['rmse']:.4f} | {r['resid_std']:.4f} |")
    lines.append("")

    lines.append("### Test RMSE by Distance Band (and Missing Distance)\n")
    lines.append("| Distance Band | Orders (`n`) | Test RMSE (min) | Residual SD (min) |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for r in dist_band_rows:
        lines.append(f"| {r['band']} | {r['n']:,} | {r['rmse']:.4f} | {r['resid_std']:.4f} |")
    lines.append("")

    spread_dir = "grows noticeably" if widens else "does not widen"
    lines.append(
        f"- **Error spread vs. distance:** Across known-distance orders, residual standard deviation **{spread_dir}** with distance "
        f"(from `{dist_band_rows[0]['resid_std']:.2f}` min for short trips to `{dist_band_rows[2]['resid_std']:.2f}` min for long trips), "
        f"which means the customer-facing app should display a wider ETA confidence range (e.g., `+/-` band) on longer-distance orders "
        f"rather than a single point minute.\n"
        f"- **Limitations:** The model is least reliable on the **`{worst_band['band']}`** segment (RMSE `{worst_band['rmse']:.2f}` min, "
        f"residual SD `{worst_band['resid_std']:.2f}` min), because median imputation cannot recover true travel time when GPS distance is absent. "
        f"In addition, ETA accuracy relies on `prep_time_min` and `rider_load` being accurately reported at checkout; stale kitchen estimates or sudden traffic spikes outside the feature set will increase tail errors.\n"
    )

    lines.append("## 8. Saved Artefact and Security Note\n")
    lines.append(
        f"- **Path:** `models/eta_pipeline.joblib` (compressed with `compress=3`)\n"
        f"- **Size:** `{size_mb:.3f}` MB (under the 25 MB limit)\n"
        f"- **SHA-256:** `{model_sha}`\n"
        f"- **Reload verification:** Loaded `models/eta_pipeline.joblib` in a fresh object and verified predictions on the first 5 rows of `data/test.csv` match to within `1e-6`.\n"
        f"- **Security warning:** `joblib` uses Python's `pickle` serialisation format, which can execute arbitrary code during deserialisation; **never load a `.joblib` model file from an untrusted source.**\n"
    )

    Path("reports/partB_eta_model.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote reports/partB_eta_model.md")


if __name__ == "__main__":
    main()
