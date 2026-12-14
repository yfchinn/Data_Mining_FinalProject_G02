"""Evaluate CatBoost, XGBoost and LightGBM with the shared temporal splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from sklearn.model_selection import ParameterSampler

from data_loading import DATE, KEYS, PROPOSED, PROPOSED_PATH, RFM, load_data
from metrics import ranking_metrics

ROOT = Path(__file__).resolve().parent
RAW = ("invoice_date", "country", "stock_code", "quantity", "price")
CATEGORICAL = ("country", "stock_code")
ACTIVITY_CHANGE = ("orders_30d_change", "spend_30d_change")
FEATURE_SETS = {
    "raw": RAW, "rfm": RFM, "raw-rfm": RAW + RFM, "proposed": PROPOSED,
    "proposed-no-activity-change": tuple(name for name in PROPOSED if name not in ACTIVITY_CHANGE),
}
FEATURE_LABELS = {
    "raw": "Raw", "rfm": "RFM", "raw-rfm": "Raw + RFM", "proposed": "Proposed",
    "proposed-no-activity-change": "Proposed without activity change",
}
MODEL_NAMES = {"catboost": "CatBoost", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
SEED = 42
GRID = {
    "iterations": [100, 300, 500],
    "depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 10],
}
XGB_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
LGBM_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [5, 7],
    "num_leaves": [7, 15, 31],
    "learning_rate": [0.01, 0.05, 0.1],
    "min_child_samples": [20, 50, 100],
}
GRIDS = {"catboost": GRID, "xgboost": XGB_GRID, "lightgbm": LGBM_GRID}
VERSIONS = {"catboost": catboost.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__}


def raw_features(keys, transactions):
    tx = pd.read_parquet(transactions, columns=["customer_id", "invoice", *RAW])
    # At the latest invoice timestamp, choose the greatest invoice ID, then the
    # first line by stock code, quantity, price and country in ascending order.
    tx = tx.sort_values(["invoice_date", "invoice", "stock_code", "quantity", "price", "country"],
                        ascending=[False, False, True, True, True, True])
    snapshots = []
    for date in sorted(keys[DATE].unique()):
        cutoff = date + pd.Timedelta(days=1)
        lines = tx.loc[tx["invoice_date"] < cutoff].drop_duplicates("customer_id")
        snapshots.append(lines[["customer_id", *RAW]].assign(**{DATE: date}))

    aligned = keys.merge(pd.concat(snapshots, ignore_index=True), on=KEYS,
                         how="left", validate="one_to_one")
    if aligned[list(RAW)].isna().any().any() or not aligned[KEYS].equals(keys):
        raise ValueError("Raw transaction features must cover and align with all requested snapshots")
    X = aligned[list(RAW)].copy()
    X["invoice_date"] = (X["invoice_date"] - pd.Timestamp("1970-01-01")).dt.total_seconds()
    return X


def evaluate(params, X_fit, y_fit, X_eval, y_eval, keys, args):
    categories = [name for name in CATEGORICAL if name in X_fit]
    if args.model == "xgboost":
        # Use the training fold's categories. Unseen values become missing at inference.
        dtypes = {name: X_fit[name].astype("category").dtype for name in categories}
        X_fit = X_fit.astype(dtypes)
        X_eval = X_eval.assign(**{
            name: X_eval[name].where(X_eval[name].isin(dtype.categories)).astype(dtype)
            for name, dtype in dtypes.items()
        })
        model = xgboost.XGBClassifier(
            **params, objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            enable_categorical=bool(categories), device="cpu", n_jobs=args.threads, random_state=SEED,
        )
    elif args.model == "lightgbm":
        categorical_types = dict.fromkeys(categories, "category")
        X_fit = X_fit.astype(categorical_types)
        X_eval = X_eval.astype(categorical_types)
        model = lightgbm.LGBMClassifier(
            **params, objective="binary", device_type="cpu", n_jobs=args.threads,
            random_state=SEED, deterministic=True, force_col_wise=True, verbosity=-1,
        )
    else:
        runtime = {"task_type": args.task_type, "thread_count": args.threads}
        if args.task_type == "GPU":
            runtime["devices"] = args.devices
        model = catboost.CatBoostClassifier(
            **params, loss_function="Logloss", cat_features=categories,
            random_seed=SEED, allow_writing_files=False, verbose=False, **runtime,
        )
    start = perf_counter()
    model.fit(X_fit, y_fit)
    fitted = perf_counter()
    scores = model.predict_proba(X_eval)[:, 1]
    elapsed = perf_counter() - fitted
    metrics = ranking_metrics(y_eval, scores, keys["customer_id"])
    stats = dict(**metrics, train_seconds=fitted - start, inference_seconds=elapsed)
    return scores, stats, model, X_eval


def rank_predictions(predictions, args):
    ranked = predictions.assign(
        model=f"{MODEL_NAMES[args.model]} + {FEATURE_LABELS[args.feature_set]}", seed=SEED,
    )
    ranked = ranked.sort_values([DATE, "y_score", "customer_id"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby(DATE).cumcount() + 1
    return ranked


def explain_final_model(args, model, X_train, X_test, test, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    started = perf_counter()
    reference_path = args.fixed_settings.with_name("predictions.parquet")
    reference = pd.read_parquet(reference_path, columns=[*KEYS, "y_true", "y_score"])
    aligned = test.keys.merge(reference, on=KEYS, how="left", validate="one_to_one")
    np.testing.assert_array_equal(aligned["y_true"], test.y)
    np.testing.assert_allclose(aligned["y_score"], scores, rtol=0, atol=1e-12)

    probability_scale = args.model == "lightgbm"
    if probability_scale:
        background = X_train.sample(n=100, random_state=SEED)
        explainer = shap.TreeExplainer(model, data=background, model_output="probability",
                                      feature_perturbation="interventional")
        values = explainer(X_test)
        np.testing.assert_allclose(values.base_values + values.values.sum(axis=1), scores,
                                   rtol=0, atol=1e-6)
        contributions = pd.DataFrame(values.values * 100, columns=X_test.columns)
        base_values = values.base_values * 100
        unit, base_column = "pp", "base_probability_pp"
        xlabel = "SHAP value (percentage points of predicted repurchase probability)"
        method = dict(model_output="probability", feature_perturbation="interventional",
                      background_rows=len(background), background_source="refit snapshots")
    else:
        categories = [name for name in CATEGORICAL if name in X_test]
        if args.model == "catboost":
            pool = catboost.Pool(X_test, cat_features=categories, thread_count=args.threads)
            values = model.get_feature_importance(pool, type="ShapValues", thread_count=args.threads)
        else:
            matrix = xgboost.DMatrix(X_test, enable_categorical=bool(categories), nthread=args.threads)
            values = model.get_booster().predict(matrix, pred_contribs=True)
        contributions = pd.DataFrame(values[:, :-1], columns=X_test.columns, dtype=float)
        base_values = values[:, -1].astype(float)
        margins = base_values + contributions.sum(axis=1)
        np.testing.assert_allclose(1 / (1 + np.exp(-margins)), scores, rtol=0, atol=2e-6)
        unit, base_column = "log_odds", "base_log_odds"
        xlabel = "SHAP value (log-odds of repurchase)"
        method = dict(model_output="log_odds", feature_perturbation="tree_path_dependent",
                      background_source="native tree paths")

    # Resample October customers while holding the model and background fixed.
    rng = np.random.default_rng(SEED)
    absolute = contributions.abs().to_numpy()
    repetitions = 2000
    bootstrap = np.array([
        absolute[rng.integers(len(test.y), size=len(test.y))].mean(axis=0)
        for _ in range(repetitions)
    ])
    low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    numeric = X_test.select_dtypes(include="number")
    direction = numeric.corrwith(contributions[numeric.columns], method="spearman")
    importance = f"mean_abs_shap_{unit}"
    summary = pd.DataFrame({
        "feature": X_test.columns,
        importance: absolute.mean(axis=0),
        f"ci95_low_{unit}": low,
        f"ci95_high_{unit}": high,
        "spearman_feature_vs_shap": direction.reindex(X_test.columns).to_numpy(),
    }).sort_values(importance, ascending=False)

    cases = test.keys.assign(y_true=test.y, y_score=scores,
                             absolute_error_pp=(test.y - scores).abs() * 100)
    named_contributions = contributions.add_prefix(f"shap_{unit}_")
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "feature_importance.csv", index=False)
    pd.concat([cases.assign(**{base_column: base_values}), named_contributions], axis=1).to_parquet(
        args.output / "contributions.parquet", index=False,
    )

    # Nominal inputs have no numeric ordering, so beeswarm shows them in gray.
    categorical_types = dict.fromkeys(X_test.columns.difference(numeric.columns), "category")
    plot_data = X_test.astype(categorical_types) if categorical_types else X_test.to_numpy()
    explanation = shap.Explanation(values=contributions.to_numpy(), base_values=base_values,
                                   data=plot_data, feature_names=X_test.columns.tolist())
    axis = shap.plots.beeswarm(explanation, max_display=X_test.shape[1], show=False)
    axis.set_xlabel(xlabel)
    axis.figure.savefig(args.output / "beeswarm.png", dpi=220, bbox_inches="tight")
    plt.close(axis.figure)
    if probability_scale:
        worst = cases.sort_values(["absolute_error_pp", "customer_id"], ascending=[False, True]).head(3)
        details = pd.concat([worst, X_test.loc[worst.index], named_contributions.loc[worst.index]], axis=1)
        details.to_csv(args.output / "largest_errors.csv", index=False)
        for number, (index, case) in enumerate(worst.iterrows(), 1):
            shap.plots.waterfall(explanation[index], max_display=X_test.shape[1], show=False)
            figure = plt.gcf()
            figure.axes[0].set_xlabel("Predicted repurchase probability (%)")
            figure.suptitle(f"Customer {case.customer_id} | observed {case.y_true} | predicted {case.y_score:.2%}",
                            y=1.02)
            figure.savefig(args.output / f"error_{number}.png", dpi=220, bbox_inches="tight")
            plt.close(figure)
        print(worst.to_string(index=False))

    settings = dict(
        fixed_settings=str(args.fixed_settings), reference_predictions=str(reference_path),
        features=list(X_test.columns), test_rows=len(test.y), refit_rows=len(X_train), seed=SEED,
        model=args.model, model_version=VERSIONS[args.model], feature_set=args.feature_set,
        shap_version=shap.__version__, **method,
        bootstrap_repetitions=repetitions, bootstrap_unit="October customer",
        bootstrap_interval="95% percentile, conditional on fixed model and background",
        elapsed_seconds=perf_counter() - started,
    )
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(summary.round(4).to_string(index=False))


def final_test(args, source, train, test, X_train, X_test):
    params = source["best_params"]
    scores, stats, model, prepared_test = evaluate(params, X_train, train.y, X_test, test.y, test.keys, args)
    if args.shap:
        explain_final_model(args, model, X_train, prepared_test, test, scores)
        return
    row = dict(split="test", fold=0, snapshot_date=test.keys[DATE].iloc[0], n=len(test.y),
               k=(len(test.y) + 9) // 10, positive_rate=test.y.mean(), **stats)
    predictions = test.keys.assign(y_true=test.y, y_score=scores, split="test", fold=0)
    settings = dict(source, fixed_settings=str(args.fixed_settings), evaluation="final_test",
                    task_type=args.task_type, threads=args.threads,
                    devices=args.devices if args.task_type == "GPU" else None,
                    refit_rows=len(train.y), refit_start=str(train.keys[DATE].min().date()),
                    refit_end=str(train.keys[DATE].max().date()), test_date=str(row["snapshot_date"].date()))
    monthly = pd.DataFrame([row])
    args.output.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(args.output / "monthly_summary.csv", index=False)
    rank_predictions(predictions, args).to_parquet(args.output / "predictions.parquet", index=False)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(monthly.to_string(index=False))


def run(args):
    grid = GRIDS[args.model]
    columns = FEATURE_SETS[args.feature_set]
    fixed = None
    if args.fixed_settings is not None:
        source = json.loads(args.fixed_settings.read_text(encoding="utf-8"))
        fixed = source["best_params"]
        if set(fixed) != set(grid):
            raise ValueError(f"Fixed settings for {args.model} must specify {', '.join(grid)}")
        if args.test and (
            tuple(source.get("features", ())) != columns or f"{args.model}_version" not in source
        ):
            raise ValueError("Final evaluation settings must match the selected model and feature set")
    proposed_sets = {"proposed", "proposed-no-activity-change"}
    feature_table = PROPOSED_PATH if args.feature_set in proposed_sets else None
    if feature_table is not None:
        data = load_data(feature_table, features=columns)
    else:
        data = load_data(features=RFM)
    train, val = (data.refit, data.test) if args.test else (data.train, data.val)
    features = pd.concat([train.X, val.X], ignore_index=True)
    if args.feature_set in {"raw", "raw-rfm"}:
        keys = pd.concat([train.keys, val.keys], ignore_index=True)
        features = pd.concat([raw_features(keys, args.transactions), features], axis=1)
    features = features[list(columns)]
    X_train = features.iloc[:len(train.y)]
    X_val = features.iloc[len(train.y):].reset_index(drop=True)

    if args.test:
        final_test(args, source, train, val, X_train, X_val)
        return

    trials, trial_predictions, parameters = [], {}, {}
    if fixed is None:
        candidates = list(ParameterSampler(grid, n_iter=args.trials, random_state=SEED))
    else:
        candidates = [fixed]
    for trial, params in enumerate(candidates, 1):
        parameters[trial] = params
        predictions = []
        for fold, (fit, valid) in enumerate(data.cv, 1):
            eval_keys, y = train.keys.iloc[valid], train.y.iloc[valid]
            scores, stats, _, _ = evaluate(params, X_train.iloc[fit], train.y.iloc[fit],
                                           X_train.iloc[valid], y, eval_keys, args)
            trials.append(dict(trial=trial, fold=fold, split="cv", **params,
                               snapshot_date=eval_keys[DATE].iloc[0], n=len(y),
                               k=(len(y) + 9) // 10, positive_rate=y.mean(), **stats))
            predictions.append(eval_keys.assign(y_true=y, y_score=scores, split="cv", fold=fold))
        trial_predictions[trial] = predictions
        lift = np.mean([row["lift_at_10"] for row in trials[-len(data.cv):]])
        print(f"Trial {trial}/{len(candidates)}: CV Lift@10% = {lift:.4f}", flush=True)

    search = pd.DataFrame(trials)
    # idxmax picks the first sampled trial if the mean Lift is tied.
    best = int(search.groupby("trial")["lift_at_10"].mean().idxmax())
    scores, stats, _, _ = evaluate(parameters[best], X_train, train.y, X_val, val.y, val.keys, args)
    validation = dict(trial=best, fold=0, split="val", **parameters[best],
                      snapshot_date=val.keys[DATE].iloc[0], n=len(val.y), k=(len(val.y) + 9) // 10,
                      positive_rate=val.y.mean(), **stats)
    cv = search.loc[search["trial"] == best]
    summary = cv.loc[:, "lift_at_10":].agg(["mean", "std"]).T
    monthly = pd.concat([cv, pd.DataFrame([validation])], ignore_index=True)
    val_predictions = val.keys.assign(y_true=val.y, y_score=scores, split="val", fold=0)
    predictions = pd.concat([*trial_predictions[best], val_predictions], ignore_index=True)
    predictions = rank_predictions(predictions, args)

    args.output.mkdir(parents=True, exist_ok=True)
    search.to_csv(args.output / "cv_search.csv", index=False)
    summary.to_csv(args.output / "cv_summary.csv", index_label="metric")
    monthly.to_csv(args.output / "monthly_summary.csv", index=False)
    predictions.to_parquet(args.output / "predictions.parquet", index=False)
    (args.output / "settings.json").write_text(json.dumps({
        "features": columns, "categorical_features": [name for name in CATEGORICAL if name in columns],
        "seed": SEED,
        "task_type": args.task_type, "threads": args.threads,
        "devices": args.devices if args.task_type == "GPU" else None,
        f"{args.model}_version": VERSIONS[args.model],
        "search_space": grid if args.fixed_settings is None else None,
        "trials": len(candidates), "best_trial": best, "best_params": parameters[best],
        "selection_metric": "mean CV lift_at_10" if args.fixed_settings is None else None,
        "fixed_settings": str(args.fixed_settings) if args.fixed_settings else None,
        "transactions": str(args.transactions) if args.feature_set in {"raw", "raw-rfm"} else None,
        "feature_table": str(feature_table) if feature_table is not None else None,
    }, indent=2) + "\n", encoding="utf-8")
    print(monthly.to_string(index=False))
    print(summary.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path,
                        default=ROOT / "data/processed/transactions_clean.parquet")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES, default="catboost")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="raw")
    parser.add_argument("--trials", type=int, choices=range(1, 109), default=30, metavar="1..108")
    parser.add_argument("--fixed-settings", type=Path, help="Reuse best_params from another run's settings.json")
    parser.add_argument("--test", action="store_true", help="Refit with frozen settings and evaluate October")
    parser.add_argument("--shap", action="store_true", help="Explain saved final predictions with TreeSHAP")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--task-type", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--devices", default="0", help="CatBoost GPU device IDs, e.g. 0 or 0:1")
    args = parser.parse_args()
    if args.test and args.fixed_settings is None:
        parser.error("--test requires --fixed-settings")
    if args.shap:
        allowed = {"proposed-no-activity-change"} if args.model == "lightgbm" else {"raw", "rfm"}
        if not args.test or args.feature_set not in allowed:
            parser.error(f"--shap requires --test and one of these feature sets for {args.model}: {sorted(allowed)}")
    if args.model != "catboost" and args.task_type != "CPU":
        parser.error("This workflow currently runs XGBoost and LightGBM on CPU")
    if args.output is None:
        name = "shap" if args.shap else "test" if args.test else "development"
        if args.feature_set != "raw":
            name += "_" + args.feature_set.replace("-", "_")
        if args.task_type == "GPU":
            name += "_gpu"
        if args.fixed_settings is not None and not args.test:
            name += "_fixed"
        model_dir = "lightgbm" if args.model == "lightgbm" else f"baseline_{args.model}"
        args.output = ROOT / "outputs" / model_dir / name
    run(args)
