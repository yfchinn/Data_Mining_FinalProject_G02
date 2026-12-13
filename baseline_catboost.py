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
    return scores, dict(**metrics, train_seconds=fitted - start, inference_seconds=elapsed)


def rank_predictions(predictions, args):
    ranked = predictions.assign(
        model=f"{MODEL_NAMES[args.model]} + {FEATURE_LABELS[args.feature_set]}", seed=SEED,
    )
    ranked = ranked.sort_values([DATE, "y_score", "customer_id"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby(DATE).cumcount() + 1
    return ranked


def final_test(args, source, train, test, X_train, X_test):
    params = source["best_params"]
    scores, stats = evaluate(params, X_train, train.y, X_test, test.y, test.keys, args)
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
            scores, stats = evaluate(params, X_train.iloc[fit], train.y.iloc[fit],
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
    scores, stats = evaluate(parameters[best], X_train, train.y, X_val, val.y, val.keys, args)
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
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--task-type", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--devices", default="0", help="CatBoost GPU device IDs, e.g. 0 or 0:1")
    args = parser.parse_args()
    if args.test and args.fixed_settings is None:
        parser.error("--test requires --fixed-settings")
    if args.model != "catboost" and args.task_type != "CPU":
        parser.error("This workflow currently runs XGBoost and LightGBM on CPU")
    if args.output is None:
        name = "test" if args.test else "development"
        if args.feature_set != "raw":
            name += "_" + args.feature_set.replace("-", "_")
        if args.task_type == "GPU":
            name += "_gpu"
        if args.fixed_settings is not None and not args.test:
            name += "_fixed"
        model_dir = "lightgbm" if args.model == "lightgbm" else f"baseline_{args.model}"
        args.output = ROOT / "outputs" / model_dir / name
    run(args)
