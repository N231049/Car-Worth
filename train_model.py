"""Train an experimental used-car price model from a licensed sales CSV.

Expected columns: make, model, variant, year, km_driven, city, fuel,
transmission, owners, condition, new_price, sale_price, sale_date.
The model estimates historical listed/sale price according to the data provided.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
NUMERIC = ["year", "km_driven", "owners", "new_price"]
CATEGORICAL = ["make", "model", "variant", "city", "fuel", "transmission", "condition"]
FEATURES = NUMERIC + CATEGORICAL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV file containing historical car records")
    parser.add_argument("--out", type=Path, default=ROOT / "carworth_model.joblib")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    sale_dates = pd.to_datetime(df["sale_date"], errors="coerce") if "sale_date" in df.columns else None
    required = set(FEATURES + ["sale_price"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit("Missing columns: " + ", ".join(missing))
    df = df[FEATURES + ["sale_price"]].copy()
    df["sale_price"] = pd.to_numeric(df.sale_price, errors="coerce")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["sale_price"])
    df = df[(df.sale_price > 0) & (df.new_price > 0) & df.year.between(1980, 2035)]
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().str.lower()
    if len(df) < 100:
        raise SystemExit(f"Only {len(df)} usable rows. Use at least 100; more and more recent records are strongly preferred.")
    # Hold out the newest records when a date is available, to simulate future estimates.
    if sale_dates is not None:
        sale_dates = sale_dates.loc[df.index]
    if sale_dates is not None and sale_dates.notna().all() and len(df) >= 200:
        order = np.argsort(sale_dates.to_numpy())
        cut = int(len(order) * .8)
        train_i, test_i = order[:cut], order[cut:]
        split_kind = "newest 20% by sale_date held out"
    else:
        rng = np.random.default_rng(42)
        order = rng.permutation(len(df))
        cut = int(len(order) * .8)
        train_i, test_i = order[:cut], order[cut:]
        split_kind = "random 80/20 holdout (sale_date missing or invalid)"
    prep = ColumnTransformer([
        ("numeric", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=3))]), CATEGORICAL),
    ])
    # Random forest is robust with mixed vehicle attributes and has no heavy optional dependency.
    model = Pipeline([("prepare", prep), ("model", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=.85,
        random_state=42, n_jobs=-1,
    ))])
    X, y = df[FEATURES], df.sale_price
    model.fit(X.iloc[train_i], y.iloc[train_i])
    pred = np.maximum(0, model.predict(X.iloc[test_i]))
    metrics = {
        "rows_used": int(len(df)), "train_rows": int(len(train_i)), "test_rows": int(len(test_i)),
        "split": split_kind, "median_absolute_error": round(float(median_absolute_error(y.iloc[test_i], pred)), 2),
        "mean_absolute_error": round(float(mean_absolute_error(y.iloc[test_i], pred)), 2),
        "median_absolute_percentage_error": round(float(np.median(np.abs(pred-y.iloc[test_i].to_numpy()) / y.iloc[test_i].to_numpy()) * 100), 2),
        "target": "sale_price from supplied CSV; target quality depends on source",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "currency": "as supplied in CSV"}, args.out)
    metrics_path = args.out.with_name("model_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"model_file": str(args.out), "metrics_file": str(metrics_path), **metrics}, indent=2))


if __name__ == "__main__":
    main()
