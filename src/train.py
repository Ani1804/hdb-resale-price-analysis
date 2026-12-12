"""Train and compare price-prediction models.

Usage:
    python src/train.py

Reads  data/processed/hdb_clean.csv
Writes reports/model_results.csv, reports/figures/06_*.png, 07_*.png

Validation is time-based: the model trains on older sales and is tested on
the most recent 12 months, which is how it would be used in practice.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "hdb_clean.csv"
FIG = ROOT / "reports" / "figures"

NUMERIC = ["floor_area_sqm", "remaining_lease_years", "storey_mid", "flat_age", "months_since_start"]
CATEGORICAL = ["town", "flat_type", "flat_model"]
TARGET = "resale_price"


def evaluate(name, y_true, y_pred) -> dict:
    return {
        "model": name,
        "MAE (S$)": round(mean_absolute_error(y_true, y_pred)),
        "RMSE (S$)": round(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE (%)": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100), 2),
        "R2": round(r2_score(y_true, y_pred), 3),
    }


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["month"])
    start = df["month"].min()
    df["months_since_start"] = (df["month"].dt.year - start.year) * 12 + (df["month"].dt.month - start.month)

    cutoff = df["month"].max() - pd.DateOffset(months=12)
    train, test = df[df["month"] <= cutoff], df[df["month"] > cutoff]
    X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]
    print(f"Train: {len(train):,} rows (to {cutoff:%b %Y}) | Test: {len(test):,} rows")

    one_hot = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    ordinal = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])

    models = {
        "Baseline (median by flat type)": None,
        "Linear Regression": Pipeline([("prep", one_hot), ("model", LinearRegression())]),
        "Random Forest": Pipeline([("prep", ordinal), ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=42))]),
        "XGBoost": Pipeline([("prep", one_hot), ("model", XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
            colsample_bytree=0.8, n_jobs=-1, random_state=42))]),
    }

    results, preds = [], {}
    for name, model in models.items():
        if model is None:
            medians = train.groupby("flat_type")[TARGET].median()
            p = X_test["flat_type"].map(medians).fillna(y_train.median()).values
        else:
            model.fit(X_train, y_train)
            p = model.predict(X_test)
        preds[name] = p
        results.append(evaluate(name, y_test.values, p))
        print(f"  {name}: {results[-1]}")

    res = pd.DataFrame(results)
    res.to_csv(ROOT / "reports" / "model_results.csv", index=False)

    # Actual vs predicted for the best model
    best = res.sort_values("MAE (S$)").iloc[0]["model"]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test / 1000, preds[best] / 1000, s=4, alpha=0.3)
    lim = [y_test.min() / 1000, y_test.max() / 1000]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(title=f"{best}: actual vs predicted (test set)",
           xlabel="Actual price (S$ '000)", ylabel="Predicted price (S$ '000)")
    fig.tight_layout(); fig.savefig(FIG / "06_actual_vs_predicted.png", dpi=120); plt.close(fig)

    # Feature importance from XGBoost (summed back to original columns)
    xgb = models["XGBoost"]
    names = xgb.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(xgb.named_steps["model"].feature_importances_, index=names)
    imp.index = [n.split("__", 1)[1] for n in names]  # drop "cat__" / "num__" prefix
    grouped = {}
    for col in NUMERIC + CATEGORICAL:
        grouped[col] = imp[[i for i in imp.index if i == col or i.startswith(col + "_")]].sum()
    grouped = pd.Series(grouped).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(grouped.index, grouped.values)
    ax.set(title="XGBoost feature importance", xlabel="Importance (gain share)")
    fig.tight_layout(); fig.savefig(FIG / "07_feature_importance.png", dpi=120); plt.close(fig)
    print(f"Best model: {best}. Results saved to reports/model_results.csv")


if __name__ == "__main__":
    main()
