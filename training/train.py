"""Train the sales model and save it for the API.

    python training/train.py --data data/SuperKart.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Product_Store_Sales_Total"
CATEGORIES = ["Product_Sugar_Content", "Product_Type", "Store_Id"]
NUMBERS = ["Product_Weight", "Product_Allocated_Area", "Product_MRP"]


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the inputs that carry information.

    Each product appears once, so its ID says nothing about a new product. The other
    store columns are left out because the store ID already decides all of them.
    """
    return data[CATEGORIES + NUMBERS].replace({"Product_Sugar_Content": {"reg": "Regular"}})


def build() -> Pipeline:
    return Pipeline([
        ("prepare", ColumnTransformer([("categories", OneHotEncoder(), CATEGORIES)], remainder="passthrough")),
        ("model", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "SuperKart.csv")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    x_train, x_test, y_train, y_test = train_test_split(prepare(data), data[TARGET], test_size=0.2, random_state=42)
    model = build().fit(x_train, y_train)
    predicted = model.predict(x_test)
    average = [y_train.mean()] * len(y_test)
    metrics = {
        "test_rows": len(y_test),
        "r2": round(r2_score(y_test, predicted), 4),
        "mean_absolute_error": round(mean_absolute_error(y_test, predicted), 1),
        "root_mean_squared_error": round(root_mean_squared_error(y_test, predicted), 1),
        "mean_absolute_error_of_always_guessing_the_average": round(mean_absolute_error(y_test, average), 1),
    }
    model.set_params(model__n_jobs=1)
    joblib.dump(model, ROOT / "backend" / "superkart_model.joblib", compress=3)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
