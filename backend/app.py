"""Sales prediction API."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load(Path(__file__).with_name("superkart_model.joblib"))

_, encoder, CATEGORY_NAMES = model.named_steps["prepare"].transformers_[0]
CATEGORIES = {name: list(values) for name, values in zip(CATEGORY_NAMES, encoder.categories_)}
NUMBERS = ["Product_Weight", "Product_Allocated_Area", "Product_MRP"]


def problems(row: object) -> list[str]:
    """Say what is wrong with a request, field by field."""
    if not isinstance(row, dict):
        return ["Send one JSON object."]
    found = [f"{name} must be one of: {', '.join(values)}" for name, values in CATEGORIES.items() if row.get(name) not in values]
    for name in NUMBERS:
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            found.append(f"{name} must be a number of 0 or more")
    return found


@app.get("/")
def health():
    return jsonify(status="ok")


@app.get("/options")
def options():
    return jsonify(CATEGORIES)


@app.post("/predict")
def predict():
    row = request.get_json(silent=True)
    if found := problems(row):
        return jsonify(errors=found), 400
    inputs = pd.DataFrame([{name: row[name] for name in [*CATEGORIES, *NUMBERS]}])
    return jsonify(predicted_sales=round(float(model.predict(inputs)[0]), 2))
