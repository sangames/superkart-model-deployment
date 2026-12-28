import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "training")]

from app import CATEGORIES, app  # noqa: E402
from train import prepare  # noqa: E402

ROW = {
    "Store_Id": "OUT004", "Product_Type": "Dairy", "Product_Sugar_Content": "Low Sugar",
    "Product_MRP": 147.0, "Product_Weight": 12.7, "Product_Allocated_Area": 0.06,
}


@pytest.fixture
def client():
    return app.test_client()


def test_health(client):
    assert client.get("/").json == {"status": "ok"}


def test_prediction_is_in_the_range_of_the_data(client):
    answer = client.post("/predict", json=ROW)
    assert answer.status_code == 200
    assert 33 <= answer.json["predicted_sales"] <= 8000


@pytest.mark.parametrize("change", [
    {"Store_Id": "OUT999"}, {"Store_Id": ["OUT004"]}, {"Product_MRP": "147"}, {"Product_MRP": -1}, {"Product_Weight": None},
])
def test_a_wrong_field_is_named(client, change):
    answer = client.post("/predict", json=ROW | change)
    assert answer.status_code == 400
    assert next(iter(change)) in answer.json["errors"][0]


def test_a_request_without_json_is_refused(client):
    assert client.post("/predict", data="hello").status_code == 400


def test_options_cover_every_category(client):
    assert client.get("/options").json == CATEGORIES
    assert "reg" not in CATEGORIES["Product_Sugar_Content"]


def test_spelling_variant_is_merged():
    row = pd.DataFrame([ROW | {"Product_Sugar_Content": "reg"}])
    assert prepare(row)["Product_Sugar_Content"].item() == "Regular"
