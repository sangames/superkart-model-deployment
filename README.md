# SuperKart sales forecast

Estimates how much a product will sell in one of four stores. It has a prediction API and a demo page, each in its own container.

Built as coursework for the Great Learning AI and machine learning program, then reorganised as a deployable project.

## Results

On 1,753 products held back from training:

| | Average error |
|---|---|
| This model | 106 |
| Always guessing the average | 841 |

R² is 0.93. Total sales in the data run from 33 to 8,000.

## What changed from the notebook

- **The product ID is no longer an input.** Every product appears once, so its ID says nothing about a new product. Leaving it out and growing smaller trees kept R² the same, and cut the model file from 64 MB to 3.5 MB.
- **You choose a store, not its details.** The store decides its own size, city and type. The first page let you combine details that don't exist.
- **Wrong input is refused.** The API names the field that is wrong, where it used to return an error inside a successful answer.

The original analysis is in `notebooks/`.

## Structure

```text
training/train.py   trains the model and writes reports/metrics.json
backend/            prediction API (Flask) and the trained model
frontend/           demo page (Streamlit)
tests/              checks for the API and the data step
```

## Run it

```bash
docker compose up --build
```

The page is at http://localhost:8501 and the API at http://localhost:7860.

```bash
curl -X POST http://localhost:7860/predict -H "Content-Type: application/json" -d '{
  "Store_Id": "OUT004", "Product_Type": "Dairy", "Product_Sugar_Content": "Low Sugar",
  "Product_MRP": 147, "Product_Weight": 12.7, "Product_Allocated_Area": 0.06}'
```

For the tests, run `pip install -r backend/requirements.txt pytest` and `python -m pytest`.

## Deploy it

`backend/` and `frontend/` each work as a Docker Space on Hugging Face, or on any container host. Set `API_URL` on the page to the address of the API.

## Limits

- The data covers four stores, so the model can't say anything about a fifth.
- It has no dates, so this is an estimate of total sales, not a forecast by week or season.
