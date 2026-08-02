from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("superkart_model.joblib")


@app.route("/")
def home():
    return jsonify({
        "message": "SuperKart Sales Prediction API is running."
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]

        return jsonify({
            "predicted_sales": float(round(prediction, 2))
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)