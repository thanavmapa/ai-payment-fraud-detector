from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("fraud_model.pkl")

@app.route("/")
def home():
    return "AI Payment Fraud Detection API Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = np.array(data["features"]).reshape(1, -1)
    result = model.predict(features)[0]

    return jsonify({
        "fraud": bool(result)
    })

if __name__ == "__main__":
    app.run(debug=True)
