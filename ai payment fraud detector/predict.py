import joblib
import numpy as np

model = joblib.load("fraud_model.pkl")

sample = np.array([[5000, 2, 1, 0]]).reshape(1, -1)

result = model.predict(sample)

if result[0] == 1:
    print("⚠ Fraudulent Transaction")
else:
    print("Legit Transaction")
