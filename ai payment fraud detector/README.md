# AI Payment Fraud Detector 💳⚠

A machine learning project that detects fraudulent payment transactions using a Random Forest model.

## Features
- Train ML model
- Fraud prediction API
- Flask backend
- REST endpoints
- Ready for fintech demos

## Tech Stack
- Python
- Scikit-learn
- Flask
- Pandas

## How to Run

Install dependencies:

pip install -r requirements.txt

Train model:

python train_model.py

Run server:

python app.py

POST to:

http://localhost:5000/predict

Body:
{
  "features": [5000,2,1,0]
}
