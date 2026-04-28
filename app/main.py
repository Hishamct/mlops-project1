# from fastapi import FastAPI
# from pydantic import BaseModel
# import joblib
# import logging

# app = FastAPI()

# model = joblib.load("model.pkl")

# logging.basicConfig(level=logging.INFO)

# # Define input schema
# class InputData(BaseModel):
#     features: list

# @app.get("/")
# def home():
#     return {"message": "API running"}

# @app.post("/predict")
# def predict(data: InputData):
#     logging.info(f"Input: {data.features}")
#     prediction = model.predict([data.features])
#     logging.info(f"Output: {prediction}")
#     return {"prediction": prediction.tolist()}
import numpy as np
import logging
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("model.pkl")

logging.basicConfig(level=logging.INFO)

class InputData(BaseModel):
    features: list

@app.get("/")
def home():
    return {"message": "API running"}

@app.post("/predict")
def predict(data: InputData):
    features = data.features

    prediction = model.predict([features])

    # Monitoring logs
    avg = np.mean(features)
    logging.info(f"Input features: {features}")
    logging.info(f"Prediction: {prediction}")

    # Simple drift detection
    if avg > 10:   # threshold (for demo)
        logging.warning("⚠️ Potential data drift detected!")

    return {"prediction": prediction.tolist()}