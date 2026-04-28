from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import logging

app = FastAPI()

model = joblib.load("model.pkl")

logging.basicConfig(level=logging.INFO)

# Define input schema
class InputData(BaseModel):
    features: list

@app.get("/")
def home():
    return {"message": "API running"}

@app.post("/predict")
def predict(data: InputData):
    logging.info(f"Input: {data.features}")
    prediction = model.predict([data.features])
    logging.info(f"Output: {prediction}")
    return {"prediction": prediction.tolist()}