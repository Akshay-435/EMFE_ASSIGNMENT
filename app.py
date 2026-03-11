from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Waiter's Tip Predictor")

# Allow CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the saved model and encoders
MODEL_PATH = "models/xgb_model.pkl"
ENCODERS_PATH = "models/encoders.pkl"

try:
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    print("Successfully loaded model and encoders.")
except Exception as e:
    print(f"Error loading model: {e}. Please run tip_prediction.py first.")
    model = None
    encoders = None

# Define input data schema
class TipPredictionRequest(BaseModel):
    total_bill: float
    size: int
    sex: str
    smoker: str
    day: str
    time: str

@app.post("/predict")
def predict_tip(request: TipPredictionRequest):
    if not model or not encoders:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    try:
        # Transform categorical inputs using saved encoders
        sex_encoded = encoders["sex"].transform([request.sex])[0]
        smoker_encoded = encoders["smoker"].transform([request.smoker])[0]
        day_encoded = encoders["day"].transform([request.day])[0]
        time_encoded = encoders["time"].transform([request.time])[0]

        # Prepare features for prediction
        # Column order must match training: ["total_bill", "size", "sex", "smoker", "day", "time"]
        features = pd.DataFrame([{
            "total_bill": request.total_bill,
            "size": request.size,
            "sex": sex_encoded,
            "smoker": smoker_encoded,
            "day": day_encoded,
            "time": time_encoded
        }])

        # Make prediction
        prediction = model.predict(features)[0]

        return {
            "predicted_tip": round(float(prediction), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Mount static files for the frontend UI
# We check if the static directory exists, if not we create it so FastAPI doesn't crash on startup
if not os.path.exists("static"):
    os.makedirs("static")

app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
