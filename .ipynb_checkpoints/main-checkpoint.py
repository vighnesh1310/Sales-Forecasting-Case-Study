from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from datetime import datetime, timedelta

app = FastAPI(title="Sales Forecasting API")

# Load model
MODEL_PATH = "best_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

class PredictionRequest(BaseModel):
    state: str

class PredictionResponse(BaseModel):
    state: str
    forecast: list[dict]

@app.get("/")
def read_root():
    return {"message": "Welcome to the Sales Forecasting API"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Please train the model first.")
    
    # In a real scenario, we would fetch the latest data for the state
    # Here we mock the feature engineering for the next 8 weeks
    state = request.state
    forecast = []
    
    # Mocking the next 8 weeks
    last_date = datetime(2022, 1, 1) # Example last date
    for i in range(1, 9):
        future_date = last_date + timedelta(weeks=i)
        
        # Mock features (these should ideally come from the latest known state data)
        # month, day_of_week, lag_1, lag_7, lag_30, roll_mean_4
        features = pd.DataFrame([[
            future_date.month,
            future_date.weekday(),
            1000000.0, # lag_1 mock
            1000000.0, # lag_7 mock
            1000000.0, # lag_30 mock
            1000000.0  # roll_mean_4 mock
        ]], columns=['month', 'day_of_week', 'lag_1', 'lag_7', 'lag_30', 'roll_mean_4'])
        
        prediction = model.predict(features)[0]
        forecast.append({
            "date": future_date.strftime("%Y-%m-%d"),
            "predicted_sales": float(prediction)
        })
    
    return {
        "state": state,
        "forecast": forecast
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
