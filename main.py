from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta

app = FastAPI(title="Sales Forecasting API")

# Add CORS support
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load data and model
MODEL_PATH = "best_model.pkl"
DATA_PATH = "Forecasting Case- Study.xlsx"

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

# Global data storage
df_cache = None

def load_data():
    global df_cache
    if os.path.exists(DATA_PATH):
        df_cache = pd.read_excel(DATA_PATH)
        df_cache['Date'] = pd.to_datetime(df_cache['Date'])
        df_cache = df_cache.sort_values(['State', 'Date'])
    else:
        print(f"Warning: {DATA_PATH} not found.")

load_data()

class PredictionRequest(BaseModel):
    state: str
    weeks: int = 8

@app.get("/")
def read_root():
    return {"status": "online", "message": "Sales Forecasting API is running"}

@app.get("/states")
def get_states():
    if df_cache is None:
        return []
    return sorted(df_cache['State'].unique().tolist())

@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    if df_cache is None:
        raise HTTPException(status_code=500, detail="Data not loaded.")
    
    state = request.state
    state_data = df_cache[df_cache['State'] == state].copy()
    
    if state_data.empty:
        raise HTTPException(status_code=404, detail="State not found.")
    
    # Get last 30 points for historical context in frontend
    history = []
    for _, row in state_data.tail(30).iterrows():
        history.append({
            "date": row['Date'].strftime("%Y-%m-%d"),
            "sales": float(row['Total'])
        })
    
    # Feature Engineering for Forecast
    forecast = []
    current_data = state_data.tail(31).copy() # Need enough for lags/rolling
    
    last_date = current_data['Date'].max()
    
    for i in range(1, request.weeks + 1):
        future_date = last_date + timedelta(weeks=i)
        
        # Calculate features based on last available data in current_data
        # month, day_of_week, lag_1, lag_7, lag_30, roll_mean_4
        
        lag_1 = current_data['Total'].iloc[-1]
        lag_7 = current_data['Total'].iloc[-7] if len(current_data) >= 7 else lag_1
        lag_30 = current_data['Total'].iloc[-30] if len(current_data) >= 30 else lag_1
        roll_mean_4 = current_data['Total'].tail(4).mean()
        
        features = pd.DataFrame([[
            future_date.month,
            future_date.weekday(),
            lag_1,
            lag_7,
            lag_30,
            roll_mean_4
        ]], columns=['month', 'day_of_week', 'lag_1', 'lag_7', 'lag_30', 'roll_mean_4'])
        
        prediction = model.predict(features)[0]
        
        # Add prediction to current_data to allow recursive forecasting
        new_row = pd.DataFrame({
            'State': [state],
            'Date': [future_date],
            'Total': [prediction]
        })
        current_data = pd.concat([current_data, new_row], ignore_index=True)
        
        forecast.append({
            "date": future_date.strftime("%Y-%m-%d"),
            "predicted_sales": float(prediction)
        })
    
    return {
        "state": state,
        "history": history,
        "forecast": forecast
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
