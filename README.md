# Time Series Forecasting System

This project provides a production-ready forecasting system for state-wise sales prediction.

## Components

1.  **Jupyter Notebook (`Forecasting_Analysis.ipynb`)**: Contains the end-to-end data science workflow, including EDA, feature engineering, model training (ARIMA, Prophet, XGBoost), and evaluation.
2.  **REST API (`main.py`)**: A FastAPI-based service that serves sales predictions.
3.  **Dataset (`Forecasting Case- Study.xlsx`)**: The historical sales data used for training.

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train the Model**:
    Open the `Forecasting_Analysis.ipynb` notebook and run all cells. This will generate the `best_model.pkl` file.

3.  **Run the API**:
    ```bash
    python main.py
    ```
    The API will be available at `http://localhost:8000`.

## API Usage

### Predict Sales
**Endpoint**: `POST /predict`
**Body**:
```json
{
  "state": "Alabama"
}
```

## Features Implemented
- Handling missing dates/values.
- Trend and Seasonality analysis.
- Lag features (t-1, t-7, t-30).
- Rolling statistics (mean, std).
- Automatic model comparison and selection.
- Production-ready REST API with Pydantic validation.
