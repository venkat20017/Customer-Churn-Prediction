from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import pandas as pd
import joblib

app = FastAPI(title="Customer Churn Prediction API")

# 1. Load saved model artifact
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "artifacts" / "logistic_model_artifact.pkl"

model_artifact = joblib.load(MODEL_PATH)

model = model_artifact["model"]
imputer = model_artifact["imputer"]
feature_columns = model_artifact["feature_columns"]


# 2. Customer input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: Optional[float] = None


# 3. Health endpoint
@app.get("/health")
def health():
    return {"status": "API is running"}


# 4. Model status endpoint
@app.get("/model-status")
def model_status():
    return {
        "model_name": type(model).__name__,
        "number_of_features": len(feature_columns),
        "imputer_strategy": imputer.strategy
    }

@app.get("/debug-model")
def debug_model():
    return {
        "model_classes": model.classes_.tolist()
    }

# 5. Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        # Convert input into DataFrame
        input_data = pd.DataFrame([customer.model_dump()])

        # Apply the already fitted imputer
        input_data["TotalCharges"] = imputer.transform(
            input_data[["TotalCharges"]]
        ).ravel()

        # Categorical columns
        cat_cols = [
            "gender", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract",
            "PaperlessBilling", "PaymentMethod"
        ]

        # One-hot encoding
        input_data = pd.get_dummies(
            input_data,
            columns=cat_cols,
            drop_first=True
        )

        # Match training feature names and order
        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction_array = model.predict(input_data)
        probability_array = model.predict_proba(input_data)

        prediction = int(prediction_array[0])

        churn_index = list(model.classes_).index(1)
        churn_probability = float(probability_array[0, churn_index])

        result = "Yes" if prediction == 1 else "No"

        return {
            "prediction": result,
            "churn_probability": round(float(churn_probability), 4),
            "message": "Customer is likely to churn" if prediction == 1 else "Customer is unlikely to churn"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))