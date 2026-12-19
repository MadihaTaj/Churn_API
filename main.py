    import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path

# Load the saved model, scaler, feature list and cutoff once, when the app starts
saved = joblib.load("churn_model.joblib")
model = saved["model"]
scaler = saved["scaler"]
cols_to_scale = saved["columns_to_scale"]
features = saved["features"]
threshold = saved["threshold"]

app = FastAPI(title="Telecom Churn Predictor")


class Customer(BaseModel):
    AccountWeeks: int
    ContractRenewal: int
    DataPlan: int
    DataUsage: float
    CustServCalls: int
    DayMins: float
    DayCalls: int
    MonthlyCharge: float
    OverageFee: float
    RoamMins: float


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/predict")
def predict(customer: Customer):
    df = pd.DataFrame([customer.model_dump()])
    df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    risk = float(model.predict_proba(df[features])[:, 1][0])
    return {
        "prediction": "High Risk" if risk >= threshold else "Low Risk",
        "probability": f"{risk * 100:.0f}%",
    }
