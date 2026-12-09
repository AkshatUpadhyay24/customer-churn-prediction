
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using a trained Random Forest pipeline",
    version="1.0.0"
)

# Load the saved model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

model = joblib.load(MODEL_PATH)


# Define customer input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=1000)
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
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        # Convert incoming JSON into a DataFrame
        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        # Generate churn probability
        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        return {
            "prediction": prediction,
            "churn_status": (
                "Churn" if prediction == 1 else "No Churn"
            ),
            "churn_probability": round(probability, 4),
            "risk_percentage": round(probability * 100, 2)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
