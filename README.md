# Customer Churn Prediction

End-to-end machine learning solution that predicts telecom customer churn: EDA, preprocessing, three models (Logistic Regression, Random Forest, XGBoost), evaluation, explainability, a FastAPI prediction service and business recommendations.

> **Scope note (please read).** The supplied dataset has **7,043 historical customer records** (churn rate 26.5%), not the 100,000 customers (about 20% churn) described in the problem statement. It also has **no dated, future 30-day churn label**. The model therefore predicts the **supplied historical `Churn` label**; it is *not* a validated 30-day forecasting model. A true 30-day model would need time-stamped snapshots of customer behaviour with churn outcomes observed 30 days later.

## Project structure

```
Customer_Churn_Prediction/
├── data/Customer_churn_data.csv      # input dataset
├── notebooks/01_EDA.ipynb            # EDA, preprocessing, modelling, evaluation, explainability
├── src/train.py                      # reproducible training script (same pipeline as notebook)
├── models/churn_model.joblib         # trained Random Forest pipeline (preprocessing + model)
├── api/main.py                       # FastAPI prediction service
├── reports/
│   ├── model_evaluation_report.md    # full evaluation report
│   ├── business_recommendations.md   # retention strategy
│   ├── top_10_features.csv / feature_importance.png
│   └── model_comparison.csv / confusion_matrix.png / classification_report.txt
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell; use `python3` / `source .venv/bin/activate` on macOS/Linux)

```powershell
git clone <your-repo-url>
cd Customer_Churn_Prediction
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 1. Reproduce training and reports (optional)

The trained model is already included in `models/`. To retrain and regenerate every report artefact:

```powershell
python src/train.py
```

Or open `notebooks/01_EDA.ipynb` and run all cells (the notebook reads `../data/...` and writes to `../models` and `../reports`).

## 2. Run the API

From the project root:

```powershell
uvicorn api.main:app --reload
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: `GET /health`
- Prediction: `POST /predict`

> The model is a scikit-learn pipeline pickled with joblib; install the exact versions in `requirements.txt` to load it without version warnings.

### Sample request

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.7,
  "TotalCharges": 151.65
}
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@sample_request.json"
```

### Sample response

```json
{
  "prediction": 1,
  "churn_status": "Churn",
  "churn_probability": 0.8359,
  "risk_percentage": 83.59
}
```

## Results (20% stratified hold-out, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| **Random Forest (selected)** | **0.7587** | **0.5310** | 0.7781 | 0.6312 | 0.8399 |
| XGBoost | 0.7580 | 0.5299 | 0.7807 | 0.6314 | 0.8385 |

Random Forest confusion matrix: TN 778, FP 257, FN 83, TP 291. Class imbalance is handled with stratified splitting, `class_weight="balanced"` (LR, RF) and `scale_pos_weight` (XGBoost), and evaluation focuses on recall, precision, F1 and ROC-AUC rather than accuracy.

Full discussion: [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md).

## Top drivers of churn (permutation importance)

Contract, tenure, InternetService, TotalCharges, OnlineSecurity, TechSupport, PaperlessBilling, OnlineBackup, StreamingMovies, PaymentMethod.

## Limitations

- Historical-label model on 7,043 records, not a validated 30-day forecast.
- Single train/test split; no cross-validation or hyperparameter search.
- Default 0.5 decision threshold; a production threshold should be set from retention cost versus customer value.
- Permutation importance shows association, not causation; test retention actions with controlled campaigns.
