# Model Evaluation Report: Customer Churn Prediction

## 1. Scope and important limitations

- The supplied dataset contains **7,043 historical customer records** with a **26.54% churn rate** (1,869 churned, 5,174 retained). The problem statement describes 100,000 customers and about 20% churn.
- The dataset has **no dated future churn label**. The model predicts the supplied historical `Churn` field. It is **not a validated 30-day forecasting model**.
- All results come from a single stratified 80/20 split (5,634 train / 1,409 test, `random_state=42`).

## 2. Data quality and EDA findings

- 21 columns, no duplicate rows or customer IDs.
- `TotalCharges` was stored as text. After numeric conversion, 11 values were missing; all 11 rows have `tenure = 0` (new customers), so they were set to 0 rather than imputed with a mean or median.
- Outliers in `MonthlyCharges` and `TotalCharges` were kept: they represent genuine high-value customers.
- Churn rate by segment:

| Segment | Churn rate |
|---|---|
| Month-to-month contract | 42.71% |
| One-year / two-year contract | 11.27% / 2.83% |
| Fiber optic internet | 41.89% |
| No online security / no tech support | 41.77% / 41.64% |
| Electronic check payment | 45.29% |
| Paperless billing | 33.57% |
| Tenure 0-6 months | 52.94% |
| Tenure 49-72 months | 9.51% |

## 3. Preprocessing and feature handling

- Dropped `customerID` (unique identifier, no predictive value).
- Numerical features (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`): median imputation and standard scaling.
- Categorical features (15 columns): most-frequent imputation and one-hot encoding with `handle_unknown="ignore"`, giving 45 model inputs.
- Everything sits inside a single scikit-learn `Pipeline`, fitted on training data only, so there is no train/test leakage and the API applies identical transformations.
- No additional engineered features are used by the final model. A tenure-band feature was explored in EDA only. All 19 raw features were kept; feature selection relied on permutation importance after training.

## 4. Models and class-imbalance handling

| Model | Key settings | Imbalance handling |
|---|---|---|
| Logistic Regression | `max_iter=2000` | `class_weight="balanced"` |
| Random Forest | 300 trees, `max_depth=12`, `min_samples_split=10`, `min_samples_leaf=4` | `class_weight="balanced"` |
| XGBoost | 300 trees, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8` | `scale_pos_weight=2.77` |

Additional measures: stratified train/test split and metrics that stay informative under imbalance (precision, recall, F1, ROC-AUC) instead of accuracy alone.

## 5. Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| Random Forest | 0.7587 | 0.5310 | 0.7781 | 0.6312 | 0.8399 |
| XGBoost | 0.7580 | 0.5299 | 0.7807 | 0.6314 | 0.8385 |

### Confusion matrix (Random Forest, test set)

|  | Predicted No Churn | Predicted Churn |
|---|---|---|
| **Actual No Churn** | 778 | 257 |
| **Actual Churn** | 83 | 291 |

- Churn class: precision 0.53, recall 0.78, F1 0.63. The model finds about 78% of actual churners (291 of 374).
- About 47% of customers flagged as churners did not churn (257 false positives), so retention offers should be cost-aware.

## 6. Final model selection

**Random Forest** was selected and saved to `models/churn_model.joblib`.

- The three models are very close. ROC-AUC differs by less than 0.004 and F1 by about 0.02, which is within what a single split can resolve. Logistic Regression has the best ROC-AUC (0.8416) but the lowest precision and accuracy.
- Random Forest has the highest precision and accuracy at essentially the same recall (about 0.78), meaning fewer wasted retention actions for the same number of churners caught. XGBoost is statistically indistinguishable (F1 0.6314 vs 0.6312).
- Random Forest captures non-linear interactions (for example contract type x tenure) without manual feature crafting and works directly with the shared preprocessing pipeline.
- Trade-off to acknowledge: Logistic Regression is simpler and more interpretable and would be a defensible alternative. Cross-validation would be needed to separate the models with confidence.

## 7. Explainability: top 10 features

Method: permutation importance on the held-out test set (ROC-AUC drop, 10 repeats) applied to the full pipeline, so each feature is measured on its original, un-encoded column.

| Rank | Feature | Importance (mean ROC-AUC drop) | Std |
|---|---|---|---|
| 1 | Contract | 0.0632 | 0.0058 |
| 2 | tenure | 0.0243 | 0.0019 |
| 3 | InternetService | 0.0175 | 0.0053 |
| 4 | TotalCharges | 0.0131 | 0.0019 |
| 5 | OnlineSecurity | 0.0055 | 0.0020 |
| 6 | TechSupport | 0.0034 | 0.0015 |
| 7 | PaperlessBilling | 0.0015 | 0.0018 |
| 8 | OnlineBackup | 0.0013 | 0.0021 |
| 9 | StreamingMovies | 0.0013 | 0.0016 |
| 10 | PaymentMethod | 0.0012 | 0.0014 |

Features ranked 7-10 have importance close to their standard deviation, so their ordering is not reliable. Contract type is the dominant driver, followed by tenure and internet service. Importance indicates predictive association, not causation.

## 8. Business use (summary)

- Score the customer base regularly and rank customers by churn probability; target the highest-risk, highest-value customers first.
- Month-to-month customers in their first 6 months are the highest-risk group: offer contract-upgrade incentives and structured onboarding.
- Investigate fiber-optic service quality, promote online security and tech-support bundles, and improve the electronic-check payment experience (or encourage automatic payment).
- Set the probability threshold from retention cost versus customer lifetime value, and A/B test every intervention against a control group.

See `reports/business_recommendations.md` for the full list and KPIs.

## 9. API

`api/main.py` serves the saved pipeline with FastAPI: `GET /`, `GET /health`, `POST /predict` (validated by Pydantic). It returns the class, churn probability and risk percentage. Sample request and response are in the README.

## 10. Limitations and next steps

- Historical-label model on a small dataset, not a validated 30-day forecast.
- No cross-validation, hyperparameter tuning, probability calibration or threshold optimisation.
- A time-based dataset with a 30-day outcome window would be required to build and validate a true 30-day churn model.
- No monitoring or drift detection is in place.
