# Vercel Deployment Guide

This deployment serves the existing `models/best_churn_model.joblib` artifact. It does not retrain the model.

## Included deployment files

- `api/index.py` — Vercel Python Function. `GET /api` checks model readiness; `POST /api` returns a churn prediction.
- `api/features.py` — reproduces the feature engineering and feature order from `src/churn_analysis.py`.
- `index.html` — responsive customer input form and prediction UI.
- `requirements.txt` — runtime dependencies. scikit-learn is pinned to **1.9.1**, the version recorded in the supplied model artifact.
- `.python-version` — selects Python 3.12.
- `vercel.json` — configures the Python function.

## Deploy

1. Push the complete `customer_churn_project` folder to a GitHub repository.
2. In Vercel, choose **Add New → Project** and import that repository.
3. Set the project Root Directory to the folder containing `vercel.json`, `index.html`, `api/`, `models/`, and `requirements.txt`.
4. Leave the Framework Preset as **Other**. No build command or environment variables are required for this version.
5. Deploy. Vercel installs the Python dependencies from `requirements.txt` and exposes the Python function at `/api`.
6. Open the deployed site. The status indicator should say **Prediction API online**.
7. Submit a customer profile. The result panel displays the churn probability and class prediction.

## API contract

### Health check

`GET /api`

Success response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "message": "Customer churn prediction API is ready."
}
```

### Prediction

`POST /api` with JSON containing all 19 original customer input fields (excluding `customerID` and `Churn`). Example:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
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
  "MonthlyCharges": 70.0,
  "TotalCharges": 840.0
}
```

The API creates `TenureGroup`, `AvgMonthlyCharge`, `HasStreaming`, and `HasSecurityBundle` exactly as the training script does, then sends the features through the saved pipeline.

## Model compatibility warning

The uploaded joblib model records scikit-learn **1.9.1**. Loading it with scikit-learn 1.8.0 produced an `InconsistentVersionWarning` and an `AttributeError` (`ColumnTransformer` missing `force_int_remainder_cols`). For that reason, the deployment requirements pin scikit-learn to 1.9.1. Do not downgrade or casually change scikit-learn. If Vercel cannot install that exact version for its selected Python runtime, recreate/export the artifact in the target environment from the original training script, then update the pin to the actual training version.

## Local checks

From the project root:

```bash
python -m pip install -r requirements.txt
python tests/test_features.py
python -m py_compile api/index.py api/features.py
```

Then run the API locally with a compatible WSGI/HTTP test harness or deploy a Vercel Preview and check `GET /api` before testing predictions.

## Important project note

The training script currently selects the best model using test-set ROC-AUC. For a future model iteration, choose the model using cross-validation/validation data and reserve the test set for one final unbiased evaluation. This deployment intentionally leaves your existing trained model and reported metrics unchanged.
