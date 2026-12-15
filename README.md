# Customer Churn Prediction

End-to-end machine learning project predicting customer churn using the IBM Telco Customer Churn dataset (7,043 customers).

## Live application architecture

- **Frontend:** responsive HTML/CSS/JavaScript customer form (`index.html`).
- **Backend:** Vercel Python Function (`api/index.py`).
- **Inference:** existing serialized scikit-learn / imbalanced-learn pipeline (`models/best_churn_model.joblib`).
- **Feature preparation:** `api/features.py`, kept aligned with the transformations in `src/churn_analysis.py`.

The deployed app accepts a customer's service and billing details and returns a churn probability. It does not retrain the model at request time.

## Project structure

```text
customer_churn_project/
├── api/
│   ├── __init__.py
│   ├── features.py
│   └── index.py
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   └── best_churn_model.joblib
├── reports/
│   ├── 01_churn_distribution.png
│   ├── 02_numeric_by_churn.png
│   ├── 03_contract_vs_churn.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_roc_curves.png
│   ├── 06_pr_curves.png
│   ├── 07_confusion_matrices.png
│   ├── 08_shap_summary.png
│   ├── 09_shap_importance.png
│   ├── model_comparison.csv
│   └── PROJECT_REPORT.md
├── src/
│   └── churn_analysis.py
├── tests/
│   └── test_features.py
├── index.html
├── requirements.txt
├── vercel.json
├── .python-version
├── DEPLOYMENT.md
└── README.md
```

## Existing model results

| Model | CV ROC-AUC | Test ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8462 ± 0.0111 | 0.8433 | 0.6255 | 0.5194 | 0.7861 |
| Random Forest | 0.8423 ± 0.0095 | 0.8383 | 0.6070 | 0.5541 | 0.6711 |
| XGBoost | 0.8406 ± 0.0105 | 0.8373 | 0.6208 | 0.5042 | 0.8075 |

Selected artifact: Logistic Regression pipeline, chosen by the original training script using test ROC-AUC.

## Run analysis locally

The original analysis script uses additional packages for training, plots, XGBoost and SHAP. Install those packages separately if you intend to rerun the full analysis. Then run:

```bash
python src/churn_analysis.py
```

## Deploy to Vercel

Follow [DEPLOYMENT.md](DEPLOYMENT.md). In brief: import the project repository into Vercel, set the Root Directory to this project folder, use the **Other** framework preset, and deploy without a build command.

## API

- `GET /api` — model health check.
- `POST /api` — score one customer. Send all 19 original input features (excluding `customerID` and `Churn`); the API calculates the four engineered features used during training.

## Model artifact compatibility

The supplied model was serialized with scikit-learn 1.9.1. `requirements.txt` pins that version to preserve compatibility. Do not change the scikit-learn version without validating or re-exporting the model.
