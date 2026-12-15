"""Feature preparation that mirrors src/churn_analysis.py exactly."""

import pandas as pd

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlyCharge", "SeniorCitizen"
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "TenureGroup"
]
BINARY_FEATURES = ["HasStreaming", "HasSecurityBundle"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

RAW_REQUIRED_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]


def build_features(customer: dict) -> pd.DataFrame:
    """Convert one raw customer record into the exact training feature schema."""
    missing = [field for field in RAW_REQUIRED_FIELDS if field not in customer]
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))

    try:
        tenure = int(customer["tenure"])
        senior_citizen = int(customer["SeniorCitizen"])
        monthly_charges = float(customer["MonthlyCharges"])
        total_charges = float(customer["TotalCharges"])
    except (TypeError, ValueError):
        raise ValueError("tenure, SeniorCitizen, MonthlyCharges and TotalCharges must be valid numbers")

    if not 0 <= tenure <= 72:
        raise ValueError("tenure must be between 0 and 72 months")
    if senior_citizen not in (0, 1):
        raise ValueError("SeniorCitizen must be 0 or 1")
    if monthly_charges < 0 or total_charges < 0:
        raise ValueError("MonthlyCharges and TotalCharges cannot be negative")

    row = {field: customer[field] for field in RAW_REQUIRED_FIELDS}
    row["tenure"] = tenure
    row["SeniorCitizen"] = senior_citizen
    row["MonthlyCharges"] = monthly_charges
    row["TotalCharges"] = total_charges

    frame = pd.DataFrame([row])
    frame["TenureGroup"] = pd.cut(
        frame["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )
    frame["AvgMonthlyCharge"] = frame["TotalCharges"] / (frame["tenure"] + 1)
    frame["HasStreaming"] = (
        (frame["StreamingTV"] == "Yes") | (frame["StreamingMovies"] == "Yes")
    ).astype(int)
    frame["HasSecurityBundle"] = (
        (frame["OnlineSecurity"] == "Yes") &
        (frame["OnlineBackup"] == "Yes") &
        (frame["DeviceProtection"] == "Yes") &
        (frame["TechSupport"] == "Yes")
    ).astype(int)

    return frame[FEATURE_COLUMNS]
