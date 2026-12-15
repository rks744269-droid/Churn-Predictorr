"""Quick local check that API feature engineering matches training columns."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.features import FEATURE_COLUMNS, build_features


def main():
    source = pd.read_csv(ROOT / "data" / "Telco-Customer-Churn.csv")
    source["TotalCharges"] = pd.to_numeric(source["TotalCharges"], errors="coerce").fillna(0)
    source["TenureGroup"] = pd.cut(
        source["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )
    source["AvgMonthlyCharge"] = source["TotalCharges"] / (source["tenure"] + 1)
    source["HasStreaming"] = (
        (source["StreamingTV"] == "Yes") | (source["StreamingMovies"] == "Yes")
    ).astype(int)
    source["HasSecurityBundle"] = (
        (source["OnlineSecurity"] == "Yes") &
        (source["OnlineBackup"] == "Yes") &
        (source["DeviceProtection"] == "Yes") &
        (source["TechSupport"] == "Yes")
    ).astype(int)

    for idx in [0, 17, 250, 1024, 7042]:
        raw = source.iloc[idx].to_dict()
        actual = build_features(raw)
        expected = source.loc[[idx], FEATURE_COLUMNS]
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False)
    print("PASS: API feature engineering matches the training script on 5 dataset rows.")


if __name__ == "__main__":
    main()
